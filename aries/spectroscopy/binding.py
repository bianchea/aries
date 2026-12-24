"""Experiment/molecule binding for the symbolic response IR."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
import numpy as np

from ..conventions.units import convert_time
from .compiler import SymbolicResponseIR
from .schema import RoleBindingError, SchemaError


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str,
                                     separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class PhysicalField:
    field_id: str
    values: object

    def __post_init__(self):
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))

    @property
    def support(self):
        values = self.values
        if values.get("kind",values.get("representation")) in {
                'monochromatic','cw','stationary','continuous_wave'}:
            return -np.inf,np.inf
        if values.get("kind", values.get("representation")) == "impulsive":
            center = float(values.get("center", values.get("center_fs", 0.0)))
            unit = "fs" if "center_fs" in values else values.get("time_unit", "au")
            center *= convert_time(1.0, unit, "au")
            return center, center
        unit = values.get("time_unit", "fs" if (
            "center_fs" in values or "fwhm_fs" in values) else "au")
        scale = convert_time(1.0, unit, "au")
        if "support_lower" in values and "support_upper" in values:
            return (float(values["support_lower"]) * scale,
                    float(values["support_upper"]) * scale)
        if values.get('kind') == 'sampled' and 'time_grid' in values:
            grid = np.asarray(values['time_grid'], float) * scale
            return float(grid.min()), float(grid.max())
        center_value = values.get("center", values.get("center_fs"))
        width_value = values.get("width")
        if width_value is None and "fwhm_fs" in values:
            # Field width is the standard deviation of the complex amplitude.
            import math
            width_value = float(values["fwhm_fs"]) / (2 * math.sqrt(2 * math.log(2)))
        if center_value is not None and width_value is not None:
            center = float(center_value) * scale
            width = float(width_value) * scale
            sigma = float(values.get("support_sigma", 10.0))
            return center - sigma * width, center + sigma * width
        raise RoleBindingError(
            f"field {self.field_id!r} requires explicit support_lower/support_upper "
            "or center/width")


@dataclass(frozen=True)
class ScanCoordinate:
    """One physical response-delay coordinate supplied by an experiment.

    ``interval`` indexes the propagation interval following the corresponding
    interaction in ``interaction_order``.  It is deliberately distinct from
    finite-pulse quadrature coordinates: the latter remain private to the
    temporal execution plan.
    """

    name: str
    coordinate: str
    interval: int
    values: tuple[float, ...]
    unit: str = "au"
    operation: str = "sample"

    def __post_init__(self):
        values = tuple(float(value) for value in self.values)
        if not values or any(not np.isfinite(value) for value in values):
            raise SchemaError(f"scan {self.name!r} requires finite values")
        if self.interval < 0:
            raise SchemaError("scan interval must be nonnegative")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class ExperimentDefinition:
    schema_version: int
    name: str
    spectroscopy: str
    channels: tuple[str, ...]
    bindings: object
    fields: object
    observation_time: float
    geometry: object
    parameters: object
    scans: tuple[ScanCoordinate, ...]
    interaction_order: tuple[str, ...]
    source_hash: str
    semantic_hash: str
    chronology_kind: str = "causal_integration"

    def __post_init__(self):
        for name in ("bindings", "fields", "geometry", "parameters"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "scans", tuple(self.scans))
        object.__setattr__(self, "interaction_order", tuple(self.interaction_order))


@dataclass(frozen=True)
class BoundSymbolicChannel:
    symbolic: object
    fields_by_slot: object

    def __post_init__(self):
        object.__setattr__(self, "fields_by_slot",
                          MappingProxyType(dict(self.fields_by_slot)))


@dataclass(frozen=True)
class BoundResponseProgram:
    symbolic_ir: SymbolicResponseIR
    definition: object
    experiment: ExperimentDefinition
    molecular_model: object
    channels: tuple[BoundSymbolicChannel, ...]
    surfaces_by_role: object
    operators_by_role: object
    molecule_hash: str
    bound_hash: str

    def __post_init__(self):
        object.__setattr__(self, "surfaces_by_role",
                          MappingProxyType(dict(self.surfaces_by_role)))
        object.__setattr__(self, "operators_by_role",
                          MappingProxyType(dict(self.operators_by_role)))




def _molecule_hash(molecule):
    if hasattr(molecule, "semantic_hash"):
        return str(molecule.semantic_hash)
    backend_model = getattr(molecule, "backend_model", None)
    if backend_model is not None:
        return str(backend_model.semantic_hash)
    raise RoleBindingError("molecular binding requires a typed MolecularModel")


def _verify_molecule(symbolic, molecule):
    """Validate symbolic state/operator capabilities against CalculationInput-like models."""
    physical_surfaces = {
        getattr(item, "role", None): item for item in getattr(molecule, "surfaces", ())}
    # Symbolic manifold spelling is independent of molecular state-role
    # spelling; case-insensitive matching is deterministic binding.
    surfaces = {}
    for role in {symbolic.initial_state.surface_role} | {
            endpoint for operator in symbolic.operator_definitions
            for edge in operator.connectivity for endpoint in edge}:
        matches = [item for physical_role, item in physical_surfaces.items()
                   if str(physical_role).casefold() == str(role).casefold()]
        if len(matches) == 1:
            surfaces[role] = matches[0]
    operators = {getattr(item, "role", None): item for item in getattr(molecule, "operators", ())}
    required_surfaces = {symbolic.initial_state.surface_role}
    for operator in symbolic.operator_definitions:
        required_surfaces.update(x for edge in operator.connectivity for x in edge)
        if operator.role not in operators:
            raise RoleBindingError(f"molecule is missing operator role {operator.role!r}")
    missing = sorted(required_surfaces - set(surfaces))
    if missing:
        raise RoleBindingError(f"molecule is missing surface role(s): {', '.join(missing)}")
    for requirement in symbolic.operator_definitions:
        actual = operators[requirement.role]
        actual_edges = set()
        for transition in getattr(actual, "transitions", ()):
            source = transition.from_surface
            target = transition.to_surface
            if source.startswith("role:"):
                source = source[5:]
            else:
                source = getattr(next((x for x in physical_surfaces.values()
                                      if x.object_id == source), None), "role", source)
            if target.startswith("role:"):
                target = target[5:]
            else:
                target = getattr(next((x for x in physical_surfaces.values()
                                      if x.object_id == target), None), "role", target)
            symbolic_source = next((role for role in required_surfaces
                                    if str(role).casefold() == str(source).casefold()), source)
            symbolic_target = next((role for role in required_surfaces
                                    if str(role).casefold() == str(target).casefold()), target)
            actual_edges.add((symbolic_source, symbolic_target))
        missing_edges = set(requirement.connectivity) - actual_edges
        if missing_edges:
            raise RoleBindingError(
                f"operator {requirement.role!r} lacks directed block(s): "
                + ", ".join(f"{a}->{b}" for a, b in sorted(missing_edges)))
    return surfaces, operators


def bind_response(symbolic_ir, *, definition=None, molecule, experiment):
    """Bind physical experiment and molecule without numerical planning."""
    definition = definition or symbolic_ir.definition
    if definition.semantic_declaration_hash != symbolic_ir.semantic_declaration_hash:
        raise RoleBindingError(
            "spectroscopy definition does not match the compiled symbolic IR")
    if experiment.spectroscopy != symbolic_ir.spectroscopy_name:
        raise RoleBindingError(
            f"experiment requests {experiment.spectroscopy!r}, not "
            f"{symbolic_ir.spectroscopy_name!r}")
    surfaces, operators = _verify_molecule(symbolic_ir, molecule)
    channels = []
    wanted = experiment.channels or tuple(channel.name for channel in symbolic_ir.channels)
    for name in wanted:
        symbolic_channel = symbolic_ir.channel(name)
        definition_channel = definition.channel(name)
        slots = {
            factor.field_role for vertex in definition_channel.interactions
            for factor in vertex.field_factors}
        slots.update(factor.field_role
                     for factor in definition_channel.readout_field_factors)
        if symbolic_channel.reference_field_role is not None:
            slots.add(symbolic_channel.reference_field_role)
        missing = sorted(slots - set(experiment.bindings))
        if missing:
            raise RoleBindingError(
                f"experiment is missing field-slot binding(s): {', '.join(missing)}")
        fields = {slot: experiment.fields[experiment.bindings[slot]] for slot in slots}
        channels.append(BoundSymbolicChannel(symbolic_channel, fields))
    molecule_hash = _molecule_hash(molecule)
    payload = {"ir": symbolic_ir.ir_hash, "experiment": experiment.semantic_hash,
               "molecule": molecule_hash, "channels": wanted}
    return BoundResponseProgram(
        symbolic_ir, definition, experiment, molecule, tuple(channels), surfaces,
        operators, molecule_hash, _hash(payload))
