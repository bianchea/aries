"""Typed topology compiler, independent of molecule and experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import itertools
import json

from .response_definition import SpectroscopyDefinition
from .interaction_models import action_choices
from .schema import Branch, Direction, SchemaError


@dataclass(frozen=True)
class SymbolicAction:
    chronological_slot: int
    occurrence_id: str
    field_role: str
    field_component: str
    operator_role: str
    branch: str
    direction: str
    from_surface_role: str
    to_surface_role: str
    field_factors: tuple[tuple[str, str], ...] = ()
    coupling_law: str = "electric_dipole_rwa"
    property_tensor_convention: str = "ordered"
    coupling_permutation_convention: str = "declared"

    @property
    def time_symbol(self):
        return self.occurrence_id + '.t'


@dataclass(frozen=True)
class SymbolicPathway:
    pathway_id: str
    actions: tuple[SymbolicAction, ...]
    state_pair_history: tuple[tuple[str, str], ...]
    hamiltonian_sequence: tuple[tuple[str, str], ...]
    liouville_prefactor: complex


@dataclass(frozen=True)
class SymbolicChannelIR:
    name: str
    unordered_occurrences: tuple
    derived_frequency_signature: str
    derived_wavevector_signature: str
    reference_field_role: str | None
    readout_kind: str
    signal_kind: str
    pathways: tuple[SymbolicPathway, ...]
    interaction_count: int = 0
    applied_field_degree: int = 0
    readout_field_factors: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class SymbolicResponseIR:
    schema_version: int
    spectroscopy_name: str
    semantic_declaration_hash: str
    interaction_model: str
    initial_state: object
    operator_definitions: tuple
    channels: tuple[SymbolicChannelIR, ...]
    ir_hash: str
    definition: SpectroscopyDefinition = field(repr=False, compare=False)

    def channel(self, name=None):
        selected = name or self.definition.default_channel
        for channel in self.channels:
            if channel.name == selected:
                return channel
        raise SchemaError(f"unknown symbolic channel {selected!r}")


def _liouville_prefactor(branches):
    branches = tuple(branches)
    return (1j ** len(branches)) * ((-1) ** branches.count(Branch.BRA))


def _edge_direction(source, target, initial):
    if source == target:
        return None
    if source == initial and target != initial:
        return Direction.RAISING
    if target == initial and source != initial:
        return Direction.LOWERING
    return None


def _targets(operator, current, direction, branch, initial, surface_energies=None):
    """Apply ``|target><source|`` by matrix multiplication on either side."""
    result = []
    for source, target in operator.connectivity:
        if direction is not None:
            # The default one-photon electric-dipole RWA convention.
            if source == current:
                if surface_energies and source in surface_energies and target in surface_energies:
                    delta = surface_energies[target] - surface_energies[source]
                    valid = (delta > 0 if direction is Direction.RAISING else delta < 0)
                else:
                    valid = _edge_direction(source, target, initial) is direction
                if valid:
                    result.append(target)
        elif branch is Branch.KET and source == current:
            result.append(target)
        elif branch is Branch.BRA and target == current:
            result.append(source)
    return tuple(dict.fromkeys(result))


def _field_factor_payload(occurrence):
    return tuple((factor.field_role, factor.component.value)
                 for factor in occurrence.field_factors)


def _choice_components(occurrence):
    if occurrence.coupling_law == 'dipole_observation':
        return (occurrence.coupling_metadata['observation_component'],)
    return tuple(factor.component for factor in occurrence.field_factors)


def _compile_channel(definition, channel):
    initial = definition.initial_state.surface_role
    accepted = []
    occurrence_orders = ((tuple(channel.interactions),) if
                         channel.chronology == "declared" else
                         itertools.permutations(channel.interactions))
    for occurrence_order in occurrence_orders:
        alternatives = tuple(tuple(replace(
            occurrence,
            field_factors=tuple(occurrence.field_factors[index]
                                for index in permutation),
            field_role=(occurrence.field_factors[permutation[0]].field_role
                        if permutation else occurrence.field_role),
            component=(occurrence.field_factors[permutation[0]].component
                       if permutation else occurrence.component),
            field_permutations=(tuple(range(len(permutation))),))
            for permutation in occurrence.field_permutations)
            for occurrence in occurrence_order)
        for assigned_order in itertools.product(*alternatives):
            choices = tuple(action_choices(occurrence.coupling_law,
                                           _choice_components(occurrence))
                            for occurrence in assigned_order)
            for selected in itertools.product(*choices):
                partial = [(initial, initial, (), ((initial, initial),))]
                for slot, (occurrence, choice) in enumerate(
                        zip(assigned_order, selected)):
                    if channel.forced_branches:
                        forced = channel.forced_branches[slot]
                        if forced and choice.branch.value != forced:
                            partial = []
                            break
                    operator = definition.operator_definitions[
                        occurrence.operator_role]
                    next_partial = []
                    for ket, bra, actions, history in partial:
                        current = ket if choice.branch is Branch.KET else bra
                        for target in _targets(
                                operator, current, choice.direction,
                                choice.branch, initial,
                                definition.surface_energies):
                            new_ket = (target if choice.branch is Branch.KET
                                       else ket)
                            new_bra = (target if choice.branch is Branch.BRA
                                       else bra)
                            action = SymbolicAction(
                                slot, occurrence.occurrence_id,
                                occurrence.field_role,
                                (occurrence.coupling_metadata['observation_component']
                                 if occurrence.coupling_law == 'dipole_observation'
                                 else occurrence.component.value),
                                occurrence.operator_role,
                                choice.branch.value,
                                (choice.direction.value if choice.direction
                                 else "algebraic"),
                                current, target,
                                _field_factor_payload(occurrence),
                                occurrence.coupling_law,
                                occurrence.coupling_metadata.get(
                                    "tensor_convention", "ordered"),
                                occurrence.coupling_metadata.get(
                                    "field_slot_permutation_convention",
                                    "declared"))
                            next_partial.append((
                                new_ket, new_bra, actions + (action,),
                                history + ((new_ket, new_bra),)))
                    if channel.explicit_state_history:
                        expected = channel.explicit_state_history[slot + 1]
                        next_partial = [item for item in next_partial
                                        if item[0:2] == expected]
                    partial = next_partial
                for ket, bra, actions, history in partial:
                    allowed = channel.allowed_final_state_pairs or (
                        (channel.final_ket_role, channel.final_bra_role),)
                    if (ket, bra) not in allowed:
                        continue
                    accepted.append((actions, history))

    unique = {}
    for actions, history in accepted:
        key = tuple((a.occurrence_id, a.branch, a.direction,
                     a.from_surface_role, a.to_surface_role, a.field_factors)
                    for a in actions)
        unique.setdefault(key, (actions, history))
    prefix = f"{definition.name}-{channel.name}".upper().replace("-", "_")
    pathways = []
    for index, (actions, history) in enumerate(unique.values(), 1):
        pathways.append(SymbolicPathway(
            f"{prefix}-{index:03d}", actions, history, history[1:],
            _liouville_prefactor(tuple(Branch(a.branch) for a in actions
                                       if a.coupling_law != 'dipole_observation'))))
    signal = channel.signal
    return SymbolicChannelIR(
        channel.name,
        tuple((item.occurrence_id, item.field_role, item.component.value,
               item.operator_role) for item in channel.interactions),
        channel.derived_signature.canonical,
        channel.derived_signature.canonical,
        signal.reference_field_role,
        channel.readout_kind,
        signal.kind.value,
        tuple(pathways), channel.interaction_count, channel.applied_field_degree,
        tuple((factor.field_role, factor.component.value)
              for factor in channel.readout_field_factors))


def compile_spectroscopy(definition: SpectroscopyDefinition) -> SymbolicResponseIR:
    """Compile symbolic topology without inspecting molecule or pulse values."""
    if definition.schema_version != 3:
        raise SchemaError("response definitions must use schema version 3")
    channels = tuple(_compile_channel(definition, definition.channels[name])
                     for name in definition.channels)
    payload = {
        "schema": 3,
        "definition": definition.semantic_declaration_hash,
        "channels": [asdict(channel) for channel in channels],
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str,
                                       separators=(",", ":")).encode()).hexdigest()
    return SymbolicResponseIR(
        3, definition.name, definition.semantic_declaration_hash,
        definition.interaction_model, definition.initial_state,
        tuple(definition.operator_definitions.values()), channels, digest,
        definition)
