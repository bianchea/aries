"""Typed response definitions consumed by the pathway compiler."""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Optional, Tuple
import math

from ..postprocessing.compiler import PostProcessingDeclaration
from .schema import FieldComponent, InitialStateKind, SchemaError, SignalContract
from .signatures import SignedFieldSignature

@dataclass(frozen=True)
class FieldOccurrence:
    field_role: str
    component: FieldComponent

    def __post_init__(self):
        object.__setattr__(self, "component", FieldComponent.parse(self.component))


@dataclass(frozen=True)
class InteractionOccurrence:
    """One driven molecular vertex or field-free electric-dipole insertion."""

    occurrence_id: str
    field_role: str
    component: FieldComponent
    operator_role: str
    field_factors: tuple[FieldOccurrence, ...] = ()
    coupling_law: str = "electric_dipole_rwa"
    coupling_metadata: Mapping[str, str] = field(default_factory=dict)
    field_permutations: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "component", FieldComponent.parse(self.component))
        if self.coupling_law == "dipole_observation":
            if self.field_factors:
                raise SchemaError("field-free observations cannot consume optical fields")
            object.__setattr__(self, "field_permutations", ((),))
            object.__setattr__(self, "coupling_metadata", dict(self.coupling_metadata))
            return
        factors = tuple(self.field_factors) or (
            FieldOccurrence(self.field_role, self.component),)
        if not factors:
            raise SchemaError("an interaction vertex requires field factors")
        if (self.field_role, self.component) != (
                factors[0].field_role, factors[0].component):
            raise SchemaError("field role/component must identify the first factor")
        object.__setattr__(self, "field_factors", factors)
        object.__setattr__(self, "coupling_metadata", dict(self.coupling_metadata))
        permutations = tuple(self.field_permutations) or (tuple(range(len(factors))),)
        expected = tuple(range(len(factors)))
        if any(tuple(sorted(item)) != expected for item in permutations):
            raise SchemaError("field permutations must permute every field slot once")
        object.__setattr__(self, "field_permutations",
                          tuple(tuple(item) for item in permutations))

    @property
    def applied_field_degree(self):
        return len(self.field_factors)


@dataclass(frozen=True)
class ChannelDefinition:
    name: str
    interactions: Tuple[InteractionOccurrence, ...]
    output_role: str
    final_ket_role: str
    final_bra_role: str
    detector: str
    allowed_outputs: Tuple[str, ...]
    readout_operator_role: str
    carrier_expression: str
    optional_local_oscillator_role: Optional[str]
    phase_matching_expression: str = ""
    readout_kind: str = "local_trace"
    signal: SignalContract | None = None
    derived_signature: SignedFieldSignature | None = None
    expected_output_signature: str = ""
    axis_operations: tuple = ()
    response_phase: complex = 1 + 0j
    readout_field_factors: Tuple[FieldOccurrence, ...] = ()
    readout_coupling_law: str | None = None
    allowed_final_state_pairs: Tuple[Tuple[str, str], ...] = ()
    chronology: str = "unordered"
    readout_coupling_metadata: Mapping[str, object] = field(default_factory=dict)
    # Constraints supplied by the explicit public state sequence.
    explicit_state_history: Tuple[Tuple[str, str], ...] = ()
    forced_branches: Tuple[str | None, ...] = ()

    @property
    def order(self):
        return self.interaction_count

    @property
    def interaction_count(self):
        return sum(item.coupling_law != 'dipole_observation' for item in self.interactions)

    @property
    def applied_field_degree(self):
        return (sum(item.applied_field_degree for item in self.interactions)
                + len(self.readout_field_factors))


@dataclass(frozen=True)
class SpectroscopyDefinition:
    schema_version: int
    name: str
    description: str
    default_channel: str
    interaction_model: str
    pathway_sum: str
    field_roles: Tuple[str, ...]
    optional_detection_field_roles: Tuple[str, ...]
    operator_roles: Tuple[str, ...]
    surface_roles: Tuple[str, ...]
    initial_state: object
    channels: Mapping[str, ChannelDefinition]
    postprocessing: tuple[PostProcessingDeclaration, ...] = ()
    source_hash: str = field(default="", compare=False)
    semantic_declaration_hash: str = field(default="", compare=True)
    operator_definitions: Mapping[str, object] = field(default_factory=dict)
    required_manifolds: Tuple[str, ...] = ()
    optional_manifolds: Tuple[str, ...] = ()
    surface_energies: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "channels", MappingProxyType(dict(self.channels)))
        object.__setattr__(self, "postprocessing", tuple(self.postprocessing))
        object.__setattr__(self, "operator_definitions",
                          MappingProxyType(dict(self.operator_definitions)))
        object.__setattr__(self, "surface_energies",
                          MappingProxyType({str(k): float(v) for k, v in self.surface_energies.items()}))

    def channel(self, name=None):
        selected = name or self.default_channel
        try:
            return self.channels[selected]
        except KeyError as exc:
            raise SchemaError("unknown channel %r (available: %s)" %
                              (selected, ", ".join(self.channels))) from exc


@dataclass(frozen=True)
class InitialStateDefinition:
    ket_surface_role: str
    bra_surface_role: str
    kind: InitialStateKind = InitialStateKind.PURE_PRODUCT

    @property
    def surface_role(self):
        if self.ket_surface_role != self.bra_surface_role:
            return None
        return self.ket_surface_role


@dataclass(frozen=True)
class OperatorDefinition:
    role: str
    kind: str
    connectivity: tuple[tuple[str, str], ...]
    optional_connectivity: tuple[tuple[str, str], ...] = ()
    optical_tensor_slots: tuple[str, ...] = ()
    coordinate_reference: str = ""
    optical_frequency_arguments: tuple[str, ...] = ()
    units: str = ""
    convention_metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not self.kind:
            raise SchemaError("property kind cannot be empty")
        object.__setattr__(self, "convention_metadata", dict(self.convention_metadata))


@dataclass(frozen=True)
class AxisOperation:
    coordinate: str
    operation: str
    sign: int | None = None
    frequency_coordinate: str | None = None
    frequency_values: tuple[float, ...] = ()

    def __post_init__(self):
        if self.operation not in {"keep", "fourier", "integrate"}:
            raise SchemaError(f"unsupported axis operation {self.operation!r}")
        if self.operation == "fourier" and self.sign not in {-1, 1}:
            raise SchemaError("fourier axis operation requires sign = + or -")
        if self.operation != "fourier" and self.sign is not None:
            raise SchemaError("keep axis operation does not accept a sign")
        values = tuple(float(value) for value in self.frequency_values)
        if values and (not all(map(math.isfinite, values)) or
                       any(b <= a for a, b in zip(values, values[1:]))):
            raise SchemaError("physical Fourier frequencies must be finite and increasing")
        if values and self.operation != "fourier":
            raise SchemaError("physical Fourier frequencies require a Fourier operation")
        object.__setattr__(self, "frequency_values", values)
