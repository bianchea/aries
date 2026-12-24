"""Spectroscopy-neutral declarative response-program intermediate representation.

The objects in this module describe *what* response is requested.  They do
not select an integration backend and carry no built-in spectroscopy names.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Protocol, runtime_checkable

from .contracts import (OutputLayout, ResponseIdentity, immutable_metadata,
                        stable_digest)


class ProgramCompilationError(Exception):
    """A declarative response cannot be lowered to a numerical program."""


class UnsupportedBoundaryError(ProgramCompilationError):
    pass


class UnsupportedReadoutError(ProgramCompilationError):
    pass


class CoordinatePlanConstructionError(ProgramCompilationError):
    pass


class InteractionSide(str, Enum):
    KET = "ket"
    BRA = "bra"


@dataclass(frozen=True)
class OperatorSpec:
    identifier: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.identifier:
            raise ProgramCompilationError("operator identifier cannot be empty")
        object.__setattr__(self, "metadata", immutable_metadata(self.metadata))


# Preferred scientific spelling; operators remain the algebraic objects
# applied by response programs, while the bound data are molecular properties.
PropertySpec = OperatorSpec


@dataclass(frozen=True)
class FieldBinding:
    identifier: str
    component: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.identifier or not self.component:
            raise ProgramCompilationError("field binding requires identifier and component")
        object.__setattr__(self, "metadata", immutable_metadata(self.metadata))


@dataclass(frozen=True)
class CouplingLaw:
    """Physics carried by a local light/matter vertex, not by its property.

    ``tensor_convention`` is deliberately explicit because an ordered
    two-photon tensor and a photon-permutation-summed tensor must not be
    multiplied by the same combinatorial factor.
    """

    identifier: str
    hamiltonian_prefactor: complex = 1 + 0j
    tensor_convention: str = "ordered"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.identifier:
            raise ProgramCompilationError("coupling law identifier cannot be empty")
        if self.tensor_convention not in {"ordered", "permutation_summed"}:
            raise ProgramCompilationError(
                "tensor_convention must be ordered or permutation_summed")
        object.__setattr__(self, "metadata", immutable_metadata(self.metadata))


@dataclass(frozen=True)
class TransitionSpec:
    from_surface: str
    to_surface: str
    direction: str = ""

    def __post_init__(self) -> None:
        if not self.from_surface or not self.to_surface:
            raise ProgramCompilationError("transition surfaces cannot be empty")


@dataclass(frozen=True)
class ActionConstraint:
    kind: str
    target: str
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.kind or not self.target:
            raise ProgramCompilationError("action constraint requires kind and target")
        object.__setattr__(self, "parameters", immutable_metadata(self.parameters))


@dataclass(frozen=True)
class InteractionAction:
    side: InteractionSide
    operator: OperatorSpec
    field: FieldBinding
    transition: TransitionSpec
    time_label: str
    constraints: tuple[ActionConstraint, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    field_factors: tuple[FieldBinding, ...] = ()
    coupling: CouplingLaw = field(
        default_factory=lambda: CouplingLaw("electric_dipole_rwa"))

    def __post_init__(self) -> None:
        object.__setattr__(self, "side", InteractionSide(self.side))
        if not self.time_label:
            raise ProgramCompilationError("interaction time_label cannot be empty")
        factors = tuple(self.field_factors) or ((self.field,) if self.field else ())
        if not factors:
            raise ProgramCompilationError(
                "interaction action requires at least one field factor")
        if self.field is not None and factors[0] != self.field:
            raise ProgramCompilationError(
                "field must equal the first field_factors entry")
        object.__setattr__(self, "field_factors", factors)
        object.__setattr__(self, "metadata", immutable_metadata(self.metadata))

    @property
    def applied_field_degree(self) -> int:
        return len(self.field_factors)

    @property
    def identity(self) -> str:
        return stable_digest(self)


@runtime_checkable
class BoundarySpec(Protocol):
    @property
    def identity(self) -> str: ...


@dataclass(frozen=True)
class PureProductBoundary:
    ket_surface: str
    bra_surface: str
    ket_state: Mapping[str, int] = field(default_factory=dict)
    bra_state: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.ket_surface or not self.bra_surface:
            raise UnsupportedBoundaryError("pure-product boundary requires ket and bra surfaces")
        object.__setattr__(self, "ket_state", immutable_metadata(self.ket_state))
        object.__setattr__(self, "bra_state", immutable_metadata(self.bra_state))

    @property
    def identity(self) -> str:
        return stable_digest({"kind": "pure_product", **self.__dict__})


def canonical_vibrational_occupations(
    occupations: Mapping[str, int] | None,
) -> dict[str, int]:
    """Return a stable sparse mapping for nonzero vibrational occupations."""
    return {
        str(mode): int(value)
        for mode, value in sorted((occupations or {}).items())
        if int(value) != 0
    }


@dataclass(frozen=True)
class ThermalBoundary:
    """Representable future boundary; current Gaussian lowering rejects it."""
    temperature: float
    surface: str

    @property
    def identity(self) -> str:
        return stable_digest({"kind": "thermal", "temperature": self.temperature,
                              "surface": self.surface})


@runtime_checkable
class ReadoutSpec(Protocol):
    @property
    def identity(self) -> str: ...


@dataclass(frozen=True)
class LocalTraceReadout:
    operator: OperatorSpec
    ket_surface: str
    bra_surface: str
    field_factors: tuple[FieldBinding, ...] = ()
    coupling: CouplingLaw | None = None

    @property
    def identity(self) -> str:
        return stable_digest({"kind": "local_trace", **self.__dict__})


@dataclass(frozen=True)
class StateProjectionReadout:
    ket_surface: str
    bra_surface: str
    ket_state: Mapping[str, int] = field(default_factory=dict)
    bra_state: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "ket_state", immutable_metadata(self.ket_state))
        object.__setattr__(self, "bra_state", immutable_metadata(self.bra_state))

    @property
    def identity(self) -> str:
        return stable_digest({"kind": "state_projection", **self.__dict__})


@dataclass(frozen=True)
class ProjectedOperatorReadout:
    """Readout that projects onto specific vibrational states with an operator.

    Represents ⟨f| Ô |Φ(t)⟩ — a final-state projection with an operator.

    Attributes
    ----------
    operator : OperatorSpec
        The operator applied before projection (e.g., outgoing dipole).
    surface : str
        The electronic surface for both ket and bra projection.
    quanta : Mapping[str, int]
        Final vibrational quanta per mode (e.g., ``{"h": 1}`` for 0→1).
        Empty mapping means ground-state projection (Rayleigh).
    output_indices : tuple[str, ...]
        Cartesian tensor output component labels (e.g., ``("x", "y", "z")``).
    """

    operator: OperatorSpec
    surface: str
    quanta: Mapping[str, int] = field(default_factory=dict)
    output_indices: tuple[str, ...] = ()
    field_factors: tuple[FieldBinding, ...] = ()
    coupling: CouplingLaw | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "quanta", immutable_metadata(self.quanta))
        object.__setattr__(self, "field_factors", tuple(self.field_factors))

    @property
    def identity(self) -> str:
        return stable_digest({
            "kind": "projected_operator",
            "operator": self.operator.identifier,
            "surface": self.surface,
            "quanta": dict(self.quanta),
            "output_indices": list(self.output_indices),
        })


@dataclass(frozen=True)
class DirectAmplitudeReadout:
    component_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.component_names or len(set(self.component_names)) != len(self.component_names):
            raise UnsupportedReadoutError("direct readout components must be nonempty and unique")

    @property
    def identity(self) -> str:
        return stable_digest({"kind": "direct_amplitude", "components": self.component_names})


@dataclass(frozen=True)
class ObservationSpec:
    label: str
    value: float | None = None
    retained: bool = False

    @property
    def identity(self) -> str:
        return stable_digest(self)


@dataclass(frozen=True)
class ResponseProgram:
    """One ordered interaction sequence and its numerical boundary/readout."""
    identity: ResponseIdentity
    initial_boundary: BoundarySpec
    actions: tuple[InteractionAction, ...]
    final_readout: ReadoutSpec
    observation_request: ObservationSpec | None
    output_layout: OutputLayout
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.actions:
            raise ProgramCompilationError("response program requires at least one action")
        labels = tuple(action.time_label for action in self.actions)
        if len(set(labels)) != len(labels):
            raise ProgramCompilationError("interaction time labels must be unique")
        positions = {label: index for index, label in enumerate(labels)}
        for index, action in enumerate(self.actions):
            for constraint in action.constraints:
                if constraint.kind in {"after", "before"} and constraint.target not in positions:
                    raise ProgramCompilationError(
                        f"constraint target {constraint.target!r} is not an action time label")
                if constraint.kind == "after" and positions[constraint.target] >= index:
                    raise ProgramCompilationError("declared action order violates an 'after' constraint")
                if constraint.kind == "before" and positions[constraint.target] <= index:
                    raise ProgramCompilationError("declared action order violates a 'before' constraint")
        object.__setattr__(self, "metadata", immutable_metadata(self.metadata))

    @property
    def order(self) -> int:
        return len(self.actions)

    @property
    def action_count(self) -> int:
        return len(self.actions)

    @property
    def applied_field_degree(self) -> int:
        """Number of applied field occurrences, distinct from vertex count."""
        return (sum(action.applied_field_degree for action in self.actions)
                + len(getattr(self.final_readout, "field_factors", ())))


@dataclass(frozen=True)
class LoweredProgramStructure:
    """Order-generated structural input to the existing Gaussian compiler.

    Scientific lowering adapters translate this neutral structure to the
    already validated ``LoweredGaussianGraph`` representation.
    """
    action_count: int
    interval_labels: tuple[str, ...]
    node_labels: tuple[str, ...]
    interaction_labels: tuple[str, ...]
    boundary_identity: str
    readout_identity: str


def lower_program_structure(program: ResponseProgram) -> LoweredProgramStructure:
    n = program.action_count
    return LoweredProgramStructure(
        n, tuple(action.time_label for action in program.actions),
        tuple(f"node_{index}" for index in range(n + 1)),
        tuple(f"interaction_{index}" for index in range(n)),
        program.initial_boundary.identity, program.final_readout.identity)


@dataclass(frozen=True)
class NumericalCoordinateSpec:
    chart: str
    axis_names: tuple[str, ...] = ()
    observation: float | None = None


class CoordinatePlanFactory:
    """Build arbitrary-dimensional plans from program structure, never names."""

    def build(self, program: ResponseProgram, spec: NumericalCoordinateSpec):
        from .contracts import (DirectCoordinatePlan,
                                DirectIntervalCoordinatePlan,
                                ObservedIntervalCoordinatePlan)
        names = spec.axis_names or tuple(action.time_label for action in program.actions)
        if len(names) != program.action_count:
            raise CoordinatePlanConstructionError(
                "coordinate axis count must equal the number of program actions")
        if spec.chart == "direct":
            return DirectCoordinatePlan(names)
        if spec.chart == "intervals":
            return DirectIntervalCoordinatePlan(names)
        if spec.chart == "observed_intervals":
            if spec.observation is None:
                raise CoordinatePlanConstructionError("observed intervals require an observation")
            return ObservedIntervalCoordinatePlan(names, float(spec.observation))
        raise CoordinatePlanConstructionError(f"unknown coordinate chart {spec.chart!r}")
