"""Typed physical meaning for arrays crossing response-pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DataStage(str, Enum):
    KERNEL = "molecular_kernel"
    RESPONSE = "response"
    MEASUREMENT = "measurement"
    PRESENTATION = "presentation"


class Domain(str, Enum):
    HISTORY = "history"
    TIME = "time"
    FREQUENCY = "frequency"
    MIXED = "mixed"
    DISCRETE = "discrete"


class ScalarType(str, Enum):
    REAL = "real"
    COMPLEX = "complex"


class QuantityKind(str, Enum):
    MOLECULAR_CORRELATION = "molecular_correlation"
    MOLECULAR_RESPONSE = "molecular_response"
    PROJECTED_AMPLITUDE = "projected_amplitude"
    RESPONSE_FUNCTION = "response_function"
    POLARIZATION = "polarization"
    TENSOR = "tensor"
    SCALAR_OBSERVABLE = "scalar_observable"
    POLARIZABILITY = "polarizability"
    EMITTED_FIELD = "emitted_field"
    HETERODYNE_SIGNAL = "heterodyne_signal"
    HOMODYNE_SIGNAL = "homodyne_signal"
    ABSORPTION_CROSS_SECTION = "absorption_cross_section"
    REPORTED_POLARIZATION = "reported_polarization"
    DIFFERENTIAL_CROSS_SECTION = "differential_cross_section"
    PRESENTED_SPECTRUM = "presented_spectrum"


_ALLOWED_STAGES = {
    QuantityKind.TENSOR: {DataStage.RESPONSE},
    QuantityKind.SCALAR_OBSERVABLE: {DataStage.MEASUREMENT},
    QuantityKind.MOLECULAR_CORRELATION: {DataStage.KERNEL},
    QuantityKind.MOLECULAR_RESPONSE: {DataStage.KERNEL},
    QuantityKind.PROJECTED_AMPLITUDE: {DataStage.RESPONSE},
    QuantityKind.RESPONSE_FUNCTION: {DataStage.RESPONSE},
    QuantityKind.POLARIZATION: {DataStage.RESPONSE, DataStage.MEASUREMENT},
    QuantityKind.POLARIZABILITY: {DataStage.RESPONSE},
    QuantityKind.EMITTED_FIELD: {DataStage.MEASUREMENT},
    QuantityKind.HETERODYNE_SIGNAL: {DataStage.MEASUREMENT},
    QuantityKind.HOMODYNE_SIGNAL: {DataStage.MEASUREMENT},
    QuantityKind.ABSORPTION_CROSS_SECTION: {DataStage.MEASUREMENT},
    QuantityKind.REPORTED_POLARIZATION: {DataStage.MEASUREMENT},
    QuantityKind.DIFFERENTIAL_CROSS_SECTION: {DataStage.MEASUREMENT},
    QuantityKind.PRESENTED_SPECTRUM: {DataStage.PRESENTATION},
}


@dataclass(frozen=True)
class QuantitySpec:
    """Semantic contract independent of a display/serialization variable name."""

    quantity_id: str
    kind: QuantityKind
    stage: DataStage
    domain: Domain
    axes: tuple[str, ...] = ()
    tensor_indices: tuple[str, ...] = ()
    units: str = "au"
    scalar_type: ScalarType = ScalarType.COMPLEX
    display_name: str | None = None
    semantic_role: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "kind", QuantityKind(self.kind))
        object.__setattr__(self, "stage", DataStage(self.stage))
        object.__setattr__(self, "domain", Domain(self.domain))
        object.__setattr__(self, "scalar_type", ScalarType(self.scalar_type))
        object.__setattr__(self, "axes", tuple(self.axes))
        object.__setattr__(self, "tensor_indices", tuple(self.tensor_indices))
        if self.stage not in _ALLOWED_STAGES[self.kind]:
            raise ValueError(
                f"quantity {self.kind.value} cannot live at stage {self.stage.value}")


__all__ = ("DataStage", "Domain", "ScalarType", "QuantityKind", "QuantitySpec")
