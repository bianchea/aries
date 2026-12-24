from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Tuple

import numpy as np
from scipy.integrate import trapezoid

from ..fields import FieldComponent
from ..optical_math import project_polarization


class DetectionKind(str, Enum):
    HETERODYNE = "heterodyne"
    HOMODYNE = "homodyne"


@dataclass(frozen=True)
class DetectionSpec:
    detection_id: str
    kind: DetectionKind
    source_polarization_id: str
    local_oscillator_field_id: Optional[str] = None
    local_oscillator_component: Optional[FieldComponent] = None
    analyzer_polarization: Optional[Tuple[complex, ...]] = None
    quadrature: str = "phase"
    phase: float = 0.0
    integrate_over_time: bool = False
    background_subtraction: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "kind", DetectionKind(self.kind))
        if self.analyzer_polarization is not None:
            analyzer = tuple(complex(value) for value in self.analyzer_polarization)
            if len(analyzer) != 3:
                raise ValueError("analyzer polarization requires three components")
            object.__setattr__(self, "analyzer_polarization", analyzer)
        if self.kind == DetectionKind.HETERODYNE:
            if self.local_oscillator_field_id is None:
                raise ValueError("heterodyne detection requires a local oscillator")
            if self.local_oscillator_component is None:
                object.__setattr__(self, "local_oscillator_component", FieldComponent.NEGATIVE)
        if self.quadrature not in {"real", "imaginary", "phase"}:
            raise ValueError("unsupported detection quadrature")


def detect(polarization, spec, fields, observation_grid=None):
    """Apply ideal heterodyne or homodyne detection to complex polarization."""

    projected = project_polarization(polarization, spec.analyzer_polarization)
    if spec.kind == DetectionKind.HOMODYNE:
        if spec.analyzer_polarization is None and np.asarray(projected).ndim > 0 and np.asarray(projected).shape[-1] == 3:
            signal = np.sum(np.abs(projected) ** 2, axis=-1)
        else:
            signal = np.abs(projected) ** 2
    else:
        field = fields[spec.local_oscillator_field_id]
        times = 0.0 if observation_grid is None else observation_grid
        local_oscillator = field.evaluate(times, spec.local_oscillator_component)
        cross = np.exp(-1j * spec.phase) * local_oscillator * projected
        if spec.quadrature == "imaginary":
            signal = 2.0 * np.imag(cross)
        else:
            signal = 2.0 * np.real(cross)
        if not spec.background_subtraction:
            signal = signal + np.abs(local_oscillator) ** 2 + np.abs(projected) ** 2
    signal = np.asarray(signal, dtype=float)
    if spec.integrate_over_time:
        if observation_grid is None:
            return float(np.sum(signal))
        return float(trapezoid(signal, np.asarray(observation_grid, dtype=float)))
    return float(signal) if signal.ndim == 0 else signal
