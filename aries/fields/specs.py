from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Tuple

import numpy as np


class FieldComponent(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"


class FieldKind(str, Enum):
    IMPULSIVE = "impulsive"
    GAUSSIAN = "gaussian"
    MONOCHROMATIC = "monochromatic"
    SAMPLED = "sampled"


@dataclass(frozen=True)
class InteractionFieldBinding:
    field_id: str
    component: FieldComponent

    def __post_init__(self):
        object.__setattr__(self, "field_id", str(self.field_id))
        object.__setattr__(self, "component", FieldComponent(self.component))


@dataclass(frozen=True)
class FieldSpec:
    """One reusable scalar envelope plus a Cartesian polarization vector.

    Gaussian ``width`` is the standard deviation of the complex field
    amplitude. Runtime times and carrier frequencies use atomic units.
    """

    field_id: str
    kind: FieldKind = FieldKind.IMPULSIVE
    amplitude: complex = 1.0 + 0.0j
    carrier_frequency: Optional[float] = None
    phase: float = 0.0
    polarization: Tuple[complex, ...] = (1.0 + 0.0j, 0.0j, 0.0j)
    center: Optional[float] = None
    width: Optional[float] = None
    time_grid: Optional[Any] = None
    positive_component: Optional[Any] = None
    negative_component: Optional[Any] = None
    outside_grid: str = "zero"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "field_id", str(self.field_id))
        object.__setattr__(self, "kind", FieldKind(self.kind))
        object.__setattr__(self, "amplitude", complex(self.amplitude))
        polarization = tuple(complex(value) for value in self.polarization)
        if len(polarization) != 3:
            raise ValueError("field polarization must contain three Cartesian components")
        object.__setattr__(self, "polarization", polarization)
        if self.kind == FieldKind.GAUSSIAN and (self.width is None or self.width <= 0):
            raise ValueError("Gaussian fields require a positive width")
        if self.kind in {FieldKind.GAUSSIAN, FieldKind.MONOCHROMATIC} and self.carrier_frequency is None:
            raise ValueError("oscillatory fields require carrier_frequency")
        if self.kind == FieldKind.SAMPLED:
            if self.time_grid is None or self.positive_component is None:
                raise ValueError("sampled fields require time_grid and positive_component")
            grid = np.asarray(self.time_grid, dtype=float)
            values = np.asarray(self.positive_component, dtype=complex)
            if grid.ndim != 1 or values.shape != grid.shape or grid.size < 2:
                raise ValueError("sampled field arrays must be matching one-dimensional arrays")
            if np.any(np.diff(grid) <= 0):
                raise ValueError("sampled field time_grid must be strictly increasing")
            if self.negative_component is not None:
                negative = np.asarray(self.negative_component, dtype=complex)
                if negative.shape != grid.shape:
                    raise ValueError("sampled negative component shape mismatch")
                if not np.allclose(negative, values.conj()):
                    raise ValueError("sampled negative component must conjugate the positive component")
        if self.outside_grid not in {"zero", "error", "periodic"}:
            raise ValueError("unsupported sampled-field boundary behavior")

    def _sampled_value(self, time, values=None):
        grid = np.asarray(self.time_grid, dtype=float)
        values = np.asarray(
            self.positive_component if values is None else values, dtype=complex
        )
        query = np.asarray(time, dtype=float)
        if self.outside_grid == "periodic":
            period = grid[-1] - grid[0]
            query = grid[0] + np.mod(query - grid[0], period)
        elif self.outside_grid == "error" and np.any((query < grid[0]) | (query > grid[-1])):
            raise ValueError("sampled field evaluated outside its grid")
        real = np.interp(query, grid, values.real, left=0.0, right=0.0)
        imag = np.interp(query, grid, values.imag, left=0.0, right=0.0)
        return real + 1j * imag

    def evaluate_positive(self, time):
        time = np.asarray(time, dtype=float)
        center = 0.0 if self.center is None else float(self.center)
        if self.kind == FieldKind.IMPULSIVE:
            # Delta collapse is handled by the impulsive compiler. This value is
            # its complex coefficient, not a sampled numerical delta.
            value = np.ones_like(time, dtype=complex) * self.amplitude * np.exp(1j * self.phase)
        elif self.kind == FieldKind.GAUSSIAN:
            delta = time - center
            value = self.amplitude * np.exp(-0.5 * (delta / self.width) ** 2)
            value = value * np.exp(-1j * self.carrier_frequency * delta + 1j * self.phase)
        elif self.kind == FieldKind.MONOCHROMATIC:
            value = self.amplitude * np.exp(
                -1j * self.carrier_frequency * (time - center) + 1j * self.phase
            )
        else:
            value = self._sampled_value(time)
        return complex(value) if value.ndim == 0 else value

    def evaluate_negative(self, time):
        if self.kind == FieldKind.SAMPLED and self.negative_component is not None:
            return self._sampled_value(time, self.negative_component)
        return np.conjugate(self.evaluate_positive(time))

    def evaluate(self, time, component):
        component = FieldComponent(component)
        return self.evaluate_positive(time) if component == FieldComponent.POSITIVE else self.evaluate_negative(time)
