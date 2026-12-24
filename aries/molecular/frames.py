"""Immutable harmonic preparation frame shared by Cartesian and internal adapters."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class HarmonicFrame:
    frequencies: np.ndarray
    modes: np.ndarray
    minimum: np.ndarray
    energy: float
    rotation: np.ndarray
    reference_geometry: np.ndarray
    diagnostics: dict

    def __post_init__(self):
        for name in ('frequencies', 'modes', 'minimum', 'rotation', 'reference_geometry'):
            value = np.array(getattr(self, name), copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)
