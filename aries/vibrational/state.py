"""Canonical, source-independent input to spectroscopy calculations."""

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from ..transition_properties import PreparedTransitionProperties
from .harmonic import HarmonicTransform


@dataclass(frozen=True)
class HarmonicDiagnostics:
    """Continuous harmonic-model diagnostics; NaN means unavailable."""

    maximum_geometry_displacement: float = np.nan
    maximum_gradient: float = np.nan
    minimum_metric_eigenvalue: float = np.nan
    maximum_metric_eigenvalue: float = np.nan

    def __post_init__(self):
        names = (
            "maximum_geometry_displacement",
            "maximum_gradient",
            "minimum_metric_eigenvalue",
            "maximum_metric_eigenvalue",
        )
        values = []
        for name in names:
            value = float(getattr(self, name))
            if np.isinf(value):
                raise ValueError(f"{name} must be finite or NaN")
            values.append(value)
            object.__setattr__(self, name, value)

        displacement, gradient, minimum, maximum = values
        for name, value in ((names[0], displacement), (names[1], gradient)):
            if np.isfinite(value) and value < 0.0:
                raise ValueError(f"{name} must be nonnegative")
        min_finite, max_finite = np.isfinite(minimum), np.isfinite(maximum)
        if min_finite != max_finite:
            raise ValueError("metric eigenvalue bounds must both be finite or both be NaN")
        if min_finite and (minimum <= 0.0 or maximum <= 0.0 or minimum > maximum):
            raise ValueError("metric eigenvalue bounds must be positive and ordered")


def maximum_atomic_gradient(gradient, n_atoms):
    """Return max atom-wise Cartesian gradient norm; omitted means stationary."""
    if gradient is None:
        return 0.0
    values = np.asarray(gradient, dtype=float)
    if values.shape == (3, n_atoms):
        atom_vectors = values.T
    elif values.shape == (n_atoms, 3):
        atom_vectors = values
    elif values.shape == (3 * n_atoms,):
        atom_vectors = values.reshape(n_atoms, 3)
    else:
        raise ValueError("Cartesian gradient must contain 3*n_atoms components")
    if not np.all(np.isfinite(atom_vectors)):
        raise ValueError("Cartesian gradient must contain only finite values")
    return float(np.max(np.linalg.norm(atom_vectors, axis=1), initial=0.0))


@dataclass(frozen=True)
class PreparedVibronicState:
    """Harmonic model and prepared transition properties for one electronic state.

    ``energy_diff`` is the source producer's model 0-0 energy: the electronic
    transition energy with its existing zero-point/model correction. It is
    not an incident-detuned energy; incident-frequency handling belongs to
    the spectroscopy calculation.
    """

    transform: HarmonicTransform
    properties: PreparedTransitionProperties
    energy_diff: float
    diagnostics: HarmonicDiagnostics = field(default_factory=HarmonicDiagnostics)
    metadata: Mapping[str, object] | None = None

    def __post_init__(self):
        if not isinstance(self.transform, HarmonicTransform):
            raise TypeError("transform must be a HarmonicTransform")
        if not isinstance(self.properties, PreparedTransitionProperties):
            raise TypeError("properties must be PreparedTransitionProperties")
        if not isinstance(self.diagnostics, HarmonicDiagnostics):
            raise TypeError("diagnostics must be HarmonicDiagnostics")
        energy_diff = float(self.energy_diff)
        if not np.isfinite(energy_diff):
            raise ValueError("energy_diff must be finite")
        object.__setattr__(self, "energy_diff", energy_diff)
        if self.metadata is not None:
            object.__setattr__(self, "metadata", dict(self.metadata))
