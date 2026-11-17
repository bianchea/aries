"""Internal preprocessing uses bohr, Hartree, and electron masses."""

import numpy as np

from ..constants import amu_to_au


def coordinates(x):
    """Validate atom-major (N, 3) Cartesian coordinates in bohr."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not np.all(np.isfinite(x)):
        raise ValueError("coordinates must have finite atom-major shape (N, 3)")
    return x


def cartesian_masses(masses_amu):
    masses = np.asarray(masses_amu, dtype=float)
    if masses.ndim != 1 or not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("atomic masses must be finite and positive")
    return np.repeat(masses * amu_to_au, 3)
