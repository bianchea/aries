"""Builder and canonical engine relations from one common internal chart."""

import numpy as np

from ..vibrational.harmonic import HarmonicTransform


def builder_transform(L_initial, L_target, initial_minus_target):
    """Q_target = J_fi Q_initial + K_fi; differences must be periodic-aware."""
    return (
        np.linalg.solve(L_target, L_initial),
        np.linalg.solve(L_target, initial_minus_target),
    )


def harmonic_transform(initial, target, initial_minus_target):
    J_fi, K_fi = builder_transform(initial.L, target.L, initial_minus_target)
    return HarmonicTransform(
        initial.frequencies,
        target.frequencies,
        np.linalg.solve(J_fi, np.eye(len(K_fi))),
        -np.linalg.solve(J_fi, K_fi),
    )
