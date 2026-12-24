"""Generalized harmonic modes with y-y0 = L Q and L.T G^-1 L = I."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StateInternalModel:
    F: np.ndarray
    G: np.ndarray
    gradient: np.ndarray
    L: np.ndarray
    frequencies: np.ndarray
    cartesian_mode_vectors: np.ndarray
    # Local inverse Wilson map dx/dy, before the surface's native modes L.
    # Property preparation can therefore use A @ L_reference directly.
    cartesian_map: np.ndarray | None = None

    def transform_cartesian_property_gradient(self, derivative):
        return np.asarray(derivative) @ self.cartesian_mode_vectors


def solve_normal_modes(F, G, *, gradient=None, cartesian_map=None):
    F, G = np.asarray(F, float), np.asarray(G, float)
    if F.ndim != 2 or F.shape != G.shape or F.shape[0] != F.shape[1]:
        raise ValueError("F and G must have matching square shapes")
    if not np.all(np.isfinite(F)) or not np.all(np.isfinite(G)):
        raise ValueError("harmonic matrices must be finite")
    if not np.allclose(F, F.T) or not np.allclose(G, G.T):
        raise ValueError("harmonic matrices must be symmetric")
    R = np.linalg.cholesky(G)
    values, U = np.linalg.eigh(R.T @ F @ R)
    L = R @ U
    signs = np.where(L[np.argmax(abs(L), axis=0), np.arange(L.shape[1])] < 0, -1, 1)
    L *= signs
    omega = np.sign(values) * np.sqrt(abs(values))
    if not np.allclose(
        L.T @ np.linalg.solve(G, L), np.eye(len(values)), rtol=1e-9, atol=1e-9
    ):
        raise ArithmeticError("generalized mode normalization failed")
    cartesian = (
        np.zeros((0, len(values))) if cartesian_map is None else cartesian_map @ L
    )
    gradient = (
        np.zeros(len(values)) if gradient is None else np.asarray(gradient, float)
    )
    return StateInternalModel(F, G, gradient, L, omega, cartesian, cartesian_map)
