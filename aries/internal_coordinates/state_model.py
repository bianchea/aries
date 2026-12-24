"""State harmonic data expressed in a fixed common primitive basis."""

from dataclasses import replace

import numpy as np

from .derivative_transform import transform_derivatives
from .normal_modes import solve_normal_modes
from .units import cartesian_masses


def build_state_model(adapter, x, C, masses_amu, hessian, gradient=None, *, reference=None):
    B = C.T @ adapter.wilson_B(x)
    if hessian is None:
        if reference is None:
            raise ValueError('a shift model requires a reference harmonic surface')
        # Retain the reference metric and force field. Dipole derivatives
        # still require the inverse Wilson map at the expansion geometry.
        weighted = B / cartesian_masses(masses_amu)
        A = np.linalg.solve(weighted @ B.T, weighted).T
        g = np.zeros(len(B)) if gradient is None else A.T @ np.asarray(gradient).ravel()
        return replace(reference, gradient=g, cartesian_map=A,
                       cartesian_mode_vectors=A @ reference.L)
    DB = np.einsum("pa,pij->aij", C, adapter.second_derivatives(x))
    d = B.shape[1]
    gradient = np.zeros(d) if gradient is None else np.asarray(gradient).reshape(-1)
    g, F, G, A = transform_derivatives(
        B, DB, gradient, hessian, cartesian_masses(masses_amu)
    )
    return solve_normal_modes(F, G, gradient=g, cartesian_map=A)
