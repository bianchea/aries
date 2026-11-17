"""State harmonic data expressed in a fixed common primitive basis."""

import numpy as np

from .derivative_transform import transform_derivatives
from .normal_modes import solve_normal_modes
from .units import cartesian_masses


def build_state_model(adapter, x, C, masses_amu, hessian, gradient=None):
    B = C.T @ adapter.wilson_B(x)
    DB = np.einsum("pa,pij->aij", C, adapter.second_derivatives(x))
    d = B.shape[1]
    gradient = np.zeros(d) if gradient is None else np.asarray(gradient).reshape(-1)
    g, F, G, A = transform_derivatives(
        B, DB, gradient, hessian, cartesian_masses(masses_amu)
    )
    return solve_normal_modes(F, G, gradient=g, cartesian_map=A)
