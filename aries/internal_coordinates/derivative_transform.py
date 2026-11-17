"""Transform harmonic derivatives including coordinate curvature."""

import numpy as np


def transform_derivatives(B, DB, gradient, hessian, masses):
    """Mass-weighted right inverse, internal gradient, force matrix and metric.

    dx/dy = M^-1 B.T G^-1; g_y = (dx/dy).T g_x;
    F = (dx/dy).T [H_x - sum_a g_y[a] DB[a]] (dx/dy).
    The gradient-times-curvature term is essential away from a stationary point.
    Masses are Cartesian electron masses, not atomic masses in amu.
    """
    B, DB = np.asarray(B, float), np.asarray(DB, float)
    masses = np.asarray(masses, float)
    gradient, hessian = np.asarray(gradient, float), np.asarray(hessian, float)
    n, d = B.shape
    if (
        DB.shape != (n, d, d)
        or masses.shape != (d,)
        or gradient.shape != (d,)
        or hessian.shape != (d, d)
    ):
        raise ValueError("inconsistent derivative/mass dimensions")
    if not all(
        np.all(np.isfinite(v)) for v in (B, DB, masses, gradient, hessian)
    ) or np.any(masses <= 0):
        raise ValueError("derivatives must be finite and masses positive")
    if not np.allclose(hessian, hessian.T, rtol=1e-9, atol=1e-12):
        raise ValueError("Cartesian Hessian must be symmetric")
    G = (B / masses) @ B.T
    A = np.linalg.solve(G, B / masses).T
    g = A.T @ gradient
    corrected = hessian - np.einsum("a,aij->ij", g, DB)
    F = A.T @ corrected @ A
    return g, 0.5 * (F + F.T), G, A
