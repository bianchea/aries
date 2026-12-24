"""Conventional common-pool DICs and the reference harmonic normal gauge."""

import numpy as np


def conventional_basis(B, *, rank=None, relative_threshold=1e-8):
    if not 0 < relative_threshold < 1:
        raise ValueError("relative rank threshold must be between zero and one")
    u, s, _ = np.linalg.svd(np.asarray(B, float), full_matrices=False)
    retained = int(np.count_nonzero(s > relative_threshold * s[0])) if s.size else 0
    if rank is not None and retained != rank:
        raise ValueError(
            f"primitive pool rank {retained}, expected vibrational rank {rank}"
        )
    if retained == 0:
        raise ValueError("primitive pool has zero rank")
    C = u[:, :retained]
    signs = np.where(C[np.argmax(abs(C), axis=0), np.arange(retained)] < 0, -1, 1)
    return C * signs


def reference_normal_gauge(C0, L):
    """C_A = C0 L^-T so reference coordinates are canonical normal Q."""
    return np.linalg.solve(np.asarray(L), np.asarray(C0).T).T


def primitive_null_space(B, *, relative_threshold=1e-8):
    if not 0 < relative_threshold < 1:
        raise ValueError("relative rank threshold must be between zero and one")
    _, s, vh = np.linalg.svd(np.asarray(B).T, full_matrices=True)
    rank = int(np.count_nonzero(s > relative_threshold * s[0]))
    return vh[rank:].T
