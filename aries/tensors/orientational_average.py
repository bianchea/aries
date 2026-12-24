"""Named-spectroscopy-free rank-2 and rank-4 isotropic contractions."""

import numpy as np


def _vector(value):
    value = np.asarray(value, dtype=complex).reshape(-1)
    if value.shape != (3,):
        raise ValueError("orientation vectors must have three components")
    return value


def isotropic_rank2(molecular_a, molecular_b, laboratory_a, laboratory_b):
    """Average (ea·Rμa)(eb·Rμb) over SO(3)."""
    ma, mb, ea, eb = map(_vector, (molecular_a, molecular_b,
                                   laboratory_a, laboratory_b))
    return np.dot(ma, mb) * np.dot(ea, eb) / 3.0


def isotropic_rank4(molecular_vectors, laboratory_vectors):
    """Analytic SO(3) average of four dipole/polarization contractions."""
    if len(molecular_vectors) != 4 or len(laboratory_vectors) != 4:
        raise ValueError("rank-4 orientation average requires four molecular and laboratory vectors")
    m = tuple(_vector(x) for x in molecular_vectors)
    e = tuple(_vector(x) for x in laboratory_vectors)
    pairs = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
    mv = np.asarray([np.dot(m[a], m[b]) * np.dot(m[c], m[d])
                     for (a, b), (c, d) in pairs])
    ev = np.asarray([np.dot(e[a], e[b]) * np.dot(e[c], e[d])
                     for (a, b), (c, d) in pairs])
    coefficient = np.asarray(((4, -1, -1), (-1, 4, -1), (-1, -1, 4)), dtype=float) / 30.0
    return ev @ coefficient @ mv
