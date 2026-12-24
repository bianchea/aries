"""Independent Euler-angle SO(3) cubature; no production projector imports."""
from itertools import product

import numpy as np


def _rotation():
    rotation, _ = np.linalg.qr(np.random.default_rng(818).normal(size=(3,3)))
    rotation[:,0] *= np.linalg.det(rotation)
    return rotation


def _haar_quadrature():
    """Independent Euler-angle Haar rule exact through eighth rotation moments.

    Periodic nine-point rules integrate Fourier harmonics through order eight;
    after the azimuthal integrals the beta integral is polynomial in cos(beta),
    integrated by six-point GL. We integrate SO(3), not the cubic subgroup.
    """
    rotations, weights = [], []
    cosine, beta_weights = np.polynomial.legendre.leggauss(6)
    angles = np.arange(9)*2*np.pi/9
    def z(angle):
        c,s = np.cos(angle),np.sin(angle)
        return np.array(((c,-s,0),(s,c,0),(0,0,1)))
    for a,g in product(angles, repeat=2):
        for c,w in zip(cosine,beta_weights):
            s = np.sqrt(1-c*c)
            y = np.array(((c,0,s),(0,1,0),(-s,0,c)))
            rotations.append(z(a)@y@z(g))
            weights.append(w/(2*9*9))
    return np.array(rotations),np.array(weights)


def _explicit_average(tensor, vectors):
    rotations,weights = _haar_quadrature()
    body = [np.einsum('i,ria->ra', vector, rotations) for vector in vectors]
    rank = len(vectors)
    arguments = [tensor, list(range(rank))]
    for axis, vector in enumerate(body):
        arguments.extend((vector, [rank, axis]))
    return np.dot(weights, np.einsum(*arguments, [rank], optimize=True))


def _random(rank):
    rng = np.random.default_rng(952+rank)
    tensor = rng.normal(size=(3,)*rank)+1j*rng.normal(size=(3,)*rank)
    vectors = [rng.normal(size=3)+1j*rng.normal(size=3) for _ in range(rank)]
    return tensor,vectors
