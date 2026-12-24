"""Quadratic potentials in one common chart; energies exclude zero-point energy.

V(Q) = energy_at_origin + gradient.T Q + Q.T hessian Q / 2.
The covariant kinetic metric defines the classical kinetic energy in this chart.
No stationary point or inverse force matrix is needed to construct these data.
"""
from dataclasses import dataclass, field
from types import MappingProxyType
from collections.abc import Mapping
import numpy as np


def frozen_array(value):
    if np.iscomplexobj(value) and np.any(np.asarray(value).imag != 0):
        raise ValueError('quadratic molecular coordinates and derivatives must be real')
    result = np.array(np.asarray(value).real, dtype=float, copy=True)
    if not np.isfinite(result).all():
        raise ValueError('quadratic molecular data must be finite')
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class QuadraticSurface:
    energy_at_origin: float
    gradient: np.ndarray
    hessian: np.ndarray
    kinetic_metric: np.ndarray

    def __post_init__(self):
        energy = np.asarray(self.energy_at_origin)
        if energy.shape != () or not np.isfinite(energy) or (np.iscomplexobj(energy) and energy.imag != 0):
            raise ValueError('surface energy must be a finite real scalar')
        object.__setattr__(self, 'energy_at_origin', float(energy.real))
        for name in ('gradient', 'hessian', 'kinetic_metric'):
            object.__setattr__(self, name, frozen_array(getattr(self, name)))
        n = self.gradient.size
        if self.gradient.shape != (n,) or n == 0:
            raise ValueError('quadratic gradient must be a nonempty vector')
        for name in ('hessian', 'kinetic_metric'):
            a = getattr(self, name)
            if a.shape != (n, n) or not np.allclose(a, a.T, rtol=1e-9, atol=1e-12):
                raise ValueError(f'{name} must be a symmetric {n} by {n} matrix')


@dataclass(frozen=True)
class QuadraticModel:
    surfaces: Mapping[str, QuadraticSurface]
    reference: str
    reference_frequencies: np.ndarray
    provenance: Mapping = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, 'surfaces', MappingProxyType(dict(self.surfaces)))
        object.__setattr__(self, 'provenance', MappingProxyType(dict(self.provenance)))
        object.__setattr__(self, 'reference_frequencies', frozen_array(self.reference_frequencies))
        if self.reference_frequencies.ndim != 1 or not len(self.reference_frequencies):
            raise ValueError('reference frequencies must be a nonempty vector')
        n = len(self.reference_frequencies)
        if self.reference not in self.surfaces or any(s.gradient.shape != (n,) for s in self.surfaces.values()):
            raise ValueError('all surfaces require the same declared reference chart')
