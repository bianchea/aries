"""Immutable active-space requests and finalized reduced harmonic data."""
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
from ..quadratic import frozen_array


@dataclass(frozen=True, order=True)
class GeometricCoordinate:
    """Physical primitive identity; atom indices are zero-based."""
    kind: str
    atoms: tuple[int, ...]

    def __post_init__(self):
        sizes={'distance':2,'angle':3,'dihedral':4}
        atoms=tuple(self.atoms)
        if self.kind not in sizes or len(atoms)!=sizes[self.kind]:
            raise ValueError('expected distance(a,b), angle(a,b,c), or dihedral(a,b,c,d)')
        if any(isinstance(i,bool) or not isinstance(i,(int,np.integer)) or i<0 for i in atoms) or len(set(atoms))!=len(atoms):
            raise ValueError('geometric coordinates require distinct nonnegative integer atom indices')
        # Reversal leaves all three accepted physical coordinates unchanged.
        object.__setattr__(self,'atoms',tuple(int(i) for i in min(atoms,atoms[::-1])))

    @property
    def label(self):
        return self.kind+'('+','.join(str(i+1) for i in self.atoms)+')'


@dataclass(frozen=True)
class ReductionSpec:
    """Exclude original zero-based reference modes; cutoff is angular frequency au.

    A general active_basis maps arbitrary retained coordinates to the original
    chart. It is mutually exclusive with normal-mode selectors.
    """
    exclude_below: float | None = None
    exclude: tuple[int, ...] = ()
    active_basis: np.ndarray | None = None
    geometric: tuple[GeometricCoordinate, ...] = ()

    def __post_init__(self):
        geometry=tuple(self.geometric)
        if any(not isinstance(g,GeometricCoordinate) for g in geometry) or len(set(geometry))!=len(geometry):
            raise ValueError('invalid or repeated geometric coordinate selector')
        object.__setattr__(self,'geometric',tuple(sorted(geometry)))
        indices = tuple(self.exclude)
        if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or i < 0 for i in indices):
            raise ValueError('excluded mode indices must be nonnegative integers (zero-based API)')
        if len(set(indices)) != len(indices):
            raise ValueError('repeated excluded mode index')
        object.__setattr__(self, 'exclude', tuple(sorted(int(i) for i in indices)))
        if self.exclude_below is not None and (not np.isfinite(self.exclude_below) or self.exclude_below < 0):
            raise ValueError('mode frequency cutoff must be finite and nonnegative')
        if self.active_basis is not None:
            if indices or self.exclude_below is not None or geometry:
                raise ValueError('active_basis cannot be combined with normal-mode exclusions')
            object.__setattr__(self, 'active_basis', frozen_array(self.active_basis))


@dataclass(frozen=True)
class ReducedSurface:
    frequencies: np.ndarray
    duschinsky: np.ndarray
    displacement: np.ndarray
    energy: float

    def __post_init__(self):
        for name in ('frequencies', 'duschinsky', 'displacement'):
            object.__setattr__(self, name, frozen_array(getattr(self, name)))


@dataclass(frozen=True)
class ReducedModel:
    surfaces: dict
    reference: str
    basis: np.ndarray
    offset: np.ndarray
    metadata: dict

    def __post_init__(self):
        object.__setattr__(self, 'surfaces', MappingProxyType(dict(self.surfaces)))
        object.__setattr__(self, 'metadata', MappingProxyType(dict(self.metadata)))
        for name in ('basis', 'offset'):
            object.__setattr__(self, name, frozen_array(getattr(self, name)))
