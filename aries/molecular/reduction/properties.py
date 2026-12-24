"""Ordered polynomial substitution and factored coordinate pullbacks."""
from itertools import product
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np


def _coordinate_value(coefficients, q, *, jacobian=False):
    """Evaluate an ordered coordinate polynomial without expanding its map."""
    value = 0
    derivative = 0
    for degree, coefficient in coefficients.items():
        term = coefficient
        for _ in range(degree):
            term = np.tensordot(term, q, axes=(-1, 0))
        value = value + term
        if jacobian:
            for retained in range(degree):
                term = coefficient
                for slot in reversed(range(degree)):
                    if slot != retained:
                        term = np.tensordot(term, q, axes=(1+slot, 0))
                derivative = derivative + term
    return (value, derivative) if jacobian else value


@dataclass(frozen=True)
class ComposedCoordinateMap:
    """Keep x = outer(inner(q)) factored during molecular preparation.

    The inner map fixes the origin. Property Taylor truncation can therefore
    be performed after each substitution, at the frozen origin and before
    any stationary-point rebase. Coordinate values/Jacobians instead evaluate
    the complete composition, including its known higher-degree terms.
    """
    outer: dict
    inner: dict

    def __post_init__(self):
        previous_input = None
        for name in ('outer', 'inner'):
            coefficients = getattr(self, name)
            if 1 not in coefficients or np.ndim(coefficients[1]) != 2:
                raise ValueError('coordinate polynomial requires a linear map')
            n, m = np.shape(coefficients[1])
            if previous_input is not None and n != previous_input:
                raise ValueError('composed coordinate maps have inconsistent dimensions')
            previous_input = m
            frozen = {}
            for degree, a in coefficients.items():
                a = np.array(a, copy=True)
                if (not isinstance(degree, (int, np.integer)) or degree < 0
                        or a.shape != (n,)+(m,)*degree or not np.isfinite(a).all()):
                    raise ValueError('coordinate polynomial has inconsistent dimensions')
                a.setflags(write=False)
                frozen[degree] = a
            object.__setattr__(self, name, MappingProxyType(frozen))
        if 0 in self.inner and np.any(self.inner[0] != 0):
            raise ValueError('factored Taylor pullback requires an origin-preserving inner map')

    def evaluate(self, q):
        """Evaluate the full coordinate map, without a dense composed tensor."""
        return _coordinate_value(self.outer, _coordinate_value(self.inner, q))

    def value_and_jacobian(self, q):
        """Evaluate the full map and its derivative using the chain rule."""
        inner, inner_jacobian = _coordinate_value(self.inner, q, jacobian=True)
        value, outer_jacobian = _coordinate_value(self.outer, inner, jacobian=True)
        return value, outer_jacobian @ inner_jacobian

    def pullback(self, coefficients, optical_rank, *, output_rotation=None):
        """Compose a property through its supplied Taylor order at q=0.

        Contract optical-property tensors before coordinate maps are composed.
        No tensor with axes (Cartesian component, reduced mode**4) is needed.
        Ordered nuclear slots, complex values and existing factorials survive.
        """
        if not coefficients:
            return {}
        order = max(coefficients)
        outer = self.outer
        if output_rotation is not None:
            outer = {d: np.tensordot(output_rotation, a, axes=(1, 0))
                     for d, a in outer.items()}
        intermediate = compose_polynomial(coefficients, outer, optical_rank, max_degree=order)
        return compose_polynomial(intermediate, self.inner, optical_rank, max_degree=order)


def transform_polynomial(coefficients, matrix, offset, optical_rank):
    """Substitute Q = matrix q + offset in every nuclear slot (no factorials).

    Contract and remove slots one at a time; do not allocate an augmented
    (retained+1)**degree coefficient tensor. No nuclear symmetry is assumed.
    """
    if not isinstance(optical_rank, (int, np.integer)) or optical_rank < 0:
        raise ValueError('optical_rank must be a nonnegative integer')
    matrix, offset = np.asarray(matrix), np.asarray(offset)
    if matrix.ndim != 2 or offset.shape != (matrix.shape[0],):
        raise ValueError('polynomial affine map has inconsistent dimensions')
    if not np.isfinite(matrix).all() or not np.isfinite(offset).all():
        raise ValueError('polynomial affine map must be finite')
    result = {}
    shape = None
    for degree, coefficient in coefficients.items():
        a = np.asarray(coefficient)
        if not isinstance(degree, (int, np.integer)) or degree < 0 or a.ndim != optical_rank+degree or a.shape[optical_rank:] != (matrix.shape[0],)*degree:
            raise ValueError(f'polynomial degree {degree} has incompatible nuclear/optical axes')
        if not np.isfinite(a).all():
            raise ValueError('polynomial coefficients must be finite')
        if shape is not None and a.shape[:optical_rank] != shape:
            raise ValueError('polynomial optical dimensions must agree at every degree')
        shape = a.shape[:optical_rank]
        patterns = product((False, True), repeat=degree) if np.any(offset != 0) else [tuple([True]*degree)]
        for slots in patterns:
            term = a
            # Work from the last slot so remaining original slots keep indices.
            for i in reversed(range(degree)):
                axis = optical_rank+i
                if slots[i]:
                    term = np.moveaxis(np.tensordot(term, matrix, axes=(axis,0)), -1, axis)
                else:
                    term = np.tensordot(term, offset, axes=(axis,0))
            order = sum(slots)
            result[order] = result.get(order, 0) + term
    for degree, a in result.items():
        result[degree] = np.array(a, copy=True)
        result[degree].setflags(write=False)
    return result


def compose_polynomial(coefficients, coordinate_coefficients, optical_rank, *, max_degree=None):
    """Compose ordered polynomials and truncate at the declared Taylor order.

    coordinate_coefficients[d] has axes (old coordinate, new coordinate**d).
    Coefficients include their Taylor factorials already; in particular a
    coordinate curvature is supplied as K/2. No conjugation is performed.
    """
    if not isinstance(optical_rank,(int,np.integer)) or optical_rank<0:
        raise ValueError('optical_rank must be a nonnegative integer')
    if not coefficients:return {}
    p=max(coefficients) if max_degree is None else max_degree
    if not isinstance(p,(int,np.integer)) or p<0:
        raise ValueError('polynomial truncation order must be a nonnegative integer')
    maps={int(d):np.asarray(a) for d,a in coordinate_coefficients.items()}
    if 1 not in maps or maps[1].ndim!=2:
        raise ValueError('coordinate polynomial requires a linear map')
    n,m=maps[1].shape
    for d,a in maps.items():
        if d<0 or a.shape!=(n,)+(m,)*d or not np.isfinite(a).all():
            raise ValueError('coordinate polynomial has inconsistent dimensions')
    orders=tuple(d for d,a in sorted(maps.items()) if np.any(a))
    out={};optical_shape=None
    for degree,coefficient in coefficients.items():
        a=np.asarray(coefficient)
        if not isinstance(degree,(int,np.integer)) or degree<0 or a.ndim!=optical_rank+degree or a.shape[optical_rank:]!=(n,)*degree or not np.isfinite(a).all():
            raise ValueError('polynomial coefficient has inconsistent nuclear axes')
        if optical_shape is not None and a.shape[:optical_rank]!=optical_shape:
            raise ValueError('polynomial optical dimensions must agree')
        optical_shape=a.shape[:optical_rank]
        for pattern in product(orders,repeat=degree):
            order=sum(pattern)
            if order>p:continue
            term=a
            for i in reversed(range(degree)):
                axis=optical_rank+i;d=pattern[i]
                term=np.tensordot(term,maps[d],axes=(axis,0))
                if d:
                    term=np.moveaxis(term,tuple(range(term.ndim-d,term.ndim)),tuple(range(axis,axis+d)))
            out[order]=out.get(order,0)+term
    for d,a in out.items():
        out[d]=np.array(a,copy=True);out[d].setflags(write=False)
    return out
