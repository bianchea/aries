"""geomeTRIC endpoint-pool union and evaluation of one fixed primitive function.

Coordinates are atom-major bohr throughout; only molecule construction uses
angstrom. Ordered atom identities are retained except symmetric distances.
Linear-angle axis and fixed e0 gauge are part of their identity.
"""

from itertools import pairwise

import numpy as np

from ..constants import bohr_to_ang
from .units import coordinates


def _geometric():
    try:
        from geometric import internal
        from geometric.molecule import Molecule
    except ImportError as exc:
        raise ImportError(
            "Geometry preprocessing requires geomeTRIC; reinstall with pip install ."
        ) from exc
    return internal, Molecule


def primitive_atoms(p):
    return tuple(
        int(getattr(p, name)) for name in ("a", "b", "c", "d") if hasattr(p, name)
    )


def primitive_key(p):
    """Conservative identity; do not sort angle, torsion or OOP atoms."""
    kind = type(p).__name__
    atoms = primitive_atoms(p)
    if kind == "Distance":
        atoms = tuple(sorted(atoms))
    orientation = ()
    if kind == "LinearAngle":
        if p.e0 is None:
            raise ValueError("LinearAngle gauge must be initialized before merging")
        orientation = (int(p.axis), tuple(float(v) for v in p.e0))
    return kind, atoms, orientation, bool(p.isPeriodic)


def endpoint_primitives(topology, x):
    internal, Molecule = _geometric()
    x = coordinates(x)
    molecule = Molecule()
    molecule.elem = list(topology.symbols)
    molecule.xyzs = [x * bohr_to_ang]
    molecule.bonds = list(topology.bonds)
    molecule.top_settings["read_bonds"] = True
    pool = internal.PrimitiveInternalCoordinates(
        molecule, connect=False, addcart=False, connect_isolated=False
    )
    if tuple(sorted(molecule.bonds)) != topology.bonds:
        raise ArithmeticError("geomeTRIC changed the frozen topology")
    keep = (
        internal.Distance,
        internal.Angle,
        internal.LinearAngle,
        internal.OutOfPlane,
        internal.Dihedral,
    )
    primitives = [p for p in pool.Internals if isinstance(p, keep)]
    for p in primitives:
        if isinstance(p, internal.LinearAngle):
            p.reset(x)
    return primitives


def common_primitive_adapter(topology, initial, target):
    """Generate both pools on one bond graph, then union exact identities."""
    first = endpoint_primitives(topology, initial)
    second = endpoint_primitives(topology, target)
    merged = {}
    for p in first + second:
        merged.setdefault(primitive_key(p), p)
    ordered = [merged[key] for key in sorted(merged)]
    return GeometricPrimitiveAdapter(topology, ordered), (len(first), len(second))


class _SecondOrder:
    """Scalar value, gradient and Hessian for local coordinate arithmetic."""

    def __init__(self, value, gradient, hessian):
        self.value = value
        self.gradient = gradient
        self.hessian = hessian

    def _coerce(self, other):
        if isinstance(other, _SecondOrder):
            return other
        return _SecondOrder(
            other, np.zeros_like(self.gradient), np.zeros_like(self.hessian)
        )

    def __add__(self, other):
        other = self._coerce(other)
        return _SecondOrder(
            self.value + other.value,
            self.gradient + other.gradient,
            self.hessian + other.hessian,
        )

    __radd__ = __add__

    def __neg__(self):
        return _SecondOrder(-self.value, -self.gradient, -self.hessian)

    def __sub__(self, other):
        return self + -self._coerce(other)

    def __mul__(self, other):
        other = self._coerce(other)
        cross = np.outer(self.gradient, other.gradient)
        return _SecondOrder(
            self.value * other.value,
            self.gradient * other.value + self.value * other.gradient,
            self.hessian * other.value + self.value * other.hessian + cross + cross.T,
        )

    __rmul__ = __mul__

    def __pow__(self, power):
        first = power * self.value ** (power - 1)
        second = power * (power - 1) * self.value ** (power - 2)
        return _SecondOrder(
            self.value**power,
            first * self.gradient,
            first * self.hessian + second * np.outer(self.gradient, self.gradient),
        )

    def __truediv__(self, other):
        return self * self._coerce(other) ** -1


def _analytic_curvature(kind, values, axis=None, e0=()):
    """Differentiate the fixed-gauge LinearAngle/OutOfPlane formulas to order two.

    These are the same coordinate conventions as geomeTRIC. Propagating the
    derivatives numerically avoids symbolic compilation and finite differences.
    """
    n = len(values)
    basis = np.eye(n)
    variables = [
        _SecondOrder(v, basis[i], np.zeros((n, n))) for i, v in enumerate(values)
    ]
    x = [variables[i : i + 3] for i in range(0, n, 3)]

    def subtract(a, b):
        return [a[i] - b[i] for i in range(3)]

    def dot(a, b):
        return sum(a[i] * b[i] for i in range(3))

    def cross(a, b):
        return [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]

    def unit(a):
        length = dot(a, a) ** 0.5
        return [v / length for v in a]

    if kind == "LinearAngle":
        ev = unit(subtract(x[2], x[0]))
        e1 = unit(cross(ev, list(e0)))
        e2 = unit(cross(ev, e1))
        eba, ebc = unit(subtract(x[0], x[1])), unit(subtract(x[2], x[1]))
        expression = dot(eba, e1 if axis == 0 else e2) + dot(
            ebc, e1 if axis == 0 else e2
        )
        return expression.hessian

    v1, v2, v3 = subtract(x[1], x[0]), subtract(x[2], x[1]), subtract(x[3], x[2])
    numerator = dot(v1, cross(v2, v3)) * dot(v2, v2) ** 0.5
    denominator = dot(cross(v2, v3), cross(v1, v2))
    z = denominator + 1j * numerator
    # atan2(y, x) = Im(log(x + i*y)); differentiate log without choosing a branch.
    return np.imag(z.hessian / z.value - np.outer(z.gradient, z.gradient) / z.value**2)


class GeometricPrimitiveAdapter:
    """Own the exact ordered primitive objects shared by every geometry."""

    def __init__(self, topology, primitives):
        self.topology = topology
        self.primitives = tuple(primitives)
        self.keys = tuple(primitive_key(p) for p in self.primitives)
        if not self.primitives:
            raise ValueError("empty vibrational primitive pool")

    def _flat(self, x):
        x = coordinates(x)
        if x.shape != (self.topology.n_atoms, 3):
            raise ValueError("primitive geometry atom count changed")
        for p in self.primitives:
            atoms = primitive_atoms(p)
            for a, b in pairwise(atoms):
                if np.linalg.norm(x[a] - x[b]) <= 1e-10:
                    raise ValueError(f"coincident atoms in {p}")
            if type(p).__name__ in ("Angle", "Dihedral", "OutOfPlane"):
                for a, b, c in zip(atoms, atoms[1:], atoms[2:]):
                    u, v = x[a] - x[b], x[c] - x[b]
                    if (
                        np.linalg.norm(np.cross(u, v))
                        / (np.linalg.norm(u) * np.linalg.norm(v))
                        <= 1e-8
                    ):
                        raise ValueError(f"singular angular primitive {p}")
        return x.reshape(-1).copy()

    def _checked(self, array):
        array = np.asarray(array, float)
        if not np.all(np.isfinite(array)):
            raise ArithmeticError("primitive evaluation left its valid chart")
        return array

    def values(self, x):
        flat = self._flat(x)
        return self._checked([p.value(flat) for p in self.primitives])

    def difference(self, x1, x2):
        a, b = self._flat(x1), self._flat(x2)
        return self._checked([p.calcDiff(a, b) for p in self.primitives])

    def wilson_B(self, x):
        flat = self._flat(x)
        return self._checked([p.derivative(flat).reshape(-1) for p in self.primitives])

    def second_derivatives(self, x):
        flat = self._flat(x)
        n = flat.size
        result = []
        for p in self.primitives:
            kind = type(p).__name__
            if kind in ("LinearAngle", "OutOfPlane"):
                atoms = primitive_atoms(p)
                axis = int(p.axis) if kind == "LinearAngle" else None
                e0 = tuple(float(v) for v in p.e0) if kind == "LinearAngle" else ()
                indices = np.array([3 * a + d for a in atoms for d in range(3)])
                small = _analytic_curvature(kind, flat[indices], axis, e0)
                block = np.zeros((n, n))
                block[np.ix_(indices, indices)] = small
            else:
                block = p.second_derivative(flat).reshape(n, n)
            result.append(block)
        return self._checked(result)
