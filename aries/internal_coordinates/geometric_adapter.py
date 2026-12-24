"""geomeTRIC endpoint-pool union and evaluation of one fixed primitive function.

Coordinates are atom-major bohr throughout; only molecule construction uses
angstrom. Ordered atom identities are retained except symmetric distances.
Linear-angle axis and fixed e0 gauge are part of their identity.
"""

from itertools import pairwise

import numpy as np

from ..constants import bohr_to_ang
from .units import coordinates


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
    from geometric import internal
    from geometric.molecule import Molecule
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
        for primitive in self.primitives:
            if type(primitive).__name__ in ("LinearAngle", "OutOfPlane"):
                # geomeTRIC uses a fixed 1e-3 bohr difference step here.
                # Angles are scale invariant, so H(x) = s² H(s x). This
                # reduces the effective step without changing the angle.
                scale = 32.0
                block = primitive.second_derivative(flat * scale).reshape(n, n)
                block = (block + block.T) * (0.5 * scale**2)
            else:
                block = primitive.second_derivative(flat.copy()).reshape(n, n)
            result.append(block)
        return self._checked(result)
