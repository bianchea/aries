"""One frozen bond graph inferred from the union of endpoint connectivity."""

from dataclasses import dataclass

import numpy as np

from ..constants import bohr_to_ang
from .units import coordinates


@dataclass(frozen=True)
class Topology:
    symbols: tuple
    bonds: tuple

    @property
    def n_atoms(self):
        return len(self.symbols)


def build_common_topology(
    symbols,
    initial,
    target,
    *,
    bond_scale=1.3,
    covalent_radii=None,
    add_bonds=(),
    remove_bonds=(),
):
    """Infer bonds at both endpoints; radii are in angstrom and indices zero-based."""
    initial, target = coordinates(initial), coordinates(target)
    symbols = tuple(symbols)
    n = len(symbols)
    if initial.shape != (n, 3) or target.shape != initial.shape:
        raise ValueError("symbols and endpoint atom counts must agree")
    if not np.isfinite(bond_scale) or bond_scale <= 0:
        raise ValueError("bond_scale must be positive")
    if covalent_radii is None:
        from geometric.molecule import Elements, Radii

        try:
            covalent_radii = [Radii[Elements.index(s) - 1] for s in symbols]
        except ValueError as exc:
            raise ValueError("unknown element; supply explicit covalent_radii") from exc
    radii = np.asarray(covalent_radii, float)
    if radii.shape != (n,) or not np.all(np.isfinite(radii)) or np.any(radii <= 0):
        raise ValueError("covalent_radii must be a positive vector in angstrom")
    bonds = set()
    for x in (initial, target):
        for a in range(n):
            for b in range(a + 1, n):
                if np.linalg.norm(x[a] - x[b]) * bohr_to_ang <= bond_scale * (
                    radii[a] + radii[b]
                ):
                    bonds.add((a, b))

    def bond(pair):
        a, b = sorted(int(i) for i in pair)
        if not 0 <= a < b < n:
            raise ValueError("bond must contain two distinct valid atom indices")
        return a, b

    bonds.update(bond(p) for p in add_bonds)
    bonds.difference_update(bond(p) for p in remove_bonds)
    return Topology(symbols, tuple(sorted(bonds)))
