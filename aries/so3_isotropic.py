"""SO(3) orientational averages of complex Cartesian tensors.

The module is independent of molecular propagation, spectroscopy names and field models.
It averages *linear/coherent* tensor amplitudes over uniformly distributed proper
rotations.  It does NOT average intensities or conjugate Jones vectors for you.

For rank n, the rotational invariants are generated from Kronecker-delta
pairings (even n) or one Levi-Civita tensor times delta pairings (odd n).
Overcomplete invariant sets are handled by the Moore--Penrose inverse of their
Gram matrix.  Rank is not hard-coded; a candidate-basis safety cap prevents
unreasonably costly higher-rank preparation.

No raw 3**n isotropic-averaging matrix is allocated, and Gram elements are
computed combinatorially, without constructing rank-n invariant tensors.
Requires only NumPy.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations
from math import comb
from string import ascii_letters
from typing import Sequence

import numpy as np


class IsotropicAverageError(ValueError):
    """Invalid tensor geometry or impractical invariant basis."""


@dataclass(frozen=True)
class Invariant:
    """One SO(3)-invariant tensor head (factor of epsilon and/or deltas).

    epsilon: three index *positions*, or None; pairs: disjoint pairs of
    positions.  Every tensor index position appears exactly once.  This is a
    mathematical invariant label, not a dense tensor.
    """

    epsilon: tuple[int, int, int] | None
    pairs: tuple[tuple[int, int], ...]

    def description(self) -> str:
        factors = []
        if self.epsilon is not None:
            factors.append("epsilon[" + ",".join(map(str, self.epsilon)) + "]")
        factors.extend(f"delta[{a},{b}]" for a, b in self.pairs)
        return " * ".join(factors) if factors else "1"


def _double_factorial(n: int) -> int:
    """n!!, including (-1)!! = 1."""
    result = 1
    for k in range(n, 0, -2):
        result *= k
    return result


def _candidate_count(rank: int) -> int:
    if rank == 1:
        return 0
    if rank % 2 == 0:
        return _double_factorial(rank - 1)
    return comb(rank, 3) * _double_factorial(rank - 4)


def _perfect_matchings(positions: tuple[int, ...]):
    """Generate perfect matchings in deterministic order, with no duplicates."""
    if not positions:
        yield ()
        return
    first = positions[0]
    for i in range(1, len(positions)):
        second = positions[i]
        remaining = positions[1:i] + positions[i + 1:]
        for tail in _perfect_matchings(remaining):
            yield ((first, second),) + tail


@lru_cache(maxsize=32)
def invariant_basis(rank: int) -> tuple[Invariant, ...]:
    """All spanning (possibly redundant) SO(3) invariant heads of rank n.

    The number of heads grows combinatorially; this function is for modest
    ranks and the projector separately enforces a resource cap.
    """
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or rank < 0:
        raise IsotropicAverageError("rank must be a nonnegative integer")
    rank = int(rank)
    positions = tuple(range(rank))
    if rank == 1:
        return ()  # A uniform proper-rotation average of a vector is zero.
    if rank % 2 == 0:
        return tuple(Invariant(None, p) for p in _perfect_matchings(positions))
    return tuple(
        Invariant(triple, pairs)
        for triple in combinations(positions, 3)
        for pairs in _perfect_matchings(tuple(i for i in positions if i not in triple))
    )


def _connected_components(rank: int, equalities: Sequence[tuple[int, int]]) -> int:
    """Number of free Cartesian indices after imposing delta equalities."""
    parent = list(range(rank))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in equalities:
        parent[root(a)] = root(b)
    return len({root(i) for i in range(rank)})


def _parity(perm: tuple[int, ...]) -> int:
    inversions = sum(perm[i] > perm[j]
                     for i in range(len(perm)) for j in range(i + 1, len(perm)))
    return -1 if inversions % 2 else 1


_EPS_PERMS = tuple((p, _parity(p)) for p in permutations((0, 1, 2)))


def _gram_entry(rank: int, a: Invariant, b: Invariant) -> int:
    """Exact integer contraction of two invariant heads in three dimensions.

    epsilon_abc * epsilon_def = det(delta_{a_i,d_j}), so an odd-rank Gram
    entry is the signed sum over six delta-only connected-component counts.
    """
    pair_equalities = a.pairs + b.pairs
    if a.epsilon is None:
        return 3 ** _connected_components(rank, pair_equalities)
    assert b.epsilon is not None
    return sum(
        sign * (3 ** _connected_components(
            rank,
            pair_equalities + tuple((a.epsilon[i], b.epsilon[p[i]]) for i in range(3))
        ))
        for p, sign in _EPS_PERMS
    )


@lru_cache(maxsize=16)
def _gram_and_projector(rank: int, max_candidates: int, rtol: float):
    # Check the exact combinatorial count *before* generating a large basis.
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or rank < 0:
        raise IsotropicAverageError("rank must be a nonnegative integer")
    size = _candidate_count(int(rank))
    if size > max_candidates:
        raise IsotropicAverageError(
            f"rank {rank} produces {size} candidate SO(3) invariant heads; "
            f"limit is {max_candidates}. Reduce rank, specialize the tensor, "
            "or implement an orthonormal angular-momentum-coupling backend."
        )
    basis = invariant_basis(rank)
    if len(basis) != size:
        raise RuntimeError("internal invariant basis size inconsistency")
    if not size:
        gram = np.empty((0, 0))
        pinv = gram.copy()
        return basis, gram, pinv, 0
    gram = np.empty((size, size), dtype=float)
    for i, a in enumerate(basis):
        for j in range(i, size):
            val = _gram_entry(rank, a, basis[j])
            gram[i, j] = val
            gram[j, i] = val
    # The invariant set is overcomplete for many ranks.  Never invert G
    # directly unless its effective dimension equals its candidate count.
    eig, vec = np.linalg.eigh(gram)
    limit = rtol * np.max(np.abs(eig))
    if np.min(eig) < -limit:
        raise ArithmeticError("invariant Gram matrix is not positive semidefinite")
    used = eig > limit
    if not np.any(used):
        raise ArithmeticError("invariant Gram matrix has no usable directions")
    pinv = (vec[:, used] / eig[used]) @ vec[:, used].T
    pinv = (pinv + pinv.T) / 2
    # Cached arrays must not be altered by callers.
    gram.setflags(write=False)
    pinv.setflags(write=False)
    return basis, gram, pinv, int(np.count_nonzero(used))


def _epsilon_tensor() -> np.ndarray:
    eps = np.zeros((3, 3, 3), dtype=float)
    for perm, sign in _EPS_PERMS:
        eps[perm] = sign
    eps.setflags(write=False)
    return eps


_EPS = _epsilon_tensor()


def _invariant_einsum_labels(head: Invariant, rank: int):
    """Return einsum labels for scalar contraction with an invariant head."""
    nlabels = len(head.pairs) + (3 if head.epsilon is not None else 0)
    if nlabels > len(ascii_letters):
        raise IsotropicAverageError("tensor order exceeds NumPy einsum label limit")
    labels = [None] * rank
    cursor = 0
    if head.epsilon is not None:
        for pos in head.epsilon:
            labels[pos] = ascii_letters[cursor]
            cursor += 1
    for a, b in head.pairs:
        labels[a] = labels[b] = ascii_letters[cursor]
        cursor += 1
    assert all(label is not None for label in labels)
    return "".join(labels)


class SO3Projector:
    """Cached invariant projector for uniformly oriented proper rotations.

    Parameters
    ----------
    rank:
        Number of independent Cartesian tensor slots (optical readout and
        interactions, for a spectroscopy application).
    max_candidates:
        Safety cap on generated invariant heads.  Defaults to 256, supporting
        ranks 0--8. Rank 9 already has 1260 candidate heads.
    rtol:
        Relative numerical tolerance for detecting redundant Gram directions.

    The average is a *coherent linear average*. If an application needs
    <|A(R)|^2>, it must construct a separate quadratic tensor contraction;
    this module must not silently replace it by |<A(R)>|^2.

    Jones vectors are accepted as already resolved Cartesian components.
    Conjugate detector / negative-frequency field vectors *before* passing
    them here. Dot products below are bilinear by design.
    """

    def __init__(self, rank: int, *, max_candidates: int = 256, rtol: float = 1e-11):
        # Validate before cache lookup: bool and int compare equal as tuple keys.
        if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or rank < 0:
            raise IsotropicAverageError("rank must be a nonnegative integer")
        if not isinstance(max_candidates, (int, np.integer)) or max_candidates < 1:
            raise IsotropicAverageError("max_candidates must be a positive integer")
        if not np.isfinite(rtol) or rtol <= 0:
            raise IsotropicAverageError("rtol must be positive and finite")
        basis, gram, pinv, dim = _gram_and_projector(
            rank, int(max_candidates), float(rtol))
        self.rank = int(rank)
        self.basis = basis
        self._gram = gram
        self._pinv = pinv
        self.invariant_dimension = dim

    @property
    def candidate_count(self) -> int:
        return len(self.basis)

    @property
    def gram(self) -> np.ndarray:
        """Read-only matrix of inner products between invariant heads."""
        return self._gram

    @property
    def gram_pseudoinverse(self) -> np.ndarray:
        return self._pinv

    def _vectors(self, vectors) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=complex)
        if self.rank == 0 and vectors.size == 0:
            vectors = np.empty((0, 3), dtype=complex)
        if vectors.shape != (self.rank, 3):
            raise IsotropicAverageError(
                f"expected {self.rank} Cartesian vectors of length 3, got {vectors.shape}")
        if not np.all(np.isfinite(vectors)):
            raise IsotropicAverageError("vectors must contain finite values")
        return vectors

    def laboratory_invariants(self, vectors) -> np.ndarray:
        """Contractions of invariant heads with laboratory Jones vectors."""
        vec = self._vectors(vectors)
        vals = np.empty(len(self.basis), dtype=complex)
        for idx, h in enumerate(self.basis):
            val = 1.0 + 0j
            if h.epsilon is not None:
                i, j, k = h.epsilon
                val *= np.dot(vec[i], np.cross(vec[j], vec[k]))
            for i, j in h.pairs:
                val *= np.dot(vec[i], vec[j])
            vals[idx] = val
        return vals

    def invariant_weights(self, vectors) -> np.ndarray:
        """Weights w satisfying averaged(T,vectors) = sum_head w_head * M_head.

        Cache externally for repeated molecular-time evaluations with identical
        polarization vectors.  Weight-vector preparation requires only small
        Gram operations and never evaluates molecular tensors.
        """
        return self._pinv @ self.laboratory_invariants(vectors)

    def molecular_invariants(self, tensor: np.ndarray) -> np.ndarray:
        """Contract each invariant head with trailing Cartesian tensor slots.

        Accepts batched tensors with shape (...,3,...,3), last `rank` axes
        being Cartesian. Returns shape (...,candidate_count).
        """
        T = np.asarray(tensor)
        if self.rank > T.ndim or (self.rank and T.shape[-self.rank:] != (3,) * self.rank):
            raise IsotropicAverageError(
                f"tensor trailing optical axes must be {(3,) * self.rank}; "
                f"got shape {T.shape}")
        if T.dtype.kind not in {"f", "c", "i", "u"} or not np.all(np.isfinite(T)):
            raise IsotropicAverageError("tensor must have finite numeric components")
        if not self.basis:
            return np.zeros(T.shape[:-self.rank] + (0,), dtype=np.result_type(T, float))
        values = []
        # These are one trace or a two-operand epsilon contraction: path search
        # costs more than the contraction for ordinary scalar response rows.
        for h in self.basis:
            subs = _invariant_einsum_labels(h, self.rank)
            if h.epsilon is None:
                values.append(np.einsum(f"...{subs}->...", T, optimize=False))
            else:
                values.append(np.einsum(
                    f"abc,...{subs}->...", _EPS, T, optimize=False))
        return np.stack(values, axis=-1)

    def average_tensor(self, tensor: np.ndarray) -> np.ndarray:
        """Return the full SO(3)-averaged tensor (use only for small outputs).

        This operation creates the averaged
        Cartesian tensor. For efficient scalar spectroscopy, prefer average()
        or compile invariant contractions directly.
        """
        T = np.asarray(tensor)
        molecular = self.molecular_invariants(T)
        coeff = np.einsum("...i,ij->...j", molecular, self._pinv, optimize=True)
        out = np.zeros(T.shape, dtype=np.result_type(T, float))
        if not self.basis:
            return out
        grid = np.indices((3,) * self.rank) if self.rank else np.empty((0,))
        batch_shape = T.shape[:-self.rank] if self.rank else T.shape
        for i, h in enumerate(self.basis):
            basis_tensor = np.ones((3,) * self.rank)
            if h.epsilon is not None:
                a, b, c = h.epsilon
                basis_tensor *= _EPS[grid[a], grid[b], grid[c]]
            for a, b in h.pairs:
                basis_tensor *= (grid[a] == grid[b])
            out += coeff[..., i].reshape(batch_shape + (1,) * self.rank) * basis_tensor
        return out

    def average(self, tensor: np.ndarray, vectors) -> np.ndarray:
        """Uniform SO(3) average of the fully Jones-contracted tensor.

        Returns scalar or batched array depending on leading dimensions.
        Does not produce a dense averaged rank-n tensor.
        """
        m = self.molecular_invariants(tensor)
        w = self.invariant_weights(vectors)
        return np.einsum("...i,i->...", m, w, optimize=True)


def average_isotropic(tensor: np.ndarray, vectors, **kwargs) -> np.ndarray:
    """Convenience coherent SO(3) average (tensor rank = number of vectors)."""
    return SO3Projector(len(vectors), **kwargs).average(tensor, vectors)


def contract_oriented(tensor: np.ndarray, vectors) -> np.ndarray:
    """Bilinear Cartesian tensor/Jones contraction with no rotational average."""
    vec = np.asarray(vectors, dtype=complex)
    if vec.size == 0:
        vec = np.empty((0, 3), dtype=complex)
    if vec.ndim != 2 or vec.shape[1] != 3:
        raise IsotropicAverageError("vectors must have shape (rank, 3)")
    rank = len(vec)
    t = np.asarray(tensor)
    if rank > t.ndim or (rank and t.shape[-rank:] != (3,) * rank):
        raise IsotropicAverageError("tensor trailing optical axes have wrong shape")
    if not np.all(np.isfinite(vec)) or not np.all(np.isfinite(t)):
        raise IsotropicAverageError("vectors/tensor must be finite")
    result = t
    for remaining, v in zip(range(rank, 0, -1), vec):
        # Remove the first remaining optical slot, retaining any batch axes.
        result = np.tensordot(result, v, axes=([-remaining], [0]))
    return result


__all__ = [
    "Invariant", "SO3Projector", "IsotropicAverageError", "invariant_basis",
    "average_isotropic", "contract_oriented",
]
