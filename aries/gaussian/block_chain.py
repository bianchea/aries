"""Exact block-chain Gaussian algebra and coordinate scaling.

This module changes only the linear algebra applied to production Gaussian
factors.  It never alters a Duschinsky matrix, a vibrational coordinate, or a
factor. Every pivot retains accretivity and conditioning gates, using a
complex-symmetric factorization with an unwrapped trace-log. The symmetric-
definite eigen formulation remains an exact fallback. There is no phase
history, branch anchor, global LU route, or diagonal regularization.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from functools import lru_cache
from hashlib import sha256

import numpy as np
from scipy.linalg import cholesky, eigh
from scipy.linalg.lapack import get_lapack_funcs


class BlockChainIneligible(RuntimeError):
    """The quadratic graph is not an exact block chain."""

    def __init__(self, reason, metadata=None):
        super().__init__(str(reason))
        self.reason = str(reason)
        self.metadata = dict(metadata or {})


class BlockChainNumericalError(RuntimeError):
    """A valid chain could not be evaluated reliably; never a dense retry."""
    def __init__(self, reason, metadata=None):
        self.reason = str(reason)
        self.metadata = dict(metadata or {})
        super().__init__(f"{self.reason}: {self.metadata}")


@dataclass(frozen=True)
class ModeDiagonalMatrix:
    """Local matrix with diagonal mode blocks, stored as (nodes, nodes, modes).

    Conversion to a dense array is reserved for the existing general fallback
    and explicit diagnostics. Ordinary independent-mode execution stays compact.
    """
    blocks: np.ndarray

    def __post_init__(self):
        blocks = np.array(self.blocks, dtype=complex, copy=True)
        if blocks.ndim != 3 or blocks.shape[0] != blocks.shape[1] or not blocks.shape[2]:
            raise ValueError("mode-diagonal block shape mismatch")
        blocks.setflags(write=False)
        object.__setattr__(self, "blocks", blocks)

    @property
    def shape(self):
        n = self.blocks.shape[0] * self.blocks.shape[2]
        return n, n

    def __array__(self, dtype=None, copy=None):
        q, _, m = self.blocks.shape
        result = np.zeros(self.shape, dtype=complex)
        index = np.arange(m)
        for i in range(q):
            for j in range(q):
                result[i*m+index, j*m+index] = self.blocks[i, j]
        return np.asarray(result, dtype=dtype)

    def conj(self):
        return type(self)(self.blocks.conj())


@dataclass
class BlockChainWorkspace:
    q: int
    modes: int
    mode_diagonal: bool = False
    batch_size: int | None = None
    diagonal: np.ndarray = field(init=False)
    off_diagonal: dict = field(init=False)
    source: np.ndarray = field(init=False)
    pivot_cache: object = field(default_factory=lambda: _PivotCache(), repr=False)
    reusable_nodes: frozenset | None = field(default=None, repr=False)

    def __post_init__(self):
        shape = (self.q, self.modes) if self.mode_diagonal else (self.q, self.modes, self.modes)
        if self.batch_size is not None and (not self.mode_diagonal or self.batch_size < 1):
            raise ValueError("batched workspace requires positive size and diagonal mode blocks")
        prefix = () if self.batch_size is None else (self.batch_size,)
        self.diagonal = np.zeros(prefix + shape, complex)
        self.off_diagonal = {}
        self.source = np.zeros(prefix + (self.q, self.modes), complex)

    def clear(self):
        self.diagonal.fill(0)
        for value in self.off_diagonal.values(): value.fill(0)
        self.source.fill(0)


@dataclass
class BlockChainResult:
    mean: np.ndarray
    covariance: np.ndarray | None
    logdet: complex | np.ndarray
    chain_order: tuple
    pivots: tuple
    solve_residual: float | np.ndarray
    timings: dict
    block_storage_bytes: int
    global_storage_bytes: int
    covariance_columns: tuple=()


_SQRT_HALF = float(np.sqrt(0.5))
_MEHLER_PHASES = (
    1.0+0.0j,
    _SQRT_HALF+1j*_SQRT_HALF,
    0.0+1.0j,
    -_SQRT_HALF+1j*_SQRT_HALF,
    -1.0+0.0j,
    -_SQRT_HALF-1j*_SQRT_HALF,
    0.0-1.0j,
    _SQRT_HALF-1j*_SQRT_HALF,
)


def mehler_phase_from_mod8(phase_mod8):
    """Return the analytic eighth-root phase for an integer phase index."""
    return _MEHLER_PHASES[int(phase_mod8) % 8]


@dataclass(frozen=True)
class GaussianCoordinateScaling:
    """Positive block scaling that cancels harmonic-kernel magnitudes.

    ``per_node_scale`` is indexed by the original integration-node number.
    The first node in the actual chain order is left unscaled; every harmonic
    edge contributes its reciprocal mode-wise magnitude exactly once to the
    following node.  No global diagonal matrix or determinant is formed.
    """

    per_node_scale: tuple
    mehler_phase_mod8: int

    @classmethod
    def from_factors(cls, factors, order, modes):
        order = tuple(map(int, order)); modes = int(modes)
        position = {node: index for index, node in enumerate(order)}
        scales = [np.ones(modes, dtype=float) for _ in order]
        phase = 0
        for factor in factors:
            reciprocal = getattr(
                factor, "mehler_reciprocal_magnitude", None)
            if reciprocal is None:
                if getattr(factor, "mehler_log_normalization", 0j) != 0j:
                    raise ValueError("MEHLER_SCALING_DATA_GATE")
                continue
            reciprocal = np.asarray(reciprocal, dtype=float).reshape(-1)
            if reciprocal.shape != (modes,) or not np.all(
                    np.isfinite(reciprocal) & (reciprocal > 0.0)):
                raise ValueError("MEHLER_SCALING_DATA_GATE")
            blocks = _factor_node_set(tuple(factor.variables), modes)
            if len(blocks) != 2 or any(node not in position for node in blocks):
                raise ValueError("MEHLER_SCALING_EDGE_GATE")
            left, right = sorted(blocks, key=position.__getitem__)
            scales[right] *= reciprocal
            phase = (phase + int(factor.mehler_phase_mod8)) % 8
        return cls(tuple(scales), phase)

    @property
    def phase(self):
        return mehler_phase_from_mod8(self.mehler_phase_mod8)

    def scale_workspace(self, workspace):
        for node, scale in enumerate(self.per_node_scale):
            workspace.diagonal[node] *= (scale*scale if workspace.mode_diagonal
                                         else scale[:, None]*scale[None, :])
            workspace.source[node] *= scale
        for (left, right), block in workspace.off_diagonal.items():
            block *= (self.per_node_scale[left]*self.per_node_scale[right]
                      if workspace.mode_diagonal else
                      self.per_node_scale[left][:, None]*self.per_node_scale[right][None, :])
        return workspace

    @property
    def global_scale(self):
        """Return the diagonal entries of D without constructing matrix D."""
        return np.concatenate(self.per_node_scale)

    def scale_dense(self, matrix, source):
        """Apply the positive congruence to an already-dense G0 system."""
        scale = self.global_scale
        matrix = np.asarray(matrix)
        source = np.asarray(source)
        matrix *= scale[:, None]*scale[None, :]
        source *= scale
        return matrix, source

    def unscale_mean(self, mean):
        return self.global_scale*np.asarray(mean)

    def unscale_covariance(self, covariance):
        if covariance is None:
            return None
        scale = self.global_scale
        return scale[:, None]*np.asarray(covariance)*scale[None, :]

    def unscale_covariance_columns(self, covariance, columns):
        if covariance is None:
            return None
        scale = self.global_scale
        columns = np.asarray(tuple(columns), dtype=int)
        return (scale[:, None]*np.asarray(covariance)
                * scale[columns][None, :])

    def normalization_from_logdet(
            self, constant_without_mehler, source, scaled_mean, logdet):
        dimension = len(source)
        exponent = (complex(constant_without_mehler)
                    + 0.5*(np.asarray(source) @ np.asarray(scaled_mean))
                    + 0.5*(dimension*np.log(2.0*np.pi)-complex(logdet)))
        return self.phase*np.exp(exponent)


def _chain_order(q, edges):
    adjacency = {i: set() for i in range(q)}
    for i, j in edges:
        adjacency[i].add(j); adjacency[j].add(i)
    if q == 1:
        return (0,)
    if len(edges) != q - 1 or any(len(x) > 2 for x in adjacency.values()):
        return None
    endpoints = sorted(i for i, x in adjacency.items() if len(x) == 1)
    if len(endpoints) != 2:
        return None
    order = []
    previous = None
    current = endpoints[0]
    while current is not None:
        order.append(current)
        remaining = adjacency[current] - ({previous} if previous is not None else set())
        nxt = min(remaining) if remaining else None
        previous, current = current, nxt
    return tuple(order) if len(order) == q else None


def chain_order_from_factors(factors, node_count, modes):
    """Recover the exact quadratic-block chain independently of node order."""
    # Mode-space blocks can be fully dense. Only nonzero inter-node blocks
    # of the assembled quadratic form determine the path, not factor labels.
    return direct_block_assembly(factors, range(int(node_count)), modes)[2]


def chain_order_from_edges(node_count, edges):
    """Public structural wrapper used by array-native dense assembly."""
    order = _chain_order(int(node_count), tuple(sorted(set(edges))))
    if order is None:
        raise BlockChainIneligible(
            "GRAPH_NOT_EXACT_CHAIN",
            {"edges": tuple(sorted(set(edges)))})
    return order


@lru_cache(maxsize=256)
def _factor_node_set(variables, modes):
    return tuple(sorted(set(np.asarray(variables, dtype=np.int64)//modes)))


@lru_cache(maxsize=256)
def _compact_node_layout(variables, modes, q):
    """Validate immutable coordinate placement once; numerical blocks vary."""
    variables = np.asarray(variables).reshape(-1, modes)
    nodes = variables[:, 0] // modes
    if (np.any(nodes < 0) or np.any(nodes >= q)
            or not np.array_equal(variables, nodes[:, None]*modes+np.arange(modes))
            or len(set(nodes)) != len(nodes)):
        raise ValueError("BLOCK_DIMENSION_GATE")
    return tuple(map(int, nodes))


def accumulate_mode_diagonal(workspace, variables, blocks, source):
    """Accumulate compact scalar or batched factors into the same workspace."""
    modes = workspace.modes
    nodes = _compact_node_layout(tuple(variables), modes, workspace.q)
    if blocks.shape[-3:] != (len(nodes), len(nodes), modes):
        raise ValueError("BLOCK_DIMENSION_GATE")
    for i, node in enumerate(nodes):
        workspace.source[..., node, :] += source[..., i*modes:(i+1)*modes]
        workspace.diagonal[..., node, :] += blocks[..., i, i, :]
        for j in range(i+1, len(nodes)):
            upper, lower = blocks[..., i, j, :], blocks[..., j, i, :]
            if np.any(np.linalg.norm(lower-upper, axis=-1) >
                      1e-10*np.maximum(np.linalg.norm(upper, axis=-1), 1.0)):
                raise ValueError("COMPLEX_SYMMETRY_GATE")
            edge = tuple(sorted((node, nodes[j])))
            if edge not in workspace.off_diagonal:
                workspace.off_diagonal[edge] = np.zeros_like(workspace.diagonal[..., 0, :])
            workspace.off_diagonal[edge] += (upper+lower)*0.5


def _accumulate_mode_diagonal(workspace, factor):
    accumulate_mode_diagonal(workspace, factor.variables, factor.A.blocks, factor.b)


def _accumulate_full_node_blocks(workspace, factor, nodes):
    """Accumulate contiguous node blocks without index grids or dense expansion."""
    m = workspace.modes
    compact = isinstance(factor.A, ModeDiagonalMatrix)
    matrix = factor.A.blocks if compact else np.asarray(factor.A)
    source = np.asarray(factor.b)
    indices = np.arange(m) if compact else None
    for i, node in enumerate(nodes):
        si = slice(i*m, (i+1)*m)
        workspace.source[node] += source[si]
        diagonal = matrix[i, i] if compact else matrix[si, si]
        if compact:
            workspace.diagonal[node][indices, indices] += diagonal
        else:
            if _symmetry_error(diagonal) > 1e-10:
                raise ValueError("COMPLEX_SYMMETRY_GATE")
            workspace.diagonal[node] += (diagonal + diagonal.T)*0.5
        for j in range(i+1, len(nodes)):
            sj = slice(j*m, (j+1)*m)
            upper = matrix[i, j] if compact else matrix[si, sj]
            lower = matrix[j, i] if compact else matrix[sj, si].T
            if np.linalg.norm(lower-upper) > 1e-10*max(np.linalg.norm(upper), 1.0):
                raise ValueError("COMPLEX_SYMMETRY_GATE")
            value = (upper+lower)*0.5
            edge = tuple(sorted((node, nodes[j])))
            if edge not in workspace.off_diagonal:
                workspace.off_diagonal[edge] = np.zeros((m, m), complex)
            if compact:
                workspace.off_diagonal[edge][indices, indices] += value
            else:
                workspace.off_diagonal[edge] += value if node < nodes[j] else value.T


def direct_block_assembly(factors, nodes, modes, workspace=None):
    """Assemble exact node blocks without first materializing global ``A``."""
    nodes = tuple(nodes); q = len(nodes); modes = int(modes)
    factors = tuple(factors)
    compact = all(isinstance(factor.A, ModeDiagonalMatrix) for factor in factors)
    workspace = workspace if workspace is not None else BlockChainWorkspace(q, modes, compact)
    if workspace.batch_size is not None:
        raise ValueError("scalar factor assembly requires an unbatched workspace")
    if workspace.mode_diagonal and not compact:
        raise ValueError("compact workspace requires mode-diagonal factors")
    if workspace.q != q or workspace.modes != modes:
        raise ValueError("G4 workspace shape mismatch")
    workspace.clear(); c = 0j; structural_edges = set()
    for factor in factors:
        if workspace.mode_diagonal:
            _accumulate_mode_diagonal(workspace, factor)
            c += complex(factor.c)
            continue
        variables = np.asarray(factor.variables, dtype=np.int64)
        if variables.size != factor.A.shape[0] or factor.A.shape[0] != factor.A.shape[1]:
            raise ValueError("BLOCK_DIMENSION_GATE")
        try:
            layout = _compact_node_layout(tuple(factor.variables), modes, q)
        except ValueError:
            layout = None
        if layout is not None:
            _accumulate_full_node_blocks(workspace, factor, layout)
            c += complex(factor.c)
            continue
        # Arbitrary partial/reordered coordinates retain the general scatter.
        matrix = np.asarray(factor.A)
        block_ids = variables // modes
        local_ids = variables % modes
        if np.any(block_ids < 0) or np.any(block_ids >= q):
            raise ValueError("BLOCK_DIMENSION_GATE")
        groups = {int(block): np.flatnonzero(block_ids == block) for block in np.unique(block_ids)}
        for block, positions in groups.items():
            local = local_ids[positions]
            workspace.source[block, local] += np.asarray(factor.b)[positions]
            diagonal = matrix[np.ix_(positions, positions)]
            if _symmetry_error(diagonal) > 1e-10:
                raise ValueError("COMPLEX_SYMMETRY_GATE")
            workspace.diagonal[block][np.ix_(local, local)] += (diagonal + diagonal.T)*0.5
        keys = sorted(groups)
        for a, left in enumerate(keys):
            for right in keys[a + 1:]:
                lp, rp = groups[left], groups[right]
                li, ri = local_ids[lp], local_ids[rp]
                upper = matrix[np.ix_(lp, rp)]
                lower = matrix[np.ix_(rp, lp)]
                if np.linalg.norm(lower-upper.T) > 1e-10*max(np.linalg.norm(upper),1.0):
                    raise ValueError("COMPLEX_SYMMETRY_GATE")
                # x.T A x depends only on the symmetric part. Spectral
                # reconstruction of degenerate mode blocks can leave small
                # antisymmetric roundoff; do not amplify it in Schur pivots.
                upper = (upper + lower.T)*0.5
                edge=(left,right)
                if edge not in workspace.off_diagonal:
                    workspace.off_diagonal[edge]=np.zeros((modes,modes),complex)
                workspace.off_diagonal[edge][np.ix_(li, ri)] += upper

        c += complex(factor.c)
    structural_edges = {edge for edge, block in workspace.off_diagonal.items()
                        if np.any(block != 0)}
    order = _chain_order(q, tuple(sorted(structural_edges)))
    if order is None:
        raise BlockChainIneligible("GRAPH_NOT_EXACT_CHAIN", {"edges": tuple(sorted(structural_edges))})
    return workspace, c, order, tuple(sorted(structural_edges))


def reconstruct_global(workspace):
    q, m = workspace.q, workspace.modes
    A = np.zeros((q*m, q*m), complex)
    b = workspace.source.reshape(q*m).copy()
    for i in range(q):
        si = slice(i*m, (i+1)*m)
        A[si, si] = np.diag(workspace.diagonal[i]) if workspace.mode_diagonal else workspace.diagonal[i]
        for (left,right),B in workspace.off_diagonal.items():
            if workspace.mode_diagonal: B = np.diag(B)
            if i==left:
                sj=slice(right*m,(right+1)*m);A[si,sj]=B
            elif i==right:
                sj=slice(left*m,(left+1)*m);A[si,sj]=B.T
    return A, b


def _symmetry_error(A):
    return float(np.linalg.norm(A-A.T)/max(np.linalg.norm(A), 1.0))


try:
    _sysv, _sysv_lwork = get_lapack_funcs(("sysv", "sysv_lwork"), dtype=np.complex128)
except ValueError:  # Unusual LAPACK builds retain the established eigen route.
    _sysv = _sysv_lwork = None


@lru_cache(maxsize=None)
def _pivot_sysv_workspace(dimension):
    work, info = _sysv_lwork(int(dimension), lower=1)
    if info != 0:
        raise np.linalg.LinAlgError("ZSYSV workspace query failed")
    return max(int(dimension), int(work.real))


def _sysv_trace_log(factors, ipiv):
    """Accumulate ``Tr(Log(A))`` from LAPACK's lower ``ZSYSV`` factors.

    ``ZSYSV`` stores a pivoted complex-symmetric ``L D L.T`` factorization in
    the lower triangle.  The unit-triangular factor has determinant one and
    the symmetric pivot permutations contribute determinant one, so only the
    1x1 and 2x2 diagonal blocks of ``D`` contribute.  For accretive input,
    every Schur-complement pivot block is accretive; the principal scalar log
    of a 2x2 block determinant therefore equals the sum of the two principal
    eigenvalue logs, without wrapping the accumulated phase across blocks.

    This routine intentionally reads only the packed lower-triangle entries
    that belong to ``D``.  Entries below a 2x2 block may contain multipliers
    and are not part of that block.
    """

    factors = np.asarray(factors, dtype=np.complex128)
    ipiv = np.asarray(ipiv)
    if factors.ndim != 2 or factors.shape[0] != factors.shape[1]:
        raise ValueError("ZSYSV factors must be a square matrix")
    n = factors.shape[0]
    if ipiv.shape != (n,):
        raise ValueError("ZSYSV pivot array must have one entry per row")
    if not np.all(np.isfinite(factors)):
        raise ArithmeticError("ZSYSV returned nonfinite factor entries")

    trace_log = 0.0j
    k = 0
    while k < n:
        pivot = int(ipiv[k])
        if pivot > 0:
            value = factors[k, k]
            if value.real <= 0.0 or value == 0.0:
                raise ArithmeticError(
                    "ZSYSV 1x1 pivot left the accretive Gaussian domain"
                )
            trace_log += np.log(value)
            k += 1
            continue

        if k + 1 >= n or int(ipiv[k + 1]) != pivot:
            raise ArithmeticError("ZSYSV returned an invalid 2x2 pivot encoding")
        a = factors[k, k]
        c = factors[k + 1, k]
        d = factors[k + 1, k + 1]
        scale = max(abs(a), abs(c), abs(d))
        if not np.isfinite(scale) or scale == 0.0:
            raise ArithmeticError("ZSYSV produced a singular 2x2 pivot block")
        h00 = a.real / scale
        h01 = c.real / scale
        h11 = d.real / scale
        if h00 <= 0.0 or h11 <= 0.0 or h00 * h11 - h01 * h01 <= 0.0:
            raise ArithmeticError(
                "ZSYSV 2x2 pivot block left the accretive Gaussian domain"
            )
        # Scaling avoids overflow/underflow while retaining the complex-
        # symmetric determinant ad-c^2 (not the Hermitian ad-|c|^2).
        determinant_scaled = (a / scale) * (d / scale) - (c / scale) ** 2
        if determinant_scaled == 0.0 or not np.isfinite(determinant_scaled):
            raise ArithmeticError("ZSYSV produced a singular 2x2 pivot block")
        trace_log += 2.0 * np.log(scale) + np.log(determinant_scaled)
        k += 2

    if not np.isfinite(trace_log):
        raise ArithmeticError("ZSYSV pivot log produced a nonfinite trace log")
    return complex(trace_log)

def _pivot(D, rhs, threshold):
    started=perf_counter()
    if _symmetry_error(D) >= 1e-13:
        raise ValueError("COMPLEX_SYMMETRY_GATE")
    R = np.asarray(D.real, float); S = np.asarray(D.imag, float)
    if np.linalg.norm(R-R.T) >= 1e-13*max(np.linalg.norm(R), 1.0) or \
       np.linalg.norm(S-S.T) >= 1e-13*max(np.linalg.norm(S), 1.0):
        raise ValueError("PIVOT_REAL_IMAG_SYMMETRY_GATE")
    eigen_R = np.linalg.eigvalsh(R)
    minimum = float(eigen_R[0]); maximum = float(eigen_R[-1])
    # Both existing safety gates use the same singular values.
    singular_values = np.linalg.svd(D, compute_uv=False)
    scale = max(1.0, float(singular_values[0]))
    if minimum <= threshold*scale:
        raise BlockChainNumericalError("PIVOT_ACCRETIVITY_GATE", {"minimum_real_eigenvalue": minimum, "scale": scale})
    try:
        L = cholesky(R, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise BlockChainNumericalError("GENERALIZED_EIGENSOLVE_GATE", {"exception": type(exc).__name__}) from exc
    # Keep all existing gates. Only the complex-symmetric solve and phase
    # factorization change; the accumulated trace-log is never wrapped.
    fallback_reason=None; factor=None; rhs_solve_seconds=0.; solver="ZSYSV"
    try:
        if _sysv is None:raise np.linalg.LinAlgError("ZSYSV unavailable")
        factors,pivots,solution,info=_sysv(
            np.array(D,dtype=complex,order="F",copy=True),
            np.array(rhs,dtype=complex,order="F",copy=True),lower=1,
            lwork=_pivot_sysv_workspace(len(D)),overwrite_a=1,overwrite_b=1)
        if info != 0 or not np.isfinite(solution).all():
            raise np.linalg.LinAlgError(f"ZSYSV solve failed (info={info})")
        logdet=_sysv_trace_log(factors,pivots)
        factor=("ZSYSV", factors, pivots)
        factorization_seconds=perf_counter()-started
        mu_min=mu_max=None
    except (ArithmeticError,np.linalg.LinAlgError) as exc:
        # A factor-phase limitation is not a reason to discard a valid G4
        # system. The previous fully checked phase formula remains exact.
        fallback_reason=str(exc);solver="generalized_eigen"
        try:mu,V=eigh(S,R,check_finite=False,driver="gvd")
        except np.linalg.LinAlgError as error:
            raise BlockChainNumericalError("GENERALIZED_EIGENSOLVE_GATE", {"exception":type(error).__name__}) from error
        factorization_seconds=perf_counter()-started;solve_started=perf_counter()
        solution=V@((V.T@rhs)/(1.+1j*mu)[:,None])
        rhs_solve_seconds=perf_counter()-solve_started
        logdet=complex(2*np.sum(np.log(np.diag(L)))+
            np.sum(.5*np.log1p(mu*mu)+1j*np.arctan2(mu,1.)))
        mu_min,mu_max=float(mu[0]),float(mu[-1]);factor=(mu,V)
    condition = (float(singular_values[0]/singular_values[-1])
                 if singular_values[-1] > 0 else float("inf"))
    if not np.isfinite(condition) or condition > 1e12:
        raise BlockChainNumericalError("PIVOT_CONDITIONING_GATE", {"condition": condition})
    metadata = {"factorization_seconds":factorization_seconds,"rhs_solve_seconds":rhs_solve_seconds,
                "minimum_real_eigenvalue": minimum, "maximum_real_eigenvalue": maximum,
                "scale": scale, "condition": condition, "reciprocal_condition": 1.0/condition,
                "mu_min": mu_min, "mu_max": mu_max,
                "pivot_solver":solver,"sysv_fallback_reason":fallback_reason,
                "factorization_includes_rhs":solver=="ZSYSV",
                "phase_contribution": float(logdet.imag)}
    return solution, logdet, metadata, factor


try:
    _sytrs = get_lapack_funcs("sytrs", dtype=np.complex128)
except ValueError:
    _sytrs = None


class _PivotCache:
    """Exact reuse of checked complex-symmetric factorizations.

    Hashes only locate candidates: full matrix equality is required. Different RHSs reuse only the factorization; identical RHSs can
    also reuse their solution. The full-chain residual is still checked.
    Retention is bounded even outside the temporal executor. The executor also
    releases row-specific pivots at chunk boundaries, keeping workspace buffers.
    """
    def __init__(self, max_entries=16):
        self.max_entries = max_entries
        self.bytes = 0
        self.entries = {}

    def clear(self):
        self.entries.clear()
        self.bytes = 0

    def _store(self, key, D, rhs, solution, factor, logdet, metadata, update):
        size = D.nbytes + factor[1].nbytes + factor[2].nbytes + rhs.nbytes + solution.nbytes
        size += sum(x.nbytes for x in update) if update is not None else 0
        if len(self.entries) >= self.max_entries:
            self.bytes -= self.entries.pop(next(iter(self.entries)))[-1]
        original, source, solved = D.copy(), rhs.copy(), solution.copy()
        for array in (original, source, solved, factor[1], factor[2]):
            array.setflags(write=False)
        if update is not None:
            for array in update: array.setflags(write=False)
        self.entries[key] = (original, factor, logdet, dict(metadata), source, solved, update, size)
        self.bytes += size

    def solve(self, D, rhs, threshold):
        return self.eliminate(D, rhs, threshold)[:4]

    def eliminate(self, D, rhs, threshold, edge_columns=0):
        """Prepare the exact outgoing Schur correction along with the solve."""
        def prepare(solution):
            if not edge_columns:
                return None
            B = rhs[:, :edge_columns]
            return B.T @ solution[:, :edge_columns], B.T @ solution[:, edge_columns:]

        if _sytrs is None or _sysv is None or self.max_entries <= 0:
            result = _pivot(D, rhs, threshold)
            return (*result, prepare(result[0]))
        key = (D.shape, threshold, edge_columns, _sysv, _sytrs,
               sha256(np.ascontiguousarray(D).view(np.uint8)).digest())
        entry = self.entries.pop(key, None)
        if entry is not None:
            original, factor, logdet, metadata, source, solved, update, size = entry
            self.bytes -= size
            if np.array_equal(D, original):
                if np.array_equal(rhs, source):
                    self.entries[key] = entry
                    self.bytes += size
                    return solved, logdet, dict(metadata, factorization_seconds=0.,
                        rhs_solve_seconds=0., factorization_includes_rhs=False,
                        factorization_reused=True, rhs_solution_reused=True,
                        branch_reused=update is not None), factor, update
                started = perf_counter()
                solution, info = _sytrs(factor[1], factor[2],
                    np.array(rhs, dtype=complex, order="F", copy=True),
                    lower=1, overwrite_b=1)
                if info == 0 and np.isfinite(solution).all():
                    meta = dict(metadata, factorization_seconds=0.,
                        rhs_solve_seconds=perf_counter()-started,
                        factorization_includes_rhs=False, factorization_reused=True,
                        rhs_solution_reused=False)
                    update = prepare(solution)
                    self._store(key, D, rhs, solution, factor, logdet, metadata, update)
                    return solution, logdet, meta, factor, update
                # A failed reused solve must pass the original checked path.
        solution, logdet, metadata, factor = _pivot(D, rhs, threshold)
        update = prepare(solution)
        if metadata['pivot_solver'] == 'ZSYSV':
            self._store(key, D, rhs, solution, factor, logdet, metadata, update)
        return solution, logdet, dict(metadata, factorization_reused=False,
                                     rhs_solution_reused=False), factor, update


def _is_diagonal(matrix):
    """Exact structural check: never discard even a tiny nonzero coupling."""
    return np.count_nonzero(matrix) == np.count_nonzero(np.diag(matrix))


def _diagonal_pivot(d, rhs, threshold):
    """Vectorized independent pivots, with the same full-block safety gates."""
    started = perf_counter()
    magnitude = np.abs(d)
    minimum, maximum = np.min(d.real, axis=-1), np.max(d.real, axis=-1)
    scale = np.maximum(1.0, np.max(magnitude, axis=-1))
    if np.any(~np.isfinite(d)) or np.any(minimum <= threshold * scale):
        raise BlockChainNumericalError("PIVOT_ACCRETIVITY_GATE",
            {"minimum_real_eigenvalue": minimum, "scale": scale})
    condition = np.max(magnitude, axis=-1) / np.min(magnitude, axis=-1)
    if np.any(~np.isfinite(condition)) or np.any(condition > 1e12):
        raise BlockChainNumericalError("PIVOT_CONDITIONING_GATE", {"condition": condition})
    # Sum principal scalar logs per tuple, never wrap the full determinant.
    logdet = np.sum(np.log(d), axis=-1)
    factor_seconds = perf_counter() - started
    started = perf_counter()
    solution = rhs / d[..., :, None]
    metadata = dict(factorization_seconds=factor_seconds,
        rhs_solve_seconds=perf_counter()-started,
        minimum_real_eigenvalue=minimum, maximum_real_eigenvalue=maximum,
        scale=scale, condition=condition, reciprocal_condition=1.0/condition,
        mu_min=None, mu_max=None, pivot_solver="diagonal",
        sysv_fallback_reason=None, factorization_includes_rhs=False,
        phase_contribution=logdet.imag)
    return solution, logdet, metadata, None


def solve_block_chain(workspace, order, return_covariance=False,
                      covariance_columns=None, accretivity_threshold=1e-12, covariance_rhs=None):
    """Exact leaf elimination with checked forward and reverse fallbacks."""
    order = tuple(order)
    args = (workspace, order, return_covariance, covariance_columns,
            accretivity_threshold, covariance_rhs)
    started = perf_counter()
    try:
        return _solve_block_chain(*args)
    except BlockChainNumericalError as error:
        if workspace.mode_diagonal:
            raise
        # Ordering can affect floating-point conditioning. Retry the original
        # traversal with identical safety gates; never relax a failed gate.
        failed_seconds = perf_counter()-started
        try:
            result = _solve_block_chain(*args, two_ended=False)
            fallback_order = 'forward'
        except BlockChainNumericalError:
            # A nearly imaginary pivot can fail the relative accretivity gate
            # from one end while the opposite Schur traversal is well scaled.
            # Reverse the same exact chain; keep every safety and phase check.
            reverse_args = (workspace, order[::-1], return_covariance,
                            covariance_columns, accretivity_threshold,
                            covariance_rhs)
            fallback_started = perf_counter()
            result = _solve_block_chain(*reverse_args, two_ended=False)
            failed_seconds = fallback_started-started
            fallback_order = 'reverse'
        result.timings['elimination_fallback_reason'] = error.reason
        result.timings['elimination_fallback_order'] = fallback_order
        result.timings['failed_order_seconds'] = failed_seconds
        return result


def _solve_block_chain(workspace, order, return_covariance=False,
                      covariance_columns=None, accretivity_threshold=1e-12, covariance_rhs=None, *, two_ended=True):
    """Perform exact multi-RHS block Schur elimination."""
    t0 = perf_counter(); q, m = workspace.q, workspace.modes
    order = tuple(order); n = q*m
    batched = workspace.batch_size is not None
    prefix = () if not batched else (workspace.batch_size,)
    diagonal = [(workspace.diagonal[..., node, :] if workspace.mode_diagonal
                 else workspace.diagonal[node]).copy() for node in order]
    def edge(left,right):
        key=(left,right) if left<right else (right,left)
        if key not in workspace.off_diagonal:
            raise BlockChainIneligible("GRAPH_NOT_EXACT_CHAIN", {"missing_edge":key})
        return workspace.off_diagonal[key] if left<right or workspace.mode_diagonal else workspace.off_diagonal[key].T
    upper = [edge(order[k],order[k+1]).copy() for k in range(q-1)]
    # A common diagonal mode basis across every block is sufficient for exact
    # separation. Inspect the actual assembled matrix, including boundaries.
    # Compact workspaces carry this structure explicitly; dense providers are
    # checked exactly before using the same independent-mode arithmetic.
    independent = workspace.mode_diagonal or all(_is_diagonal(block) for block in diagonal + upper)
    if independent and not workspace.mode_diagonal:
        diagonal = [np.diag(block).copy() for block in diagonal]
        upper = [np.diag(block).copy() for block in upper]
    columns=(tuple(range(n)) if return_covariance else
             tuple(map(int,covariance_columns or ())))
    if covariance_rhs is not None:
        covariance_rhs=np.asarray(covariance_rhs,complex)
        if columns or covariance_rhs.ndim!=2+len(prefix) or covariance_rhs.shape[:-1]!=prefix+(n,) or not np.isfinite(covariance_rhs).all():
            raise ValueError("projected covariance RHS shape/selection mismatch")
    nrhs = 1+(covariance_rhs.shape[-1] if covariance_rhs is not None else len(columns))
    node_columns = {}
    for column, position in dict(zip(columns, range(len(columns)))).items():
        node, local = divmod(column, m)
        node_columns.setdefault(node, []).append((local, 1+position))
    rhs = []
    for position, node in enumerate(order):
        block = np.zeros(prefix+(m, nrhs), complex)
        block[..., 0] = workspace.source[..., node, :]
        for local, position in node_columns.get(node, ()):
            block[..., local, position] = 1.
        if covariance_rhs is not None:block[...,1:]=covariance_rhs[...,node*m:(node+1)*m,:]
        rhs.append(block)
    assembly_seconds = perf_counter()-t0
    # Peel leaves, keeping the same chain representation and pivot solver.
    lo, hi = 0, q-1
    visit = []
    while lo <= hi:
        visit.append(lo); lo += 1
        if lo <= hi:
            visit.append(hi); hi -= 1
    if independent or not two_ended:
        visit = list(range(q))
    parents = [None]*q
    remaining = set(range(q))
    pivots=[]; solved_edges=[None]*q; solved_rhs=[None]*q
    logdet=0j; pivot_seconds=0.; solve_seconds=0.; schur_seconds=0.
    for step, k in enumerate(visit):
        ts=perf_counter()
        neighbor = next((j for j in (k-1,k+1) if j in remaining), None)
        B = None
        if neighbor is not None:
            B = upper[k] if neighbor==k+1 else (upper[k-1] if independent else upper[k-1].T)
        edge_rhs = B[..., :, None] if independent and B is not None else B
        combined = np.concatenate((edge_rhs,rhs[k]),axis=-1) if B is not None else rhs[k]
        schur_seconds += perf_counter()-ts
        ts=perf_counter()
        try:
            update = None
            if independent:
                solved, ld, metadata, factor = _diagonal_pivot(diagonal[k], combined, accretivity_threshold)
            elif workspace.reusable_nodes is None or order[k] in workspace.reusable_nodes:
                solved, ld, metadata, factor, update = workspace.pivot_cache.eliminate(
                    diagonal[k], combined, accretivity_threshold, m if B is not None else 0)
            else:
                solved, ld, metadata, factor = _pivot(diagonal[k], combined, accretivity_threshold)
        except BlockChainNumericalError as error:
            error.metadata.update({"pivot":step,"node":order[k],"pivots":tuple(pivots)})
            raise
        elapsed=perf_counter()-ts; pivot_seconds += elapsed
        width = (1 if independent else m) if B is not None else 0
        rhs_solution=solved[...,width:]
        solved_rhs[k]=rhs_solution
        metadata.update({"pivot":step,"node":order[k],"dimension":m,
            "factorization_wall_seconds":elapsed,
            "eigen_wall_seconds":elapsed if metadata['pivot_solver']=='generalized_eigen' else None,
            "eigenspectrum_scope":('DIAGONAL_ENTRIES' if independent else 'SCHUR_PIVOT' if metadata['pivot_solver']=='generalized_eigen' else 'REAL_PIVOT_SAFETY')})
        pivots.append(metadata);logdet+=ld
        ts=perf_counter()
        if B is not None:
            edge_solution=solved[...,0] if independent else solved[:,:m]
            solved_edges[k]=edge_solution;parents[k]=neighbor
            if update is None:
                update = (B*edge_solution, B[..., :,None]*rhs_solution) if independent else (
                    B.T@edge_solution, B.T@rhs_solution)
            diagonal[neighbor] -= update[0]
            if not independent:diagonal[neighbor]=(diagonal[neighbor]+diagonal[neighbor].T)*.5
            rhs[neighbor] -= update[1]
        remaining.remove(k)
        schur_seconds+=perf_counter()-ts
    ts=perf_counter();x=[None]*q
    for k in reversed(visit):
        parent=parents[k]
        x[k]=solved_rhs[k] if parent is None else solved_rhs[k]-(
            solved_edges[k][..., :,None]*x[parent] if independent else solved_edges[k]@x[parent])
    solve_seconds+=perf_counter()-ts
    solution=np.empty(prefix+(n,nrhs),complex)
    for position,node in enumerate(order): solution[...,node*m:(node+1)*m,:]=x[position]
    mean=solution[...,0]; covariance=solution[...,1:] if nrhs>1 else None
    residual_started=perf_counter()
    # Exact block residual, without constructing the global matrix.
    residual_squared=0.; denominator_A_squared=0.
    def norm(value, axis):
        return np.linalg.norm(value, axis=axis) if batched else np.linalg.norm(value)
    for i in range(q):
        block = workspace.diagonal[...,i,:] if workspace.mode_diagonal else workspace.diagonal[i]
        if independent:
            d = block if workspace.mode_diagonal else np.diag(block)
            yi = d[..., :, None] * solution[...,i*m:(i+1)*m,:]
        else:
            yi = block @ solution[i*m:(i+1)*m]
        expected=np.zeros_like(yi); expected[...,0]=workspace.source[...,i,:]
        for local, position in node_columns.get(i, ()):
            expected[...,local, position] = 1.
        if covariance_rhs is not None:expected[...,1:]=covariance_rhs[...,i*m:(i+1)*m,:]
        denominator_A_squared += norm(block, axis=-1 if workspace.mode_diagonal else (-2,-1))**2
        for (left,right),B in workspace.off_diagonal.items():
            if i==left:Bij=B;j=right
            elif i==right:Bij=B if independent else B.T;j=left
            else:continue
            if independent:
                d = Bij if workspace.mode_diagonal else np.diag(Bij)
                yi += d[..., :, None] * solution[...,j*m:(j+1)*m,:]
            else:
                yi += Bij @ solution[j*m:(j+1)*m]
            denominator_A_squared += norm(Bij, axis=-1 if workspace.mode_diagonal else (-2,-1))**2
        residual_squared += norm(yi-expected, axis=(-2,-1))**2
    covariance_norm_squared=norm(covariance_rhs, axis=(-2,-1))**2 if covariance_rhs is not None else len(columns)
    expected_norm=np.sqrt(covariance_norm_squared + norm(workspace.source, axis=(-2,-1))**2)
    residual=np.sqrt(residual_squared)/(np.sqrt(denominator_A_squared)*norm(solution, axis=(-2,-1))+expected_norm+1e-300)
    if np.any(~np.isfinite(residual)) or np.any(residual >= 1e-12):
        raise BlockChainNumericalError("SOLVE_RESIDUAL_GATE", {"solve_residual": residual, "pivots": tuple(pivots)})
    timings={"block_rhs_seconds":assembly_seconds,"pivot_seconds":pivot_seconds,"backsolve_seconds":solve_seconds,
        "schur_seconds":schur_seconds,"residual_seconds":perf_counter()-residual_started,
        "factorization_seconds":sum(p["factorization_seconds"] for p in pivots),
        "rhs_solve_seconds":sum(p["rhs_solve_seconds"] for p in pivots)}
    block_bytes=workspace.diagonal.nbytes + sum(x.nbytes for x in workspace.off_diagonal.values()) + workspace.source.nbytes
    return BlockChainResult(mean,covariance,logdet,order,tuple(pivots),residual if batched else float(residual),timings,
                    int(block_bytes),int((n*n+n)*np.dtype(complex).itemsize),columns)


__all__ = (
    "BlockChainIneligible", "BlockChainNumericalError", "BlockChainResult", "BlockChainWorkspace",
    "GaussianCoordinateScaling", "chain_order_from_edges",
    "chain_order_from_factors", "direct_block_assembly",
    "mehler_phase_from_mod8", "reconstruct_global", "solve_block_chain")
