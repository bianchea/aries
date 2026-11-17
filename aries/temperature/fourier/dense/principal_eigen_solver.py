"""Dense Gaussian solves for complex-symmetric accretive precision matrices."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

try:
    from scipy import linalg as scipy_linalg
except ImportError:  # pragma: no cover - SciPy is optional.
    scipy_linalg = None

try:
    from scipy.linalg.lapack import get_lapack_funcs
except ImportError:  # pragma: no cover - SciPy is optional.
    get_lapack_funcs = None

from .principal_trace_log import (
    principal_trace_log,
    principal_trace_log_from_sysv,
)

if get_lapack_funcs is None:  # pragma: no cover - NumPy-only installation.
    _sysv = None
    _sysv_lwork = None
else:
    try:
        _sysv, _sysv_lwork = get_lapack_funcs(
            ("sysv", "sysv_lwork"), dtype=np.complex128
        )
    except (ImportError, ValueError):  # pragma: no cover - unusual SciPy builds.
        _sysv = None
        _sysv_lwork = None


@dataclass
class DenseGaussianBatchResult:
    log_scalar: np.ndarray
    mean: np.ndarray
    projected_covariance: np.ndarray


def require_zsysv():
    """Fail clearly when the wavepacket solver's SciPy LAPACK API is absent."""

    if _sysv is None or _sysv_lwork is None:
        if get_lapack_funcs is None:
            detail = "SciPy is not installed"
        else:
            detail = "the installed SciPy build does not provide LAPACK ZSYSV"
        raise ImportError(
            "The thermofield wavepacket solver requires SciPy with LAPACK ZSYSV; "
            "%s. Reinstall the default dependencies with "
            "pip install ." % detail
        )


def _solve(A, rhs):
    if scipy_linalg is not None:
        lu_and_piv = scipy_linalg.lu_factor(A, check_finite=False)
        return scipy_linalg.lu_solve(lu_and_piv, rhs, check_finite=False)
    return np.linalg.solve(A, rhs)


@lru_cache(maxsize=None)
def _sysv_workspace_size(dimension):
    if _sysv_lwork is None:  # pragma: no cover - SciPy is optional.
        raise RuntimeError("LAPACK ZSYSV requires SciPy")
    work, info = _sysv_lwork(int(dimension), lower=1)
    if info < 0:
        raise ValueError(f"LAPACK ZSYSV_LWORK rejected argument {-info}")
    if info > 0:
        raise ArithmeticError(f"LAPACK ZSYSV_LWORK failed with info={info}")
    lwork = int(np.real(work))
    if lwork < max(1, int(dimension)):
        raise ArithmeticError("LAPACK returned an undersized ZSYSV workspace")
    return lwork


def _sysv_factor_solve(A, rhs):
    """Return ZSYSV packed factors, pivots, and all solved RHS columns."""
    if _sysv is None:  # pragma: no cover - SciPy is optional.
        raise RuntimeError("LAPACK ZSYSV requires SciPy")
    matrix = np.array(A, dtype=np.complex128, order="F", copy=True)
    right_hand_sides = np.array(rhs, dtype=np.complex128, order="F", copy=True)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("ZSYSV precision matrix must be square")
    if right_hand_sides.ndim != 2 or right_hand_sides.shape[0] != matrix.shape[0]:
        raise ValueError("ZSYSV right-hand sides must have shape (n, nrhs)")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(right_hand_sides)):
        raise ArithmeticError("ZSYSV input contains nonfinite values")

    factors, pivots, solution, info = _sysv(
        matrix,
        right_hand_sides,
        lower=1,
        lwork=_sysv_workspace_size(matrix.shape[0]),
        overwrite_a=1,
        overwrite_b=1,
    )
    if info < 0:
        raise ValueError(f"LAPACK ZSYSV rejected argument {-info}")
    if info > 0:
        raise ArithmeticError(
            f"LAPACK ZSYSV found a singular pivot at leading minor {info}"
        )
    if not np.all(np.isfinite(solution)):
        raise ArithmeticError("LAPACK ZSYSV returned nonfinite solution values")
    return factors, pivots, solution


def _sysv_solve_and_logdet(A, rhs, compute_logdet=True):
    """Factor one complex-symmetric system, solve RHS, and obtain its trace-log."""

    factors, pivots, solution = _sysv_factor_solve(A, rhs)
    logdet = principal_trace_log_from_sysv(factors, pivots) if compute_logdet else None
    return solution, logdet


def _reference_solve_and_logdet(A, rhs, compute_logdet=True):
    solution = _solve(A, rhs)
    return solution, principal_trace_log(A) if compute_logdet else None


def minimum_hermitian_accretivity_eigenvalue(A):
    """Return the Hermitian-part minimum eigenvalue for debugging/tests only."""

    matrix = np.asarray(A, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("accretivity diagnostic requires a square matrix")
    hermitian = 0.5 * (matrix + matrix.conj().T)
    return float(np.min(np.linalg.eigvalsh(hermitian).real))


def _solve_dense_gaussian_batch(
    precision_batch,
    linear_batch,
    log_prefactor_batch,
    derivative_directions=None,
    principal_logdet_batch=None,
    *,
    solve_and_logdet=_reference_solve_and_logdet,
):
    """Shared assembly for reference and complex-symmetric solver paths."""

    A_batch = np.asarray(precision_batch, dtype=np.complex128)
    b_batch = np.asarray(linear_batch, dtype=np.complex128)
    ell_batch = np.asarray(log_prefactor_batch, dtype=np.complex128)
    single = A_batch.ndim == 2
    if single:
        A_batch = A_batch[np.newaxis, :, :]
        b_batch = b_batch[np.newaxis, :]
        ell_batch = ell_batch.reshape(1)
    if A_batch.ndim != 3 or A_batch.shape[1] != A_batch.shape[2]:
        raise ValueError("precision_batch must have shape (batch, d, d)")
    batch, dimension, _ = A_batch.shape
    if b_batch.shape != (batch, dimension):
        raise ValueError("linear_batch must have shape (batch, d)")
    if ell_batch.shape != (batch,):
        raise ValueError("log_prefactor_batch must have shape (batch,)")

    D_batch = None
    n_projected = 0
    if derivative_directions is not None:
        D_batch = np.asarray(derivative_directions, dtype=np.complex128)
        if D_batch.ndim == 2:
            D_batch = D_batch[np.newaxis, :, :]
        if D_batch.shape[0] == 1 and batch != 1:
            D_batch = np.repeat(D_batch, batch, axis=0)
        if D_batch.shape[:2] != (batch, dimension):
            raise ValueError("derivative_directions must have shape (batch, d, k)")
        n_projected = D_batch.shape[2]

    supplied_logdet = None
    if principal_logdet_batch is not None:
        supplied_logdet = np.asarray(
            principal_logdet_batch,
            dtype=np.complex128,
        ).reshape(-1)
        if supplied_logdet.shape != (batch,):
            raise ValueError("principal_logdet_batch must have shape (batch,)")

    log_scalar = np.empty(batch, dtype=np.complex128)
    mean = np.empty((batch, dimension), dtype=np.complex128)
    projected = (
        np.empty((batch, n_projected, n_projected), dtype=np.complex128)
        if D_batch is not None
        else None
    )
    log_2pi = np.log(2.0 * np.pi)

    for index in range(batch):
        A = A_batch[index]
        b = b_batch[index]
        rhs = b[:, np.newaxis]
        if D_batch is not None:
            rhs = np.concatenate((rhs, D_batch[index]), axis=1)

        solved, computed_logdet = solve_and_logdet(
            A, rhs, compute_logdet=supplied_logdet is None
        )
        logdet = (
            supplied_logdet[index]
            if supplied_logdet is not None
            else computed_logdet
        )
        m = solved[:, 0]
        mean[index] = m
        log_scalar[index] = (
            ell_batch[index]
            + 0.5 * dimension * log_2pi
            - 0.5 * logdet
            + 0.5 * (b @ m)
        )
        if D_batch is not None:
            projected[index] = D_batch[index].T @ solved[:, 1:]
    if (
        not np.all(np.isfinite(log_scalar))
        or not np.all(np.isfinite(mean))
        or (projected is not None and not np.all(np.isfinite(projected)))
    ):
        raise ArithmeticError("dense Gaussian solve produced nonfinite observables")
    return DenseGaussianBatchResult(
        log_scalar=log_scalar,
        mean=mean,
        projected_covariance=projected,
    )


def solve_dense_gaussian_batch_reference(
    precision_batch,
    linear_batch,
    log_prefactor_batch,
    derivative_directions=None,
    principal_logdet_batch=None,
):
    """Reference LU-solve plus eigenvalue trace-log implementation."""

    return _solve_dense_gaussian_batch(
        precision_batch,
        linear_batch,
        log_prefactor_batch,
        derivative_directions,
        principal_logdet_batch,
        solve_and_logdet=_reference_solve_and_logdet,
    )


def solve_dense_gaussian_batch_sysv(
    precision_batch,
    linear_batch,
    log_prefactor_batch,
    derivative_directions=None,
    principal_logdet_batch=None,
):
    """LAPACK ZSYSV implementation, also exposed to tests and benchmarks."""

    return _solve_dense_gaussian_batch(
        precision_batch,
        linear_batch,
        log_prefactor_batch,
        derivative_directions,
        principal_logdet_batch,
        solve_and_logdet=_sysv_solve_and_logdet,
    )


def solve_dense_gaussian_batch(
    precision_batch,
    linear_batch,
    log_prefactor_batch,
    derivative_directions=None,
    principal_logdet_batch=None,
):
    """Solve dense Gaussian batches with one pivoted complex-symmetric factorization.

    SciPy's LAPACK ZSYSV is the production path.  The NumPy/SciPy LU plus
    eigenvalue implementation remains a compact reference and a fallback for
    installations without SciPy.
    """

    implementation = (
        solve_dense_gaussian_batch_sysv
        if _sysv is not None
        else solve_dense_gaussian_batch_reference
    )
    return implementation(
        precision_batch,
        linear_batch,
        log_prefactor_batch,
        derivative_directions,
        principal_logdet_batch,
    )


__all__ = [
    "DenseGaussianBatchResult",
    "minimum_hermitian_accretivity_eigenvalue",
    "solve_dense_gaussian_batch",
    "solve_dense_gaussian_batch_reference",
    "solve_dense_gaussian_batch_sysv",
]
