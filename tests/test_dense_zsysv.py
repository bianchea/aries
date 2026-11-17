import numpy as np
import pytest

import aries.temperature.fourier.dense.correlation as dense_correlation_module
import aries.temperature.fourier.dense.principal_eigen_solver as solver_module
from aries.constants import cm_1_to_au
from aries.temperature.fourier.dense.principal_eigen_solver import (
    _sysv_factor_solve,
    minimum_hermitian_accretivity_eigenvalue,
    solve_dense_gaussian_batch_reference,
    solve_dense_gaussian_batch_sysv,
)
from aries.temperature.fourier.dense.principal_trace_log import (
    principal_trace_log,
    principal_trace_log_from_sysv,
)


pytest.importorskip("scipy")


def _random_accretive_matrix(dimension, seed):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(dimension, dimension))
    hermitian_part = raw.T @ raw + 0.5 * np.eye(dimension)
    imaginary_symmetric = rng.normal(size=(dimension, dimension))
    imaginary_symmetric = 2.0 * (
        imaginary_symmetric + imaginary_symmetric.T
    ) / 2.0
    return hermitian_part + 1j * imaginary_symmetric


def test_sysv_trace_log_preserves_accumulated_phase_outside_scalar_principal_range():
    matrix = (1.0 + 1.0j) * np.eye(5)
    factors, pivots, _ = _sysv_factor_solve(matrix, np.ones((5, 1)))

    trace_log = principal_trace_log_from_sysv(factors, pivots)

    assert trace_log.imag == pytest.approx(5.0 * np.pi / 4.0, abs=1e-14)
    np.testing.assert_allclose(trace_log, principal_trace_log(matrix), atol=1e-14)


@pytest.mark.parametrize("dimension", [2, 4, 6, 12, 24, 48])
def test_sysv_block_trace_log_and_multi_rhs_solve_match_eigen_reference(dimension):
    matrix = _random_accretive_matrix(dimension, seed=100 + dimension)
    rng = np.random.default_rng(200 + dimension)
    rhs = rng.normal(size=(dimension, 4)) + 1j * rng.normal(size=(dimension, 4))

    factors, pivots, solution = _sysv_factor_solve(matrix, rhs)
    trace_log = principal_trace_log_from_sysv(factors, pivots)
    reference_log = principal_trace_log(matrix)
    relative_residual = np.linalg.norm(matrix @ solution - rhs) / (
        np.linalg.norm(matrix) * np.linalg.norm(solution) + np.linalg.norm(rhs)
    )

    np.testing.assert_allclose(trace_log, reference_log, rtol=2e-12, atol=2e-12)
    assert relative_residual < 2e-14


def test_sysv_trace_log_reads_a_forced_two_by_two_complex_symmetric_pivot():
    # The Hermitian part is I, while the large imaginary coupling forces the
    # Bunch-Kaufman factorization to use one 2x2 D block.
    matrix = np.array([[1.0, 10.0j], [10.0j, 1.0]], dtype=complex)
    factors, pivots, solution = _sysv_factor_solve(matrix, np.ones((2, 1)))

    np.testing.assert_array_equal(pivots, [-2, -2])
    expected_block_log = np.log(
        factors[0, 0] * factors[1, 1] - factors[1, 0] ** 2
    )
    actual_log = principal_trace_log_from_sysv(factors, pivots)
    np.testing.assert_allclose(actual_log, expected_block_log, atol=1e-14)
    np.testing.assert_allclose(actual_log, principal_trace_log(matrix), atol=1e-14)
    np.testing.assert_allclose(matrix @ solution, np.ones((2, 1)), atol=1e-14)


def test_sysv_trace_log_handles_nontrivial_symmetric_pivot_permutation():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(6, 6))
    real_part = raw.T @ raw + 0.01 * np.eye(6)
    imag_part = rng.normal(size=(6, 6))
    imag_part = imag_part + imag_part.T
    matrix = real_part + 2.0j * imag_part
    rhs = np.arange(1.0, 7.0, dtype=complex)[:, np.newaxis]

    factors, pivots, solution = _sysv_factor_solve(matrix, rhs)
    trace_log = principal_trace_log_from_sysv(factors, pivots)

    assert not np.array_equal(np.abs(pivots), np.arange(1, 7))
    np.testing.assert_allclose(trace_log, principal_trace_log(matrix), atol=2e-12)
    np.testing.assert_allclose(matrix @ solution, rhs, rtol=2e-13, atol=2e-13)


def test_sysv_near_accretive_boundary_has_finite_log_and_small_solve_residual():
    matrix = np.diag(
        [1.0e-12 + 0.1j, 1.0e-8 - 0.02j, 0.3 + 0.04j, 1.0 + 0.2j]
    )
    rhs = np.arange(1.0, 5.0)[:, np.newaxis] * (1.0 + 0.3j)

    factors, pivots, solution = _sysv_factor_solve(matrix, rhs)
    trace_log = principal_trace_log_from_sysv(factors, pivots)
    relative_residual = np.linalg.norm(matrix @ solution - rhs) / (
        np.linalg.norm(matrix) * np.linalg.norm(solution) + np.linalg.norm(rhs)
    )

    assert minimum_hermitian_accretivity_eigenvalue(matrix) > 0.0
    assert np.all(np.isfinite(solution))
    np.testing.assert_allclose(trace_log, principal_trace_log(matrix), atol=1e-12)
    assert relative_residual < 2e-14


def test_sysv_workspace_query_is_cached_by_matrix_dimension(monkeypatch):
    solver_module._sysv_workspace_size.cache_clear()
    original = solver_module._sysv_lwork
    calls = []

    def counted(dimension, **kwargs):
        calls.append(dimension)
        return original(dimension, **kwargs)

    monkeypatch.setattr(solver_module, "_sysv_lwork", counted)
    assert solver_module._sysv_workspace_size(7) == solver_module._sysv_workspace_size(7)
    assert calls == [7]
    solver_module._sysv_workspace_size.cache_clear()


@pytest.mark.parametrize(
    ("info", "exception"),
    [(-5, ValueError), (1, ArithmeticError)],
)
def test_sysv_lapack_info_is_reported(monkeypatch, info, exception):
    def fake_sysv(matrix, rhs, **kwargs):
        n = matrix.shape[0]
        return matrix, np.ones(n, dtype=int), rhs, info

    monkeypatch.setattr(solver_module, "_sysv", fake_sysv)
    with pytest.raises(exception, match="ZSYSV"):
        solver_module._sysv_factor_solve(np.eye(2, dtype=complex), np.ones((2, 1)))


def test_production_dense_path_does_not_compute_accretivity_eigenspectrum(monkeypatch):
    data = _two_state_model()

    def unexpected_eigenspectrum(*args, **kwargs):
        raise AssertionError("production dense path computed eigvalsh")

    monkeypatch.setattr(np.linalg, "eigvalsh", unexpected_eigenspectrum)
    dense_correlation_module.dense_correlation(
        data,
        tau_grid=np.array([-5.0, 0.0, 5.0]),
        beta=100.0,
        eta=0.2,
        include_ht=True,
        optical_activity=False,
    )


def _two_state_model():
    omega = np.array([720.0, 1030.0]) * cm_1_to_au
    angle_a, angle_b = 0.31, -0.22
    rotation_a = np.array(
        [[np.cos(angle_a), -np.sin(angle_a)],
         [np.sin(angle_a), np.cos(angle_a)]]
    )
    rotation_b = np.array(
        [[np.cos(angle_b), -np.sin(angle_b)],
         [np.sin(angle_b), np.cos(angle_b)]]
    )
    common = {
        "omega_initial": omega,
        "omega_target": omega * np.array([1.06, 0.94]),
        "energy_diff": 0.08,
        "dip": np.array([1.0 + 0.1j, 0.2 - 0.1j, -0.12 + 0.03j]),
        "ddip": np.array(
            [[0.01 + 0.002j, -0.006j], [0.004, 0.009j], [-0.003, 0.002]]
        ),
        "mdip": np.array([0.02j, -0.01 + 0.005j, 0.004]),
        "dmdip": np.full((3, 2), 0.001 + 0.0002j),
        "quad": np.full(6, 0.01 - 0.002j),
        "dquad": np.full((6, 2), 0.0005 + 0.0001j),
        "times": np.array([7.0, 19.0]),
        "weights": np.array([0.4, 0.6]),
    }
    first = dict(common, J=rotation_a @ np.diag([1.04, 0.96]), K=np.array([0.02, -0.01]))
    second = dict(
        common,
        J=rotation_b @ np.diag([0.95, 1.07]),
        K=np.array([-0.013, 0.018]),
        energy_diff=0.095,
        dip=0.7 * common["dip"] + 0.1j,
    )
    return {"omega_initial": omega, "states": [first, second]}


@pytest.mark.parametrize("beta", [float("inf"), 100.0])
@pytest.mark.parametrize("optical_activity", [False, True])
def test_sysv_matches_reference_on_physical_dense_fourier_matrices(
    beta, optical_activity, monkeypatch
):
    data = _two_state_model()
    tau = np.array([-35.0, 0.0, 35.0])
    captured = []
    original_solver = dense_correlation_module.solve_dense_gaussian_batch

    def capture_solver(A, b, ell, derivative_directions=None):
        captured.append(
            (
                np.array(A, copy=True),
                np.array(b, copy=True),
                np.array(ell, copy=True),
                None
                if derivative_directions is None
                else np.array(derivative_directions, copy=True),
            )
        )
        return solve_dense_gaussian_batch_reference(
            A, b, ell, derivative_directions=derivative_directions
        )

    monkeypatch.setattr(
        dense_correlation_module, "solve_dense_gaussian_batch", capture_solver
    )
    reference = dense_correlation_module.dense_correlation(
        data,
        tau_grid=tau,
        beta=beta,
        eta=0.2,
        include_ht=True,
        optical_activity=optical_activity,
    )
    assert captured
    for A, b, ell, directions in captured:
        assert minimum_hermitian_accretivity_eigenvalue(A) > 0.0
        expected = solve_dense_gaussian_batch_reference(
            A, b, ell, derivative_directions=directions
        )
        actual = solve_dense_gaussian_batch_sysv(
            A, b, ell, derivative_directions=directions
        )
        np.testing.assert_allclose(actual.log_scalar, expected.log_scalar, rtol=2e-11, atol=2e-12)
        np.testing.assert_allclose(actual.mean, expected.mean, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(
            actual.projected_covariance,
            expected.projected_covariance,
            rtol=2e-11,
            atol=2e-12,
        )

    monkeypatch.setattr(
        dense_correlation_module,
        "solve_dense_gaussian_batch",
        solve_dense_gaussian_batch_sysv,
    )
    candidate = dense_correlation_module.dense_correlation(
        data,
        tau_grid=tau,
        beta=beta,
        eta=0.2,
        include_ht=True,
        optical_activity=optical_activity,
    )
    np.testing.assert_allclose(
        candidate.raw_correlation,
        reference.raw_correlation,
        rtol=3e-10,
        atol=3e-12,
    )
    for name in reference.components:
        np.testing.assert_allclose(
            candidate.components[name],
            reference.components[name],
            rtol=3e-10,
            atol=3e-12,
            err_msg=name,
        )
