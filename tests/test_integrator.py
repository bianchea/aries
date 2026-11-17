"""Shared electronic-time quadrature; no large molecular fixtures."""

import inspect

import numpy as np
import pytest

import aries.integrator as integrator_module
from aries._argparse import parse_args
from aries.constants import cm_1_to_au
from aries.direct_moment_generator import evaluate_dense_direct_property
from aries.integrator import DEFAULT_BETA, Integrator
from aries.intermediates import get_intermediates, prepare_intermediate_constants
from aries.property_contractor import PropertyContractor
from aries.resonance_raman import ResonanceRaman
from aries.tensor_expr import TensorExpr


def _model(gamma, n_modes=2):
    rng = np.random.default_rng(71)
    omega = np.linspace(400.0, 1100.0, n_modes) * cm_1_to_au
    target = omega * np.linspace(1.05, 0.95, n_modes)
    return {
        "gamma": np.asarray(gamma) * cm_1_to_au,
        "omega_initial": omega,
        "omega_target": target,
        "energy_diff": -0.5 * target.sum(),
        "J": np.eye(n_modes) + 0.03 * rng.normal(size=(n_modes, n_modes)),
        "K": np.linspace(-0.2, 0.3, n_modes),
        "sqrt_omega_s0": np.sqrt(omega),
        "dip": np.array([1.0 + 0.1j, 0.3 - 0.2j, -0.4 + 0.05j]),
        "ddip": 0.02 * (
            rng.normal(size=(3, n_modes)) + 1j * rng.normal(size=(3, n_modes))
        ),
    }


def test_sinh_is_the_cli_and_python_default():
    assert parse_args([]).integration_type == "sinh"
    assert Integrator().integration_type == "sinh"
    assert inspect.signature(ResonanceRaman).parameters["integration_type"].default == "sinh"
    assert parse_args(["--integration-type", "exponential"]).integration_type == "exponential"


@pytest.mark.parametrize("method", ["exponential", "sinh"])
def test_scalar_and_single_element_gamma_list_keep_explicit_shapes(method):
    times, weights = Integrator(method, n_points=100).build_time_grid(_model(200.0))
    list_times, list_weights = Integrator(method, n_points=100).build_time_grid(
        _model([200.0])
    )
    assert times.ndim == weights.ndim == 1
    assert list_weights.shape == (1, times.size)
    np.testing.assert_array_equal(list_times, times)
    np.testing.assert_array_equal(list_weights[0], weights)


@pytest.mark.parametrize("method", ["exponential", "sinh"])
def test_gamma_weights_preserve_order_duplicates_and_sum_time_damping(method):
    data = _model([200.0, 1000.0, 100.0, 200.0])
    times, weights = Integrator(method, n_points=100).build_time_grid(data)
    reverse_times, reverse_weights = Integrator(method, n_points=100).build_time_grid(
        dict(data, gamma=data["gamma"][::-1])
    )
    assert weights.shape == (4, times.size)
    np.testing.assert_array_equal(reverse_times, times)
    np.testing.assert_array_equal(reverse_weights, weights[::-1])
    np.testing.assert_array_equal(weights[0], weights[3])
    damping = data["gamma"] - data["gamma"].min()
    np.testing.assert_allclose(
        weights / weights[2], np.exp(-damping[:, None] * times), rtol=2e-15
    )
    i, j = 1, times.size // 2
    np.testing.assert_allclose(
        weights[:, i] * weights[:, j] / (weights[2, i] * weights[2, j]),
        np.exp(-damping * (times[i] + times[j])),
        rtol=2e-15,
    )


def test_exponential_uses_gamma_min_and_exact_requested_node_count():
    data = _model([1000.0, 100.0, 200.0])
    times, weights = Integrator("exponential", n_points=100).build_time_grid(data)
    reference_times, reference_weights = Integrator(
        "exponential", n_points=100
    ).build_time_grid(_model(100.0))
    assert times.shape == (100,)
    np.testing.assert_array_equal(times, reference_times)
    np.testing.assert_array_equal(weights[1], reference_weights)
    assert times[-1] == pytest.approx(np.log(200.0) / data["gamma"].min(), rel=1e-12)


def test_scalar_sinh_preserves_the_existing_grid():
    data = _model(200.0)
    q = Integrator("sinh", C=10.0)
    times, weights = q.build_time_grid(data)
    L = -np.log(q.eps)
    b = DEFAULT_BETA
    omega_s = max(data["omega_initial"].max(), data["omega_target"].max())
    expected_count = int(np.ceil(
        1 + q.C * omega_s * L * b / (2 * np.pi * data["gamma"] * np.sinh(b))
        * np.sqrt(1 + (np.sinh(b) / L) ** 2)
    ))
    u = (np.arange(expected_count) + 0.5) / expected_count
    expected_times = L / data["gamma"] * np.sinh(b * u) / np.sinh(b)
    expected_weights = (
        L / data["gamma"] * b * np.cosh(b * u) / np.sinh(b)
        / expected_count * np.exp(-data["gamma"] * expected_times)
    )
    np.testing.assert_allclose(times, expected_times, rtol=3e-15)
    np.testing.assert_allclose(weights, expected_weights, rtol=3e-14)


def test_sinh_uses_gamma_min_for_tail_and_gamma_max_for_origin():
    data = _model([100.0, 1000.0])
    q = Integrator("sinh")
    times, _ = q.build_time_grid(data)
    T = -np.log(q.eps) / data["gamma"].min()
    assert T * q.beta / np.sinh(q.beta) == pytest.approx(1 / data["gamma"].max())
    assert np.all(np.diff(times) > 0)
    assert times[-1] < T
    u_last = 1 - 0.5 / times.size
    assert times[-1] == pytest.approx(T * np.sinh(q.beta * u_last) / np.sinh(q.beta))
    base_times, _ = Integrator("sinh").build_time_grid(_model(100.0))
    assert times[0] < base_times[0]
    # Intermediate damping values do not affect the shared grid geometry.
    more_times, _ = Integrator("sinh").build_time_grid(_model([100.0, 200.0, 1000.0]))
    np.testing.assert_array_equal(more_times, times)


@pytest.mark.parametrize("omega_cm", [0.0, -200.0, 200.0, 1000.0])
def test_sinh_multiple_dampings_match_analytic_complex_laplace_integrals(omega_cm):
    data = _model([1000.0, 100.0, 200.0])
    times, weights = Integrator("sinh", C=20.0).build_time_grid(data)
    omega = omega_cm * cm_1_to_au
    actual = weights @ np.exp(1j * omega * times)
    expected = 1.0 / (data["gamma"] - 1j * omega)
    np.testing.assert_allclose(actual, expected, rtol=1.1e-6)


@pytest.mark.parametrize("gamma,expected_count", [
    (300.0, 34),
    ([300.0, 300.0], 34),
    ([300.0 * (1.0 + 1e-12), 300.0], 34),
    ([301.0, 300.0], 34),
    ([500.0, 400.0, 300.0], 38),
    ([500.0, 300.0, 500.0], 38),
    ([3000.0, 300.0], 50),
])
def test_sinh_node_count_has_no_damping_scan_floor(gamma, expected_count):
    q = Integrator("sinh", C=10.0)
    times, _ = q.build_time_grid(_model(gamma))
    assert times.size == q.n_points == expected_count


def test_nearly_equal_dampings_approach_the_single_gamma_grid():
    times, weights = Integrator("sinh").build_time_grid(_model(300.0))
    scan_times, scan_weights = Integrator("sinh").build_time_grid(
        _model([300.0 * (1.0 + 1e-12), 300.0])
    )
    np.testing.assert_allclose(scan_times, times, rtol=5e-11, atol=0.0)
    for row in scan_weights:
        np.testing.assert_allclose(row, weights, rtol=5e-11, atol=0.0)


def test_small_harmonic_scales_do_not_add_an_envelope_node_floor():
    data = _model([1.0, 1000.0, 10.0])
    data["omega_initial"] = np.array([1e-6]) * cm_1_to_au
    data["omega_target"] = data["omega_initial"]
    data["energy_diff"] = -0.5 * data["omega_target"].sum()
    q = Integrator("sinh")
    times, weights = q.build_time_grid(data)
    assert times.size == q.n_points == 2
    assert weights.shape == (3, 2)
    assert np.all(np.isfinite(times))
    assert np.all(np.isfinite(weights))


@pytest.mark.parametrize("method", ["exponential", "sinh"])
@pytest.mark.parametrize("gamma", [[], [[1.0, 2.0]], 0.0, -1.0, np.nan, np.inf, 1.0 + 1.0j,
                                        [100.0, 0.0], [100.0, -1.0], [100.0, np.nan]])
def test_invalid_gamma_is_rejected_before_gaussian_preparation(method, gamma, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid damping reached Gaussian preparation")
    monkeypatch.setattr(integrator_module, "prepare_intermediate_constants", unexpected)
    with pytest.raises(ValueError, match="gamma"):
        Integrator(method).integrate(None, _model(gamma))


@pytest.mark.parametrize("method", ["exponential", "sinh"])
@pytest.mark.parametrize("include_ht", [False, True])
@pytest.mark.parametrize("n_modes", [2, 6])
def test_multi_gamma_complex_raman_tensor_matches_independent_direct_evaluation(
    method, include_ht, n_modes, monkeypatch
):
    data = _model([200.0, 800.0, 400.0], n_modes)
    q = Integrator(method, n_points=31, C=4.0, time_chunk_size=7)
    times, weights = q.build_time_grid(data)
    pytest.importorskip("symengine")
    equation = PropertyContractor((0,), (1,), 1).get_equation(
        "dipole", "dipole", include_ht=include_ht
    )
    original_outputs = equation.out_indices
    intermediate_calls = 0
    contraction_calls = 0
    original_evaluate = TensorExpr.evaluate

    def count_intermediates(*args, **kwargs):
        nonlocal intermediate_calls
        intermediate_calls += 1
        return get_intermediates(*args, **kwargs)

    def count_contractions(self, *args, **kwargs):
        nonlocal contraction_calls
        contraction_calls += 1
        return original_evaluate(self, *args, **kwargs)

    monkeypatch.setattr(integrator_module, "get_intermediates", count_intermediates)
    monkeypatch.setattr(TensorExpr, "evaluate", count_contractions)
    actual = q.integrate(equation, dict(data))
    assert actual.shape == (3, 3, 3, n_modes)
    assert intermediate_calls == times.size  # Not n_gamma * n_time.
    assert contraction_calls == int(np.ceil(times.size / 7))
    assert equation.out_indices == original_outputs

    constants = prepare_intermediate_constants(
        data["omega_initial"], data["omega_target"], data["J"], data["K"]
    )
    expected = np.zeros_like(actual)
    phase = 0.0
    for i, time in enumerate(times):
        prefactor, eta, d_inv, c_inv, phase = get_intermediates(
            data["omega_initial"], data["omega_target"], data["energy_diff"],
            float(data["gamma"].min()), data["J"], data["K"], time, phase, constants,
        )
        point = dict(
            data, prefactor=np.array([prefactor]), eta=eta[:, None],
            D_inv=d_inv[:, :, None], C_inv=c_inv[:, :, None],
            exp_omega=np.exp(1j * data["omega_initial"][:, None] * time),
            identity=np.ones(n_modes),
        )
        for mode in range(n_modes):
            tensor = evaluate_dense_direct_property(
                (0,), (1,), (mode,), point, do_HT=include_ht
            )[:, :, 0]
            expected[:, :, :, mode] += weights[:, i, None, None] * tensor
    error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert error < 1e-11


@pytest.mark.parametrize("method", ["exponential", "sinh"])
def test_list_with_one_gamma_matches_scalar_integrated_tensor(method):
    pytest.importorskip("symengine")
    equation = PropertyContractor((0,), (1,), 1).get_equation("dipole", "dipole")
    scalar = Integrator(method, n_points=23).integrate(equation, _model(200.0))
    listed = Integrator(method, n_points=23).integrate(equation, _model([200.0]))
    assert listed.shape == (1, *scalar.shape)
    np.testing.assert_allclose(listed[0], scalar, rtol=1e-12, atol=1e-12)


def test_reusing_sinh_integrator_does_not_keep_an_old_gamma_range():
    q = Integrator("sinh")
    expected = q.build_time_grid(_model(200.0))
    q.build_time_grid(_model([100.0, 1000.0]))
    actual = q.build_time_grid(_model(200.0))
    for old, new in zip(expected, actual):
        np.testing.assert_array_equal(new, old)


def test_sinh_small_tail_interval_has_a_finite_linear_map_limit():
    data = _model(200.0)
    q = Integrator("sinh", eps=0.5)
    times, weights = q.build_time_grid(data)
    assert q.beta == 0.0
    assert np.all(np.isfinite(times))
    assert np.all(weights > 0)


@pytest.mark.parametrize("options", [
    {"n_points": 0}, {"n_points": -1}, {"n_points": 2.5},
    {"C": 0.0}, {"C": -1.0}, {"C": np.nan},
    {"eps": 0.0}, {"eps": 1.0}, {"eps": np.nan},
])
def test_invalid_grid_controls_fail_early(options):
    with pytest.raises(ValueError):
        Integrator("sinh", **options)


@pytest.mark.parametrize("method", ["exponential", "sinh"])
@pytest.mark.parametrize("gamma", [200.0, [200.0, 500.0]])
@pytest.mark.parametrize("engine,strategy", [
    ("numpy", "einsum"), ("opt_einsum", "einsum"), ("numpy", "einsum_dag"),
])
def test_symbolic_workers_evaluate_on_threads_and_preserve_gaussian_work(
    method, gamma, engine, strategy, monkeypatch
):
    pytest.importorskip("symengine")
    import threading
    from aries.tensor_eval_settings import TensorEvalSettings

    data = _model(gamma)
    equation = PropertyContractor((0,), (1,), 1).get_equation(
        "dipole", "dipole", include_ht=True
    )
    if engine == "opt_einsum":
        pytest.importorskip("opt_einsum")
    settings = TensorEvalSettings(einsum_engine=engine, evaluation_strategy=strategy)
    options = dict(n_points=9, C=1.0, time_chunk_size=4,
                   memory_limit=1024 * 1024, tensor_eval_settings=settings)
    serial = Integrator(method, workers=1, **options).integrate(equation, dict(data))
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    thread_ids = set()
    evaluations = 0
    gaussian_calls = 0
    original_evaluate = TensorExpr.evaluate
    original_intermediates = integrator_module.get_intermediates

    def evaluate(self, *args, **kwargs):
        nonlocal evaluations
        with lock:
            evaluations += 1
            first_pair = evaluations <= 2
            thread_ids.add(threading.get_ident())
        if first_pair:
            barrier.wait(timeout=10)
        return original_evaluate(self, *args, **kwargs)

    def intermediates(*args, **kwargs):
        nonlocal gaussian_calls
        gaussian_calls += 1
        return original_intermediates(*args, **kwargs)

    monkeypatch.setattr(TensorExpr, "evaluate", evaluate)
    monkeypatch.setattr(integrator_module, "get_intermediates", intermediates)
    parallel_integrator = Integrator(method, workers=2, **options)
    parallel = parallel_integrator.integrate(equation, dict(data))
    assert len(thread_ids - {threading.get_ident()}) == 2
    assert gaussian_calls == parallel_integrator.n_points
    np.testing.assert_allclose(parallel, serial, rtol=1e-11, atol=1e-13)


def test_symbolic_workers_handle_one_time_point():
    pytest.importorskip("symengine")
    data = _model([200.0, 500.0])
    equation = PropertyContractor((0,), (1,), 1).get_equation("dipole", "dipole")
    serial = Integrator("exponential", n_points=1, workers=1).integrate(equation, dict(data))
    parallel = Integrator("exponential", n_points=1, workers=4).integrate(equation, dict(data))
    np.testing.assert_allclose(parallel, serial, rtol=1e-13, atol=1e-13)
