from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from aries.constants import cm_1_to_au, kelvin_to_au
from aries.direct_moment_generator import DenseMomentEvaluator
from aries.intermediates import get_intermediates, prepare_intermediate_constants
from aries.intensities import IntensityGetter
from aries.rroa_correlation import (
    RROA_CHANNELS,
    invariant_channels_from_property_moments,
)
from aries.temperature.fourier.dense.contracted_initial_pair import (
    build_pair_thermal_blocks,
    _build_pair_thermal_blocks_batch,
    build_projection_layout,
    build_time_blocks,
    build_unified_dense_branches,
    contract_initial_pair,
    contract_initial_pair_batch,
    prepare_dense_pair_constants,
)
from aries.temperature.fourier.dense import correlation as dense_correlation_module
from aries.temperature.fourier.dense import contracted_initial_pair as contracted_pair_module
from aries.temperature.fourier.dense import (
    reduced_dense_pair as reduced_dense_pair_module,
)
from aries.temperature.fourier.dense.thermal_gaussian import (
    build_initial_marker_state,
    build_initial_marker_numerator,
    build_initial_marker_state_batch,
    build_thermal_state,
    build_thermal_state_from_q,
)
from aries.temperature.fourier.dense.principal_trace_log import (
    principal_trace_log,
)
from aries.temperature.fourier.dense.principal_eigen_solver import (
    minimum_hermitian_accretivity_eigenvalue,
    solve_dense_gaussian_batch,
)
from aries.temperature.fourier.dense.thermal_markers import (
    build_thermal_marker_batch,
)
from aries.temperature.fourier.dense.reduced_dense_pair import (
    build_final_marker_batch,
    prepare_reduced_pair_observable,
)
from aries.temperature.fourier.dense.fcht_projected import (
    DensePairObservable,
    _accumulate_quartet_invariant_value,
    _four_affine_moment,
    dense_fcht_pair_activity,
    evaluate_dense_pair_observable,
    gaussian_wick_moment,
    raw_activity_from_total,
)
from aries.temperature.fourier import (
    build_tau_grid_plan,
    dense_correlation,
    factorized_correlation,
    finalize_tau_fft,
)
from aries.temperature.fourier.core import (
    _FS_TO_AU,
    TauCorrelationBundle,
)


def _fourier_options(**kwargs):
    model = kwargs.pop("model", "factorized")
    dense = kwargs.pop("dense", None) or {}
    kwargs.update(dense)
    beta = float(kwargs["beta"])
    eta_au = kwargs.pop("eta_au", None)
    eta_fraction = kwargs.pop("eta_fraction", 0.05)
    eta = (
        float(eta_au)
        if eta_au is not None
        else (0.0 if not np.isfinite(beta) else float(eta_fraction) * beta)
    )
    return {
        "model": model,
        "beta": beta,
        "tau_points": int(kwargs.pop("tau_points")),
        "tau_dt_fs": float(kwargs.pop("tau_dt_fs")),
        "eta": eta,
        "grid_mode": kwargs.pop("grid_mode", "positive"),
        "normalize": kwargs.pop("normalize", True),
        "include_ht": kwargs.pop("include_ht", False),
        "optical_activity": kwargs.pop("optical_activity", False),
        "incident_frequency_shifts": kwargs.pop("incident_frequency_shifts", None),
        "cpu_workers": kwargs.pop("cpu_workers", 1),
        "pair_weight_cutoff": kwargs.pop("pair_weight_cutoff", 0.0),
        "window_kind": kwargs.pop("window_kind", None),
        "window_width_cm": kwargs.pop("window_width_cm", None),
    }


def _dense_config(**kwargs):
    kwargs.pop("temperature", None)
    return _fourier_options(model="dense", **kwargs)


def _evaluate_spectrum(data, options=None, *, config=None):
    options = config if config is not None else options
    plan = build_tau_grid_plan(
        options["tau_points"], options["tau_dt_fs"], options["grid_mode"]
    )
    common = {
        "tau_grid": plan.evaluated_grid,
        "eta": options["eta"],
        "include_ht": options["include_ht"],
        "optical_activity": options["optical_activity"],
        "incident_frequency_shifts": options["incident_frequency_shifts"],
    }
    if options["model"] == "dense":
        common["beta"] = options["beta"]
        bundle = dense_correlation(
            data,
            **common,
            cpu_workers=options["cpu_workers"],
            pair_weight_cutoff=options["pair_weight_cutoff"],
        )
    else:
        bundle = factorized_correlation(
            data,
            **common,
            cpu_workers=options["cpu_workers"],
        )
    return finalize_tau_fft(
        bundle,
        plan,
        eta=options["eta"],
        normalize=options["normalize"],
        window_kind=options["window_kind"],
        window_width_cm=options["window_width_cm"],
        model=options["model"],
        include_ht=options["include_ht"],
    )


def _small_dense_tau_state():
    omega = np.array([900.0, 1100.0]) * cm_1_to_au
    return omega, {
        "omega_initial": omega,
        "omega_target": omega * np.array([1.05, 0.97]),
        "J": np.eye(2),
        "K": np.array([0.04, -0.02]),
        "energy_diff": 0.08,
        "dip": np.array([1.0, 0.2, -0.1]),
        "ddip": np.zeros((3, 2)),
        "times": np.array([10.0, 20.0]),
        "weights": np.array([0.5, 0.5]),
    }




def _thermal_phase_crossing_state(n_modes):
    J = np.diag([0.9, 0.9, 1.03, 0.97, 1.02, 0.98][:n_modes])
    if n_modes == 6:
        for i, j, angle in ((0, 2, 0.15), (1, 4, -0.2), (3, 5, 0.3)):
            rotation = np.eye(n_modes)
            rotation[np.ix_([i, j], [i, j])] = [
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ]
            J = rotation @ J
    return {
        "omega_initial": np.array([20.0, 20.0, 90.0, 190.0, 450.0, 850.0][:n_modes]) * cm_1_to_au,
        "omega_target": np.array([50.0, 50.0, 100.0, 210.0, 500.0, 900.0][:n_modes]) * cm_1_to_au,
        "J": J,
        "K": np.linspace(0.3, -0.2, n_modes),
        "energy_diff": 0.01,
        "dip": np.array([1.0 + 0.1j, 0.2 - 0.1j, -0.1j]),
        "ddip": np.array([[0.01 + 0.02j], [-0.015j], [0.005 - 0.01j]])
        * np.linspace(1.0, 0.5, n_modes),
        "times": np.array([3200.0, 5.0]),
        "weights": np.array([0.2, 0.3]),
    }


def _repeated_time_tt_state(include_ht=False):
    omega, state = _small_dense_tau_state()
    state["times"] = np.full(8, 10.0)
    state["weights"] = np.linspace(0.1, 0.8, 8)
    if include_ht:
        state["ddip"] = np.array([[0.01, -0.02], [0.005, 0.003], [-0.004, 0.002]])
    return omega, state






def _factorized_tau_data_from_dense_state(state, temperature):
    omega = np.asarray(state["omega_initial"], dtype=float)
    omega_target = np.asarray(state["omega_target"], dtype=float)
    J = np.asarray(state["J"], dtype=float)
    K = np.asarray(state["K"], dtype=float)
    times = np.asarray(state["times"], dtype=float)
    weights = np.asarray(state["weights"], dtype=float)
    n_modes = omega.shape[0]
    n_time = times.shape[0]

    prefactor = np.empty(n_time, dtype=complex)
    eta = np.empty((n_modes, n_time), dtype=complex)
    d_inv_diag = np.empty((n_modes, n_time), dtype=complex)
    c_inv_diag = np.empty((n_modes, n_time), dtype=complex)
    exp_omega = np.empty((n_modes, n_time), dtype=complex)
    phase = 0.0
    constants = prepare_intermediate_constants(omega, omega_target, J, K)
    for index, (time, weight) in enumerate(zip(times, weights)):
        step_prefactor, step_eta, d_inv, c_inv, phase = get_intermediates(
            omega,
            omega_target,
            state["energy_diff"],
            0.0,
            J,
            K,
            time,
            phase,
            constants,
        )
        prefactor[index] = weight * step_prefactor
        eta[:, index] = step_eta
        d_inv_diag[:, index] = np.diag(d_inv)
        c_inv_diag[:, index] = np.diag(c_inv)
        exp_omega[:, index] = np.exp(1j * omega * time)

    return {
        "prefactor": prefactor,
        "omega_initial": omega,
        "eta": eta,
        "K": K,
        "identity": np.ones(n_modes),
        "sqrt_omega_s0": np.sqrt(omega),
        "exp_omega": exp_omega,
        "C_inv_diag": c_inv_diag,
        "D_inv_diag": d_inv_diag,
        "dip": state["dip"],
        "ddip": state["ddip"],
        "boltzmann_weights": np.exp(-omega / temperature),
    }


def _activity_from_alpha(alpha):
    alpha_s = 0.5 * (alpha + alpha.T)
    alpha_a = 0.5 * (alpha - alpha.T)
    invariants = {key: 0.0 for key in IntensityGetter.INV_KEYS}
    invariants.update(IntensityGetter._build_alpha_invariants(alpha_s, alpha_a))
    return IntensityGetter._raman_intensities(
        invariants,
        setup="SCP(180)",
        do_ROA=False,
        get_activity=True,
    )


def _loop_fcht_pair_activity(log_scalar, mu0, derivative_directions, mean, gamma):
    scalar = np.exp(log_scalar)
    mu_bar = mu0 + derivative_directions.T @ mean
    total = {"alpha2": 0.0j, "b_s_alph": 0.0j, "b_a_alph": 0.0j}
    for quartet in product(range(3), repeat=4):
        rho, sigma, lam, kappa = quartet
        columns = (rho, 3 + sigma, 6 + lam, 9 + kappa)
        value = scalar * _four_affine_moment(mu_bar, gamma, columns)
        _accumulate_quartet_invariant_value(total, quartet, value)
    return raw_activity_from_total(total)


def _loop_rroa_fcht_channels(mu_bar, gamma, layout, scalar):
    moments = {}
    for name, slices in layout.items():
        shape = tuple(item.stop - item.start for item in slices)
        moment = np.empty(shape, complex)
        for index in np.ndindex(shape):
            columns = tuple(slices[axis].start + index[axis] for axis in range(4))
            moment[index] = scalar * _four_affine_moment(mu_bar, gamma, columns)
        moments[name] = moment
    return invariant_channels_from_property_moments(moments)


@pytest.mark.parametrize(
    "zero_mean,zero_covariance",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_dense_rroa_direct_wick_contractions_match_loop_reference(
    zero_mean, zero_covariance
):
    rng = np.random.default_rng(91837)
    shapes = {
        "alpha": (3, 3, 3, 3),
        "G": (3, 3, 3, 3),
        "G_cal": (3, 3, 3, 3),
        "A": (3, 3, 3, 6),
        "A_cal": (3, 3, 6, 3),
    }
    layout = {}
    offset = 0
    for name, shape in shapes.items():
        slices = []
        for size in shape:
            slices.append(slice(offset, offset + size))
            offset += size
        layout[name] = tuple(slices)
    mu0 = rng.normal(size=offset) + 1j * rng.normal(size=offset)
    derivative_directions = 0.03 * (
        rng.normal(size=(4, offset)) + 1j * rng.normal(size=(4, offset))
    )
    raw = rng.normal(size=(offset, offset)) + 1j * rng.normal(size=(offset, offset))
    covariance = 0.5 * (raw + raw.T)
    base_covariance = 0.17 * covariance
    if zero_mean:
        mu0 = np.zeros_like(mu0)
    if zero_covariance:
        covariance = np.zeros_like(covariance)
        base_covariance = np.zeros_like(base_covariance)
    observable = DensePairObservable(
        setup="SCP(180)",
        fc_activity_scale=0.0j,
        mu0=mu0,
        derivative_directions=derivative_directions,
        base_covariance=base_covariance,
        rroa_layout=layout,
    )
    log_scalar = -0.13 + 0.27j
    mean = (
        np.zeros(4, dtype=complex)
        if zero_mean
        else rng.normal(size=4) + 1j * rng.normal(size=4)
    )
    mu_bar = mu0 + derivative_directions.T @ mean
    gamma = covariance + base_covariance

    expected = _loop_rroa_fcht_channels(
        mu_bar, gamma, layout, np.exp(log_scalar)
    )
    actual = evaluate_dense_pair_observable(
        observable, log_scalar, mean, covariance
    )
    assert actual.keys() == expected.keys()
    for channel in expected:
        np.testing.assert_allclose(
            actual[channel], expected[channel], rtol=2.0e-12, atol=2.0e-12,
            err_msg=channel,
        )


def test_dense_rroa_direct_contraction_preserves_multistate_nonorthogonal_correlation(
    monkeypatch,
):
    omega, state = _small_dense_tau_state()
    common = {
        "ddip": np.array(
            [[0.015 + 0.003j, -0.012], [0.006, 0.010j], [-0.005, 0.004]]
        ),
        "mdip": np.array([0.12j, -0.04 + 0.07j, 0.03 - 0.02j]),
        "dmdip": np.array(
            [[0.004 - 0.006j, 0.002], [-0.003 + 0.002j, 0.001], [0.005j, -0.002]]
        ),
        "quad": np.array(
            [
                0.08 + 0.03j,
                -0.05j,
                0.04 - 0.02j,
                0.01 + 0.06j,
                -0.03 + 0.01j,
                0.02 - 0.04j,
            ]
        ),
        "dquad": np.arange(12, dtype=float).reshape(6, 2) * (1e-4 + 2e-4j),
    }
    first = dict(state)
    first.update(common)
    first.update(
        J=np.array([[1.10, 0.20], [-0.05, 0.85]]),
        K=np.array([0.04, -0.02]),
    )
    second = dict(state)
    second.update(common)
    second.update(
        J=np.array([[0.93, -0.11], [0.08, 1.07]]),
        K=np.array([-0.03, 0.025]),
        energy_diff=state["energy_diff"] + 0.015,
        dip=0.73 * state["dip"] + 0.11j,
        ddip=0.81 * common["ddip"],
        mdip=0.64 * common["mdip"] - 0.03j,
        dmdip=0.9 * common["dmdip"],
        quad=0.77 * common["quad"] + 0.02j,
        dquad=0.72 * common["dquad"],
    )
    data = {"omega_initial": omega, "states": [first, second]}
    options = dict(
        tau_grid=np.array([-2.0, 0.0, 2.0]),
        beta=80.0,
        eta=0.01,
        include_ht=True,
        optical_activity=True,
    )
    production_evaluator = dense_correlation_module.evaluate_dense_pair_observable

    def loop_reference(observable, log_scalar, mean, projected_covariance):
        if observable.uses_rroa and observable.uses_fcht:
            gamma = projected_covariance
            if observable.base_covariance is not None:
                gamma = gamma + observable.base_covariance
            mu_bar = observable.mu0 + observable.derivative_directions.T @ mean
            return _loop_rroa_fcht_channels(
                mu_bar, gamma, observable.rroa_layout, np.exp(log_scalar)
            )
        return production_evaluator(
            observable, log_scalar, mean, projected_covariance
        )

    with monkeypatch.context() as patch_context:
        patch_context.setattr(
            dense_correlation_module,
            "evaluate_dense_pair_observable",
            loop_reference,
        )
        reference = dense_correlation(data, **options)
    actual = dense_correlation(data, **options)
    np.testing.assert_allclose(
        actual.raw_correlation, reference.raw_correlation, rtol=2e-12, atol=2e-12
    )
    assert actual.components.keys() == reference.components.keys()
    for channel in actual.components:
        np.testing.assert_allclose(
            actual.components[channel],
            reference.components[channel],
            rtol=2e-12,
            atol=2e-12,
            err_msg=channel,
        )


def _zero_temperature_direct_dense_data(state):
    omega = np.asarray(state["omega_initial"], dtype=float)
    omega_target = np.asarray(state["omega_target"], dtype=float)
    J = np.asarray(state["J"], dtype=float)
    K = np.asarray(state["K"], dtype=float)
    times = np.asarray(state["times"], dtype=float)
    weights = np.asarray(state["weights"], dtype=float)
    n_modes = omega.shape[0]
    n_time = times.shape[0]

    prefactor = np.empty(n_time, dtype=complex)
    eta = np.empty((n_modes, n_time), dtype=complex)
    d_inv = np.empty((n_modes, n_modes, n_time), dtype=complex)
    c_inv = np.empty((n_modes, n_modes, n_time), dtype=complex)
    exp_omega = np.empty((n_modes, n_time), dtype=complex)
    phase = 0.0
    constants = prepare_intermediate_constants(omega, omega_target, J, K)
    for index, (time, weight) in enumerate(zip(times, weights)):
        step_prefactor, step_eta, step_d_inv, step_c_inv, phase = get_intermediates(
            omega,
            omega_target,
            state["energy_diff"],
            0.0,
            J,
            K,
            time,
            phase,
            constants,
        )
        prefactor[index] = weight * step_prefactor
        eta[:, index] = step_eta
        d_inv[:, :, index] = step_d_inv
        c_inv[:, :, index] = step_c_inv
        exp_omega[:, index] = np.exp(1j * omega * time)

    return {
        "prefactor": prefactor,
        "omega_initial": omega,
        "eta": eta,
        "K": K,
        "identity": np.ones(n_modes),
        "sqrt_omega_s0": np.sqrt(omega),
        "exp_omega": exp_omega,
        "D_inv": d_inv,
        "C_inv": c_inv,
        "D_inv_diag": np.diagonal(d_inv, axis1=0, axis2=1).T,
        "C_inv_diag": np.diagonal(c_inv, axis1=0, axis2=1).T,
        "dip": state["dip"],
        "ddip": state["ddip"],
        "boltzmann_weights": np.zeros(n_modes),
    }


def _direct_property_pair(
    direct_data,
    final_state,
    assignments,
    left,
    dleft,
    right,
    dright,
):
    result = np.empty((left.size, right.size), dtype=complex)
    for x in range(left.size):
        for y in range(right.size):
            work = direct_data.copy()
            work["dip"] = np.zeros(3, dtype=complex)
            work["ddip"] = np.zeros((3, dleft.shape[1]), dtype=complex)
            work["dip"][:2] = left[x], right[y]
            work["ddip"][:2] = dleft[x], dright[y]
            result[x, y] = DenseMomentEvaluator(work).evaluate_assignments(
                (),
                final_state,
                assignments,
                do_HT=True,
                integrate_time=True,
            )[0, 1, 0]
    return result


def test_dense_fcht_einsum_contraction_matches_quartet_loop():
    rng = np.random.default_rng(20260701)
    dimension = 8
    for _ in range(25):
        log_scalar = rng.normal(scale=0.2) + 1j * rng.normal(scale=0.2)
        mu0 = rng.normal(size=12) + 1j * rng.normal(size=12)
        derivative_directions = rng.normal(size=(dimension, 12)) + 1j * rng.normal(size=(dimension, 12))
        mean = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
        raw_gamma = rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))
        gamma = 0.5 * (raw_gamma + raw_gamma.T)

        expected = _loop_fcht_pair_activity(
            log_scalar,
            mu0,
            derivative_directions,
            mean,
            gamma,
        )
        actual = dense_fcht_pair_activity(
            log_scalar,
            mu0,
            derivative_directions,
            mean,
            gamma,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)


def test_generic_wick_recursion_supports_moments_through_order_six():
    mean = np.array([0.7 + 0.1j])
    covariance = np.array([[0.35 - 0.04j]])
    mu = mean[0]
    variance = covariance[0, 0]
    expected = [
        1.0,
        mu,
        mu**2 + variance,
        mu**3 + 3.0 * mu * variance,
        mu**4 + 6.0 * mu**2 * variance + 3.0 * variance**2,
        mu**5 + 10.0 * mu**3 * variance + 15.0 * mu * variance**2,
        mu**6
        + 15.0 * mu**4 * variance
        + 45.0 * mu**2 * variance**2
        + 15.0 * variance**3,
    ]
    for order, reference in enumerate(expected):
        actual = gaussian_wick_moment(
            mean,
            covariance,
            (0,) * order,
        )
        np.testing.assert_allclose(actual, reference, rtol=1e-13, atol=1e-13)


def test_principal_trace_log_preserves_unwrapped_eigenvalue_phase_sum():
    eigenvalues = np.exp(0.75j * np.pi) * np.array([2.0, 3.0])
    matrix = np.diag(eigenvalues)

    trace_log = principal_trace_log(matrix)
    assert trace_log.imag == pytest.approx(1.5 * np.pi)
    np.testing.assert_allclose(
        np.exp(-0.5 * trace_log),
        np.prod(1.0 / np.sqrt(eigenvalues)),
        rtol=1e-14,
        atol=1e-14,
    )


@pytest.mark.parametrize("n_modes", [1, 2, 6])
@pytest.mark.parametrize("include_ht", [False, True])
def test_thermal_root_phase_survives_left_half_plane_and_determinant_wrap(n_modes, include_ht):
    state = _thermal_phase_crossing_state(n_modes)
    omega = state["omega_initial"]
    beta = 1.0 / (300.0 * kelvin_to_au)
    tau = np.array([-60.0, -50.0, -45.0, -40.0, -35.0, -30.0,
                    -25.0, -20.0, -10.0, 0.0, 10.0, 20.0]) * _FS_TO_AU
    thermal = build_thermal_marker_batch(omega, beta, 0.05 * beta, tau)
    left, right = build_unified_dense_branches([state])
    constants = prepare_dense_pair_constants(left, right, include_ht)
    numerator = build_initial_marker_numerator(omega, thermal.boltzmann, left.time, right.time)
    markers = build_initial_marker_state_batch(omega, numerator, thermal.z_final)
    batched = contract_initial_pair_batch(markers, left, right, include_ht, pair_constants=constants)
    scalar = [contract_initial_pair(marker, left, right, include_ht, pair_constants=constants)
              for marker in markers]

    # Independent determinant phases from the actual accretive precisions,
    # before sine scaling, instead of from their normalization-ratio matrix.
    T0, _, _ = build_pair_thermal_blocks(build_thermal_state(float("inf"), omega), left, right)
    correction = np.diag(constants.E * constants.cosine / constants.sine)
    A0 = T0 - correction
    reference_log = principal_trace_log(A0)
    assert minimum_hermitian_accretivity_eigenvalue(A0) > 0.0
    minimum_real = []
    log_ratios = []
    expected = []
    for marker in markers:
        T, _, _ = build_pair_thermal_blocks(marker, left, right)
        A = T - correction
        assert minimum_hermitian_accretivity_eigenvalue(A) > 0.0
        normalized = np.linalg.solve(A0.T, A.T).T
        minimum_real.append(np.linalg.eigvals(normalized).real.min())
        log_ratio = principal_trace_log(A) - reference_log
        log_ratios.append(log_ratio)
        expected.append(constants.log_anchor + marker.log_normalization
                        - 0.5 * np.sum(np.log(omega) - np.log(np.pi)) - 0.5 * log_ratio)

    assert min(minimum_real) < -0.05
    assert max(minimum_real) > 0.05
    if n_modes == 2:
        # A scalar log(det(N)) would wrap here and give the opposite root sign.
        assert max(np.imag(log_ratios)) > np.pi
        assert min(np.imag(log_ratios)) < np.pi
    np.testing.assert_allclose([pair.log_normalization for pair in batched], expected,
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose([pair.log_normalization for pair in scalar], expected,
                               rtol=1e-12, atol=1e-12)
    reversed_pairs = contract_initial_pair_batch(markers[::-1], left, right, include_ht,
                                                 pair_constants=constants)
    np.testing.assert_allclose([pair.log_normalization for pair in reversed_pairs][::-1], expected,
                               rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("eigenvalue", [0.0, -1.0, complex(np.inf, 0.0), complex(np.nan, 0.0)])
@pytest.mark.parametrize("batched", [False, True])
def test_thermal_root_still_rejects_singular_nonfinite_and_branch_cut_values(
    monkeypatch, eigenvalue, batched
):
    state = _thermal_phase_crossing_state(1)
    omega = state["omega_initial"]
    left, right = build_unified_dense_branches([state])
    constants = prepare_dense_pair_constants(left, right, include_ht=True)
    marker = build_thermal_state_from_q(np.array([0.2 + 0.1j]), omega)
    monkeypatch.setattr(
        contracted_pair_module, "principal_eigenvalues",
        lambda matrix: np.full(matrix.shape[:-1], eigenvalue, dtype=complex),
    )
    function = contract_initial_pair_batch if batched else contract_initial_pair
    with pytest.raises(ArithmeticError, match="nonfinite, singular, or on the logarithm branch cut"):
        function([marker] if batched else marker, left, right, True, pair_constants=constants)


@pytest.mark.parametrize("n_modes", [2, 6])
@pytest.mark.parametrize("include_ht", [False, True])
def test_thermal_phase_crossing_spectrum_matches_accretive_precision_reference(
    monkeypatch, n_modes, include_ht
):
    state = _thermal_phase_crossing_state(n_modes)
    plan = build_tau_grid_plan(25, 5.0, "full")
    beta = 1.0 / (300.0 * kelvin_to_au)
    eta = 0.05 * beta
    options = dict(
        tau_grid=plan.evaluated_grid, beta=beta, eta=eta, include_ht=include_ht,
        incident_frequency_shifts=np.tile([0.0, 0.0014], 2),
        electronic_damping_shifts=np.repeat([0.0, 0.0007], 2),
    )
    actual = dense_correlation(state, **options)

    def precision_reference(marker, left, right, include_ht, **kwargs):
        pair = contract_initial_pair(marker, left, right, include_ht, **kwargs)
        constants = kwargs["pair_constants"]
        correction = np.diag(constants.E * constants.cosine / constants.sine)
        T0, _, _ = build_pair_thermal_blocks(
            build_thermal_state(float("inf"), marker.omega), left, right
        )
        T, _, _ = build_pair_thermal_blocks(marker, left, right)
        # Independent root phase from the actual accretive precisions,
        # without forming the normalization-ratio matrix N.
        log_ratio = principal_trace_log(T - correction) - principal_trace_log(T0 - correction)
        log_normalization = (
            constants.log_anchor + marker.log_normalization
            - 0.5 * np.sum(np.log(marker.omega) - np.log(np.pi)) - 0.5 * log_ratio
        )
        return replace(pair, log_normalization=log_normalization)

    def precision_reference_batch(markers, left, right, include_ht, **kwargs):
        return [precision_reference(marker, left, right, include_ht, **kwargs)
                for marker in markers]

    with monkeypatch.context() as patch:
        patch.setattr(dense_correlation_module, "contract_initial_pair", precision_reference)
        patch.setattr(dense_correlation_module, "contract_initial_pair_batch", precision_reference_batch)
        reference = dense_correlation(state, **options)

    results = [finalize_tau_fft(
        bundle, plan, eta=eta, normalize=True, window_kind="lorentzian",
        window_width_cm=10.0, model="dense", include_ht=include_ht,
    ) for bundle in (actual, reference)]
    for key in ("raw_correlation_tau", "correlation_tau", "activity_complex", "activity"):
        error = np.linalg.norm(results[0][key] - results[1][key]) / np.linalg.norm(results[1][key])
        assert error < 1e-11, (key, error)


def test_thermal_phase_crossing_remains_worker_order_independent():
    state = _thermal_phase_crossing_state(6)
    beta = 1.0 / (300.0 * kelvin_to_au)
    options = dict(
        tau_grid=np.linspace(-60.0, 20.0, 12) * _FS_TO_AU,
        beta=beta, eta=0.05 * beta, include_ht=True,
        incident_frequency_shifts=np.tile([0.0, 0.0014], 2),
        electronic_damping_shifts=np.repeat([0.0, 0.0007], 2),
    )
    serial = dense_correlation(state, **options, cpu_workers=1)
    parallel = dense_correlation(state, **options, cpu_workers=2)
    np.testing.assert_allclose(serial.raw_correlation, parallel.raw_correlation,
                               rtol=1e-12, atol=1e-12)


def test_contracted_branch_is_finite_and_physical_at_a_caustic():
    omega = np.array([0.02])
    caustic_time = np.pi / omega[0]
    state = {
        "omega_initial": omega,
        "omega_target": omega.copy(),
        "J": np.eye(1),
        "K": np.zeros(1),
        "energy_diff": 0.0,
        "dip": np.array([1.0, 0.0, 0.0]),
        "ddip": np.zeros((3, 1)),
        "times": np.array([0.0, caustic_time]),
        "weights": np.ones(2),
    }

    initial, caustic = build_unified_dense_branches([state])
    thermal = build_thermal_state(float("inf"), omega)
    pair = contract_initial_pair(thermal, caustic, initial, include_ht=False)
    ground_log_normalization = 0.25 * np.log(omega[0] / np.pi)

    assert np.all(np.isfinite(pair.precision))
    assert np.all(np.isfinite(pair.linear))
    assert np.isfinite(pair.log_normalization)
    np.testing.assert_allclose(pair.precision, np.diag([omega[0], omega[0]]), atol=1e-13)
    np.testing.assert_allclose(pair.linear, 0.0, atol=1e-13)
    np.testing.assert_allclose(
        np.exp(pair.log_normalization - 2.0 * ground_log_normalization),
        -1j,
        rtol=1e-13,
        atol=1e-13,
    )


def test_unified_contraction_matches_full_gaussian_schur_and_sources():
    omega, state = _small_dense_tau_state()
    state = dict(state)
    state["ddip"] = np.array(
        [
            [0.015, -0.012],
            [0.006, 0.010],
            [-0.005, 0.004],
        ]
    )
    branches = build_unified_dense_branches([state])
    left, right = branches[0], branches[1]
    thermal = build_thermal_state_from_q(np.array([0.12, 0.21]), omega)
    pair = contract_initial_pair(thermal, left, right, include_ht=True)

    T, b_x, scalar = build_pair_thermal_blocks(thermal, left, right)
    sine_diag, cosine_diag, E_diag = build_time_blocks(left, right)
    sine = np.diag(sine_diag)
    cosine = np.diag(cosine_diag)
    E = np.diag(E_diag)
    sine_inverse = np.linalg.inv(sine)
    A_xx = T - E @ cosine @ sine_inverse
    A_xy = E @ sine_inverse
    A_yx = A_xy.T
    A_yy = -E @ cosine @ sine_inverse
    solved_xy = np.linalg.solve(A_xx, A_xy)
    solved_b = np.linalg.solve(A_xx, b_x)

    np.testing.assert_allclose(
        pair.precision,
        A_yy - A_yx @ solved_xy,
        rtol=2e-12,
        atol=2e-12,
    )
    np.testing.assert_allclose(
        pair.linear,
        -A_yx @ solved_b,
        rtol=2e-12,
        atol=2e-12,
    )
    expected_scalar = (
        scalar
        + 0.5 * b_x @ solved_b
        - 1j * left.energy * left.time
        + 1j * right.energy.conjugate() * right.time
    )
    np.testing.assert_allclose(pair.scalar, expected_scalar, rtol=2e-12, atol=2e-12)

    constant, R_x, R_y = build_projection_layout(left, right, True)
    solved_R = np.linalg.solve(A_xx, R_x)
    np.testing.assert_allclose(
        pair.projection_directions,
        R_y - A_yx @ solved_R,
        rtol=2e-12,
        atol=2e-12,
    )
    np.testing.assert_allclose(
        pair.projection_constant,
        constant + R_x.T @ solved_b,
        rtol=2e-12,
        atol=2e-12,
    )
    np.testing.assert_allclose(
        pair.projection_covariance,
        R_x.T @ solved_R,
        rtol=2e-12,
        atol=2e-12,
    )


def test_pair_thermal_blocks_match_dense_diagonal_reference_for_nonorthogonal_j():
    omega, state = _small_dense_tau_state()
    state = dict(state)
    state["J"] = np.array([[1.12, 0.18], [-0.07, 0.91]])
    branches = build_unified_dense_branches([state])
    left, right = branches[0], branches[1]
    thermal = build_thermal_state_from_q(
        np.array([0.13 + 0.04j, -0.09 + 0.17j]), omega
    )

    precision, linear, scalar = build_pair_thermal_blocks(thermal, left, right)
    C = np.diag(thermal.precision_diag)
    S = np.diag(thermal.precision_cross)
    G_left = left.J.T @ C @ left.J
    G_right = right.J.T @ C @ right.J
    H = left.J.T @ S @ right.J
    expected_precision = np.block([[G_left, -H], [-H.T, G_right]])
    expected_linear = np.concatenate(
        (
            left.J.T @ (S @ right.K - C @ left.K),
            right.J.T @ (S @ left.K - C @ right.K),
        )
    )
    expected_scalar = (
        -0.5 * left.K @ C @ left.K
        - 0.5 * right.K @ C @ right.K
        + left.K @ S @ right.K
    )

    np.testing.assert_allclose(precision, expected_precision, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(linear, expected_linear, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(scalar, expected_scalar, rtol=2e-14, atol=2e-14)


def test_batched_pair_thermal_blocks_match_scalar_for_nonorthogonal_j():
    omega, state = _small_dense_tau_state()
    state = dict(state)
    state["J"] = np.array([[1.12, 0.18], [-0.07, 0.91]])
    left, right = build_unified_dense_branches([state])
    thermal_states = [
        build_thermal_state_from_q(q, omega)
        for q in (
            np.array([0.13 + 0.04j, -0.09 + 0.17j]),
            np.array([0.21 - 0.03j, 0.07 + 0.11j]),
            np.array([0.02 + 0.09j, -0.15 - 0.05j]),
        )
    ]

    actual = _build_pair_thermal_blocks_batch(thermal_states, left, right)
    expected = [
        build_pair_thermal_blocks(thermal, left, right)
        for thermal in thermal_states
    ]
    for field_index in range(3):
        np.testing.assert_allclose(
            actual[field_index],
            np.asarray([entry[field_index] for entry in expected]),
            rtol=2e-14,
            atol=2e-14,
        )


@pytest.mark.parametrize("beta", [45.0, 1.0e5, np.inf])
def test_initial_marker_batch_matches_scalar_builder(beta):
    omega = np.array([0.016, 0.027])
    tau = np.array([-7.0, -0.5, 0.0, 2.0, 8.0])
    thermal = build_thermal_marker_batch(omega, beta, eta=2.0, tau=tau)
    left_time, right_time = 0.21, 0.43

    numerator = build_initial_marker_numerator(
        omega,
        thermal.boltzmann,
        left_time,
        right_time,
    )
    actual = build_initial_marker_state_batch(omega, numerator, thermal.z_final)
    assert all(marker.omega is actual[0].omega for marker in actual)
    expected = [
        build_initial_marker_state(
            beta, omega, z, left_time, right_time
        )
        for z in thermal.z_final
    ]
    for got, reference in zip(actual, expected):
        for field in (
            "q",
            "precision_diag",
            "precision_cross",
            "log_normalization",
        ):
            np.testing.assert_allclose(
                getattr(got, field),
                getattr(reference, field),
                rtol=2e-14,
                atol=2e-14,
            )


def test_batched_initial_contraction_rejects_mismatched_marker_frequencies():
    omega, state = _small_dense_tau_state()
    left, right = build_unified_dense_branches([state])
    pair_constants = prepare_dense_pair_constants(left, right, include_ht=True)
    first = build_thermal_state_from_q(np.array([0.1, 0.2]), omega)
    mismatched = build_thermal_state_from_q(
        np.array([0.1, 0.2]), omega + np.array([1.0e-5, 0.0])
    )

    with pytest.raises(ValueError, match="batched thermal states must share frequencies"):
        contract_initial_pair_batch(
            [first, mismatched],
            left,
            right,
            include_ht=True,
            pair_constants=pair_constants,
        )


def test_batched_initial_contractions_match_scalar_nonorthogonal_fcht():
    omega, state = _small_dense_tau_state()
    state = dict(state)
    state["J"] = np.array([[1.12, 0.18], [-0.07, 0.91]])
    state["ddip"] = np.array(
        [[0.012 + 0.003j, -0.008j], [0.003, 0.011 - 0.002j], [-0.006, 0.004j]]
    )
    left, right = build_unified_dense_branches([state])
    thermal_batch = build_thermal_marker_batch(
        omega, beta=45.0, eta=2.0, tau=np.array([-12.0, -2.0, 0.0, 3.0, 14.0])
    )
    thermal_states = [
        build_initial_marker_state(
            45.0, omega, z, left.time, right.time
        )
        for z in thermal_batch.z_final
    ]
    pair_constants = prepare_dense_pair_constants(left, right, include_ht=True)
    reference = [
        contract_initial_pair(
            thermal, left, right, include_ht=True, pair_constants=pair_constants
        )
        for thermal in thermal_states
    ]
    actual = contract_initial_pair_batch(
        thermal_states,
        left,
        right,
        include_ht=True,
        pair_constants=pair_constants,
    )

    assert len(actual) == len(reference)
    for got, expected in zip(actual, reference):
        for field in (
            "precision",
            "linear",
            "scalar",
            "log_normalization",
            "projection_constant",
            "projection_directions",
            "projection_covariance",
        ):
            np.testing.assert_allclose(
                getattr(got, field),
                getattr(expected, field),
                rtol=2e-11,
                atol=2e-12,
                err_msg=field,
            )


def test_batched_dense_fcht_correlation_matches_scalar_branch_pair(monkeypatch):
    omega, state = _small_dense_tau_state()
    state = dict(state)
    state["J"] = np.array([[1.08, 0.14], [-0.06, 0.93]])
    state["ddip"] = np.array(
        [[0.012 + 0.003j, -0.008j], [0.003, 0.011 - 0.002j], [-0.006, 0.004j]]
    )
    second = dict(state)
    second["J"] = state["J"] @ np.array([[1.04, 0.13], [-0.06, 0.92]])
    second["K"] = -0.7 * state["K"]
    second["energy_diff"] += 0.018
    second["dip"] = 0.8 * state["dip"] + 0.15j
    second["ddip"] = 0.6 * state["ddip"]
    data = {"omega_initial": omega, "states": [state, second]}
    options = dict(
        tau_grid=np.linspace(-9.0, 11.0, 17),
        beta=45.0,
        eta=2.0,
        include_ht=True,
        cpu_workers=1,
    )
    numerator_calls = 0
    original_numerator = dense_correlation_module.build_initial_marker_numerator

    def counted_numerator(*args, **kwargs):
        nonlocal numerator_calls
        numerator_calls += 1
        return original_numerator(*args, **kwargs)

    with monkeypatch.context() as patch_context:
        patch_context.setattr(
            dense_correlation_module,
            "build_initial_marker_numerator",
            counted_numerator,
        )
        actual = dense_correlation(data, **options)
    assert numerator_calls == 16  # once per ordered electronic-time branch pair
    scalar_contract = contract_initial_pair

    def scalar_batch(thermal_states, left, right, include_ht, **kwargs):
        return [
            scalar_contract(
                thermal,
                left,
                right,
                include_ht,
                **kwargs,
            )
            for thermal in thermal_states
        ]

    with monkeypatch.context() as patch_context:
        patch_context.setattr(
            dense_correlation_module,
            "contract_initial_pair_batch",
            scalar_batch,
        )
        reference = dense_correlation(
            data, **options
        )
    np.testing.assert_allclose(
        actual.raw_correlation, reference.raw_correlation, rtol=2e-11, atol=2e-12
    )


def test_active_dense_fcht_skips_unused_fc_activity(monkeypatch):
    omega, state = _small_dense_tau_state()
    state = dict(state)
    state["ddip"] = np.array(
        [[0.012, -0.008], [0.003, 0.011], [-0.006, 0.004]], dtype=complex
    )
    left, right = build_unified_dense_branches([state])
    thermal = build_thermal_state_from_q(np.array([0.12, 0.21]), omega)
    pair = contract_initial_pair(thermal, left, right, include_ht=True)

    def unexpected_fc(*args, **kwargs):
        pytest.fail("active FCHT preparation must not calculate FC activity")

    monkeypatch.setattr(
        reduced_dense_pair_module, "dense_fc_pair_activity", unexpected_fc
    )
    observable = prepare_reduced_pair_observable(pair, include_ht=True)
    assert observable.uses_fcht
    assert observable.fc_activity_scale == 0.0j


@pytest.mark.parametrize("q", [0.0, 1.0e-8, 0.2, 0.8])
def test_unified_contraction_remains_finite_at_caustics_for_all_temperatures(q):
    omega = np.array([0.02])
    state = {
        "omega_initial": omega,
        "omega_target": omega.copy(),
        "J": np.eye(1),
        "K": np.array([0.03]),
        "energy_diff": 0.04,
        "dip": np.array([1.0, 0.2, -0.1]),
        "ddip": np.array([[0.01], [-0.02], [0.005]]),
        "times": np.array([np.pi / omega[0], 2.0 * np.pi / omega[0]]),
        "weights": np.ones(2),
    }
    left, right = build_unified_dense_branches([state])
    thermal = build_thermal_state_from_q(np.array([q]), omega)
    pair = contract_initial_pair(thermal, left, right, include_ht=True)

    for value in (
        pair.precision,
        pair.linear,
        pair.scalar,
        pair.log_normalization,
        pair.projection_constant,
        pair.projection_directions,
        pair.projection_covariance,
    ):
        assert np.all(np.isfinite(value))


def test_batched_unified_contraction_matches_scalar_near_caustics():
    omega = np.array([0.02])
    state = {
        "omega_initial": omega,
        "omega_target": omega.copy(),
        "J": np.eye(1),
        "K": np.array([0.03]),
        "energy_diff": 0.04,
        "dip": np.array([1.0, 0.2, -0.1]),
        "ddip": np.array([[0.01], [-0.02], [0.005]]),
        "times": np.array([np.pi / omega[0], 2.0 * np.pi / omega[0]]),
        "weights": np.ones(2),
    }
    left, right = build_unified_dense_branches([state])
    pair_constants = prepare_dense_pair_constants(left, right, include_ht=True)
    q_values = (0.0, 1.0e-8, 0.2, 0.8)
    thermal_states = [
        build_thermal_state_from_q(np.array([q]), omega) for q in q_values
    ]

    batched = contract_initial_pair_batch(
        thermal_states,
        left,
        right,
        include_ht=True,
        pair_constants=pair_constants,
    )
    scalar = [
        contract_initial_pair(
            thermal,
            left,
            right,
            include_ht=True,
            pair_constants=pair_constants,
        )
        for thermal in thermal_states
    ]

    for got, expected in zip(batched, scalar):
        for field in (
            "precision",
            "linear",
            "scalar",
            "log_normalization",
            "projection_constant",
            "projection_directions",
            "projection_covariance",
        ):
            np.testing.assert_allclose(
                getattr(got, field),
                getattr(expected, field),
                rtol=2e-10,
                atol=2e-11,
                err_msg=field,
            )


def test_thermal_gaussian_trace_equals_partition_function():
    omega = np.array([0.01, 0.023])
    q = np.array([0.2, 0.65])
    thermal = build_thermal_state_from_q(q, omega)
    trace_log = thermal.log_normalization + 0.5 * np.sum(
        np.log(np.pi)
        - np.log(thermal.precision_diag - thermal.precision_cross)
    )
    expected = np.prod(1.0 / (1.0 - q))
    np.testing.assert_allclose(np.exp(trace_log), expected, rtol=1e-13, atol=1e-13)


def test_unified_contraction_is_continuous_in_zero_temperature_limit():
    omega, state = _small_dense_tau_state()
    left, right = build_unified_dense_branches([state])
    reference = contract_initial_pair(
        build_thermal_state_from_q(np.zeros_like(omega), omega),
        left,
        right,
        include_ht=False,
    )
    errors = []
    for scale in (1.0e-2, 1.0e-4, 1.0e-6):
        pair = contract_initial_pair(
            build_thermal_state_from_q(
                scale * np.array([0.7, 1.0]),
                omega,
            ),
            left,
            right,
            include_ht=False,
        )
        errors.append(
            np.linalg.norm(pair.precision - reference.precision)
            + np.linalg.norm(pair.linear - reference.linear)
            + abs(pair.scalar - reference.scalar)
            + abs(pair.log_normalization - reference.log_normalization)
        )
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 1.0e-5


@pytest.mark.parametrize("beta", [float("inf"), 1000.0, 50.0])
def test_unified_dense_tau_symmetry_at_all_temperatures(beta):
    omega, state = _small_dense_tau_state()
    state = dict(state)
    state["ddip"] = np.array(
        [
            [0.015, -0.012],
            [0.006, 0.010],
            [-0.005, 0.004],
        ]
    )
    tau = np.array([-70.0, -20.0, 0.0, 20.0, 70.0])
    correlation = dense_correlation(
        {"omega_initial": omega, "states": [state]},
        beta=beta,
        tau_grid=tau,
        eta=5.0,
        include_ht=True,
    ).raw_correlation
    np.testing.assert_allclose(
        correlation,
        correlation[::-1].conj(),
        rtol=5e-13,
        atol=5e-11,
    )


@pytest.mark.parametrize("include_ht", [False, True])
def test_dense_fourier_incident_scan_matches_separate_runs(include_ht):
    omega, state = _small_dense_tau_state()
    state = dict(state)
    if include_ht:
        state["ddip"] = np.array(
            [
                [0.015, -0.012],
                [0.006, 0.010],
                [-0.005, 0.004],
            ]
        )
    tau = np.array([-30.0, 0.0, 30.0])
    shifts = np.array([0.0, 0.0017, -0.0009])
    scan = dense_correlation(
        {"omega_initial": omega, "states": [state]},
        beta=75.0,
        tau_grid=tau,
        eta=5.0,
        include_ht=include_ht,
        incident_frequency_shifts=shifts,
    )

    assert scan.raw_correlation.shape == (shifts.size, tau.size)
    for index, shift in enumerate(shifts):
        shifted_state = dict(state)
        shifted_state["energy_diff"] = state["energy_diff"] - shift
        separate = dense_correlation(
            {"omega_initial": omega, "states": [shifted_state]},
            beta=75.0,
            tau_grid=tau,
            eta=5.0,
            include_ht=include_ht,
        )
        np.testing.assert_allclose(
            scan.raw_correlation[index],
            separate.raw_correlation,
            rtol=5.0e-12,
            atol=5.0e-11,
        )


def test_contracted_dense_elastic_limit_matches_direct_across_caustics():
    omega = np.array([0.020, 0.027])
    angle = 0.31
    J = np.array(
        [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
    )
    state = {
        "omega_initial": omega,
        "omega_target": np.array([0.023, 0.025]),
        "J": J,
        "K": np.array([0.04, -0.03]),
        "energy_diff": 0.08,
        "dip": np.array([1.0, 0.2, -0.1]),
        "ddip": np.zeros((3, 2)),
        # The last two points lie beyond multiple coordinate-space caustics.
        "times": np.array([10.0, 170.0, 340.0]),
        "weights": np.array([0.3, 0.4, 0.3]),
    }
    direct = _zero_temperature_direct_dense_data(state)
    direct_alpha = (
        np.outer(state["dip"], state["dip"])
        * np.sum(direct["prefactor"])
    )
    expected = _activity_from_alpha(direct_alpha)

    actual = dense_correlation(
        {"omega_initial": omega, "states": [state]},
        beta=float("inf"),
        tau_grid=np.array([0.0, 1.0e-6]),
        eta=1.0e6,
        include_ht=False,
    ).raw_correlation[0]

    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


def test_principal_eigen_solver_projected_covariance_matches_inverse():
    rng = np.random.default_rng(17)
    raw = rng.normal(size=(5, 5))
    real_part = raw.T @ raw + 2.0 * np.eye(5)
    imag_part = rng.normal(size=(5, 5))
    imag_part = 0.5 * (imag_part + imag_part.T)
    A = real_part + 1j * imag_part
    assert minimum_hermitian_accretivity_eigenvalue(A) > 0.0
    b = rng.normal(size=5) + 1j * rng.normal(size=5)
    D = rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3))

    result = solve_dense_gaussian_batch(
        A,
        b,
        np.array([0.3 + 0.2j]),
        D,
    )
    inv_A = np.linalg.inv(A)
    mean = inv_A @ b
    projected = D.T @ inv_A @ D
    log_scalar = (
        0.3
        + 0.2j
        + 0.5 * A.shape[0] * np.log(2.0 * np.pi)
        - 0.5 * np.sum(np.log(np.linalg.eigvals(A)))
        + 0.5 * b @ mean
    )

    np.testing.assert_allclose(result.mean[0], mean, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(result.projected_covariance[0], projected, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(result.log_scalar[0], log_scalar, rtol=1e-11, atol=1e-11)


def test_thermal_marker_requires_positive_eta():
    omega = np.array([1000.0]) * cm_1_to_au
    with pytest.raises(ValueError, match="positive eta"):
        build_thermal_marker_batch(omega, beta=100.0, eta=0.0, tau=np.array([0.0]))


def test_precomputed_final_marker_matches_direct_state_pair_formula():
    omega, first = _small_dense_tau_state()
    second = dict(first)
    second["J"] = first["J"] @ np.array([[1.03, 0.11], [-0.04, 0.94]])
    second["K"] = np.array([-0.03, 0.025])
    branches = build_unified_dense_branches([first, second])
    left, right = branches[0], branches[-1]
    tau = np.array([-1.4, 0.0, 0.9])
    thermal = build_thermal_marker_batch(omega, beta=35.0, eta=1.0, tau=tau)
    precision, linear, scalar = build_final_marker_batch(
        left, right, thermal, 0, tau.size
    )

    for index in range(tau.size):
        C = np.diag(thermal.diag_final[index])
        S = np.diag(-thermal.cross_final[index])
        F_left = left.J.T @ C @ left.J
        F_right = right.J.T @ C @ right.J
        H = left.J.T @ S @ right.J
        expected_precision = np.block(
            [[F_left, -H], [-H.T, F_right]]
        )
        expected_linear = np.concatenate(
            (
                left.J.T @ (S @ right.K - C @ left.K),
                right.J.T @ (S @ left.K - C @ right.K),
            )
        )
        expected_scalar = (
            -0.5 * left.K @ C @ left.K
            - 0.5 * right.K @ C @ right.K
            + left.K @ S @ right.K
        )
        np.testing.assert_allclose(precision[index], expected_precision, atol=1e-13)
        np.testing.assert_allclose(linear[index], expected_linear, atol=1e-13)
        np.testing.assert_allclose(scalar[index], expected_scalar, atol=1e-13)

    reverse = build_final_marker_batch(right, left, thermal, 0, tau.size)
    assert not np.allclose(precision, reverse[0])


def test_final_marker_cache_reuses_state_pair_markers_and_matches_streaming(
    monkeypatch,
):
    omega, state = _small_dense_tau_state()
    state = dict(state)
    state["times"] = np.array([0.1, 0.25, 0.4])
    state["weights"] = np.array([0.2, 0.3, 0.5])
    state["ddip"] = np.array(
        [[0.012, -0.008], [0.006, 0.010], [-0.005, 0.003]], dtype=complex
    )
    tau = np.array([-0.7, -0.1, 0.25, 0.8])
    data = {"omega_initial": omega, "states": [state]}
    options = dict(tau_grid=tau, beta=30.0, eta=1.0, include_ht=True)

    calls = {"batch_calls": 0, "marker_rows": 0, "streamed_markers": 0}
    original_batch = dense_correlation_module.build_final_marker_batch
    original_streamed = reduced_dense_pair_module._final_marker_in_excited_coordinates

    def counted_batch(*args, **kwargs):
        result = original_batch(*args, **kwargs)
        calls["batch_calls"] += 1
        calls["marker_rows"] += result[0].shape[0]
        return result

    def counted_streamed(*args, **kwargs):
        calls["streamed_markers"] += 1
        return original_streamed(*args, **kwargs)

    monkeypatch.setattr(
        dense_correlation_module, "build_final_marker_batch", counted_batch
    )
    monkeypatch.setattr(
        reduced_dense_pair_module,
        "_final_marker_in_excited_coordinates",
        counted_streamed,
    )
    cached = dense_correlation_module.dense_correlation(data, **options)
    assert calls == {
        "batch_calls": 1,
        "marker_rows": tau.size,
        "streamed_markers": 0,
    }

    monkeypatch.setattr(dense_correlation_module, "_FINAL_MARKER_CACHE_BUDGET", 0)
    calls.update(batch_calls=0, marker_rows=0, streamed_markers=0)
    streamed = dense_correlation_module.dense_correlation(data, **options)
    assert calls["batch_calls"] == 0
    assert calls["marker_rows"] == 0
    assert calls["streamed_markers"] == 9 * tau.size
    np.testing.assert_allclose(
        cached.raw_correlation, streamed.raw_correlation, rtol=2e-12, atol=2e-12
    )


def test_final_marker_tile_cache_is_bounded_and_equivalent(monkeypatch):
    omega, state = _small_dense_tau_state()
    state = dict(state)
    state["times"] = np.array([0.1, 0.25, 0.4])
    state["weights"] = np.array([0.2, 0.3, 0.5])
    tau = np.linspace(-0.7, 0.8, 5)
    data = {"omega_initial": omega, "states": [state]}
    options = dict(tau_grid=tau, beta=30.0, eta=1.0, include_ht=True)
    dimension = 2 * omega.size
    bytes_per_marker = 16 * (dimension * dimension + dimension + 1)
    monkeypatch.setattr(
        dense_correlation_module,
        "_FINAL_MARKER_CACHE_BUDGET",
        2 * bytes_per_marker,
    )
    batch_sizes = []
    original_batch = dense_correlation_module.build_final_marker_batch

    def counted_batch(*args, **kwargs):
        result = original_batch(*args, **kwargs)
        batch_sizes.append(result[0].shape[0])
        return result

    monkeypatch.setattr(
        dense_correlation_module, "build_final_marker_batch", counted_batch
    )
    tiled = dense_correlation_module.dense_correlation(data, **options)
    assert batch_sizes == [2, 2, 1]

    monkeypatch.setattr(dense_correlation_module, "_FINAL_MARKER_CACHE_BUDGET", 0)
    streamed = dense_correlation_module.dense_correlation(data, **options)
    np.testing.assert_allclose(
        tiled.raw_correlation, streamed.raw_correlation, rtol=2e-12, atol=2e-12
    )


def test_final_marker_cache_separates_ordered_electronic_state_pairs(monkeypatch):
    omega, first = _small_dense_tau_state()
    first = dict(first)
    first["times"] = np.array([0.1, 0.25])
    first["weights"] = np.array([0.4, 0.6])
    second = dict(first)
    second["J"] = first["J"] @ np.array([[1.04, 0.13], [-0.06, 0.92]])
    second["K"] = np.array([-0.03, 0.025])
    second["energy_diff"] += 0.02
    tau = np.array([-0.5, 0.15, 0.7])
    data = {"omega_initial": omega, "states": [first, second]}
    options = dict(tau_grid=tau, beta=30.0, eta=1.0, include_ht=True)
    batch_sizes = []
    original_batch = dense_correlation_module.build_final_marker_batch

    def counted_batch(*args, **kwargs):
        result = original_batch(*args, **kwargs)
        batch_sizes.append(result[0].shape[0])
        return result

    monkeypatch.setattr(
        dense_correlation_module, "build_final_marker_batch", counted_batch
    )
    cached = dense_correlation_module.dense_correlation(data, **options)
    assert batch_sizes == [tau.size] * 4

    monkeypatch.setattr(dense_correlation_module, "_FINAL_MARKER_CACHE_BUDGET", 0)
    streamed = dense_correlation_module.dense_correlation(data, **options)
    np.testing.assert_allclose(
        cached.raw_correlation, streamed.raw_correlation, rtol=2e-12, atol=2e-12
    )


@pytest.mark.parametrize("include_ht", [False, True])
def test_unified_dense_finite_temperature_matches_factorized_diagonal_limit(
    include_ht,
):
    omega, state = _small_dense_tau_state()
    if include_ht:
        state = dict(state)
        state["ddip"] = np.array(
            [
                [0.015, -0.012],
                [0.006, 0.010],
                [-0.005, 0.004],
            ]
        )
    temperature = 1.0e-3
    beta = 1.0 / temperature
    eta = 0.05 * beta
    config = _dense_config(
        beta=beta,
        tau_points=9,
        tau_dt_fs=2.0,
        eta_fraction=None,
        eta_au=eta,
        normalize=False,
        include_ht=include_ht,
    )
    dense = _evaluate_spectrum(
        {"omega_initial": omega, "states": [state]},
        config=config,
    )
    factorized = _evaluate_spectrum(
        _factorized_tau_data_from_dense_state(state, temperature),
        config=_fourier_options(
            beta=beta,
            tau_points=9,
            tau_dt_fs=2.0,
            eta_fraction=None,
            eta_au=eta,
            normalize=False,
            include_ht=include_ht,
        ),
    )
    np.testing.assert_allclose(
        dense["raw_correlation_tau"],
        factorized["raw_correlation_tau"],
        rtol=2e-11,
        atol=2e-11,
    )


def test_dense_fourier_zero_derivatives_fcht_matches_fc():
    omega, state = _small_dense_tau_state()
    base = dict(
        beta=float("inf"),
        tau_points=9,
        tau_dt_fs=2.0,
        eta_fraction=None,
        eta_au=40.0,
    )
    fc = _evaluate_spectrum(
        {"omega_initial": omega, "states": [state]},
        config=_dense_config(include_ht=False, **base),
    )
    fcht = _evaluate_spectrum(
        {"omega_initial": omega, "states": [state]},
        config=_dense_config(include_ht=True, **base),
    )

    np.testing.assert_allclose(
        fcht["raw_correlation_tau"],
        fc["raw_correlation_tau"],
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        fcht["activity_complex"],
        fc["activity_complex"],
        rtol=1e-11,
        atol=1e-11,
    )


def test_dense_fourier_diagonal_limit_matches_factorized_fourier():
    omega, state = _small_dense_tau_state()
    beta = float("inf")
    tau_points = 9
    dtau_fs = 2.0
    eta = 40.0

    dense = _evaluate_spectrum(
        {"omega_initial": omega, "states": [state]},
        config=_dense_config(
                beta=beta,
            tau_points=tau_points,
            tau_dt_fs=dtau_fs,
                eta_fraction=None,
                eta_au=eta,
            include_ht=False,
        ),
    )
    factorized_data = _zero_temperature_direct_dense_data(state)
    factorized = _evaluate_spectrum(
        factorized_data,
        config=_fourier_options(
            beta=beta,
            tau_points=tau_points,
            tau_dt_fs=dtau_fs,
            eta_fraction=None,
            eta_au=eta,
            normalize=False,
            include_ht=False,
        ),
    )

    np.testing.assert_allclose(
        dense["raw_correlation_tau"],
        factorized["raw_correlation_tau"],
        rtol=1e-11,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        dense["raw_activity_complex"],
        factorized["raw_activity_complex"],
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize("n_modes", [4, 8])
@pytest.mark.parametrize("include_ht", [False, True])
def test_dense_identity_j_matches_factorized_with_few_time_points(
    n_modes,
    include_ht,
):
    omega = (700.0 + 15.0 * np.arange(n_modes)) * cm_1_to_au
    mode_indices = np.arange(n_modes)
    ddip = 0.008 * np.vstack(
        (
            np.cos(mode_indices),
            np.sin(0.7 * mode_indices),
            np.cos(0.3 * mode_indices + 0.2),
        )
    )
    state = {
        "omega_initial": omega,
        "omega_target": omega * (
            1.02 + 0.002 * np.sin(np.arange(n_modes))
        ),
        "J": np.eye(n_modes),
        "K": 0.015 * np.cos(np.arange(n_modes)),
        "energy_diff": 0.08,
        "dip": np.array([1.0, 0.2, -0.1]),
        "ddip": ddip,
        "times": np.array([10.0, 20.0]),
        "weights": np.array([0.5, 0.5]),
    }
    beta = float("inf")
    eta = 40.0
    common = dict(
        beta=beta,
        tau_points=5,
        tau_dt_fs=2.0,
        grid_mode="positive",
        eta_fraction=None,
        eta_au=eta,
        normalize=False,
        include_ht=include_ht,
    )
    dense = _evaluate_spectrum(
        {"omega_initial": omega, "states": [state]},
        config=_dense_config(**common),
    )
    factorized = _evaluate_spectrum(
        _zero_temperature_direct_dense_data(state),
        config=_fourier_options(**common),
    )

    np.testing.assert_allclose(
        dense["raw_correlation_tau"],
        factorized["raw_correlation_tau"],
        rtol=1.0e-11,
        atol=1.0e-11,
    )
    np.testing.assert_allclose(
        dense["raw_activity_complex"],
        factorized["raw_activity_complex"],
        rtol=1.0e-10,
        atol=1.0e-10,
    )


@pytest.mark.parametrize("include_ht", [False, True])
def test_dense_fourier_positive_grid_matches_direct_full_grid(include_ht):
    omega, state = _small_dense_tau_state()
    if include_ht:
        state = dict(state)
        state["ddip"] = np.array(
            [
                [0.015, -0.012],
                [0.006, 0.010],
                [-0.005, 0.004],
            ]
        )
    common = dict(
        beta=float("inf"),
        tau_points=5,
        tau_dt_fs=2.0,
        eta_fraction=None,
        eta_au=40.0,
        include_ht=include_ht,
    )
    data = {"omega_initial": omega, "states": [state]}
    positive = _evaluate_spectrum(
        data,
        config=_dense_config(grid_mode="positive", **common),
    )
    full = _evaluate_spectrum(
        data,
        config=_dense_config(grid_mode="full", **common),
    )

    assert positive["fourier_backend"] == full["fourier_backend"] == "dense"
    assert positive["vibronic_model"] == ("fcht" if include_ht else "fc")
    assert positive["evaluated_tau_grid"].size == 3
    assert full["evaluated_tau_grid"].size == 5
    np.testing.assert_allclose(
        positive["raw_correlation_tau"],
        full["raw_correlation_tau"],
        rtol=1.0e-10,
        atol=1.0e-10,
    )
    np.testing.assert_allclose(
        positive["raw_activity_complex"],
        full["raw_activity_complex"],
        rtol=1.0e-10,
        atol=1.0e-10,
    )


def test_unified_dense_fourier_accepts_coherent_multiple_states():
    omega, state = _small_dense_tau_state()
    second = dict(state)
    second["energy_diff"] = state["energy_diff"] + 0.01
    second["dip"] = np.asarray(state["dip"]) * np.array([0.8, 1.1, -0.9])
    config = _dense_config(
        beta=float("inf"),
        tau_points=3,
        tau_dt_fs=2.0,
        eta_fraction=None,
        eta_au=40.0,
        include_ht=False,
    )

    result = _evaluate_spectrum(
        {"omega_initial": omega, "states": [state, second]},
        config=config,
    )

    assert np.all(np.isfinite(result["activity_complex"]))


def test_dense_fourier_principal_eigen_worker_parity():
    omega, state = _small_dense_tau_state()
    state = dict(state)
    state["ddip"] = np.array(
        [
            [0.015, -0.012],
            [0.006, 0.010],
            [-0.005, 0.004],
        ]
    )
    base = dict(
        beta=float("inf"),
        tau_points=7,
        tau_dt_fs=2.0,
        eta_fraction=None,
        eta_au=40.0,
        include_ht=True,
        incident_frequency_shifts=np.array([0.0, 0.0014]),
    )

    serial = _evaluate_spectrum(
        {"omega_initial": omega, "states": [state]},
        config=_dense_config(cpu_workers=1, **base),
    )
    threaded = _evaluate_spectrum(
        {"omega_initial": omega, "states": [state]},
        config=_dense_config(cpu_workers=2, **base),
    )

    np.testing.assert_allclose(
        threaded["raw_correlation_tau"],
        serial["raw_correlation_tau"],
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        threaded["raw_activity_complex"],
        serial["raw_activity_complex"],
        rtol=1e-14,
        atol=1e-14,
    )


def test_dense_fourier_is_invariant_to_an_inert_spectator_mode():
    omega_initial = np.array(
        [
            0.00068337247028715,
            0.00027542947640257,
            0.00156280494866151,
            0.00192765237773637,
            0.00330700645214455,
        ]
    )
    omega_target = np.array(
        [
            0.00022877046694714,
            0.00037409161045199,
            0.00104584229427499,
            0.00064691592426037,
            0.00138702575832691,
        ]
    )
    J = np.array(
        [
            [0.8187865252217924, 0.5053527060866261, 0.1963611739715588, 0.09179395406699269, 0.16499523605063882],
            [-0.507542363048004, 0.8533969327179569, -0.02902901452387186, -0.11515073973184876, 0.00347107968972637],
            [-0.21449492261913297, -0.10305028740588199, 0.9203807815559568, -0.04105714782655382, 0.30754852298616603],
            [-0.14498188072674256, 0.04749677314806616, 0.01247358773093123, 0.9881703094028772, 0.00938935701731537],
            [-0.07043832946926588, -0.05879636455252842, -0.3366648663342363, -0.01216253932883556, 0.9370647094359122],
        ]
    )
    state = {
        "omega_initial": omega_initial,
        "omega_target": omega_target,
        "J": J,
        "K": np.array([110.86580905344691, -74.93363232651357, -30.068755926176504, -12.983009379102647, -11.243452153397195]),
        "energy_diff": -0.0018413230271306924,
        "dip": np.array([0.01639020904970021, -0.06007299166085499, -0.00786773349385319]),
        "ddip": np.zeros((3, 5)),
        "times": np.array([56.28788439, 178.34391071, 315.69458401, 472.72960853, 656.05027678, 876.26091134, 1152.04661886, 1521.28221934, 2081.84854667, 3287.436182]),
        "weights": np.full(10, 109.73731568),
    }
    spectator_frequency = 1034.17379 * cm_1_to_au
    spectator = dict(state)
    spectator["omega_initial"] = np.append(omega_initial, spectator_frequency)
    spectator["omega_target"] = np.append(omega_target, spectator_frequency)
    spectator["J"] = np.pad(J, ((0, 1), (0, 1)))
    spectator["J"][-1, -1] = 1.0
    spectator["K"] = np.append(state["K"], 0.0)
    spectator["ddip"] = np.zeros((3, 6))
    spectator["energy_diff"] = state["energy_diff"] - 0.5 * spectator_frequency

    config = _dense_config(
        beta=float("inf"),
        tau_points=3,
        tau_dt_fs=2.77970079322465,
        eta_fraction=None,
        eta_au=0.1,
        include_ht=False,
        grid_mode="full",
    )
    base = _evaluate_spectrum(
        {"omega_initial": omega_initial, "states": [state]},
        config=config,
    )
    extended = _evaluate_spectrum(
        {"omega_initial": spectator["omega_initial"], "states": [spectator]},
        config=config,
    )

    np.testing.assert_allclose(
        extended["raw_correlation_tau"],
        base["raw_correlation_tau"],
        rtol=1e-11,
        atol=1e-9,
    )


def test_dense_fourier_zero_temperature_bins_match_direct_dense_sticks():
    tau_points = 128
    dtau_fs = 2.0
    dtau_au = dtau_fs * _FS_TO_AU
    domega = 2.0 * np.pi / (tau_points * dtau_au)
    bins = np.array([5, 9])
    omega = bins * domega
    angle = 0.23
    J = np.array(
        [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
    )
    state = {
        "omega_initial": omega,
        "omega_target": omega * np.array([1.07, 0.94]),
        "J": J,
        "K": np.array([0.035, -0.025]),
        "energy_diff": 0.085,
        "dip": np.array([1.0, 0.25, -0.15]),
        "ddip": np.array(
            [
                [0.015, -0.012],
                [0.006, 0.010],
                [-0.005, 0.004],
            ]
        ),
        "times": np.array([8.0, 18.0, 31.0]),
        "weights": np.array([0.35, 0.40, 0.25]),
    }
    direct_data = _zero_temperature_direct_dense_data(state)
    assignments = np.arange(omega.shape[0])[:, np.newaxis]
    direct_evaluator = DenseMomentEvaluator(direct_data)
    direct_fc_alpha = direct_evaluator.evaluate_assignments(
        (),
        (1,),
        assignments,
        do_HT=False,
        integrate_time=True,
    )
    direct_fcht_alpha = direct_evaluator.evaluate_assignments(
        (),
        (1,),
        assignments,
        do_HT=True,
        integrate_time=True,
    )
    direct_fc = np.array(
        [_activity_from_alpha(direct_fc_alpha[:, :, mode]) for mode in range(omega.shape[0])]
    )
    direct_fcht = np.array(
        [_activity_from_alpha(direct_fcht_alpha[:, :, mode]) for mode in range(omega.shape[0])]
    )

    config_kwargs = dict(
        temperature=0.0,
        beta=float("inf"),
        tau_points=tau_points,
        tau_dt_fs=dtau_fs,
        eta_fraction=None,
        eta_au=0.12 / float(np.max(omega)),
    )
    fft_fc = _evaluate_spectrum(
        {"omega_initial": omega, "states": [state]},
        config=_dense_config(include_ht=False, **config_kwargs),
    )
    fft_fcht = _evaluate_spectrum(
        {"omega_initial": omega, "states": [state]},
        config=_dense_config(include_ht=True, **config_kwargs),
    )
    period = tau_points * dtau_au

    for direct, fft in ((direct_fc, fft_fc), (direct_fcht, fft_fcht)):
        from_fft = np.empty_like(direct, dtype=complex)
        for mode, frequency in enumerate(omega):
            bin_index = int(np.argmin(np.abs(fft["angular_frequencies_au"] - frequency)))
            from_fft[mode] = fft["activity_complex"][bin_index] / period
        np.testing.assert_allclose(from_fft, direct, rtol=1e-11, atol=1e-11)


def test_fourier_activity_is_spectral_density_per_wavenumber():
    tau_points = 128
    dtau_fs = 2.0
    plan = build_tau_grid_plan(tau_points, dtau_fs, "full")
    dtau_au = dtau_fs * _FS_TO_AU
    period = tau_points * dtau_au
    omega = 7 * 2.0 * np.pi / period
    stick_activity = 3.25
    correlation = stick_activity * np.exp(-1j * omega * plan.full_grid)
    config = _fourier_options(
        beta=float("inf"),
        tau_points=tau_points,
        tau_dt_fs=dtau_fs,
        eta_fraction=None,
        eta_au=0.0,
        grid_mode="full",
        window_kind="lorentzian",
        window_width_cm=10.0,
    )

    result = finalize_tau_fft(
        TauCorrelationBundle(
            raw_correlation=correlation,
            partition_function=1.0,
        ),
        plan,
        eta=0.0,
        normalize=True,
        model="factorized",
        window_kind="lorentzian",
        window_width_cm=10.0,
    )
    spacing_cm = result["shift_frequencies_cm"][1] - result["shift_frequencies_cm"][0]

    np.testing.assert_allclose(
        np.sum(result["activity"]) * spacing_cm,
        stick_activity,
        rtol=1e-13,
        atol=1e-13,
    )
    bin_index = int(np.argmin(np.abs(result["angular_frequencies_au"] - omega)))
    np.testing.assert_allclose(
        result["activity_bin_weight_complex"][bin_index],
        result["activity_complex"][bin_index] / period,
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        result["activity_density_complex"],
        result["activity"],
        rtol=1e-13,
        atol=1e-13,
    )
    assert result["activity_units"] == "activity per cm^-1"
    assert result["tau_period_au"] == pytest.approx(period)


def test_dense_fourier_zero_temperature_density_integrates_to_direct_transitions():
    tau_points = 128
    dtau_fs = 2.0
    dtau_au = dtau_fs * _FS_TO_AU
    period = tau_points * dtau_au
    omega = np.array([7 * 2.0 * np.pi / period])
    state = {
        "omega_initial": omega,
        "omega_target": omega.copy(),
        "J": np.eye(1),
        "K": np.zeros(1),
        "energy_diff": 0.085,
        "dip": np.array([1.0, 0.25, -0.15]),
        "ddip": np.array([[0.015], [0.006], [-0.005]]),
        "times": np.array([8.0, 18.0, 31.0]),
        "weights": np.array([0.35, 0.40, 0.25]),
    }
    direct_data = _zero_temperature_direct_dense_data(state)
    direct_evaluator = DenseMomentEvaluator(direct_data)
    direct_transitions = (
        ((), np.empty((1, 0), dtype=int)),
        ((1,), np.array([[0]])),
        ((2,), np.array([[0]])),
    )
    direct_activity = sum(
        _activity_from_alpha(
            direct_evaluator.evaluate_assignments(
                (),
                final_state,
                assignments,
                do_HT=True,
                integrate_time=True,
            )[:, :, 0]
        )
        for final_state, assignments in direct_transitions
    )
    fft = _evaluate_spectrum(
        {"omega_initial": omega, "states": [state]},
        config=_dense_config(
            beta=float("inf"),
            tau_points=tau_points,
            tau_dt_fs=dtau_fs,
            eta_fraction=None,
            # Dense evaluation needs a positive contour offset.  Keep it tiny
            # here so de-regularization does not measurably tilt the window.
            eta_au=1e-4,
            include_ht=True,
            grid_mode="full",
            window_kind="lorentzian",
            window_width_cm=10.0,
        ),
    )
    spacing_cm = fft["shift_frequencies_cm"][1] - fft["shift_frequencies_cm"][0]

    np.testing.assert_allclose(
        np.sum(fft["activity"]) * spacing_cm,
        direct_activity,
        rtol=1e-9,
        atol=1e-10,
    )


def test_dense_tau_rroa_complex_fcht_channels_integrate_to_direct_transitions():
    tau_points = 64
    dtau_fs = 2.0
    period = tau_points * dtau_fs * _FS_TO_AU
    omega = np.array([5 * 2.0 * np.pi / period])
    state = {
        "omega_initial": omega,
        "omega_target": omega.copy(),
        "J": np.eye(1),
        "K": np.zeros(1),
        "energy_diff": 0.085,
        "dip": np.array([1.0 + 0.2j, 0.25 - 0.1j, -0.15 + 0.05j]),
        "ddip": np.array([[0.015 + 0.008j], [0.006 - 0.004j], [-0.005 + 0.003j]]),
        "mdip": np.array([0.12j, -0.04 + 0.07j, 0.03 - 0.02j]),
        "dmdip": np.array([[0.004 - 0.006j], [-0.003 + 0.002j], [0.005j]]),
        "quad": np.array([
            0.08 + 0.03j, -0.05j, 0.04 - 0.02j,
            0.01 + 0.06j, -0.03 + 0.01j, 0.02 - 0.04j,
        ]),
        "dquad": np.array([
            [0.003 + 0.002j], [-0.004j], [0.002 - 0.001j],
            [0.001 + 0.003j], [-0.002 + 0.001j], [0.004 - 0.002j],
        ]),
        "times": np.array([8.0, 18.0, 31.0]),
        "weights": np.array([0.35, 0.40, 0.25]),
    }
    direct_data = _zero_temperature_direct_dense_data(state)
    direct_channels = {name: 0.0j for name in RROA_CHANNELS}
    transitions = (
        ((), np.empty((1, 0), dtype=int)),
        ((1,), np.array([[0]])),
        ((2,), np.array([[0]])),
    )
    for final_state, assignments in transitions:
        alpha = _direct_property_pair(
            direct_data, final_state, assignments,
            state["dip"], state["ddip"], state["dip"].conj(), state["ddip"].conj(),
        )
        G = _direct_property_pair(
            direct_data, final_state, assignments,
            state["dip"], state["ddip"], state["mdip"].conj(), state["dmdip"].conj(),
        )
        G_cal = _direct_property_pair(
            direct_data, final_state, assignments,
            state["mdip"], state["dmdip"], state["dip"].conj(), state["ddip"].conj(),
        )
        A = _direct_property_pair(
            direct_data, final_state, assignments,
            state["dip"], state["ddip"], state["quad"].conj(), state["dquad"].conj(),
        )
        A_cal = _direct_property_pair(
            direct_data, final_state, assignments,
            state["quad"], state["dquad"], state["dip"].conj(), state["ddip"].conj(),
        )
        channels = invariant_channels_from_property_moments({
            "alpha": np.einsum("rs,lk->rslk", alpha, alpha.conj()),
            "G": np.einsum("rs,lk->rslk", alpha, G.conj()),
            "G_cal": np.einsum("rs,lk->rslk", alpha, G_cal.conj()),
            "A": np.einsum("rs,lq->rslq", alpha, A.conj()),
            "A_cal": np.einsum("rs,ql->rsql", alpha, A_cal.conj()),
        })
        for name in RROA_CHANNELS:
            direct_channels[name] += channels[name]

    fft = _evaluate_spectrum(
        {"omega_initial": omega, "states": [state]},
        config=_dense_config(
            beta=float("inf"),
            tau_points=tau_points,
            tau_dt_fs=dtau_fs,
            eta_fraction=None,
            eta_au=1e-4,
            include_ht=True,
            optical_activity=True,
            grid_mode="full",
            window_kind="lorentzian",
            window_width_cm=10.0,
        ),
    )
    spacing_cm = fft["shift_frequencies_cm"][1] - fft["shift_frequencies_cm"][0]
    for name in RROA_CHANNELS:
        integrated = np.sum(fft[f"activity_{name}_density_complex"]) * spacing_cm
        np.testing.assert_allclose(
            integrated,
            direct_channels[name],
            rtol=2e-9,
            atol=2e-10,
            err_msg=name,
        )
