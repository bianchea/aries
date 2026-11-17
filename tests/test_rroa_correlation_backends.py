import numpy as np
import pytest

from aries.constants import cm_1_to_au
from aries.intensities import IntensityGetter
from aries.rroa_correlation import (
    RROA_CHANNELS,
    endpoint_property_sets,
    invariant_channels_from_property_moments,
    roa_activity_from_channels,
)
from aries.temperature.cauchy import evaluate_active_bands
from aries.temperature.fourier import (
    build_tau_grid_plan,
    dense_correlation,
    factorized_correlation,
    finalize_tau_fft,
)
from aries.temperature.independent_mode import IndependentModeKernel


def _spectrum(data, *, model, beta, tau_points, tau_dt_fs, eta, include_ht):
    plan = build_tau_grid_plan(tau_points, tau_dt_fs, "full")
    common = {
        "tau_grid": plan.evaluated_grid,
        "eta": eta,
        "include_ht": include_ht,
        "optical_activity": True,
    }
    if model == "dense":
        common["beta"] = beta
        bundle = dense_correlation(data, **common)
    else:
        bundle = factorized_correlation(data, **common)
    return finalize_tau_fft(
        bundle,
        plan,
        eta=eta,
        model=model,
        include_ht=include_ht,
        normalize=True,
    )


def _properties(n_modes, seed=4, zero_derivatives=False):
    rng = np.random.default_rng(seed)
    scale = 0.0 if zero_derivatives else 0.02
    return {
        "dip": rng.normal(size=3) + 1j * rng.normal(size=3),
        "ddip": scale
        * (rng.normal(size=(3, n_modes)) + 1j * rng.normal(size=(3, n_modes))),
        "mdip": 0.1 * (rng.normal(size=3) + 1j * rng.normal(size=3)),
        "dmdip": scale
        * (rng.normal(size=(3, n_modes)) + 1j * rng.normal(size=(3, n_modes))),
        "quad": 0.1 * (rng.normal(size=6) + 1j * rng.normal(size=6)),
        "dquad": scale
        * (rng.normal(size=(6, n_modes)) + 1j * rng.normal(size=(6, n_modes))),
    }


def _factorized_data(zero_derivatives=False):
    n_modes, n_time = 1, 2
    return {
        "times": np.array([2.0, 5.0]),
        "prefactor": np.array([0.3 + 0.1j, 0.2 - 0.08j]),
        "omega_initial": np.array([900.0]) * cm_1_to_au,
        "eta": np.zeros((n_modes, n_time), complex),
        "K": np.zeros(n_modes),
        "identity": np.ones(n_modes),
        "sqrt_omega_s0": np.ones(n_modes),
        "exp_omega": np.ones((n_modes, n_time), complex),
        "C_inv_diag": np.full((n_modes, n_time), 0.10),
        "D_inv_diag": np.full((n_modes, n_time), 0.12),
        "boltzmann_weights": np.zeros(n_modes),
        **_properties(n_modes, zero_derivatives=zero_derivatives),
    }


def _dense_state(seed=4, zero_derivatives=False):
    omega = np.array([900.0]) * cm_1_to_au
    return {
        "omega_initial": omega,
        "omega_target": 1.02 * omega,
        "J": np.eye(1),
        "K": np.array([0.02]),
        "energy_diff": 0.08,
        "times": np.array([10.0]),
        "weights": np.array([1.0]),
        **_properties(1, seed=seed, zero_derivatives=zero_derivatives),
    }


def test_rroa_endpoint_sets_match_direct_complex_property_pairs():
    props = _properties(1, seed=80)
    endpoints = endpoint_property_sets(props, 1, include_ht=True)
    expected = {
        "alpha": ("dip", "dip", "dip", "dip"),
        "G": ("dip", "dip", "dip", "mdip"),
        "G_cal": ("dip", "dip", "mdip", "dip"),
        "A": ("dip", "dip", "dip", "quad"),
        "A_cal": ("dip", "dip", "quad", "dip"),
    }
    for name, keys in expected.items():
        for endpoint, key in enumerate(keys):
            value, derivative = endpoints[name][endpoint]
            conjugated = endpoint in (1, 3)
            target_value = props[key].conj() if conjugated else props[key]
            target_derivative = (
                props[f"d{key}"].conj() if conjugated else props[f"d{key}"]
            )
            np.testing.assert_array_equal(value, target_value)
            np.testing.assert_array_equal(derivative, target_derivative)


def test_rroa_channel_projection_matches_intensity_getter_exactly():
    props = _properties(1, seed=81)
    electric, magnetic, quadrupole = props["dip"], props["mdip"], props["quad"]
    alpha = np.outer(electric, electric)
    G = np.outer(electric, magnetic)
    G_cal = np.outer(magnetic, electric)
    A = np.outer(electric, quadrupole)
    A_cal = np.outer(quadrupole, electric)
    moments = {
        "alpha": np.einsum("rs,lk->rslk", alpha, alpha.conj()),
        "G": np.einsum("rs,lk->rslk", alpha, G.conj()),
        "G_cal": np.einsum("rs,lk->rslk", alpha, G_cal.conj()),
        "A": np.einsum("rs,lk->rslk", alpha, A.conj()),
        "A_cal": np.einsum("rs,ql->rsql", alpha, A_cal.conj()),
    }
    channels = invariant_channels_from_property_moments(moments)
    actual = roa_activity_from_channels(
        channels, np.array([900.0]), 18797.0, "SCP(180)"
    )[0]
    invariants = IntensityGetter._build_invariants(
        alpha, G, G_cal, A, A_cal, E_inc=18797.0, E_scat=17897.0
    )
    expected = IntensityGetter._raman_intensities(
        invariants, setup="SCP(180)", do_ROA=True, get_activity=False
    ) / 4.0
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)


@pytest.mark.parametrize("transition_delta", [1, 2])
def test_cauchy_rroa_fc_and_zero_derivative_fcht_agree(transition_delta):
    data = _factorized_data(zero_derivatives=True)
    kernel = IndependentModeKernel(2)
    fc = evaluate_active_bands(
        kernel,
        data,
        coefficient_points=8,
        include_ht=False,
        optical_activity=True,
        transition_delta=transition_delta,
    )
    fcht = evaluate_active_bands(
        kernel,
        data,
        coefficient_points=8,
        include_ht=True,
        optical_activity=True,
        transition_delta=transition_delta,
    )
    for key in RROA_CHANNELS:
        np.testing.assert_allclose(fc["rroa_channels"][key], fcht["rroa_channels"][key])


@pytest.mark.parametrize("transition_delta", [1, 2])
def test_cauchy_rroa_nonzero_fcht_changes_channels(transition_delta):
    data = _factorized_data(zero_derivatives=False)
    kernel = IndependentModeKernel(2)
    fc = evaluate_active_bands(
        kernel,
        data,
        coefficient_points=8,
        include_ht=False,
        optical_activity=True,
        transition_delta=transition_delta,
    )
    fcht = evaluate_active_bands(
        kernel,
        data,
        coefficient_points=8,
        include_ht=True,
        optical_activity=True,
        transition_delta=transition_delta,
    )

    differences = []
    for key in RROA_CHANNELS:
        channel = fcht["rroa_channels"][key]
        assert np.all(np.isfinite(channel))
        differences.append(
            np.max(np.abs(channel - fc["rroa_channels"][key]))
        )
    assert max(differences) > 1.0e-10


@pytest.mark.parametrize("transition_delta", [1, 2])
def test_cauchy_rroa_nonzero_fcht_incident_scan_matches_separate_runs(transition_delta):
    data = _factorized_data(zero_derivatives=False)
    shifts = np.array([0.0, 0.0017, -0.0009])
    phase_corrections = np.exp(
        1j * shifts[:, np.newaxis] * data["times"][np.newaxis, :]
    )
    kernel = IndependentModeKernel(
        2,
        time_pair_batch_size=1,
    )
    scan = evaluate_active_bands(
        kernel,
        data,
        coefficient_points=8,
        incident_branch_phases=phase_corrections,
        normalize=False,
        include_ht=True,
        optical_activity=True,
        transition_delta=transition_delta,
        cpu_workers=2,
    )

    assert scan["incident_frequency_scan_optimized"] is True
    assert scan["parallel_axis"] == "time-pair-chunk"
    for index, shift in enumerate(shifts):
        shifted = dict(data)
        shifted["prefactor"] = np.asarray(data["prefactor"]) * np.exp(
            1j * shift * data["times"]
        )
        separate = evaluate_active_bands(
            kernel,
            shifted,
            coefficient_points=8,
            normalize=False,
            include_ht=True,
            optical_activity=True,
            transition_delta=transition_delta,
            cpu_workers=2,
        )
        for name in RROA_CHANNELS:
            np.testing.assert_allclose(
                scan["rroa_channels"][name][index],
                separate["rroa_channels"][name],
                rtol=3e-11,
                atol=3e-11,
                err_msg=name,
            )


@pytest.mark.parametrize("include_ht", [False, True])
def test_cauchy_rroa_temperature_finalization_converts_each_scan_point(include_ht):
    from types import SimpleNamespace

    from aries.temperature.runner import (
        _add_temperature_intensities,
        _apply_rroa_temperature_channels,
    )

    data = _factorized_data(zero_derivatives=False)
    incident_cm = np.array([22000.0, 27000.0])
    incident_au = incident_cm * cm_1_to_au
    shifts_au = incident_au - incident_au[0]
    phases = np.exp(1j * shifts_au[:, None] * data["times"][None, :])
    result = evaluate_active_bands(
        IndependentModeKernel(2),
        data,
        coefficient_points=8,
        incident_branch_phases=phases,
        include_ht=include_ht,
        optical_activity=True,
        transition_delta=1,
        normalize=True,
    )
    rr = SimpleNamespace(
        do_optical_rotation=True,
        _incident_frequency_au=incident_au[0],
    )
    frequencies = np.array([900.0])
    _apply_rroa_temperature_channels(rr, result, frequencies, incident_au)
    activity = result["activity"].copy()
    raw_activity = result["raw_activity"].copy()
    _add_temperature_intensities(rr, result, frequencies, incident_au)

    factors = np.array(
        [
            IntensityGetter.raman_activity_to_intensity(
                1.0, frequencies[0], incident_frequency=laser
            )
            for laser in incident_cm
        ]
    )[:, None]
    np.testing.assert_allclose(result["intensity"], activity * factors)
    np.testing.assert_allclose(result["raw_intensity"], raw_activity * factors)
    np.testing.assert_array_equal(result["activity"], activity)
    np.testing.assert_array_equal(result["raw_activity"], raw_activity)
    assert result["intensity_units"] == "cm^3 mol^-1 sr^-1"


@pytest.mark.parametrize("model", ["factorized", "dense"])
@pytest.mark.parametrize("include_ht", [False, True])
def test_fourier_rroa_temperature_finalization_converts_density(
    model, include_ht
):
    from types import SimpleNamespace

    from aries.temperature.runner import (
        _add_temperature_intensities,
        _apply_rroa_temperature_channels,
    )

    points = 16
    eta = 0.01
    beta = 80.0
    plan = build_tau_grid_plan(points, 2.0, "full")
    data = _factorized_data() if model == "factorized" else _dense_state()
    incident_cm = np.array([22000.0, 27000.0])
    incident_au = incident_cm * cm_1_to_au
    incident_shifts = incident_au - incident_au[0]
    correlation_options = {
        "tau_grid": plan.evaluated_grid,
        "eta": eta,
        "include_ht": include_ht,
        "optical_activity": True,
        "incident_frequency_shifts": incident_shifts,
    }
    if model == "dense":
        bundle = dense_correlation(data, beta=beta, **correlation_options)
    else:
        bundle = factorized_correlation(data, **correlation_options)
    result = finalize_tau_fft(
        bundle,
        plan,
        eta=eta,
        model=model,
        include_ht=include_ht,
        normalize=True,
    )
    rr = SimpleNamespace(
        do_optical_rotation=True,
        _incident_frequency_au=incident_au[0],
    )
    _apply_rroa_temperature_channels(
        rr, result, result["shift_frequencies_cm"], incident_au
    )
    activity = result["activity"].copy()
    raw_activity = result["raw_activity"].copy()
    _add_temperature_intensities(
        rr,
        result,
        result["shift_frequencies_cm"],
        incident_au,
        spectral_density=True,
    )

    factors = np.array(
        [
            [
                IntensityGetter.raman_activity_to_intensity(
                    1.0, shift, incident_frequency=laser
                )
                for shift in result["shift_frequencies_cm"]
            ]
            for laser in incident_cm
        ]
    )
    assert activity.shape == (incident_cm.size, points)
    np.testing.assert_allclose(result["intensity"], activity * factors)
    np.testing.assert_allclose(result["raw_intensity"], raw_activity * factors)
    assert result["intensity_units"] == "cm^3 mol^-1 sr^-1 per cm^-1"


def test_factorized_tau_rroa_exposes_all_channels_and_zero_derivative_fast_path():
    data = _factorized_data(zero_derivatives=True)
    fc = _spectrum(
        data,
        model="factorized",
        beta=float("inf"),
        tau_points=4,
        tau_dt_fs=1.0,
        eta=0.0,
        include_ht=False,
    )
    fcht = _spectrum(
        data,
        model="factorized",
        beta=float("inf"),
        tau_points=4,
        tau_dt_fs=1.0,
        eta=0.0,
        include_ht=True,
    )
    for key in RROA_CHANNELS:
        np.testing.assert_allclose(
            fc[f"activity_{key}_complex"], fcht[f"activity_{key}_complex"]
        )


def test_factorized_tau_rroa_nonzero_fcht_changes_channels():
    data = _factorized_data(zero_derivatives=False)
    fc = _spectrum(
        data,
        model="factorized",
        beta=float("inf"),
        tau_points=4,
        tau_dt_fs=1.0,
        eta=0.0,
        include_ht=False,
    )
    fcht = _spectrum(
        data,
        model="factorized",
        beta=float("inf"),
        tau_points=4,
        tau_dt_fs=1.0,
        eta=0.0,
        include_ht=True,
    )

    differences = []
    for key in RROA_CHANNELS:
        spectrum = fcht[f"activity_{key}_complex"]
        assert np.all(np.isfinite(spectrum))
        differences.append(
            np.max(np.abs(spectrum - fc[f"activity_{key}_complex"]))
        )
    assert max(differences) > 1.0e-10


def test_factorized_fc_rroa_incident_scan_preserves_frequency_and_tau_axes():
    data = _factorized_data(zero_derivatives=False)
    tau_grid = np.linspace(-2.0, 2.0, 5)
    shifts = np.array([0.0, 0.0017, -0.0009])
    scan = factorized_correlation(
        data,
        tau_grid=tau_grid,
        eta=0.0,
        include_ht=False,
        optical_activity=True,
        incident_frequency_shifts=shifts,
    )

    assert scan.raw_correlation.shape == (shifts.size, tau_grid.size)
    for index, shift in enumerate(shifts):
        shifted = dict(data)
        shifted["prefactor"] = np.asarray(data["prefactor"]) * np.exp(
            1j * shift * data["times"]
        )
        separate = factorized_correlation(
            shifted,
            tau_grid=tau_grid,
            eta=0.0,
            include_ht=False,
            optical_activity=True,
        )
        np.testing.assert_allclose(
            scan.raw_correlation[index],
            separate.raw_correlation,
            rtol=3e-11,
            atol=3e-11,
        )
        for key in RROA_CHANNELS:
            np.testing.assert_allclose(
                scan.components[key][index],
                separate.components[key],
                rtol=3e-11,
                atol=3e-11,
                err_msg=key,
            )


def test_factorized_fcht_rroa_incident_scan_matches_separate_runs():
    data = _factorized_data(zero_derivatives=False)
    data["times"] = np.array([4.0, 19.0])
    tau_grid = np.linspace(-2.0, 2.0, 5)
    shifts = np.array([0.0, 0.0017, -0.0009])
    scan = factorized_correlation(
        data,
        tau_grid=tau_grid,
        eta=0.0,
        include_ht=True,
        optical_activity=True,
        incident_frequency_shifts=shifts,
    )

    assert scan.raw_correlation.shape == (shifts.size, tau_grid.size)
    for index, shift in enumerate(shifts):
        shifted = dict(data)
        shifted["prefactor"] = np.asarray(data["prefactor"]) * np.exp(
            1j * shift * data["times"]
        )
        separate = factorized_correlation(
            shifted,
            tau_grid=tau_grid,
            eta=0.0,
            include_ht=True,
            optical_activity=True,
        )
        np.testing.assert_allclose(
            scan.raw_correlation[index],
            separate.raw_correlation,
            rtol=3e-11,
            atol=3e-11,
        )
        for key in RROA_CHANNELS:
            np.testing.assert_allclose(
                scan.components[key][index],
                separate.components[key],
                rtol=3e-11,
                atol=3e-11,
                err_msg=key,
            )

    assert any(
        np.max(
            np.abs(scan.components[key][index] - scan.components[key][0])
        )
        > 1.0e-10
        for key in RROA_CHANNELS
        for index in (1, 2)
    )


@pytest.mark.parametrize("include_ht", [False, True])
def test_factorized_rroa_parallel_tau_chunks_match_serial_scan(include_ht):
    data = _factorized_data(zero_derivatives=False)
    tau_grid = np.linspace(-3.0, 3.0, 8)
    shifts = np.array([0.0, 0.0017, -0.0009])
    options = {
        "tau_grid": tau_grid,
        "eta": 0.0,
        "include_ht": include_ht,
        "optical_activity": True,
        "incident_frequency_shifts": shifts,
    }

    serial = factorized_correlation(data, cpu_workers=1, **options)
    parallel = factorized_correlation(data, cpu_workers=2, **options)

    assert parallel.raw_correlation.shape == (shifts.size, tau_grid.size)
    np.testing.assert_allclose(
        parallel.raw_correlation,
        serial.raw_correlation,
        rtol=3e-11,
        atol=3e-11,
    )
    assert parallel.components.keys() == serial.components.keys()
    for key in RROA_CHANNELS:
        np.testing.assert_allclose(
            parallel.components[key],
            serial.components[key],
            rtol=3e-11,
            atol=3e-11,
            err_msg=key,
        )

@pytest.mark.parametrize(
    ("derivative_key", "channels"),
    [
        ("ddip", ("alpha2", "b_s_alph", "b_a_alph")),
        ("dmdip", ("alp_romG", "alp_calG")),
        ("dquad", ("b_s_romA", "b_s_calA")),
    ],
)
def test_factorized_tau_rroa_activates_each_ht_property(derivative_key, channels):
    data = _factorized_data(zero_derivatives=True)
    data["K"] = np.array([0.15])
    data[derivative_key] = np.full_like(
        data[derivative_key],
        0.02 + 0.01j,
    )
    fc = _spectrum(
        data,
        model="factorized",
        beta=float("inf"),
        tau_points=5,
        tau_dt_fs=1.0,
        eta=0.0,
        include_ht=False,
    )
    fcht = _spectrum(
        data,
        model="factorized",
        beta=float("inf"),
        tau_points=5,
        tau_dt_fs=1.0,
        eta=0.0,
        include_ht=True,
    )

    differences = [
        np.max(np.abs(fcht[f"activity_{key}_complex"] - fc[f"activity_{key}_complex"]))
        for key in channels
    ]
    assert max(differences) > 1.0e-10


def test_dense_tau_rroa_supports_fcht_and_multistate_pairs():
    states = [_dense_state(91), _dense_state(92)]
    omega = states[0]["omega_initial"]
    result = _spectrum(
        {"omega_initial": omega, "states": states},
        model="dense",
        beta=float("inf"),
        tau_points=3,
        tau_dt_fs=1.0,
        eta=1.0,
        include_ht=True,
    )
    assert all(
        np.all(np.isfinite(result[f"activity_{name}_complex"]))
        for name in RROA_CHANNELS
    )
