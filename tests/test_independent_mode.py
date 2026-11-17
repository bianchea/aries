from itertools import product

import numpy as np
import pytest

from aries.constants import cm_1_to_au
from aries.direct_moment_generator import DenseMomentEvaluator
from aries.intensities import IntensityGetter
from aries.temperature.cauchy import (
    _tensorized_ht_prefix_suffix_moments,
    evaluate_active_bands,
)
from aries.temperature.fourier import (
    build_tau_grid_plan,
    factorized_correlation,
    fft_tau_correlation,
    finalize_tau_fft,
)
from aries.temperature.fourier.factorized import (
    _tensorized_tau_ht_moment,
)
from aries.raman_invariants import raman_invariant_totals_from_fourth_moment
from aries.temperature.independent_mode import (
    IndependentModeKernel,
    _data_with_dipole_derivative,
    combine_endpoint_states,
    combine_endpoint_subset_states,
    diagonal_time_data,
    ht_blocks_at_points,
    resolved_tensorized_ht_batch_size,
)


def _sample_data(n_time=5, n_modes=2, seed=77):
    rng = np.random.default_rng(seed)
    return {
        "prefactor": rng.normal(size=n_time) + 1j * rng.normal(size=n_time),
        "omega_initial": (900.0 + 150.0 * np.arange(n_modes)) * cm_1_to_au,
        "eta": 0.04 * (rng.normal(size=(n_modes, n_time)) + 1j * rng.normal(size=(n_modes, n_time))),
        "K": 0.05 * rng.normal(size=n_modes),
        "identity": np.ones(n_modes),
        "sqrt_omega_s0": 0.9 + 0.2 * rng.random(size=n_modes),
        "exp_omega": np.exp(0.02j * rng.normal(size=(n_modes, n_time))),
        "C_inv_diag": 0.05 + 0.01 * rng.normal(size=(n_modes, n_time)),
        "D_inv_diag": 0.06 + 0.01 * rng.normal(size=(n_modes, n_time)),
        "delta": np.eye(n_modes),
        "dip": rng.normal(size=3) + 1j * rng.normal(size=3),
        "ddip": 0.1 * (rng.normal(size=(3, n_modes)) + 1j * rng.normal(size=(3, n_modes))),
        "boltzmann_weights": np.array([0.01, 0.02])[:n_modes],
    }


def _factorized_spectrum(
    data,
    *,
    tau_points,
    tau_dt_fs,
    eta,
    grid_mode="positive",
    normalize=True,
    include_ht=False,
    incident_frequency_shifts=None,
):
    plan = build_tau_grid_plan(tau_points, tau_dt_fs, grid_mode)
    correlation = factorized_correlation(
        data,
        tau_grid=plan.evaluated_grid,
        eta=eta,
        include_ht=include_ht,
        incident_frequency_shifts=incident_frequency_shifts,
    )
    return finalize_tau_fft(
        correlation,
        plan,
        eta=eta,
        normalize=normalize,
        model="factorized",
        include_ht=include_ht,
    )




def _raw_scp180_activity(alpha_time):
    alpha = alpha_time.sum(axis=2)
    sym = 0.5 * (alpha + alpha.T)
    asym = 0.5 * (alpha - alpha.T)
    invariants = {key: 0.0 for key in IntensityGetter.INV_KEYS}
    invariants.update(IntensityGetter._build_alpha_invariants(sym, asym))
    return IntensityGetter._raman_intensities(
        invariants,
        setup="SCP(180)",
        do_ROA=False,
        get_activity=True,
    )


def _zero_temperature_identity_data(n_time=5, n_modes=2, seed=902):
    rng = np.random.default_rng(seed)
    d_diag = 0.12 + 0.02 * rng.random((n_modes, n_time))
    c_diag = 0.09 + 0.02 * rng.random((n_modes, n_time))
    d_inv = np.zeros((n_modes, n_modes, n_time), dtype=complex)
    c_inv = np.zeros_like(d_inv)
    idx = np.arange(n_modes)
    d_inv[idx, idx, :] = d_diag
    c_inv[idx, idx, :] = c_diag
    return {
        "J": np.eye(n_modes),
        "prefactor": 0.2 * (rng.normal(size=n_time) + 1j * rng.normal(size=n_time)),
        "omega_initial": (850.0 + 120.0 * np.arange(n_modes)) * cm_1_to_au,
        "eta": 0.04 * (
            rng.normal(size=(n_modes, n_time))
            + 1j * rng.normal(size=(n_modes, n_time))
        ),
        "K": 0.05 * rng.normal(size=n_modes),
        "identity": np.ones(n_modes),
        "sqrt_omega_s0": 0.9 + 0.2 * rng.random(size=n_modes),
        "exp_omega": np.exp(0.02j * rng.normal(size=(n_modes, n_time))),
        "C_inv": c_inv,
        "D_inv": d_inv,
        "C_inv_diag": c_diag,
        "D_inv_diag": d_diag,
        "delta": np.eye(n_modes),
        "dip": rng.normal(size=3) + 1j * rng.normal(size=3),
        "ddip": 0.03 * (
            rng.normal(size=(3, n_modes)) + 1j * rng.normal(size=(3, n_modes))
        ),
        "boltzmann_weights": np.zeros(n_modes),
    }




def test_generic_ht_zero_derivatives_match_fc_path():
    data = _sample_data()
    data["ddip"] = np.zeros_like(data["ddip"])
    kernel = IndependentModeKernel(time=len(data["prefactor"]))

    fc = evaluate_active_bands(
        kernel,
        data,
        coefficient_points=8,
        coefficient_radius=0.25,
        normalize=False,
        include_ht=False,
    )
    ht = evaluate_active_bands(
        kernel,
        data,
        coefficient_points=8,
        coefficient_radius=0.25,
        normalize=False,
        include_ht=True,
    )

    np.testing.assert_allclose(
        ht["raw_activity"],
        fc["raw_activity"],
        rtol=1e-10,
        atol=1e-10,
    )
    assert ht["temperature_method"] == "cauchy"


def test_cauchy_and_fourier_use_shared_point_evaluator(monkeypatch):
    data = _sample_data(n_time=2, n_modes=2)
    seen_shapes = []
    original = IndependentModeKernel.evaluate_moments_at_points

    def record_points(self, prepared, requests, points, **kwargs):
        seen_shapes.append(np.asarray(points).shape)
        return original(self, prepared, requests, points, **kwargs)

    monkeypatch.setattr(
        IndependentModeKernel,
        "evaluate_moments_at_points",
        record_points,
    )
    evaluate_active_bands(
        IndependentModeKernel(time=2),
        data,
        coefficient_points=8,
        coefficient_radius=0.25,
        normalize=False,
    )
    factorized_correlation(
        data,
        tau_grid=np.array([-1.0, 0.0, 1.0]),
        eta=0.0,
    )

    assert (8, 2) in seen_shapes
    assert (3, 2) in seen_shapes


def test_generic_ht_nonzero_derivatives_match_dense_direct_zero_temperature():
    data = _zero_temperature_identity_data()
    kernel = IndependentModeKernel(time=len(data["prefactor"]))

    generic = evaluate_active_bands(
        kernel,
        data,
        coefficient_points=64,
        coefficient_radius=0.5,
        normalize=False,
        include_ht=True,
    )
    dense = DenseMomentEvaluator(data)
    direct = np.asarray(
        [
            _raw_scp180_activity(
                dense.evaluate_property((), (1,), (mode,), do_HT=True)
            )
            for mode in range(len(data["boltzmann_weights"]))
        ]
    )

    np.testing.assert_allclose(
        generic["raw_activity"],
        direct,
        rtol=2e-11,
        atol=2e-11,
    )


@pytest.mark.parametrize("include_ht", [False, True])
def test_generic_overtone_matches_dense_direct_zero_temperature(include_ht):
    data = _zero_temperature_identity_data()
    kernel = IndependentModeKernel(time=len(data["prefactor"]))

    generic = evaluate_active_bands(
        kernel,
        data,
        coefficient_points=64,
        coefficient_radius=0.5,
        normalize=False,
        include_ht=include_ht,
        transition_delta=2,
    )
    dense = DenseMomentEvaluator(data)
    direct = np.asarray(
        [
            _raw_scp180_activity(
                dense.evaluate_property((), (2,), (mode,), do_HT=include_ht)
            )
            for mode in range(len(data["boltzmann_weights"]))
        ]
    )

    np.testing.assert_allclose(
        generic["raw_activity"],
        direct,
        rtol=2e-11,
        atol=2e-11,
    )
    assert generic["transition_delta"] == 2


def test_generic_overtone_order_validation():
    data = _sample_data(n_time=2, n_modes=1)
    kernel = IndependentModeKernel(time=2)

    with pytest.raises(ValueError, match="positive integer"):
        evaluate_active_bands(
            kernel,
            data,
            coefficient_points=4,
            coefficient_radius=0.25,
            transition_delta=1.5,
        )
    with pytest.raises(ValueError, match="coefficient_points"):
        evaluate_active_bands(
            kernel,
            data,
            coefficient_points=4,
            coefficient_radius=0.25,
            transition_delta=4,
        )


def test_fourier_convention_places_negative_phase_at_positive_shift():
    n_tau = 128
    dtau = 20.0
    tau_grid = (np.arange(n_tau) - n_tau // 2) * dtau
    omega0 = 3.0 * 2.0 * np.pi / (n_tau * dtau)
    C_tau = np.exp(-1j * omega0 * tau_grid)

    shift_cm, omega_au, spectrum = fft_tau_correlation(C_tau, tau_grid)
    peak_index = int(np.argmax(np.abs(spectrum)))

    assert omega_au[peak_index] > 0.0
    assert abs(omega_au[peak_index] - omega0) <= abs(omega_au[1] - omega_au[0])
    np.testing.assert_allclose(shift_cm, omega_au / cm_1_to_au)


def test_fourier_ht_zero_derivatives_matches_fc_correlation():
    data = _sample_data(n_time=3, n_modes=2)
    data["ddip"] = np.zeros_like(data["ddip"])
    fc = _factorized_spectrum(
        data,
        tau_points=6,
        tau_dt_fs=2.0,
        eta=5.0,
        grid_mode="full",
        normalize=False,
        include_ht=False,
    )
    ht = _factorized_spectrum(
        data,
        tau_points=6,
        tau_dt_fs=2.0,
        eta=5.0,
        grid_mode="full",
        normalize=False,
        include_ht=True,
    )

    np.testing.assert_allclose(
        ht["raw_correlation_tau"],
        fc["raw_correlation_tau"],
        rtol=1.0e-10,
        atol=1.0e-10,
    )
    np.testing.assert_allclose(
        ht["raw_activity_complex"],
        fc["raw_activity_complex"],
        rtol=1.0e-10,
        atol=1.0e-10,
    )
    assert ht["trace_mode"] == "fourier"


def test_tensorized_tau_fcht_contraction_matches_explicit_mask_reference():
    data = _sample_data(n_time=2, n_modes=2)
    kernel = IndependentModeKernel(time=2)
    prepared = kernel.prepare(data)
    markers = np.array([[0.21 + 0.03j, 0.18 - 0.02j]])
    left_slice = slice(0, 2)
    right_slice = slice(0, 2)
    local_moments = ht_blocks_at_points(
        kernel,
        prepared,
        2,
        left_slice,
        right_slice,
        markers,
        transition_delta=0,
    )
    pair_prefactor = (
        prepared["prefactor"][:, np.newaxis]
        * prepared["prefactor"][np.newaxis, :].conj()
    )
    actual = _tensorized_tau_ht_moment(
        local_moments,
        np.asarray(data["dip"], dtype=complex),
        np.asarray(data["ddip"], dtype=complex),
        pair_prefactor,
    )

    reference = np.zeros((3, 3, 3, 3, 1), dtype=complex)
    for quartet in product(range(3), repeat=4):
        kernel = np.zeros((1,) + pair_prefactor.shape, dtype=complex)
        mode_records = [tuple(moments[0].items()) for moments in local_moments]
        for records in product(*mode_records):
            selected = [record for record, _ in records]
            if any(
                sum(record[endpoint] for record in selected) > 1
                for endpoint in range(4)
            ):
                continue
            constants = (
                data["dip"][quartet[0]],
                data["dip"][quartet[1]],
                data["dip"][quartet[2]].conj(),
                data["dip"][quartet[3]].conj(),
            )
            factor = 1.0 + 0.0j
            for endpoint in range(4):
                if not selected[0][endpoint] and not selected[1][endpoint]:
                    factor *= constants[endpoint]
            for mode_index, (record, _) in enumerate(records):
                for endpoint, is_selected in enumerate(record):
                    if is_selected:
                        derivative = data["ddip"][
                            quartet[endpoint], mode_index
                        ]
                        if endpoint >= 2:
                            derivative = derivative.conjugate()
                        factor *= derivative
            value = factor
            for _, moment in records:
                value = value * moment
            kernel += value
        reference[quartet + (slice(None),)] = np.sum(
            pair_prefactor[np.newaxis] * kernel, axis=(-2, -1)
        )

    np.testing.assert_allclose(actual, reference, rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.parametrize("transition_delta", [1, 2])
def test_cauchy_tensorized_fcht_matches_explicit_quartet_reference(
    transition_delta,
):
    rng = np.random.default_rng(812 + transition_delta)
    n_modes = 3
    tile_shape = (2, 2)
    records = tuple(product((0, 1), repeat=4))
    local_moments = []
    for _ in range(n_modes):
        mode_moments = {}
        for delta in (0, transition_delta):
            mode_moments[delta] = {
                record: (
                    (1.0 if not any(record) else 0.05)
                    * (
                        1.0
                        + 0.02 * rng.normal(size=tile_shape)
                        + 0.02j * rng.normal(size=tile_shape)
                    )
                )
                for record in records
            }
        local_moments.append(mode_moments)

    dip = rng.normal(size=3) + 1j * rng.normal(size=3)
    ddip = 0.01 * (
        rng.normal(size=(3, n_modes))
        + 1j * rng.normal(size=(3, n_modes))
    )
    pair_prefactor = (
        rng.normal(size=tile_shape) + 1j * rng.normal(size=tile_shape)
    )

    def combine(left, right):
        combined = {}
        for left_record, left_value in left.items():
            for right_record, right_value in right.items():
                if any(
                    left_record[endpoint] + right_record[endpoint] > 1
                    for endpoint in range(4)
                ):
                    continue
                record = tuple(
                    left_record[endpoint] + right_record[endpoint]
                    for endpoint in range(4)
                )
                value = left_value * right_value
                combined[record] = (
                    value
                    if record not in combined
                    else combined[record] + value
                )
        return combined

    def mode_maps(delta, quartet):
        maps = []
        for mode, moments in enumerate(local_moments):
            derivatives = (
                ddip[quartet[0], mode],
                ddip[quartet[1], mode],
                ddip[quartet[2], mode].conj(),
                ddip[quartet[3], mode].conj(),
            )
            maps.append(
                {
                    record: np.prod(
                        [
                            derivative if selected else 1.0
                            for selected, derivative in zip(record, derivatives)
                        ]
                    )
                    * block
                    for record, block in moments[delta].items()
                }
            )
        return maps

    reference = np.zeros(
        (n_modes, 3, 3, 3, 3) + tile_shape,
        dtype=complex,
    )
    for quartet in product(range(3), repeat=4):
        spectator_maps = mode_maps(0, quartet)
        active_maps = mode_maps(transition_delta, quartet)
        identity = {(0, 0, 0, 0): np.ones(tile_shape, dtype=complex)}
        prefix = [identity]
        for mode_map in spectator_maps:
            prefix.append(combine(prefix[-1], mode_map))
        suffix = [None] * (n_modes + 1)
        suffix[-1] = identity
        for mode in range(n_modes - 1, -1, -1):
            suffix[mode] = combine(spectator_maps[mode], suffix[mode + 1])
        for active_mode, active_map in enumerate(active_maps):
            full = combine(
                combine(prefix[active_mode], active_map),
                suffix[active_mode + 1],
            )
            for record, block in full.items():
                fc_factor = np.prod(
                    [
                        1.0
                        if selected
                        else (
                            dip[quartet[endpoint]]
                            if endpoint < 2
                            else dip[quartet[endpoint]].conj()
                        )
                        for endpoint, selected in enumerate(record)
                    ]
                )
                reference[
                    active_mode,
                    quartet[0],
                    quartet[1],
                    quartet[2],
                    quartet[3],
                ] += fc_factor * block

    candidate = _tensorized_ht_prefix_suffix_moments(
        local_moments,
        dip,
        ddip,
        transition_delta,
    )
    for active_mode, moment in enumerate(candidate):
        candidate_invariants = raman_invariant_totals_from_fourth_moment(
            np.sum(moment * pair_prefactor, axis=(-2, -1))
        )
        reference_invariants = raman_invariant_totals_from_fourth_moment(
            np.sum(
                reference[active_mode] * pair_prefactor,
                axis=(-2, -1),
            )
        )
        for key in candidate_invariants:
            np.testing.assert_allclose(
                candidate_invariants[key],
                reference_invariants[key],
                rtol=1.0e-11,
                atol=1.0e-12,
                err_msg=f"{transition_delta=} {active_mode=} {key}",
            )


@pytest.mark.parametrize("n_modes", [10, 30, 60])
@pytest.mark.parametrize("point_count", [8, 32])
def test_tensorized_ht_batch_size_caps_local_batch_monotonically(
    n_modes,
    point_count,
):
    budget = 32 * 1024 * 1024
    kernel = IndependentModeKernel(
        time=2048,
        max_time_pair_batch_bytes=budget,
    )
    local_batch = kernel.resolved_time_pair_batch_size(
        2048,
        n_modes,
        point_count=point_count,
    )
    cauchy_batch = resolved_tensorized_ht_batch_size(
        kernel,
        2048,
        n_modes,
        local_batch,
        point_count=point_count,
        tensor_point_count=1,
        live_mask_states=32 * n_modes + 81,
        retained_cartesian_tensors=n_modes + 1,
    )
    factorized_batch = resolved_tensorized_ht_batch_size(
        kernel,
        2048,
        n_modes,
        local_batch,
        point_count=point_count,
        tensor_point_count=point_count,
        live_mask_states=16 * n_modes + 33,
    )
    factorized_rroa_batch = resolved_tensorized_ht_batch_size(
        kernel,
        2048,
        n_modes,
        local_batch,
        point_count=point_count,
        tensor_point_count=point_count,
        live_mask_states=16 * n_modes + 33,
        cartesian_components=162,
        retained_cartesian_tensors=5,
    )

    assert cauchy_batch <= local_batch
    assert factorized_batch <= local_batch
    assert factorized_rroa_batch <= factorized_batch


def test_tensorized_ht_batch_size_respects_budget_and_marker_count():
    def batch_size(budget, point_count, n_modes=30, worker_count=1):
        kernel = IndependentModeKernel(
            time=2048,
            max_time_pair_batch_bytes=budget,
        )
        default = kernel.resolved_time_pair_batch_size(
            2048,
            n_modes,
            point_count=point_count,
        )
        return resolved_tensorized_ht_batch_size(
            kernel,
            2048,
            n_modes,
            default,
            point_count=point_count,
            tensor_point_count=point_count,
            live_mask_states=16 * n_modes + 33,
            worker_count=worker_count,
        )

    assert batch_size(16 * 1024 * 1024, 32) <= batch_size(64 * 1024 * 1024, 32)
    assert batch_size(64 * 1024 * 1024, 32) <= batch_size(64 * 1024 * 1024, 8)
    mode_batches = [
        batch_size(64 * 1024 * 1024, 8, n_modes)
        for n_modes in (10, 30, 60)
    ]
    assert mode_batches[0] >= mode_batches[1] >= mode_batches[2]
    assert batch_size(64 * 1024 * 1024, 8, worker_count=2) <= batch_size(
        64 * 1024 * 1024,
        8,
        worker_count=1,
    )


def test_endpoint_subset_dp_matches_explicit_disjoint_mask_sum():
    rng = np.random.default_rng(184)
    value_shape = (3, 3, 3, 3, 2, 3)

    def random_value():
        return rng.normal(size=value_shape) + 1j * rng.normal(size=value_shape)

    entries_by_mode = [
        [
            (0, random_value()),
            (1, random_value()),
            (4, random_value()),
        ],
        [
            (0, random_value()),
            (2, random_value()),
            (8, random_value()),
        ],
    ]
    value_factors = {
        mask: rng.normal(size=(3, 3, 3, 3))
        + 1j * rng.normal(size=(3, 3, 3, 3))
        for mask in range(16)
    }

    actual = combine_endpoint_subset_states(entries_by_mode, value_factors)
    states = {}
    for choices in product(*entries_by_mode):
        masks = [choice[0] for choice in choices]
        if masks[0] & masks[1]:
            continue
        mask = masks[0] | masks[1]
        value = choices[0][1] * choices[1][1]
        states[mask] = value if mask not in states else states[mask] + value
    expected = np.zeros_like(actual)
    for mask, value in states.items():
        expected += value_factors[mask][(...,) + (None, None)] * value

    np.testing.assert_allclose(actual, expected, rtol=1.0e-13, atol=1.0e-13)


def test_missing_gaussian_covariance_is_not_treated_as_zero():
    with pytest.raises(KeyError, match="D_inv_diag or D_inv"):
        diagonal_time_data({}, "D_inv_diag", "D_inv", 2, 3)


def test_missing_ht_derivative_fails_but_fc_uses_physical_zero():
    data = {"dip": np.ones(3), "boltzmann_weights": np.array([0.2, 0.3])}
    with pytest.raises(ValueError, match="requires dipole derivative"):
        _data_with_dipole_derivative(data, include_ht=True)
    fc_data = _data_with_dipole_derivative(data, include_ht=False)
    np.testing.assert_array_equal(fc_data["ddip"], np.zeros((3, 2)))


def test_factorized_tau_batches_the_complete_point_grid():
    data = _sample_data(n_time=2, n_modes=2)
    tau_grid = np.array([-3.0, -1.0, 0.5, 2.5])
    batched = factorized_correlation(
        data,
        tau_grid=tau_grid,
        eta=5.0,
        include_ht=False,
    )

    repeated = np.concatenate(
        [
            factorized_correlation(
                data,
                tau_grid=tau_chunk,
                eta=5.0,
                include_ht=False,
            ).raw_correlation
            for tau_chunk in np.split(tau_grid, 2)
        ]
    )

    np.testing.assert_allclose(
        batched.raw_correlation,
        repeated,
        rtol=2e-13,
        atol=2e-13,
    )


@pytest.mark.parametrize("include_ht", [False, True])
def test_factorized_tau_parallel_point_chunks_match_serial(include_ht):
    data = _sample_data(n_time=2, n_modes=2)
    data["times"] = np.array([4.0, 19.0])
    serial = factorized_correlation(
        data,
        tau_grid=np.linspace(-3.0, 3.0, 8),
        eta=5.0,
        include_ht=include_ht,
        incident_frequency_shifts=np.array([0.0, 0.0014]),
        cpu_workers=1,
    )
    parallel = factorized_correlation(
        data,
        tau_grid=np.linspace(-3.0, 3.0, 8),
        eta=5.0,
        include_ht=include_ht,
        incident_frequency_shifts=np.array([0.0, 0.0014]),
        cpu_workers=2,
    )

    np.testing.assert_allclose(
        parallel.raw_correlation,
        serial.raw_correlation,
        rtol=2e-13,
        atol=2e-13,
    )


@pytest.mark.parametrize("include_ht", [False, True])
def test_cauchy_parallel_time_pair_chunks_match_serial(include_ht):
    data = _sample_data(n_time=4, n_modes=2)
    phase_corrections = np.exp(
        1j
        * np.array([0.0, 0.0013])[:, np.newaxis]
        * np.array([3.0, 11.0, 20.0, 34.0])[np.newaxis, :]
    )
    common = {
        "time": 4,
        "time_pair_batch_size": 2,
    }
    serial = evaluate_active_bands(
        IndependentModeKernel(
            **common,
        ),
        data,
        coefficient_points=8,
        coefficient_radius=0.25,
        incident_branch_phases=phase_corrections,
        normalize=False,
        include_ht=include_ht,
        cpu_workers=1,
    )
    parallel = evaluate_active_bands(
        IndependentModeKernel(
            **common,
        ),
        data,
        coefficient_points=8,
        coefficient_radius=0.25,
        incident_branch_phases=phase_corrections,
        normalize=False,
        include_ht=include_ht,
        cpu_workers=2,
    )

    np.testing.assert_allclose(
        parallel["raw_activity"],
        serial["raw_activity"],
        rtol=2e-12,
        atol=2e-12,
    )
    assert parallel["parallel_axis"] == "time-pair-chunk"
    assert parallel["worker_backend"] == "process"
    assert parallel["cpu_workers"] == 2
    assert parallel["incident_frequency_scan_optimized"] is True


@pytest.mark.parametrize("include_ht", [False, True])
@pytest.mark.parametrize("transition_delta", [1, 2])
def test_cauchy_incident_frequency_scan_matches_separate_runs(
    include_ht,
    transition_delta,
):
    n_modes = 2
    data = _sample_data(n_time=2, n_modes=n_modes)
    times = np.array([4.0, 19.0])
    shifts = np.array([0.0, 0.0017])
    phase_corrections = np.exp(
        1j * shifts[:, np.newaxis] * times[np.newaxis, :]
    )
    kernel = IndependentModeKernel(time=2, time_pair_batch_size=2)
    scan = evaluate_active_bands(
        kernel,
        data,
        coefficient_points=8,
        coefficient_radius=0.25,
        incident_branch_phases=phase_corrections,
        normalize=False,
        include_ht=include_ht,
        transition_delta=transition_delta,
    )

    assert scan["raw_activity"].shape == (shifts.size, n_modes)
    assert scan["incident_frequency_scan_optimized"] is True
    for index, shift in enumerate(shifts):
        shifted = dict(data)
        shifted["prefactor"] = np.asarray(data["prefactor"]) * np.exp(
            1j * shift * times
        )
        separate = evaluate_active_bands(
            kernel,
            shifted,
            coefficient_points=8,
            coefficient_radius=0.25,
            normalize=False,
            include_ht=include_ht,
                transition_delta=transition_delta,
        )
        for key in ["raw_activity"]:
            np.testing.assert_allclose(
                scan[key][index],
                separate[key],
                rtol=3.0e-11,
                atol=3.0e-11,
            )






@pytest.mark.parametrize("include_ht", [False, True])
def test_factorized_fourier_positive_grid_matches_full_grid(include_ht):
    data = _sample_data(n_time=2, n_modes=2)
    positive = _factorized_spectrum(
        data,
        tau_points=7,
        tau_dt_fs=2.0,
        eta=4.0,
        grid_mode="positive",
        normalize=False,
        include_ht=include_ht,
    )
    full = _factorized_spectrum(
        data,
        tau_points=7,
        tau_dt_fs=2.0,
        eta=4.0,
        grid_mode="full",
        normalize=False,
        include_ht=include_ht,
    )

    assert positive["evaluated_tau_grid"].size == 7 // 2 + 1
    assert full["evaluated_tau_grid"].size == 7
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


@pytest.mark.parametrize("include_ht", [False, True])
def test_factorized_fourier_incident_scan_matches_separate_runs(include_ht):
    data = _sample_data(n_time=3, n_modes=2)
    data["times"] = np.array([4.0, 13.0, 29.0])
    shifts = np.array([0.0, 0.0017, -0.0009])
    scan = _factorized_spectrum(
        data,
        tau_points=5,
        tau_dt_fs=2.0,
        eta=4.0,
        grid_mode="full",
        normalize=False,
        include_ht=include_ht,
        incident_frequency_shifts=shifts,
    )

    assert scan["raw_correlation_tau"].shape == (shifts.size, 5)
    for index, shift in enumerate(shifts):
        shifted = dict(data)
        shifted["prefactor"] = np.asarray(data["prefactor"]) * np.exp(
            1j * shift * data["times"]
        )
        separate = _factorized_spectrum(
            shifted,
            tau_points=5,
            tau_dt_fs=2.0,
            eta=4.0,
            grid_mode="full",
            normalize=False,
            include_ht=include_ht,
        )
        np.testing.assert_allclose(
            scan["raw_correlation_tau"][index],
            separate["raw_correlation_tau"],
            rtol=2.0e-11,
            atol=2.0e-11,
        )
        np.testing.assert_allclose(
            scan["raw_activity_complex"][index],
            separate["raw_activity_complex"],
            rtol=2.0e-11,
            atol=2.0e-11,
        )










def _rotation_2d(angle):
    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.array([[cosine, sine], [-sine, cosine]])


def _symmetric_random(rng, scale, size):
    matrix = scale * (
        rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    )
    return 0.5 * (matrix + matrix.T)


def _gaussian_quadratic_ratio(mean, covariance, hessian_delta):
    identity = np.eye(mean.size, dtype=complex)
    system = identity - covariance @ hessian_delta
    linear = hessian_delta @ mean
    exponent = 0.5 * (mean @ hessian_delta @ mean)
    exponent += 0.5 * (
        linear @ np.linalg.solve(system, covariance @ linear)
    )
    return np.linalg.det(system) ** -0.5 * np.exp(exponent)
