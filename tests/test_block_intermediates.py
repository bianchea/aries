import numpy as np

from aries.constants import cm_1_to_au
from aries.intermediates import (
    analyze_j_blocks,
    get_block_intermediates,
    get_intermediates,
    prepare_block_intermediate_constants,
    prepare_intermediate_constants,
)
from aries.resonance_raman import ResonanceRaman
from tests.vibronic_helpers import state_from_standard_arrays


def _zero_off_blocks(J, blocks):
    result = np.zeros_like(J)
    for idx in blocks:
        result[np.ix_(idx, idx)] = J[np.ix_(idx, idx)]
    return result


def test_real_prefactor_constant_is_stable_for_many_low_frequency_modes():
    n_modes = 282
    omega_s0 = cm_1_to_au * np.linspace(4.0, 3190.0, n_modes)
    omega_s1 = 1.01 * omega_s0
    J = np.eye(n_modes)
    K = np.zeros(n_modes)

    full = prepare_intermediate_constants(omega_s0, omega_s1, J, K)
    blocks = prepare_block_intermediate_constants(
        omega_s0, omega_s1, J, K, [np.arange(n_modes)]
    )

    expected = np.prod(
        2.0 * np.sqrt(omega_s0 * omega_s1) / (omega_s0 + omega_s1)
    )
    assert np.isfinite(full["real_constant"])
    assert np.isfinite(blocks["blocks"][0]["real_constant"])
    np.testing.assert_allclose(full["real_constant"], expected, rtol=1e-12)
    np.testing.assert_allclose(
        blocks["blocks"][0]["real_constant"], expected, rtol=1e-12
    )


def test_block_intermediates_match_full_for_forced_zero_off_blocks():
    omega_s0 = np.array([0.0041, 0.0053, 0.0062, 0.0074])
    omega_s1 = np.array([0.0044, 0.0051, 0.0065, 0.0070])
    energy_diff = 0.018
    gamma = 0.0009
    K = np.array([0.06, -0.04, 0.03, -0.02])
    blocks = [np.array([0, 1]), np.array([2, 3])]
    J = np.array(
        [
            [0.98, 0.09, 0.12, -0.05],
            [-0.08, 1.01, 0.04, 0.07],
            [0.02, -0.06, 0.97, 0.11],
            [0.03, 0.05, -0.10, 1.02],
        ]
    )
    J_forced = _zero_off_blocks(J, blocks)

    phase_full = 0.0
    phase_block = 0.0
    for time in (4.0, 9.5, 17.0):
        pref_full, eta_full, d_full, c_full, phase_full = get_intermediates(
            omega_s0,
            omega_s1,
            energy_diff,
            gamma,
            J_forced,
            K,
            time,
            phase_full,
        )
        pref_block, eta_block, d_block, c_block, phase_block = get_block_intermediates(
            omega_s0,
            omega_s1,
            energy_diff,
            gamma,
            J,
            K,
            time,
            phase_block,
            blocks,
        )

        np.testing.assert_allclose(pref_block, pref_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(eta_block, eta_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(d_block, d_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(c_block, c_full, rtol=1e-12, atol=1e-12)


def test_cached_intermediates_match_uncached_full_path():
    omega_s0 = np.array([0.0041, 0.0053, 0.0062])
    omega_s1 = np.array([0.0044, 0.0051, 0.0065])
    energy_diff = 0.018
    gamma = 0.0009
    K = np.array([0.06, -0.04, 0.03])
    J = np.array(
        [
            [0.98, 0.09, 0.02],
            [-0.08, 1.01, 0.04],
            [0.02, -0.06, 0.97],
        ]
    )
    constants = prepare_intermediate_constants(omega_s0, omega_s1, J, K)

    phase_uncached = 0.0
    phase_cached = 0.0
    for time in (4.0, 9.5, 17.0):
        uncached = get_intermediates(
            omega_s0, omega_s1, energy_diff, gamma, J, K, time, phase_uncached
        )
        cached = get_intermediates(
            omega_s0,
            omega_s1,
            energy_diff,
            gamma,
            J,
            K,
            time,
            phase_cached,
            constants,
        )
        phase_uncached = uncached[-1]
        phase_cached = cached[-1]
        for cached_value, uncached_value in zip(cached[:-1], uncached[:-1]):
            np.testing.assert_allclose(
                cached_value, uncached_value, rtol=1e-12, atol=1e-12
            )


def test_cached_block_intermediates_match_uncached_block_path():
    omega_s0 = np.array([0.0041, 0.0053, 0.0062, 0.0074])
    omega_s1 = np.array([0.0044, 0.0051, 0.0065, 0.0070])
    energy_diff = 0.018
    gamma = 0.0009
    K = np.array([0.06, -0.04, 0.03, -0.02])
    blocks = [np.array([0, 1]), np.array([2, 3])]
    J = np.array(
        [
            [0.98, 0.09, 0.12, -0.05],
            [-0.08, 1.01, 0.04, 0.07],
            [0.02, -0.06, 0.97, 0.11],
            [0.03, 0.05, -0.10, 1.02],
        ]
    )
    constants = prepare_block_intermediate_constants(omega_s0, omega_s1, J, K, blocks)

    phase_uncached = 0.0
    phase_cached = 0.0
    for time in (4.0, 9.5, 17.0):
        uncached = get_block_intermediates(
            omega_s0, omega_s1, energy_diff, gamma, J, K, time, phase_uncached, blocks
        )
        cached = get_block_intermediates(
            omega_s0,
            omega_s1,
            energy_diff,
            gamma,
            J,
            K,
            time,
            phase_cached,
            blocks,
            constants,
        )
        phase_uncached = uncached[-1]
        phase_cached = cached[-1]
        for cached_value, uncached_value in zip(cached[:-1], uncached[:-1]):
            np.testing.assert_allclose(
                cached_value, uncached_value, rtol=1e-12, atol=1e-12
            )


def test_analyze_j_blocks_uses_asymmetric_offdiagonal_couplings():
    J = np.eye(4)
    J[0, 1] = 0.2
    J[1, 0] = 0.0
    J[2, 3] = 0.04
    J[3, 2] = 0.0

    blocks = analyze_j_blocks(J, threshold=0.1)

    assert [tuple(block) for block in blocks] == [(0, 1), (2,), (3,)]


def _rr_input(J, zero_point_cm):
    n = J.shape[0]
    return {
        "Duschinsky_matrix": J,
        "Duschinsky_vector": np.linspace(0.01, 0.04, n),
        "zero_point_diff": zero_point_cm * cm_1_to_au,
        "harmonic_energies_initial_state": np.linspace(900.0, 1500.0, n) * cm_1_to_au,
        "harmonic_energies_target_state": np.linspace(880.0, 1480.0, n) * cm_1_to_au,
        "transition_dipole": np.array([1.0, 0.2, -0.1]),
        "transition_dipole_harmonic_derivative": np.zeros((3, n)),
        "transition_magnetic_dipole": np.zeros(3, dtype=complex),
        "transition_magnetic_dipole_derivative": np.zeros((3, n), dtype=complex),
        "transition_quadrupole": np.zeros(6),
        "transition_quadrupole_derivative": np.zeros((6, n)),
    }


def _rr(tmp_path, name, j_block_threshold):
    return ResonanceRaman(
        do_optical_rotation=False,
        n_iter=4,
        integration_type="exponential",
        gamma=200,
        initial_state="0",
        final_state="1",
        temperature=None,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=False,
        incident_frequency=2.0,
        print_tensors=False,
        raman_backend="direct",
        out_filename=str(tmp_path / name),
        j_block_threshold=j_block_threshold,
    )


def test_direct_backend_blocks_match_full_with_forced_zero_off_blocks(tmp_path):
    blocks = [np.array([0, 1]), np.array([2, 3])]
    J = np.array(
        [
            [1.0, 0.2, 0.01, 0.0],
            [-0.2, 1.0, 0.0, 0.02],
            [0.0, 0.01, 1.0, 0.18],
            [0.02, 0.0, -0.18, 1.0],
        ]
    )
    J_forced = _zero_off_blocks(J, blocks)

    block_rr = _rr(tmp_path, "block.md", j_block_threshold=0.1)
    full_forced_rr = _rr(tmp_path, "full_forced.md", j_block_threshold=None)
    try:
        block_rr.add_state(state_from_standard_arrays(_rr_input(J, 2.0)))
        full_forced_rr.add_state(state_from_standard_arrays(_rr_input(J_forced, 2.0)))
        block_transitions = block_rr.run()["resonance_Raman_transitions"]
        forced_transitions = full_forced_rr.run()["resonance_Raman_transitions"]
    finally:
        block_rr.close()
        full_forced_rr.close()

    np.testing.assert_allclose(
        block_transitions["frequency"], forced_transitions["frequency"]
    )
    np.testing.assert_allclose(
        block_transitions["intensity"],
        forced_transitions["intensity"],
        rtol=1e-12,
        atol=1e-20,
    )


def test_add_state_stores_j_blocks_per_input(tmp_path):
    J_two_blocks = np.array(
        [
            [1.0, 0.2, 0.01, 0.0],
            [-0.2, 1.0, 0.0, 0.02],
            [0.0, 0.01, 1.0, 0.18],
            [0.02, 0.0, -0.18, 1.0],
        ]
    )
    J_singletons = np.eye(4)

    rr = ResonanceRaman(
        do_optical_rotation=False,
        n_iter=2,
        integration_type="exponential",
        gamma=200,
        initial_state="0",
        final_state="1",
        temperature=None,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=False,
        incident_frequency=2.0,
        print_tensors=False,
        raman_backend="direct",
        out_filename=str(tmp_path / "blocks.md"),
        j_block_threshold=0.1,
    )
    try:
        rr.add_state(state_from_standard_arrays(_rr_input(J_two_blocks, 2.0)))
        rr.add_state(state_from_standard_arrays(_rr_input(J_singletons, 3.0)))
    finally:
        rr.close()

    assert [len(block) for block in rr.all_input_data[0]["j_blocks"]] == [2, 2]
    assert [len(block) for block in rr.all_input_data[1]["j_blocks"]] == [1, 1, 1, 1]
