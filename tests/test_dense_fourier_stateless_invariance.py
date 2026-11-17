import copy

import numpy as np
import pytest

import aries.temperature.fourier.dense.correlation as dense_correlation_impl

from aries.constants import cm_1_to_au
from aries.temperature.fourier.dense.contracted_initial_pair import (
    build_unified_dense_branches,
    contract_initial_pair,
)
from aries.temperature.fourier.dense.thermal_gaussian import (
    build_thermal_state,
)
from aries.temperature.fourier import dense_correlation


def _state():
    omega = np.array([720.0, 1010.0, 1370.0]) * cm_1_to_au
    angle = 0.31
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return omega, {
        "omega_initial": omega,
        "omega_target": omega * np.array([1.08, 0.94, 1.03]),
        "J": rotation,
        "K": np.array([0.025, -0.018, 0.011]),
        "energy_diff": 0.075,
        "dip": np.array([1.0, 0.2, -0.12]),
        "ddip": np.array(
            [
                [0.012, -0.006, 0.003],
                [0.004, 0.009, -0.002],
                [-0.003, 0.002, 0.005],
            ]
        ),
        "times": np.array([7.0, 19.0, 34.0]),
        "weights": np.array([0.2, 0.5, 0.3]),
    }


def _correlation(omega, state, tau, *, workers=1):
    return dense_correlation(
        {"omega_initial": omega, "states": [state]},
        beta=float("inf"),
        tau_grid=np.asarray(tau, dtype=float),
        eta=40.0,
        setup="SCP(180)",
        include_ht=True,
        cpu_workers=workers,
    ).raw_correlation


def test_independent_harmonic_blocks_factorize_at_branch_level():
    state_a = {
        "omega_initial": np.array([0.7, 1.1]),
        "omega_target": np.array([0.8, 1.0]),
        "J": np.eye(2),
        "K": np.array([0.03, -0.01]),
        "energy_diff": 0.04,
        "dip": np.ones(3),
        "ddip": np.zeros((3, 2)),
        "times": np.array([0.63]),
        "weights": np.ones(1),
    }
    state_b = {
        "omega_initial": np.array([1.4]),
        "omega_target": np.array([1.3]),
        "J": np.eye(1),
        "K": np.array([0.02]),
        "energy_diff": 0.03,
        "dip": np.ones(3),
        "ddip": np.zeros((3, 1)),
        "times": np.array([0.63]),
        "weights": np.ones(1),
    }
    combined = {
        "omega_initial": np.concatenate(
            (state_a["omega_initial"], state_b["omega_initial"])
        ),
        "omega_target": np.concatenate(
            (state_a["omega_target"], state_b["omega_target"])
        ),
        "J": np.eye(3),
        "K": np.concatenate((state_a["K"], state_b["K"])),
        "energy_diff": state_a["energy_diff"] + state_b["energy_diff"],
        "dip": np.ones(3),
        "ddip": np.zeros((3, 3)),
        "times": np.array([0.63]),
        "weights": np.ones(1),
    }

    branch_a = build_unified_dense_branches([state_a])[0]
    branch_b = build_unified_dense_branches([state_b])[0]
    branch_ab = build_unified_dense_branches([combined])[0]
    pair_a = contract_initial_pair(
        build_thermal_state(float("inf"), state_a["omega_initial"]),
        branch_a,
        branch_a,
        False,
    )
    pair_b = contract_initial_pair(
        build_thermal_state(float("inf"), state_b["omega_initial"]),
        branch_b,
        branch_b,
        False,
    )
    pair_ab = contract_initial_pair(
        build_thermal_state(float("inf"), combined["omega_initial"]),
        branch_ab,
        branch_ab,
        False,
    )

    np.testing.assert_allclose(
        pair_ab.log_normalization + pair_ab.scalar,
        pair_a.log_normalization + pair_a.scalar
        + pair_b.log_normalization + pair_b.scalar,
        rtol=0.0,
        atol=2e-15,
    )
    indices_a = np.array([0, 1, 3, 4])
    indices_b = np.array([2, 5])
    np.testing.assert_allclose(
        pair_ab.precision[np.ix_(indices_a, indices_a)],
        pair_a.precision,
        rtol=0.0,
        atol=2e-15,
    )
    np.testing.assert_allclose(
        pair_ab.precision[np.ix_(indices_b, indices_b)],
        pair_b.precision,
        rtol=0.0,
        atol=2e-15,
    )
    np.testing.assert_allclose(
        pair_ab.precision[np.ix_(indices_a, indices_b)],
        0.0,
        rtol=0.0,
        atol=2e-15,
    )


def test_full_dense_correlation_is_mode_permutation_invariant():
    omega, state = _state()
    permutation = np.array([2, 0, 1])
    permuted = copy.deepcopy(state)
    for key in ("omega_initial", "omega_target", "K"):
        permuted[key] = np.asarray(state[key])[permutation]
    permuted["J"] = np.asarray(state["J"])[np.ix_(permutation, permutation)]
    permuted["ddip"] = np.asarray(state["ddip"])[:, permutation]
    tau = np.array([-70.0, -13.0, 21.0, 66.0])

    expected = _correlation(omega, state, tau)
    actual = _correlation(omega[permutation], permuted, tau)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


def test_full_dense_correlation_is_independent_of_electronic_time_order():
    omega, state = _state()
    tau = np.array([-70.0, -13.0, 21.0, 66.0])
    expected = _correlation(omega, state, tau)

    for permutation in (np.array([2, 1, 0]), np.array([1, 2, 0])):
        shuffled = copy.deepcopy(state)
        shuffled["times"] = np.asarray(state["times"])[permutation]
        shuffled["weights"] = np.asarray(state["weights"])[permutation]
        actual = _correlation(omega, shuffled, tau)
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


def test_full_dense_correlation_is_independent_of_tau_order_and_workers():
    omega, state = _state()
    tau = np.array([-70.0, -13.0, 21.0, 66.0])
    expected = _correlation(omega, state, tau, workers=1)
    permutation = np.array([2, 0, 3, 1])

    shuffled_serial = _correlation(omega, state, tau[permutation], workers=1)
    shuffled_parallel = _correlation(omega, state, tau[permutation], workers=2)
    shuffled_parallel_four = _correlation(
        omega, state, tau[permutation], workers=4
    )
    inverse = np.argsort(permutation)
    np.testing.assert_allclose(
        shuffled_serial[inverse], expected, rtol=2e-13, atol=2e-13
    )
    np.testing.assert_allclose(
        shuffled_parallel[inverse], expected, rtol=2e-13, atol=2e-13
    )
    np.testing.assert_allclose(
        shuffled_parallel_four[inverse], expected, rtol=2e-13, atol=2e-13
    )


@pytest.mark.parametrize(
    ("beta", "expected_contractions"),
    [(float("inf"), 9), (80.0, 9 * 4)],
)
def test_dense_pair_setup_reused_and_zero_temperature_contraction_cached(
    beta, expected_contractions, monkeypatch
):
    omega, state = _state()
    state = copy.deepcopy(state)
    state["J"] = state["J"] @ np.diag([1.03, 0.97, 1.02])
    state["K"] = np.array([0.02, -0.015, 0.01])
    state["ddip"] = np.asarray(state["ddip"]) * (1.0 + 0.2j)
    calls = {"pair_setup": 0, "contraction": 0, "batch_samples": 0}
    original_setup = dense_correlation_impl.prepare_dense_pair_constants
    original_contraction = dense_correlation_impl.contract_initial_pair
    original_batch_contraction = dense_correlation_impl.contract_initial_pair_batch

    def counted_setup(*args, **kwargs):
        calls["pair_setup"] += 1
        return original_setup(*args, **kwargs)

    def counted_contraction(*args, **kwargs):
        calls["contraction"] += 1
        return original_contraction(*args, **kwargs)

    def counted_batch_contraction(thermal_states, *args, **kwargs):
        calls["batch_samples"] += len(thermal_states)
        return original_batch_contraction(thermal_states, *args, **kwargs)

    monkeypatch.setattr(
        dense_correlation_impl, "prepare_dense_pair_constants", counted_setup
    )
    monkeypatch.setattr(
        dense_correlation_impl, "contract_initial_pair", counted_contraction
    )
    monkeypatch.setattr(
        dense_correlation_impl,
        "contract_initial_pair_batch",
        counted_batch_contraction,
    )
    tau = np.array([-30.0, -10.0, 10.0, 30.0])
    dense_correlation_impl.dense_correlation(
        {"omega_initial": omega, "states": [state]},
        tau_grid=tau,
        beta=beta,
        eta=40.0,
        include_ht=True,
    )

    assert calls["pair_setup"] == 9
    assert calls["contraction"] + calls["batch_samples"] == expected_contractions
    if np.isfinite(beta):
        assert calls["contraction"] == 0
        assert calls["batch_samples"] == expected_contractions
    else:
        assert calls["contraction"] == expected_contractions
        assert calls["batch_samples"] == 0
