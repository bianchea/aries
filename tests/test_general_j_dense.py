"""Independent harmonic-basis quadrature oracle for general-J dense traces."""

from itertools import product

import numpy as np
import pytest
from numpy.polynomial.hermite import hermgauss

from aries.direct_moment_generator import DenseMomentEvaluator
from aries.temperature.fourier import dense_correlation, factorized_correlation
from aries.vibrational.harmonic import HarmonicTransform
from tests.test_dense_fourier import (
    _activity_from_alpha,
    _factorized_tau_data_from_dense_state,
    _zero_temperature_direct_dense_data,
)


def state_for_J(J, ht=False):
    n = len(J)
    return {
        "omega_initial": np.array([0.7, 0.9])[:n],
        "omega_target": np.array([0.8, 1.0])[:n],
        "J": np.array(J),
        "K": np.array([0.15, -0.10])[:n],
        "energy_diff": 0.3,
        "times": np.array([0.13, 0.29]),
        "weights": np.array([0.4, 0.6]),
        "dip": np.array([1.0, 0.2, -0.1]),
        "ddip": np.array([[0.02, -0.03], [0.01, 0.005], [-0.01, 0.015]])[:, :n] * ht,
    }


def _basis(q, omega, cutoff):
    modes = []
    for k, w in enumerate(omega):
        phi = [(w / np.pi) ** 0.25 * np.exp(-0.5 * w * q[:, k] ** 2)]
        phi.append(np.sqrt(2 * w) * q[:, k] * phi[0])
        for index in range(1, cutoff - 1):
            phi.append(
                np.sqrt(2 * w / (index + 1)) * q[:, k] * phi[index]
                - np.sqrt(index / (index + 1)) * phi[index - 1]
            )
        modes.append(phi)
    occupations = np.array(list(product(range(cutoff), repeat=len(omega))))
    basis = np.array(
        [
            np.prod([modes[k][index] for k, index in enumerate(row)], axis=0)
            for row in occupations
        ]
    )
    return occupations, basis


def basis_amplitudes(
    state,
    initial_cutoff,
    target_cutoff=24,
    quadrature_points=60,
    quadrature_frame="target",
):
    """Numerically integrate normalized wavefunctions, then propagate in target basis.

    The sqrt(|det J|) factor normalizes each transformed initial wavefunction.
    This oracle uses no production Gaussian/Mehler contraction formulas.
    """
    wi, wf, J, K = (state[key] for key in ("omega_initial", "omega_target", "J", "K"))
    nodes, weights = hermgauss(quadrature_points)
    index = np.array(list(product(range(quadrature_points), repeat=len(wi))))
    u = nodes[index]
    w = wf if quadrature_frame == "target" else wi
    measure = (
        np.prod(weights[index], axis=1)
        * np.exp(np.sum(u * u, axis=1))
        / np.sqrt(np.prod(w))
    )
    if quadrature_frame == "target":
        x = u / np.sqrt(wf)
        q = x @ J.T + K
    else:
        inverse = HarmonicTransform(wi, wf, J, K).inverse()
        q = u / np.sqrt(wi)
        x = q @ inverse.J.T + inverse.K
        measure /= abs(np.linalg.det(J))
    occupations, initial = _basis(q, wi, initial_cutoff)
    target_states, target = _basis(x, wf, target_cutoff)
    # Prepared properties expand about the canonical target center: Q_i-K.
    mu = state["dip"][:, None] + state["ddip"] @ (q - K).T
    overlap = np.array([(target * measure) @ (initial * value).T for value in mu])
    overlap *= np.sqrt(abs(np.linalg.det(J)))
    alpha = np.zeros((3, 3, len(occupations), len(occupations)), complex)
    # Initial-state interaction-picture phase is applied before summing times.
    for time, weight in zip(state["times"], state["weights"]):
        phase = np.exp(-1j * ((target_states + 0.5) @ wf + state["energy_diff"]) * time)
        step = np.einsum("alm,l,bln->abmn", overlap, phase, overlap)
        alpha += (
            weight * step * np.exp(1j * (occupations @ wi) * time)[None, None, None, :]
        )
    return occupations, alpha


def basis_trace(state, tau, beta, eta, cutoff=10):
    occupations, alpha = basis_amplitudes(
        state, cutoff, target_cutoff=28 if len(state["J"]) == 1 else 16
    )
    activity = np.array(
        [
            [_activity_from_alpha(alpha[:, :, m, n]) for n in range(len(occupations))]
            for m in range(len(occupations))
        ]
    )
    energies = occupations @ state["omega_initial"]
    delta = energies[:, None] - energies[None, :]
    thermal = (
        np.exp(-beta * energies) if np.isfinite(beta) else (energies == 0).astype(float)
    )
    return np.array(
        [
            np.sum(activity * thermal[None, :] * np.exp((-eta - 1j * t) * delta))
            for t in tau
        ]
    )


@pytest.mark.parametrize("J", [[[1.3]], [[1.10, 0.20], [-0.05, 0.85]]])
@pytest.mark.parametrize("ht", [False, True])
def test_general_j_dense_zero_temperature_matches_direct_and_basis(J, ht):
    state = state_for_J(J, ht)
    tau = np.array([-0.4, 0.0, 0.3])
    eta = 0.6
    actual = dense_correlation(
        state, tau_grid=tau, beta=float("inf"), eta=eta, include_ht=ht
    )
    expected = basis_trace(
        state, tau, float("inf"), eta, cutoff=10 if len(J) == 1 else 7
    )
    np.testing.assert_allclose(actual.raw_correlation, expected, rtol=3e-7, atol=3e-9)
    occupations, amplitudes = basis_amplitudes(
        state, 4, target_cutoff=28 if len(J) == 1 else 16
    )
    direct = DenseMomentEvaluator(_zero_temperature_direct_dense_data(state))
    for mode in range(len(J)):
        a = direct.evaluate_assignments(
            (), (1,), np.array([[mode]]), do_HT=ht, integrate_time=True
        )[:, :, 0]
        quantum = np.eye(len(J), dtype=int)[mode]
        index = int(np.flatnonzero(np.all(occupations == quantum, axis=1))[0])
        np.testing.assert_allclose(
            _activity_from_alpha(a),
            _activity_from_alpha(amplitudes[:, :, index, 0]),
            rtol=1e-7,
            atol=1e-9,
        )


@pytest.mark.parametrize("ht", [False, True])
def test_general_j_finite_temperature_matches_converged_basis_trace(ht):
    state = state_for_J([[1.3]], ht)
    tau = np.array([-0.3, 0.0, 0.35])
    beta, eta = 5.0, 0.6
    reference = basis_trace(state, tau, beta, eta, cutoff=14)
    np.testing.assert_allclose(
        reference, basis_trace(state, tau, beta, eta, cutoff=12), rtol=2e-8, atol=2e-9
    )
    actual = dense_correlation(state, tau_grid=tau, beta=beta, eta=eta, include_ht=ht)
    np.testing.assert_allclose(actual.raw_correlation, reference, rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize("J", [[[1.3]], [[1.10, 0.20], [-0.05, 0.85]]])
def test_inverse_coordinate_direction_preserves_propagation(J):
    state = state_for_J(J, ht=True)
    _, forward = basis_amplitudes(state, 4, target_cutoff=16)
    _, opposite = basis_amplitudes(
        state, 4, target_cutoff=16, quadrature_frame="initial"
    )
    np.testing.assert_allclose(forward, opposite, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("J", [[[1.3]], [[-1.3]], [[1.10, 0.20], [-0.05, 0.85]]])
def test_affine_identity_propagation_has_unit_normalization_at_finite_temperature(J):
    state = state_for_J(J)
    state["times"], state["weights"] = np.zeros(1), np.ones(1)
    beta = 5.0
    actual = dense_correlation(state, tau_grid=np.array([0.0, 0.3]), beta=beta, eta=0.6)
    expected = (
        _activity_from_alpha(np.outer(state["dip"], state["dip"]))
        * actual.partition_function
    )
    np.testing.assert_allclose(actual.raw_correlation, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ht", [False, True])
def test_separable_nonorthogonal_j_factorized_matches_dense(ht):
    state = state_for_J([[1.3]], ht)
    tau, beta, eta = np.array([-0.3, 0.0, 0.4]), 5.0, 0.6
    data = _factorized_tau_data_from_dense_state(state, 1 / beta)
    factorized = factorized_correlation(data, tau_grid=tau, eta=eta, include_ht=ht)
    dense = dense_correlation(state, tau_grid=tau, beta=beta, eta=eta, include_ht=ht)
    np.testing.assert_allclose(
        dense.raw_correlation, factorized.raw_correlation, rtol=1e-11, atol=1e-12
    )
