"""Analytical checks of native phase, channel combination and real-part operators."""

import numpy as np
import pytest

from tests.helpers.native_response import absorptive as _assemble


# ---- Case A: Equal-phase constructive signal -------------------------------

def test_absorptive_equal_phase_constructive():
    A = np.array([[2.0 + 3.0j, -1.0 + 1.0j],
                   [0.5 - 2.0j, 4.0 + 0.0j]], dtype=complex)
    s_abs = _assemble(A, A)
    expected = 2.0 * np.real(A)
    np.testing.assert_allclose(s_abs, expected, rtol=1e-14, atol=1e-15)
    assert s_abs.dtype.kind == "f"


# ---- Case B: Opposite-phase cancellation -----------------------------------

def test_absorptive_opposite_phase_cancellation():
    A = np.array([[1.5 + 0.8j, -2.3 + 4.1j],
                   [0.0 + 3.7j, 5.2 - 1.9j]], dtype=complex)
    s_abs = _assemble(A, -A)
    np.testing.assert_allclose(s_abs, np.zeros_like(A, dtype=float), atol=1e-15)


# ---- Case C: Explicit global phases ----------------------------------------

def _make_test_pattern():
    return np.array([[0.5 + 0.2j, 0.3 - 0.4j],
                      [0.1 + 0.6j, 0.7 + 0.3j]], dtype=complex)


def test_absorptive_with_rephasing_phase():
    S_R = _make_test_pattern()
    S_NR = _make_test_pattern() * 0.5
    phi_R = np.pi / 2
    s_abs = _assemble(S_R, S_NR, phi_R=phi_R)
    expected = np.real(np.exp(1j * phi_R) * S_R + S_NR)
    np.testing.assert_allclose(s_abs, expected, rtol=1e-14, atol=1e-15)


def test_absorptive_with_nonrephasing_phase():
    S_R = _make_test_pattern()
    S_NR = _make_test_pattern()
    phi_NR = np.pi / 4
    s_abs = _assemble(S_R, S_NR, phi_NR=phi_NR)
    expected = np.real(S_R + np.exp(1j * phi_NR) * S_NR)
    np.testing.assert_allclose(s_abs, expected, rtol=1e-14, atol=1e-15)


def test_absorptive_with_both_phases():
    rng = np.random.default_rng(42)
    S_R = rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5))
    S_NR = rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5))
    phi_R, phi_NR = np.pi / 3, -np.pi / 6
    s_abs = _assemble(S_R, S_NR, phi_R=phi_R, phi_NR=phi_NR)
    expected = np.real(np.exp(1j * phi_R) * S_R + np.exp(1j * phi_NR) * S_NR)
    np.testing.assert_allclose(s_abs, expected, rtol=1e-14, atol=1e-15)


def test_absorptive_phase_identity():
    rng = np.random.default_rng(43)
    S_R = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    S_NR = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    theta = 0.7
    s_abs = _assemble(S_R, S_NR, phi_R=theta, phi_NR=theta)
    expected = np.real(np.exp(1j * theta) * (S_R + S_NR))
    np.testing.assert_allclose(s_abs, expected, rtol=1e-14, atol=1e-15)


def test_absorptive_is_always_real():
    rng = np.random.default_rng(45)
    S_R = rng.normal(size=(8, 10)) + 1j * rng.normal(size=(8, 10))
    S_NR = rng.normal(size=(8, 10)) + 1j * rng.normal(size=(8, 10))
    s_abs = _assemble(S_R, S_NR)
    assert s_abs.dtype.kind == "f"
    assert not np.any(np.iscomplex(s_abs))


def test_absorptive_default_phase_equals_plain_sum():
    rng = np.random.default_rng(46)
    S_R = rng.normal(size=(6, 7)) + 1j * rng.normal(size=(6, 7))
    S_NR = rng.normal(size=(6, 7)) + 1j * rng.normal(size=(6, 7))
    s_abs = _assemble(S_R, S_NR)
    expected = np.real(S_R + S_NR)
    np.testing.assert_allclose(s_abs, expected, rtol=1e-14, atol=1e-15)


def test_absorptive_linearity():
    A1 = np.array([[1.0 + 2.0j, 3.0 - 1.0j]])
    A2 = np.array([[2.0 - 1.0j, 0.0 + 4.0j]])
    B1 = np.array([[-1.0 + 1.0j, 2.0 + 3.0j]])
    B2 = np.array([[0.5 + 1.5j, -2.0 + 0.0j]])
    alpha, beta = 2.0, -3.0

    s_abs_combined = _assemble(alpha * A1 + beta * B1, alpha * A2 + beta * B2)
    s_abs_A = _assemble(A1, A2)
    s_abs_B = _assemble(B1, B2)
    expected = alpha * s_abs_A + beta * s_abs_B
    np.testing.assert_allclose(s_abs_combined, expected, rtol=1e-14, atol=1e-15)
