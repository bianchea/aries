"""Stable thermal Gaussian states shared by all dense temperatures."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ThermalGaussianState:
    omega: np.ndarray
    q: np.ndarray
    precision_diag: np.ndarray
    precision_cross: np.ndarray
    log_normalization: complex


def _thermal_coefficients_from_q(q, omega):
    """Evaluate Mehler coefficients for one marker or a marker batch."""

    denominator = (1.0 - q) * (1.0 + q)
    omega_values = omega if q.ndim == 1 else omega[None, :]
    precision_diag = omega_values * (1.0 + q * q) / denominator
    precision_cross = 2.0 * omega_values * q / denominator
    log_normalization = 0.5 * np.sum(
        np.log(omega_values) - np.log(np.pi) - np.log(denominator), axis=-1
    )
    return precision_diag, precision_cross, log_normalization


def build_thermal_state_from_q(q, omega):
    omega = np.asarray(omega, dtype=float).reshape(-1)
    q = np.asarray(q, dtype=np.complex128).reshape(-1)
    if q.shape != omega.shape:
        raise ValueError("thermal q and omega must have the same shape")
    if np.any(omega <= 0.0):
        raise ValueError("thermal frequencies must be positive")
    if np.any(np.abs(q) >= 1.0):
        raise ValueError("thermal marker magnitude must be smaller than one")

    precision_diag, precision_cross, log_normalization = (
        _thermal_coefficients_from_q(q, omega)
    )
    return ThermalGaussianState(
        omega=omega,
        q=q,
        precision_diag=precision_diag,
        precision_cross=precision_cross,
        log_normalization=complex(log_normalization),
    )


def build_thermal_state(beta, omega):
    omega = np.asarray(omega, dtype=float).reshape(-1)
    if np.isfinite(beta):
        if float(beta) <= 0.0:
            raise ValueError("dense thermal beta must be positive")
        q = np.exp(-float(beta) * omega)
    else:
        q = np.zeros_like(omega)
    return build_thermal_state_from_q(q, omega)


def build_initial_marker_state(beta, omega, z_final, left_time, right_time):
    """Build the initial trace marker paired with a final tau marker.

    The product of the initial and final marker magnitudes is the physical
    Boltzmann factor.  At zero temperature this marker is identically zero,
    so the same contraction formulas reduce smoothly to the ground state.
    """

    omega = np.asarray(omega, dtype=float).reshape(-1)
    if np.isfinite(beta):
        boltzmann = np.exp(-float(beta) * omega)
    else:
        boltzmann = np.zeros_like(omega)
    z_final = np.asarray(z_final, dtype=np.complex128).reshape(-1)
    phase = np.exp(1j * omega * (float(left_time) - float(right_time)))
    marker = np.zeros_like(z_final)
    nonzero = boltzmann != 0.0
    marker[nonzero] = boltzmann[nonzero] * phase[nonzero] / z_final[nonzero]
    return build_thermal_state_from_q(marker, omega)


def build_initial_marker_numerator(omega, boltzmann, left_time, right_time):
    """Prepare the initial thermal numerator once for an electronic-time pair."""
    omega = np.asarray(omega, dtype=float).reshape(-1)
    boltzmann = np.asarray(boltzmann, dtype=float).reshape(-1)
    if boltzmann.shape != omega.shape:
        raise ValueError("Boltzmann factors and omega must have the same shape")
    if np.any(omega <= 0.0):
        raise ValueError("thermal frequencies must be positive")
    phase = np.exp(1j * omega * (float(left_time) - float(right_time)))
    return boltzmann * phase


def build_initial_marker_state_batch(omega, numerator, z_final):
    """Build thermal states for a tau tile from a precomputed numerator."""
    omega = np.asarray(omega, dtype=float).reshape(-1)
    numerator = np.asarray(numerator, dtype=np.complex128).reshape(-1)
    z_final = np.asarray(z_final, dtype=np.complex128)
    if z_final.ndim != 2 or z_final.shape[1] != omega.size:
        raise ValueError("batched final markers must have shape (batch, modes)")
    if numerator.shape != omega.shape:
        raise ValueError("initial marker numerator and omega must have the same shape")
    if np.any(omega <= 0.0):
        raise ValueError("thermal frequencies must be positive")

    q = np.zeros_like(z_final)
    nonzero = numerator != 0.0
    q[:, nonzero] = numerator[None, nonzero] / z_final[:, nonzero]
    if np.any(np.abs(q) >= 1.0):
        raise ValueError("thermal marker magnitude must be smaller than one")

    precision_diag, precision_cross, log_normalization = (
        _thermal_coefficients_from_q(q, omega)
    )
    return [
        ThermalGaussianState(
            omega=omega,
            q=q[index],
            precision_diag=precision_diag[index],
            precision_cross=precision_cross[index],
            log_normalization=complex(log_normalization[index]),
        )
        for index in range(z_final.shape[0])
    ]


__all__ = [
    "ThermalGaussianState",
    "build_thermal_state",
    "build_thermal_state_from_q",
    "build_initial_marker_state",
    "build_initial_marker_numerator",
    "build_initial_marker_state_batch",
]
