from dataclasses import dataclass

import numpy as np

from ..core import final_tau_markers, partition_function_from_boltzmann


@dataclass(frozen=True)
class ThermalMarkerBatch:
    omega: np.ndarray
    tau: np.ndarray
    z_final: np.ndarray
    diag_final: np.ndarray
    cross_final: np.ndarray
    log_prefactor_final: np.ndarray
    boltzmann: np.ndarray


def _safe_boltzmann(omega, beta):
    beta = float(beta)
    omega = np.asarray(omega, dtype=float)
    if not np.isfinite(beta):
        return np.zeros_like(omega)
    return np.exp(-beta * omega)


def thermal_partition_function(omega, beta):
    q = _safe_boltzmann(omega, beta)
    return partition_function_from_boltzmann(q)


def _thermal_blocks(omega, s, *, singular_tolerance=1.0e-13):
    denom = 1.0 - s * s
    if np.any(np.abs(denom) <= singular_tolerance):
        raise ValueError(
            "dense Fourier thermal marker is singular; use a positive eta "
            "regularization or avoid tau points where z^2 = 1"
        )
    diag = omega[np.newaxis, :] * (1.0 + s * s) / denom
    cross = -2.0 * omega[np.newaxis, :] * s / denom
    log_pref = 0.5 * np.sum(
        np.log(omega[np.newaxis, :]) - np.log(np.pi) - np.log(denom),
        axis=1,
    )
    return diag, cross, log_pref


def build_thermal_marker_batch(omega, beta, eta, tau):
    omega = np.asarray(omega, dtype=float).reshape(-1)
    tau = np.asarray(tau, dtype=float).reshape(-1)
    if omega.size == 0:
        raise ValueError("omega must contain at least one vibrational mode")
    if np.any(omega <= 0.0):
        raise ValueError("dense Fourier requires positive ground-state frequencies")
    eta = float(eta)
    if eta <= 0.0:
        raise ValueError(
            "dense Fourier requires positive eta regularization for the dense "
            "harmonic marker representation"
        )
    beta = float(beta)
    if np.isfinite(beta) and not (0.0 <= eta < beta):
        raise ValueError("dense Fourier eta must satisfy 0 <= eta < beta")

    z_final = final_tau_markers(omega, tau, eta)
    diag_final, cross_final, log_final = _thermal_blocks(omega, z_final)
    return ThermalMarkerBatch(
        omega=omega,
        tau=tau,
        z_final=z_final,
        diag_final=diag_final,
        cross_final=cross_final,
        log_prefactor_final=log_final,
        boltzmann=_safe_boltzmann(omega, beta),
    )
