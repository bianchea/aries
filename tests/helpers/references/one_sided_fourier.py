"""Spectroscopy-neutral one-sided Fourier transform.

Implements the damped one-sided Fourier integral:

    F(ω) = ∫_{t₀}^{t_max} dt exp( (is ω - Γ) t ) f(t)

using trapezoidal quadrature. No molecular or oracle calls.
"""
from __future__ import annotations

import numpy as np


def one_sided_fourier(
    signal: np.ndarray,
    time: np.ndarray,
    frequency: np.ndarray | float,
    sign: int = 1,
    damping: float = 0.0,
) -> np.ndarray:
    """One-sided damped Fourier transform via trapezoidal rule.

    Args:
        signal: Time-domain data. Shape (n_t, ...) — first axis is time.
        time: 1-D time grid, length n_t, must be strictly increasing.
        frequency: Frequency or frequency grid (scalar or 1-D array).
        sign: Sign convention: +1 → exp(+i ω t), -1 → exp(-i ω t).
        damping: Damping constant Γ ≥ 0.  exp(-Γ t) is applied.

    Returns:
        Complex frequency-domain data.  Shape (n_freq, ...) where
        ... are the non-time axes of the signal.
    """
    time = np.asarray(time, dtype=float)
    if time.ndim != 1:
        raise ValueError("time must be 1-D")
    if time.size < 2 or np.any(np.diff(time) <= 0):
        raise ValueError("time must have ≥2 points and be strictly increasing")

    frequency = np.asarray(frequency, dtype=float).reshape(-1)
    if frequency.ndim != 1:
        raise ValueError("frequency must be scalar or 1-D")

    signal = np.asarray(signal, dtype=complex)
    if signal.shape[0] != time.size:
        raise ValueError(f"signal first axis ({signal.shape[0]}) must match time ({time.size})")

    if damping < 0:
        raise ValueError("damping must be non-negative")

    # Weight matrix: (n_freq, n_t)
    exponent = 1j * sign * np.outer(frequency, time) - damping * time[np.newaxis, :]
    weight = np.exp(exponent)

    # Trapezoidal integration: ∫ dt weight(ω, t) * signal(t, ...)
    dt = np.diff(time)
    w_dt = np.zeros(time.size)
    w_dt[0] = 0.5 * dt[0]
    w_dt[-1] = 0.5 * dt[-1]
    w_dt[1:-1] = 0.5 * (dt[:-1] + dt[1:])

    # Contract time axis: einsum 'ft,f... -> f...' or 'ft,t... -> f...'
    weighted = weight * w_dt[np.newaxis, :]  # (n_freq, n_t)
    result = np.einsum("ft,t...->f...", weighted, signal)

    if result.shape[0] == 1:
        return result.reshape(result.shape[1:])
    return result
