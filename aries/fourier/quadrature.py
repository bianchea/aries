"""Explicit-grid quadrature and selected-frequency transforms.

These numerical primitives are shared by temporal execution and the
molecular time-action API. Physical domains and signs are supplied by callers.
"""
import numpy as np
from scipy.integrate import trapezoid


def trapezoid_weights(times):
    """Weights for an explicit nonuniform grid, in declared point order."""
    times = np.asarray(times, float)
    if times.ndim != 1 or len(times) < 2:
        raise ValueError("integration grid requires at least two points")
    weights = np.zeros_like(times)
    deltas = np.diff(times)
    weights[:-1] += .5 * deltas
    weights[1:] += .5 * deltas
    return weights


def integrate_axis(values, times, *, axis=0, weights=None):
    """Integrate a sampled grid, or contract a supplied frozen quadrature."""
    if weights is None:
        return trapezoid(values, times, axis=axis)
    moved = np.moveaxis(np.asarray(values), axis, 0)
    return np.tensordot(weights, moved, axes=(0, 0))


def fourier_axis(values, times, frequencies, *, axis=0, sign=1,
                 damping=0.0, prefactor=1.0, weights=None):
    """Selected-frequency transform on a physical source grid.

    Supplied weights use a matrix contraction, avoiding a frequency/time/tensor
    temporary. The sampled-grid path preserves adjacent-panel summation order.
    """
    if sign not in (-1, 1):
        raise ValueError('one-sided Fourier sign must be +/-1')
    times, frequencies = np.asarray(times, float), np.asarray(frequencies, float)
    values = np.moveaxis(np.asarray(values, complex), axis, 0)
    if times.ndim != 1 or frequencies.ndim != 1 or len(values) != len(times):
        raise ValueError('Fourier source and coordinate axes are inconsistent')
    phase = np.exp((1j * sign * frequencies[:, None] - damping) * times[None, :])
    if weights is None:
        transformed = prefactor * integrate_axis(
            phase[(...,) + (None,) * (values.ndim - 1)] * values[None, ...],
            times, axis=1)
    else:
        weights = np.asarray(weights, float)
        if weights.shape != times.shape:
            raise ValueError('Fourier weights must match the source grid')
        transformed = prefactor * np.tensordot(
            phase * weights[None, :], values, axes=(1, 0))
    return np.moveaxis(transformed, 0, axis)
