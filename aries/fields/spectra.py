"""Fourier operations on prepared optical fields."""

from math import ceil, pi

import numpy as np
from ..temporal.transforms import quadrature_fourier_axis


def positive_field_spectrum(field, frequencies, support, *, window=(), order=32):
    """Integrate one positive-frequency field component on its finite support.

    The field-only transform is panelized so each Gauss-Legendre panel resolves
    at most one carrier-beat cycle over the requested frequency coordinates.
    The supplied order remains a per-panel tolerance choice; molecular
    quadrature rules are unaffected.
    """
    from .specs import FieldComponent, FieldKind

    frequencies = np.asarray(frequencies, float)
    lower, upper = map(float, support)
    if window:
        lower, upper = max(lower, window[0]), min(upper, window[1])
    if lower == upper and support[0] == support[1]:
        return field.evaluate(lower, FieldComponent.POSITIVE) * np.exp(
            1j * frequencies * lower)
    if lower >= upper:
        return np.zeros_like(frequencies, dtype=complex)

    kind = getattr(field.kind, "value", field.kind)
    carrier = (float(field.carrier_frequency)
               if kind in {FieldKind.GAUSSIAN.value, FieldKind.MONOCHROMATIC.value}
               else 0.0)
    beat = (np.abs(frequencies - carrier) if carrier else
            np.abs(frequencies))
    phase_span = float(np.max(beat, initial=0.0)) * (upper - lower)
    panel_count = max(1, ceil(phase_span / (2 * pi)))

    nodes, weights = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(lower, upper, panel_count + 1)
    result = np.zeros_like(frequencies, dtype=complex)
    for left, right in zip(edges[:-1], edges[1:]):
        half_width = (right - left) / 2
        times = (left + right) / 2 + half_width * nodes
        values = field.evaluate(times, FieldComponent.POSITIVE)
        result += quadrature_fourier_axis(
            values * weights * half_width, times, frequencies)
    return result
