"""Scalar line-shape windows for linear Fourier acquisition.

This module has no molecular, spectroscopy, INI, or execution dependencies.
It does not transform data, choose grids, or broaden detected intensities.
"""
from __future__ import annotations

import numpy as np


def fourier_lineshape_window(times, *, kind: str, hwhm: float) -> np.ndarray:
    """Return a real window with the requested spectral HWHM.

    ``times`` are measured from the physical zero of the Fourier coordinate,
    not the midpoint of its sampled range. Times and angular-frequency HWHM
    must use reciprocal units (atomic time and Hartree with hbar=1 in ARIES).
    Unit conversion and Fourier-coordinate validation belong to the caller.

    Lorentzian: exp(-hwhm*abs(t)).
    Gaussian: exp(-(hwhm*t)**2/(4*log(2))).

    Both correspond to unit-area spectral convolution kernels under the
    usual Fourier convolution convention. This is a linear-response window,
    distinct from incoherent broadening of discrete transition strengths.
    The caller applies it before any subsequent nonlinear detection. It
    cannot compensate for insufficient time/frequency coverage. Zero width
    returns the identity window; inputs are never modified.
    """
    with np.errstate(under='ignore'):
        return np.asarray(np.exp(_fourier_lineshape_log_window(times, kind=kind, hwhm=hwhm)))


def _fourier_lineshape_log_window(times, *, kind: str, hwhm: float) -> np.ndarray:
    """Combined scalar exponents avoid separately overflowing other factors."""
    if kind not in {'lorentzian', 'gaussian'}:
        raise ValueError('line shape must be lorentzian or gaussian')
    values = np.asarray(times)
    width = np.asarray(hwhm)
    if np.iscomplexobj(values) or np.iscomplexobj(width) or width.ndim != 0:
        raise ValueError('times must be real and HWHM must be a real scalar')
    values = np.asarray(values, dtype=float)
    gamma = float(width)
    if not np.isfinite(values).all() or not np.isfinite(gamma) or gamma < 0:
        raise ValueError('times must be finite and HWHM finite and nonnegative')
    if gamma == 0:
        return np.zeros_like(values)
    with np.errstate(over='ignore', under='ignore'):
        scaled = gamma*np.abs(values)
        exponent = scaled if kind == 'lorentzian' else scaled**2/(4*np.log(2))
        return -exponent
