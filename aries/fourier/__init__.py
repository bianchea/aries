"""Fourier grids, windows and single-axis transforms for response operators."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np


class FourierError(Exception):
    pass


class WindowKind(str, Enum):
    NONE = "none"
    HANN = "hann"
    HAMMING = "hamming"
    BLACKMAN = "blackman"
    EXPONENTIAL = "exponential"


class Normalization(str, Enum):
    NONE = "none"
    ORTHO = "ortho"
    DT = "dt"


@dataclass(frozen=True)
class WindowSpec:
    kind: WindowKind = WindowKind.NONE
    parameter: float | None = None

    def apply(self, array: np.ndarray, axis: int) -> np.ndarray:
        n = array.shape[axis]
        if self.kind == WindowKind.NONE:
            return array
        w = np.ones(n)
        if self.kind == WindowKind.HANN:
            w = 0.5 * (1 - np.cos(2 * np.pi * np.arange(n) / (n - 1)))
        elif self.kind == WindowKind.HAMMING:
            w = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / (n - 1))
        elif self.kind == WindowKind.BLACKMAN:
            w = (0.42 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))
                 + 0.08 * np.cos(4 * np.pi * np.arange(n) / (n - 1)))
        elif self.kind == WindowKind.EXPONENTIAL:
            if self.parameter is None or self.parameter <= 0:
                raise FourierError("exponential window requires positive damping")
            t = np.linspace(0, self.parameter, n)
            w = np.exp(-t)
        shape = [1] * array.ndim
        shape[axis] = n
        return array * w.reshape(tuple(shape))


@dataclass(frozen=True)
class FourierAxisSpec:
    axis: int
    sign: Literal[-1, +1]
    window: WindowSpec | None = None
    zero_padding: int | None = None
    normalization: Normalization = Normalization.NONE

    def __post_init__(self) -> None:
        if self.sign not in (-1, +1):
            raise FourierError(f"Fourier sign must be -1 or +1, got {self.sign}")


def _fourier_1d(
    data: np.ndarray,
    t_axis: np.ndarray,
    axis_spec: FourierAxisSpec,
    array_axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = data.shape[array_axis]
    dt = float(t_axis[1] - t_axis[0])

    if not np.allclose(np.diff(t_axis), dt, rtol=1e-10):
        raise FourierError(f"axis {axis_spec.axis} is not uniformly spaced")

    result = np.asarray(data, dtype=complex).copy()

    if axis_spec.window:
        result = axis_spec.window.apply(result, array_axis)

    n_total = n
    if axis_spec.zero_padding:
        pad = [(0, 0)] * result.ndim
        pad[array_axis] = (0, axis_spec.zero_padding)
        result = np.pad(result, pad, mode="constant", constant_values=0.0)
        n_total = n + axis_spec.zero_padding

    if axis_spec.sign == -1:
        transformed = np.fft.fft(result, n=n_total, axis=array_axis)
    else:
        # sign=+1: forward transform with exp(+i*omega*t)
        # ifft computes (1/n)*sum x_j * exp(+2πi*j*k/n)
        # so ifft * n = sum x_j * exp(+2πi*j*k/n)
        transformed = np.fft.ifft(result, n=n_total, axis=array_axis) * n_total

    if axis_spec.normalization == Normalization.DT:
        transformed *= dt
    elif axis_spec.normalization == Normalization.ORTHO:
        transformed /= np.sqrt(n_total)

    freq = 2.0 * np.pi * np.fft.fftfreq(n_total, d=dt)

    return transformed, freq
