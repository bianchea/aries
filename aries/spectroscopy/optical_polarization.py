"""Spectroscopy-neutral polarization and transverse-geometry primitives.

This leaf module has no parser, molecular-model, response, or measurement
dependencies.  Both compact optical specifications and spontaneous
scattering build on these same definitions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np


class OpticalSpecificationError(ValueError):
    pass


_AXES = {
    "X": np.array([1.0, 0.0, 0.0]),
    "Y": np.array([0.0, 1.0, 0.0]),
    "Z": np.array([0.0, 0.0, 1.0]),
}


def direction_vector(symbol):
    if symbol is None or not str(symbol).strip():
        return None
    match = re.fullmatch(r"([+-])([XYZ])", str(symbol).strip().upper())
    if not match:
        raise OpticalSpecificationError(
            "direction must be one of +X,-X,+Y,-Y,+Z,-Z")
    return (1 if match.group(1) == "+" else -1) * _AXES[match.group(2)].copy()


def _unit_direction(direction):
    if np.iscomplexobj(direction):
        if np.any(np.abs(np.imag(direction)) > 1e-12):
            raise OpticalSpecificationError("propagation direction must be real")
        direction = np.real(direction)
    vector = np.asarray(direction, float)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise OpticalSpecificationError(
            "propagation direction must be nonzero and finite")
    return vector / norm


def transverse_projector(direction):
    k = _unit_direction(direction)
    return np.eye(3) - np.outer(k, k)


def transverse_basis(direction):
    """Return a deterministic right-handed basis with ``e1 x e2 = k``."""
    k = _unit_direction(direction)
    reference = next(axis for axis in (_AXES["X"], _AXES["Y"], _AXES["Z"])
                     if abs(np.dot(axis, k)) < 0.9)
    e1 = reference - np.dot(reference, k) * k
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(k, e1)
    return e1.astype(complex), e2.astype(complex)


@dataclass(frozen=True)
class PolarizationState:
    symbol: str
    direction: np.ndarray | None = None
    vector: np.ndarray | None = None
    projector: np.ndarray | None = None
    mixture: tuple[tuple[float, np.ndarray], ...] = ()

    @property
    def coherent(self):
        return self.vector is not None

    @property
    def incoherent(self):
        return not self.coherent


def polarization_state(symbol, direction=None, *, role="input"):
    symbol = str(symbol).strip().upper()
    if symbol not in {"X", "Y", "Z", "R", "L", "U"}:
        raise OpticalSpecificationError(
            "polarization must be X, Y, Z, R, L, or U")
    k = None if direction is None else _unit_direction(direction)
    if symbol in _AXES:
        vector = _AXES[symbol].astype(complex)
        if k is not None and abs(np.dot(vector.real, k)) > 1e-12:
            raise OpticalSpecificationError(
                f"linear polarization {symbol} is not transverse to propagation direction")
        return PolarizationState(symbol, k, vector)
    if k is None:
        raise OpticalSpecificationError(
            f"polarization {symbol} requires a propagation/collection direction")
    projector = transverse_projector(k)
    e1, e2 = transverse_basis(k)
    if symbol == "U":
        weight = 0.5 if role == "input" else 1.0
        return PolarizationState(symbol, k, None, projector,
                                 ((weight, e1), (weight, e2)))
    # Looking along +k, in the direction of propagation:
    # R=(e1-i*e2)/sqrt(2), L=(e1+i*e2)/sqrt(2).
    sign = -1 if symbol == "R" else 1
    vector = (e1 + sign * 1j * e2) / math.sqrt(2)
    return PolarizationState(symbol, k, vector)


__all__ = (
    "OpticalSpecificationError", "PolarizationState", "direction_vector",
    "transverse_projector", "transverse_basis", "polarization_state",
)
