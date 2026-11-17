"""The canonical affine relation between two harmonic normal-mode frames."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np


def harmonic_curvatures(frequencies):
    """Recover signed harmonic force constants from signed angular frequencies."""
    frequencies = np.asarray(frequencies, dtype=float)
    return np.sign(frequencies) * frequencies**2


def harmonic_stationary_shift(frequencies, gradient):
    """Return ``d=-F^{-1}g`` without hiding an unsupported flat direction."""
    frequencies = np.asarray(frequencies, dtype=float)
    gradient = np.asarray(gradient, dtype=float)
    if frequencies.ndim != 1 or gradient.shape != frequencies.shape:
        raise ValueError("frequencies and gradient must be matching vectors")
    if not np.all(np.isfinite(frequencies)) or not np.all(np.isfinite(gradient)):
        raise ValueError("frequencies and gradient must be finite")
    curvature = harmonic_curvatures(frequencies)
    curvature_tol = 100.0 * np.finfo(float).eps * max(
        1.0, float(np.max(np.abs(curvature), initial=0.0))
    )
    gradient_tol = 100.0 * np.finfo(float).eps * max(
        1.0, float(np.max(np.abs(gradient), initial=0.0))
    )
    flat = np.abs(curvature) <= curvature_tol
    unsupported = flat & (np.abs(gradient) > gradient_tol)
    if np.any(unsupported):
        indices = np.flatnonzero(unsupported).tolist()
        raise ValueError(
            "cannot recenter a harmonic mode with negligible curvature and "
            f"nonzero gradient (mode indices {indices})"
        )
    shift = np.zeros_like(gradient)
    shift[~flat] = -gradient[~flat] / curvature[~flat]
    return shift


def harmonic_relaxation_energy(frequencies, gradient):
    """Return the quadratic energy change from the expansion point to its stationary point."""
    gradient = np.asarray(gradient, dtype=float)
    return 0.5 * float(gradient @ harmonic_stationary_shift(frequencies, gradient))


def recenter_harmonic_transform(raw_transform, initial_shift, target_shift):
    """Translate a raw endpoint-coordinate relation to its stationary centers."""
    initial_shift = np.asarray(initial_shift, dtype=float)
    target_shift = np.asarray(target_shift, dtype=float)
    if initial_shift.shape != raw_transform.K.shape or target_shift.shape != raw_transform.K.shape:
        raise ValueError("stationary shifts must match the transform mode count")
    return HarmonicTransform(
        raw_transform.omega_initial,
        raw_transform.omega_target,
        raw_transform.J,
        raw_transform.K + raw_transform.J @ target_shift - initial_shift,
    )


def target_gap_derivative(transform, initial_gradient=None, target_gradient=None):
    """Return ``d(V_target - V_initial)/dQ_target`` at ``Q_target = 0``.

    Gradients are expressed in their respective normal-coordinate frames.
    This follows directly from ``Q_initial = J @ Q_target + K`` and uses the
    signed curvature convention ``sign(omega) * omega**2``.
    """
    n_modes = transform.K.size
    initial_gradient = (
        np.zeros(n_modes)
        if initial_gradient is None
        else np.asarray(initial_gradient, dtype=float)
    )
    target_gradient = (
        np.zeros(n_modes)
        if target_gradient is None
        else np.asarray(target_gradient, dtype=float)
    )
    if initial_gradient.shape != (n_modes,) or target_gradient.shape != (n_modes,):
        raise ValueError("normal-coordinate gradients must match the transform mode count")
    if not np.all(np.isfinite(initial_gradient)) or not np.all(np.isfinite(target_gradient)):
        raise ValueError("normal-coordinate gradients must be finite")
    return target_gradient - transform.J.T @ (
        initial_gradient
        + harmonic_curvatures(transform.omega_initial) * transform.K
    )


@dataclass(frozen=True)
class HarmonicTransform:
    """Atomic-unit harmonic data with ``Q_initial = J @ Q_target + K``.

    Frequencies may be signed; individual spectral methods decide whether
    imaginary modes are admissible. J must be nonsingular, not orthogonal.
    Arrays are copied and made read-only so validation cannot be invalidated.
    """

    omega_initial: np.ndarray
    omega_target: np.ndarray
    J: np.ndarray
    K: np.ndarray
    convention: ClassVar[str] = "Q_initial = J @ Q_target + K"

    def __post_init__(self):
        for name in ("omega_initial", "omega_target", "J", "K"):
            value = np.asarray(getattr(self, name))
            if np.iscomplexobj(value):
                raise ValueError(f"{name} must be real")
            value = np.array(value, dtype=float, copy=True)
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must contain finite values")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        n = self.omega_initial.size
        if n == 0 or self.omega_initial.shape != (n,):
            raise ValueError("omega_initial must be a nonempty vector")
        for name, shape in (("omega_target", (n,)), ("J", (n, n)), ("K", (n,))):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        if not np.isfinite(self.condition_number) or self.condition_number > 1e12:
            raise ValueError(
                "J must be nonsingular and numerically well conditioned (cond <= 1e12)"
            )

    @classmethod
    def from_arrays(cls, omega_initial, omega_target, J, K):
        return cls(omega_initial, omega_target, J, K)

    @property
    def condition_number(self):
        return float(np.linalg.cond(self.J))

    @property
    def abs_det_J(self):
        return float(abs(np.linalg.det(self.J)))

    @property
    def orthogonality_residual(self):
        return float(np.linalg.norm(self.J.T @ self.J - np.eye(self.K.size)))

    def inverse(self):
        """Exchange initial/target frames using solves, including translation."""
        return type(self)(
            self.omega_target,
            self.omega_initial,
            np.linalg.solve(self.J, np.eye(self.K.size)),
            -np.linalg.solve(self.J, self.K),
        )

    def to_arrays(self):
        return {
            name: getattr(self, name).copy()
            for name in ("omega_initial", "omega_target", "J", "K")
        } | {"convention": self.convention}

    def to_npz(self, path):
        np.savez(path, **self.to_arrays())

    @classmethod
    def from_npz(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["convention"].item()) != cls.convention:
                raise ValueError("unsupported harmonic coordinate convention")
            return cls(
                *(data[name] for name in ("omega_initial", "omega_target", "J", "K"))
            )
