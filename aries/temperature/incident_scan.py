"""Shared branch weights for incident-frequency and electronic-damping scans."""

import numpy as np


def validate_frequency_shifts(frequency_shifts):
    """Validate and return a one-dimensional incident-frequency shift array."""

    shifts = np.asarray(frequency_shifts, dtype=float)
    if shifts.ndim != 1 or shifts.size == 0:
        raise ValueError(
            "incident frequency shifts must be a non-empty one-dimensional array"
        )
    if not np.all(np.isfinite(shifts)):
        raise ValueError("incident frequency shifts must be finite")
    return shifts


def _validate_damping_shifts(damping_shifts, shape):
    if np.iscomplexobj(damping_shifts):
        raise ValueError("damping shifts must be real")
    damping = np.asarray(damping_shifts, dtype=float)
    if damping.shape != shape or not np.all(np.isfinite(damping)) or np.any(damping < 0):
        raise ValueError("damping shifts must be finite, non-negative and match the frequency channels")
    return damping


def build_branch_phases(frequency_shifts, times, damping_shifts=None):
    """Return ``exp((i*delta_omega - delta_gamma)*t)`` for each channel.

    Damping shifts are relative to gamma_min; the reference quadrature
    already contains exp(-gamma_min*t). All inputs use atomic units.
    """

    shifts = validate_frequency_shifts(frequency_shifts)
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("branch times must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(times)):
        raise ValueError("branch times must be finite")
    exponent = 1j * shifts[:, np.newaxis] * times[np.newaxis, :]
    if damping_shifts is not None:
        damping = _validate_damping_shifts(damping_shifts, shifts.shape)
        exponent -= damping[:, np.newaxis] * times[np.newaxis, :]
    return np.exp(exponent)


def validate_branch_phases(branch_phases, n_time):
    """Validate an externally prepared ``(frequency, time)`` phase array."""

    phases = np.asarray(branch_phases, dtype=np.complex128)
    if phases.ndim != 2 or phases.shape[0] < 1 or phases.shape[1] != int(n_time):
        raise ValueError(
            "incident phase corrections must have shape "
            "(n_incident_frequencies, n_time)"
        )
    if not np.all(np.isfinite(phases)):
        raise ValueError("incident phase corrections must be finite")
    return phases


def pair_phases(branch_phases, left_slice, right_slice):
    """Construct ``phase(left) * phase(right).conj()`` for a time-pair tile."""

    if branch_phases is None:
        return None
    phases = np.asarray(branch_phases, dtype=np.complex128)
    return (
        phases[:, left_slice, np.newaxis]
        * phases[:, np.newaxis, right_slice].conj()
    )


def pair_phase_vector(frequency_shifts, left_time, right_time, damping_shifts=None):
    """Frequency uses t_left-t_right; damping uses t_left+t_right."""

    shifts = validate_frequency_shifts(frequency_shifts)
    exponent = 1j * shifts * (float(left_time) - float(right_time))
    if damping_shifts is not None:
        damping = _validate_damping_shifts(damping_shifts, shifts.shape)
        exponent -= damping * (float(left_time) + float(right_time))
    return np.exp(exponent)


def contract_time_pairs(values, incident_pair_phases=None):
    """Sum the last two time axes, optionally retaining a frequency axis."""

    values = np.asarray(values)
    if values.ndim < 2:
        raise ValueError("time-pair values must have at least two dimensions")
    if incident_pair_phases is None:
        return np.sum(values, axis=(-2, -1))
    phases = np.asarray(incident_pair_phases, dtype=np.complex128)
    if phases.ndim != 3 or phases.shape[-2:] != values.shape[-2:]:
        raise ValueError(
            "incident pair phases must have shape "
            "(n_incident_frequencies, n_left_times, n_right_times)"
        )
    return np.einsum(
        "flr,...lr->f...",
        phases,
        values,
        optimize=True,
    )


__all__ = [
    "build_branch_phases",
    "contract_time_pairs",
    "pair_phase_vector",
    "pair_phases",
    "validate_branch_phases",
    "validate_frequency_shifts",
]
