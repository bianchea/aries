"""Linear RROA contractions for intensity-level correlation backends.

The Mehler/tau backends evaluate products of two transition-property tensors,
rather than transition amplitudes.  This module keeps the molecular Gaussian
calculation independent of the polarization setup by exposing the thirteen
standard Raman/ROA invariant channels.
"""

from functools import lru_cache

import numpy as np

from .intensities import IntensityGetter

ALPHA_CHANNELS = ("alpha2", "b_s_alph", "b_a_alph")
G_CHANNELS = ("alp_romG", "b_s_romG", "b_a_romG")
GCAL_CHANNELS = ("alp_calG", "b_s_calG", "b_a_calG")
A_CHANNELS = ("b_s_romA", "b_a_romA")
ACAL_CHANNELS = ("b_s_calA", "b_a_calA")
RROA_CHANNELS = ALPHA_CHANNELS + G_CHANNELS + A_CHANNELS + GCAL_CHANNELS + ACAL_CHANNELS


def property_data(data, name, n_modes, include_ht):
    """Return the FC vector and mode derivative for a named property."""

    keys = {
        "electric": ("dip", "ddip", 3),
        "magnetic": ("mdip", "dmdip", 3),
        "quadrupole": ("quad", "dquad", 6),
    }
    value_key, derivative_key, size = keys[name]
    if value_key not in data:
        raise ValueError(f"optical activity requires {value_key} data")
    value = np.asarray(data[value_key], dtype=np.complex128).reshape(-1)
    if value.shape != (size,):
        raise ValueError(f"{value_key} must have {size} components")
    derivative = np.zeros((size, int(n_modes)), dtype=np.complex128)
    if include_ht:
        if derivative_key not in data:
            raise ValueError(f"optical-activity FCHT requires {derivative_key} data")
        derivative = np.asarray(data[derivative_key], dtype=np.complex128)
        if derivative.shape != (size, int(n_modes)):
            raise ValueError(
                f"{derivative_key} must have shape ({size}, {int(n_modes)})"
            )
    return value, derivative


def endpoint_property_sets(data, n_modes, include_ht):
    electric = property_data(data, "electric", n_modes, include_ht)
    magnetic = property_data(data, "magnetic", n_modes, include_ht)
    quadrupole = property_data(data, "quadrupole", n_modes, include_ht)

    # Direct RROA amplitudes use a conjugated second transition property:
    # alpha = electric x electric*, G = electric x magnetic*, and likewise A.
    # The correlation kernels separately conjugate the complete right branch,
    # so endpoints 1 and 3 must already carry the conjugated property here.
    electric_c = tuple(value.conj() for value in electric)
    magnetic_c = tuple(value.conj() for value in magnetic)
    quadrupole_c = tuple(value.conj() for value in quadrupole)
    return {
        "alpha": (electric, electric_c, electric, electric_c),
        "G": (electric, electric_c, electric, magnetic_c),
        "G_cal": (electric, electric_c, magnetic, electric_c),
        "A": (electric, electric_c, electric, quadrupole_c),
        "A_cal": (electric, electric_c, quadrupole, electric_c),
    }


def _alpha_like_channels(moment, names):
    moment = np.asarray(moment, dtype=np.complex128)
    trace = np.einsum("rrll...->...", moment, optimize=False)
    direct = np.einsum("rsrs...->...", moment, optimize=False)
    crossed = np.einsum("rssr...->...", moment, optimize=False)
    symmetric = 0.5 * (direct + crossed)
    antisymmetric = 0.5 * (direct - crossed)
    return {
        names[0]: trace / 9.0,
        names[1]: (3.0 * symmetric - trace) / 2.0,
        names[2]: 3.0 * antisymmetric / 2.0,
    }


@lru_cache(maxsize=2)
def _a_weights(calibrated):
    """Return linear alpha/A weights before frequency, 1/c, and Im."""

    symmetric = np.zeros((3, 3, 3, 6), dtype=np.complex128)
    antisymmetric = np.zeros_like(symmetric)
    eps = IntensityGetter._eps
    for r in range(3):
        for s in range(3):
            alpha = np.zeros((3, 3), dtype=np.complex128)
            alpha[r, s] = 1.0
            alpha_s = 0.5 * (alpha + alpha.T)
            alpha_a = 0.5 * (alpha - alpha.T)
            for left in range(3):
                for q in range(6):
                    compressed = np.zeros((3, 6), dtype=np.complex128)
                    if calibrated:
                        # A_cal is stored as (6, 3).
                        compressed = np.zeros((6, 3), dtype=np.complex128)
                        compressed[q, left] = 1.0
                    else:
                        compressed[left, q] = 1.0
                    full = IntensityGetter.as_rank3(compressed)
                    if calibrated:
                        eps_a = np.einsum("ikl,ljk->ij", eps, full)
                        a1_s = 0.5 * (eps_a + eps_a.T)
                        a1_a = 0.5 * (eps_a - eps_a.T)
                        eps_a = np.einsum("ijk,kll->ij", eps, full)
                    else:
                        eps_a = np.einsum("ikl,klj->ij", eps, full)
                        a1_s = 0.5 * (eps_a + eps_a.T)
                        a1_a = 0.5 * (eps_a - eps_a.T)
                        eps_a = np.einsum("ijk,lkl->ij", eps, full)
                    a2_a = 0.5 * (eps_a - eps_a.T)
                    symmetric[r, s, left, q] = 0.5j * np.einsum(
                        "ij,ij->", alpha_s, a1_s.conj()
                    )
                    antisymmetric[r, s, left, q] = 0.5j * np.einsum(
                        "ij,ij->", alpha_a, (a1_a + a2_a).conj()
                    )
    return symmetric, antisymmetric


def invariant_channels_from_property_moments(moments):
    """Contract five property fourth moments into the 13 invariant channels."""

    required = {"alpha", "G", "G_cal", "A", "A_cal"}
    if set(moments) != required:
        raise ValueError("property moments must contain alpha, G, G_cal, A, A_cal")
    channels = _alpha_like_channels(moments["alpha"], ALPHA_CHANNELS)
    channels.update(_alpha_like_channels(moments["G"], G_CHANNELS))
    channels.update(_alpha_like_channels(moments["G_cal"], GCAL_CHANNELS))
    for name, channel_names, calibrated in (
        ("A", A_CHANNELS, False),
        ("A_cal", ACAL_CHANNELS, True),
    ):
        moment = np.asarray(moments[name], dtype=np.complex128)
        if calibrated:
            moment = np.swapaxes(moment, 2, 3)
        weight_s, weight_a = _a_weights(calibrated)
        channels[channel_names[0]] = np.einsum(
            "rslq,rslq...->...", weight_s, moment, optimize=True
        )
        channels[channel_names[1]] = np.einsum(
            "rslq,rslq...->...", weight_a, moment, optimize=True
        )
    return channels


def roa_activity_from_channels(channels, shifts_cm, incident_frequency_cm, setup):
    """Apply frequency factors and the selected ROA polarization contraction."""

    shifts = np.asarray(shifts_cm, dtype=float)
    incident = np.asarray(incident_frequency_cm, dtype=float)
    lead_shape = np.broadcast_shapes(incident.shape, shifts.shape)
    incident = np.broadcast_to(incident, lead_shape)
    shifts = np.broadcast_to(shifts, lead_shape)
    factor = (
        2.0 * np.pi * IntensityGetter.C_AU * 1.0e-8 * IntensityGetter.BOHR_TO_ANG_EST
    )
    invariants = {
        key: np.zeros(lead_shape, dtype=float) for key in IntensityGetter.INV_KEYS
    }
    for key in ALPHA_CHANNELS:
        invariants[key] = np.broadcast_to(
            np.real(np.asarray(channels[key])), lead_shape
        )
    for key in G_CHANNELS + GCAL_CHANNELS:
        invariants[key] = (
            np.broadcast_to(np.imag(np.asarray(channels[key])), lead_shape)
            / IntensityGetter.C_AU
        )
    invariants["b_s_romA"] = (
        factor
        * incident
        * np.broadcast_to(np.imag(channels["b_s_romA"]), lead_shape)
        / IntensityGetter.C_AU
    )
    invariants["b_a_romA"] = (
        factor
        * incident
        * np.broadcast_to(np.imag(channels["b_a_romA"]), lead_shape)
        / IntensityGetter.C_AU
    )
    scattered = incident - shifts
    invariants["b_s_calA"] = (
        factor
        * scattered
        * np.broadcast_to(np.imag(channels["b_s_calA"]), lead_shape)
        / IntensityGetter.C_AU
    )
    # IntensityGetter follows the source convention where the calibrated
    # antisymmetric A term carries the incident frequency.
    invariants["b_a_calA"] = (
        factor
        * incident
        * np.broadcast_to(np.imag(channels["b_a_calA"]), lead_shape)
        / IntensityGetter.C_AU
    )
    values = np.empty(lead_shape, dtype=float)
    for index in np.ndindex(lead_shape):
        local = {key: value[index] for key, value in invariants.items()}
        # Match IntensityGetter.get(): apply the polarization-table prefactor
        # and its historical factor-of-four output convention.
        values[index] = IntensityGetter._raman_intensities(
            local, setup=setup, do_ROA=True, get_activity=False
        ) / 4.0
    return values


__all__ = [
    "RROA_CHANNELS",
    "endpoint_property_sets",
    "invariant_channels_from_property_moments",
    "property_data",
    "roa_activity_from_channels",
]
