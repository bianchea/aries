"""Spectroscopy-neutral scalar optical formulas shared by detectors."""

import numpy as np
from scipy.constants import c, hbar, physical_constants


def emitted_field(polarization, frequency, positive_propagation_constant=1.0):
    constant = float(positive_propagation_constant)
    if constant < 0:
        raise ValueError("forward propagation factor must be nonnegative")
    return 1j * constant * np.asarray(frequency, float) * np.asarray(polarization, complex)


def heterodyne(reference, signal):
    return 2 * np.real(np.conjugate(np.asarray(reference, complex)) *
                       np.asarray(signal, complex))


def heterodyne_cross_term(reference, signal):
    return np.conjugate(np.asarray(reference, complex)) * np.asarray(signal, complex)


def signed_intensity_change(cross_term):
    return 2 * np.real(np.asarray(cross_term, complex))


def absorption_cross_section(polarizability, frequency):
    bohr = physical_constants["Bohr radius"][0]
    hartree = physical_constants["Hartree energy"][0]
    factor = 4 * np.pi * bohr**3 * hartree / (hbar * c)
    frequency = np.asarray(frequency, float)
    if np.any(frequency <= 0):
        raise ValueError("linear absorption requires positive angular frequencies")
    return factor * frequency * np.imag(np.asarray(polarizability, complex))


def differential_raman_cross_section(strength_au, outgoing_wavenumber_cm):
    """E1/E1 differential cross section in cm^2/(sr mol)."""
    from math import pi
    if outgoing_wavenumber_cm < 0:
        raise ValueError("outgoing wavenumber must be non-negative")
    bohr_in_cm = 5.29177210903e-9
    avogadro = 6.02214076e23
    return float((2 * pi * outgoing_wavenumber_cm) ** 4 * avogadro *
                 bohr_in_cm ** 6 * strength_au)



def homodyne_components(polarization, background=0j):
    resonant = np.asarray(polarization, complex)
    nonresonant = np.asarray(background, complex)
    resonant_intensity = np.abs(resonant) ** 2
    background_intensity = np.abs(nonresonant) ** 2
    interference = 2 * np.real(resonant * np.conjugate(nonresonant))
    return {"resonant": resonant_intensity,
            "background": background_intensity,
            "interference": interference,
            "total": resonant_intensity + background_intensity + interference}


def project_polarization(polarization, analyzer=None):
    value = np.asarray(polarization, complex)
    if analyzer is None:
        return value
    analyzer = np.asarray(analyzer, complex)
    if value.shape and value.shape[-1] == 3:
        return np.einsum("...a,a->...", value, analyzer.conj())
    return value * np.linalg.norm(analyzer)
