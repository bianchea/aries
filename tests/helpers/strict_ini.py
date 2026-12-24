"""Focused tests for the canonical, versioned spectroscopy INI frontend."""
from pathlib import Path
from dataclasses import replace
import shutil

import numpy as np
import pytest
from scipy.linalg import null_space

from aries.calculation_ini import CalculationInputError, load_calculation_ini
from aries.cartesian_harmonic import AMU_TO_ELECTRON_MASS
from aries.calculation_execution import prepare_calculation_ini
from aries.calculation_execution import execute_calculation_ini


def _molecular_fixture(folder):
    data = folder / "data"
    data.mkdir()
    geometry = np.array([[0., 0., 0.], [1., 0., 0.],
                         [0., 1., 0.], [0., 0., 1.]])
    masses = np.array([12., 1., 16., 14.])
    root = np.repeat(np.sqrt(masses * AMU_TO_ELECTRON_MASS), 3)
    centered = geometry - np.average(geometry, axis=0, weights=masses)
    rigid = []
    for axis in np.eye(3):
        rigid += [(np.sqrt(masses * AMU_TO_ELECTRON_MASS)[:, None] * axis).ravel(),
                  (np.sqrt(masses * AMU_TO_ELECTRON_MASS)[:, None] *
                   np.cross(axis, centered)).ravel()]
    modes = null_space(np.array(rigid))
    frequencies = np.linspace(.004, .009, modes.shape[1])
    hessian = ((root[:, None] * modes) @ np.diag(frequencies**2) @
               (modes.T * root[None, :]))
    rng = np.random.default_rng(983)
    dipole = np.array([1., .2, -.1])
    derivative = rng.normal(size=(3, len(root))) * .01
    arrays = {
        "masses": masses,
        "geometry_g": geometry * .529177210903,
        "geometry_e": geometry * .529177210903,
        "gradient_g": np.zeros((4, 3)),
        "gradient_e": np.zeros((4, 3)),
        "hessian_g": hessian,
        "hessian_e": hessian,
        "mu_eg": dipole,
        "dmu_eg": derivative,
    }
    for name, value in arrays.items():
        np.save(data / f"{name}.npy", value)
    np.save(data / "atomic_numbers.npy", np.array([6,1,8,7]))
    return data


def _molecule_ini():
    return """[molecule]
masses = @data/masses.npy amu
atomic_numbers = @data/atomic_numbers.npy

[surface.g]
energy = 0 hartree
geometry = @data/geometry_g.npy angstrom
gradient = @data/gradient_g.npy hartree/bohr
hessian = @data/hessian_g.npy hartree/bohr^2

[surface.e]
energy = 2.48 eV
geometry = @data/geometry_e.npy angstrom
gradient = @data/gradient_e.npy hartree/bohr
hessian = @data/hessian_e.npy hartree/bohr^2

[transition.g.e]
electric_dipole = @data/mu_eg.npy au
electric_dipole.derivative.1 = @data/dmu_eg.npy au/bohr
dephasing = 150 cm-1
"""


def _rr_spectroscopy():
    return Path('aries/presets/RR.ini').read_text().replace('start','i').replace('finish','f')


def set_signal(text, expression, observations):
    """Serialize an explicit typed tuple when a test requests N observation legs."""
    from aries.acquisition.signals import parse_signal, signal_text
    import re
    try:serialized=signal_text(parse_signal(expression,observations)).replace(' ','')
    except ValueError:serialized=expression # negative grammar controls stay invalid
    return re.sub(r'^signal = .+$','signal = '+serialized,text,flags=re.M)
