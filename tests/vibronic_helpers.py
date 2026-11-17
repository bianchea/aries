"""Small constructors for tests that start from standard harmonic arrays."""

import numpy as np

from aries.transition_properties import PreparedTransitionProperties
from aries.vibrational.harmonic import HarmonicTransform
from aries.vibrational.state import PreparedVibronicState


def state_from_standard_arrays(data):
    transform = HarmonicTransform(
        data["harmonic_energies_initial_state"],
        data["harmonic_energies_target_state"],
        data["Duschinsky_matrix"],
        data["Duschinsky_vector"],
    )
    properties = PreparedTransitionProperties(
        dipole=data["transition_dipole"],
        dipole_derivative=data.get("transition_dipole_harmonic_derivative"),
        magnetic_dipole=data.get("transition_magnetic_dipole"),
        magnetic_dipole_derivative=data.get("transition_magnetic_dipole_derivative"),
        quadrupole=data.get("transition_quadrupole"),
        quadrupole_derivative=data.get("transition_quadrupole_derivative"),
    )
    return PreparedVibronicState(transform, properties, data["zero_point_diff"])


def add_cartesian_state(rr, *args, **kwargs):
    """Exercise the Cartesian producer and then the sole RR ingestion method."""
    from aries.vibrational.cartesian import build_cartesian_vibronic_state

    kwargs.setdefault("optical_activity", rr.do_optical_rotation)
    rr.add_state(build_cartesian_vibronic_state(*args, **kwargs))


def small_standard_input_data(mixed=False):
    """Tiny independent/coupled model for CLI integration tests."""
    angle = 0.08 if mixed else 0.0
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    return {
        "Duschinsky_matrix": rotation,
        "Duschinsky_vector": np.array([0.035, -0.020]),
        "zero_point_diff": np.array(0.12),
        "harmonic_energies_initial_state": np.array([0.0038, 0.0051]),
        "harmonic_energies_target_state": np.array([0.0040, 0.0053]),
        "transition_dipole": np.array([1.0, 0.2, -0.1]),
        "transition_dipole_harmonic_derivative": np.array(
            [[0.020, -0.010], [0.005, 0.012], [-0.007, 0.004]]
        ),
        "transition_magnetic_dipole": 1j * np.array([0.03, -0.01, 0.02]),
        "transition_magnetic_dipole_derivative": 1j
        * np.array([[0.004, -0.002], [0.001, 0.003], [-0.002, 0.001]]),
        "transition_quadrupole": np.array([0.02, -0.01, 0.015, 0.004, -0.003, 0.002]),
        "transition_quadrupole_derivative": np.array(
            [
                [0.003, -0.002],
                [0.001, 0.002],
                [-0.002, 0.001],
                [0.001, -0.001],
                [0.002, 0.001],
                [-0.001, 0.002],
            ]
        ),
    }
