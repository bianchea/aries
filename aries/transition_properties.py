from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import (
    project_cart_derivative,
    rotate_quadrupole,
    rotate_vector,
)


@dataclass(frozen=True)
class PreparedTransitionProperties:
    """Properties prepared at the canonical target center and in its Q frame."""
    dipole: np.ndarray
    dipole_derivative: np.ndarray
    magnetic_dipole: np.ndarray
    magnetic_dipole_derivative: np.ndarray
    quadrupole: np.ndarray
    quadrupole_derivative: np.ndarray


def add_energy_denominator_derivative(
    property_derivative: np.ndarray,
    property_value: np.ndarray,
    transition_energy_derivative: np.ndarray | None,
    excitation_energy: float,
) -> np.ndarray:
    """Apply the derivative of the transition-energy denominator.

    Properties stored with a transition-energy denominator need the quotient-rule
    term value * (dE/dQ / E). This converts a derivative of the scaled numerator
    into the derivative of the full scaled transition property.
    """
    if transition_energy_derivative is None:
        return property_derivative
    return property_derivative + np.outer(
        property_value,
        transition_energy_derivative / excitation_energy,
    )


def prepare_transition_properties(
    do_optical_rotation: bool,
    excitation_energy: float,
    transition_dipole: np.ndarray,
    transition_dipole_harmonic_derivative: np.ndarray | None,
    transition_magnetic_dipole: np.ndarray,
    transition_magnetic_dipole_derivative: np.ndarray | None,
    transition_quadrupole: np.ndarray,
    transition_quadrupole_derivative: np.ndarray | None,
    transition_dipole_cart_derivative: np.ndarray | None,
    transition_dipole_cart_derivative_is_velocity: bool,
    transition_magnetic_dipole_cart_derivative: np.ndarray | None,
    transition_quadrupole_cart_derivative: np.ndarray | None,
    derivative_modes: np.ndarray,
    property_rotation: np.ndarray,
    cartesian_derivative_rotation: np.ndarray,
    n_atoms: int,
    masses: np.ndarray,
    *,
    gap_derivative_reference: np.ndarray | None,
    target_shift: np.ndarray,
    include_ht: bool,
) -> PreparedTransitionProperties:
    """Prepare properties at the recentered target point in the target Q frame."""
    n_modes = derivative_modes.shape[1]
    zero_vector_derivative = np.zeros((3, n_modes), dtype=complex)
    zero_quadrupole_derivative = np.zeros((6, n_modes), dtype=complex)

    dipole = rotate_vector(property_rotation, np.asarray(transition_dipole))
    magnetic_value = (
        np.zeros(3, dtype=complex)
        if transition_magnetic_dipole is None
        else np.asarray(transition_magnetic_dipole)
    )
    magnetic_dipole = rotate_vector(property_rotation, magnetic_value)
    quadrupole = (
        np.zeros(6)
        if transition_quadrupole is None
        else np.asarray(transition_quadrupole)
    )
    if quadrupole.shape == (6,):
        quadrupole = rotate_quadrupole(property_rotation, quadrupole)

    if not include_ht:
        return PreparedTransitionProperties(
            dipole=dipole,
            dipole_derivative=zero_vector_derivative,
            magnetic_dipole=magnetic_dipole,
            magnetic_dipole_derivative=zero_vector_derivative.copy(),
            quadrupole=quadrupole,
            quadrupole_derivative=zero_quadrupole_derivative,
        )

    def project_derivative(cartesian, harmonic, components, label):
        if cartesian is not None:
            value = project_cart_derivative(
                cartesian,
                cartesian_derivative_rotation,
                derivative_modes,
                n_atoms,
                masses,
            )
        elif harmonic is not None:
            value = np.asarray(harmonic)
        else:
            raise ValueError(f"HT preparation requires {label} derivative data")
        if value.shape != (components, n_modes):
            raise ValueError(f"{label} derivative must have shape ({components}, n_modes)")
        if components == 3:
            return rotate_vector(property_rotation, value)
        return np.stack(
            [rotate_quadrupole(property_rotation, value[:, i]) for i in range(n_modes)],
            axis=1,
        )

    dipole_derivative = project_derivative(
        transition_dipole_cart_derivative,
        transition_dipole_harmonic_derivative,
        3,
        "transition dipole",
    )
    magnetic_dipole_derivative = project_derivative(
        transition_magnetic_dipole_cart_derivative,
        transition_magnetic_dipole_derivative,
        3,
        "transition magnetic dipole",
    ) if do_optical_rotation else zero_vector_derivative.copy()
    quadrupole_derivative = project_derivative(
        transition_quadrupole_cart_derivative,
        transition_quadrupole_derivative,
        6,
        "transition quadrupole",
    ) if do_optical_rotation else zero_quadrupole_derivative.copy()

    if transition_dipole_cart_derivative_is_velocity:
        dipole_derivative = add_energy_denominator_derivative(
            dipole_derivative, dipole, gap_derivative_reference, excitation_energy
        )
    if do_optical_rotation:
        quadrupole_derivative = add_energy_denominator_derivative(
            quadrupole_derivative,
            quadrupole,
            gap_derivative_reference,
            excitation_energy,
        )

    shift = np.asarray(target_shift, dtype=float)
    if shift.shape != (n_modes,):
        raise ValueError("target_shift must match the target normal-mode count")
    dipole = dipole + dipole_derivative @ shift
    if do_optical_rotation:
        magnetic_dipole = magnetic_dipole + magnetic_dipole_derivative @ shift
        quadrupole = quadrupole + quadrupole_derivative @ shift

    return PreparedTransitionProperties(
        dipole=dipole,
        dipole_derivative=dipole_derivative,
        magnetic_dipole=magnetic_dipole,
        magnetic_dipole_derivative=magnetic_dipole_derivative,
        quadrupole=quadrupole,
        quadrupole_derivative=quadrupole_derivative,
    )
