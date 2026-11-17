"""Harmonic transform from Cartesian mode vectors in a common aligned frame."""

import numpy as np

from ..constants import amu_to_au, cm_1_to_au
from ..geometry import (
    center_of_mass,
    inertia_axes,
    project_cart_derivative,
    rotate_L_matrix,
    superpose,
)
from ..transition_properties import prepare_transition_properties
from .harmonic import (
    HarmonicTransform,
    harmonic_relaxation_energy,
    harmonic_stationary_shift,
    recenter_harmonic_transform,
    target_gap_derivative,
)
from .state import HarmonicDiagnostics, PreparedVibronicState, maximum_atomic_gradient


def _coordinates_3_by_n(value, n_atoms, name):
    value = np.asarray(value, dtype=float)
    if value.shape == (3, n_atoms):
        return value
    if value.shape == (n_atoms, 3):
        return value.T
    raise ValueError(f"{name} must have shape (3, n_atoms) or (n_atoms, 3)")


def _cartesian_gradient_row(gradient, n_atoms, name):
    if gradient is None:
        return None
    gradient = np.asarray(gradient, dtype=float)
    if gradient.shape == (3, n_atoms):
        return gradient.T.reshape(1, -1)
    if gradient.shape == (n_atoms, 3):
        return gradient.reshape(1, -1)
    if gradient.shape == (3 * n_atoms,):
        return gradient.reshape(1, -1)
    raise ValueError(f"{name} must contain 3*n_atoms Cartesian components")


def transform_from_cartesian_modes(
    omega_initial, omega_target, modes_initial, modes_target, mass_weighted_displacement
):
    """Use mass-weighted orthonormal Cartesian modes and an aligned displacement.

    Alignment belongs to ``aries.geometry``; displacement is target minus
    initial in atom-major order, multiplied by sqrt(mass in electron masses).
    The returned transform uses the canonical initial-from-target convention.
    """
    initial = np.asarray(modes_initial, dtype=float)
    target = np.asarray(modes_target, dtype=float)
    displacement = np.asarray(mass_weighted_displacement, dtype=float)
    n = np.asarray(omega_initial).size
    if initial.ndim != 2 or initial.shape != target.shape or initial.shape[1] != n:
        raise ValueError("Cartesian mode matrices must have matching (3N, n) shapes")
    if displacement.shape != (initial.shape[0],):
        raise ValueError("mass-weighted displacement must have shape (3N,)")
    return HarmonicTransform(
        omega_initial, omega_target, initial.T @ target, initial.T @ displacement
    )


def build_cartesian_vibronic_state(
    coords_initial,
    coords_target,
    masses,
    L_initial,
    freqs_initial,
    excitation_energy,
    transition_dipole,
    transition_dipole_harmonic_derivative,
    transition_magnetic_dipole,
    transition_magnetic_dipole_derivative,
    transition_quadrupole,
    transition_quadrupole_derivative,
    *,
    optical_activity=False,
    include_ht=False,
    gradient_initial=None,
    gradient_target=None,
    L_target=None,
    freqs_target=None,
    freqs_in_cm=True,
    transition_dipole_cart_derivative=None,
    transition_dipole_cart_derivative_is_velocity=False,
    transition_magnetic_dipole_cart_derivative=None,
    transition_quadrupole_cart_derivative=None,
):
    """Prepare endpoint quadratic surfaces and target properties as one state.

    Missing endpoint gradients mean that the supplied expansion point is
    treated as stationary. An independent target force field is present only
    when both ``L_target`` and ``freqs_target`` are supplied. Frequencies are
    converted to atomic units when requested and retain their signs.
    """
    masses = np.asarray(masses, dtype=float)
    n_at = masses.shape[0]
    coords_initial = _coordinates_3_by_n(coords_initial, n_at, "coords_initial")
    coords_target = _coordinates_3_by_n(coords_target, n_at, "coords_target")

    L_initial = np.asarray(L_initial, dtype=float)
    if L_initial.shape[0] != 3 * n_at:
        raise ValueError("L_initial must have shape (3*n_at, n_vib).")
    n_vib = L_initial.shape[1]

    if (L_target is None) != (freqs_target is None):
        raise ValueError("L_target and freqs_target must be supplied together")
    has_target_force_field = L_target is not None
    if has_target_force_field:
        L_target = np.asarray(L_target, dtype=float)
        if L_target.shape != (3 * n_at, n_vib):
            raise ValueError("L_target must have shape (3*n_at, n_vib).")

    freqs_initial = np.asarray(freqs_initial, dtype=float)
    if freqs_initial.shape != (n_vib,):
        raise ValueError("freqs_initial must have length n_vib")
    omega_i = freqs_initial * cm_1_to_au if freqs_in_cm else freqs_initial

    if has_target_force_field:
        freqs_target = np.asarray(freqs_target, dtype=float)
        if freqs_target.shape != (n_vib,):
            raise ValueError("freqs_target must have length n_vib")
        omega_f = freqs_target * cm_1_to_au if freqs_in_cm else freqs_target
    else:
        omega_f = omega_i

    com_initial = center_of_mass(coords_initial, masses)
    coords_initial_centered = coords_initial - com_initial[:, None]
    rot_initial = inertia_axes(coords_initial_centered, masses)
    rot_initial_to_axes = rot_initial.T
    coords_initial_aligned_base = rot_initial_to_axes @ coords_initial_centered

    rot_target_to_initial, shift_target = superpose(
        coords_initial_aligned_base,
        coords_target,
        masses,
    )
    rot_initial_to_eckart = rot_initial_to_axes
    rot_target_to_eckart = rot_target_to_initial.T

    coords_initial_aligned = coords_initial_aligned_base
    coords_target_aligned = rot_target_to_eckart @ (
        coords_target - shift_target[:, None]
    )

    aligned_L_init = rotate_L_matrix(L_initial, rot_initial_to_eckart, n_at)
    if has_target_force_field:
        aligned_L_target = rotate_L_matrix(
            L_target, rot_target_to_eckart, n_at
        )
    else:
        aligned_L_target = aligned_L_init

    J0 = aligned_L_init.T @ aligned_L_target if has_target_force_field else np.eye(n_vib)
    mass_sqrt = np.sqrt(masses * amu_to_au)
    mass_displacement = (
        (coords_target_aligned - coords_initial_aligned).T.reshape(-1)
        * np.repeat(mass_sqrt, 3)
    )
    K0 = aligned_L_init.T @ mass_displacement
    raw_transform = HarmonicTransform(omega_i, omega_f, J0, K0)

    gradient_initial_row = _cartesian_gradient_row(
        gradient_initial, n_at, "gradient_initial"
    )
    gradient_target_row = _cartesian_gradient_row(
        gradient_target, n_at, "gradient_target"
    )
    g_i = (
        np.zeros(n_vib)
        if gradient_initial_row is None
        else project_cart_derivative(
            gradient_initial_row,
            rot_initial_to_axes.T,
            aligned_L_init,
            n_at,
            masses,
        )[0]
    )
    g_f = (
        np.zeros(n_vib)
        if gradient_target_row is None
        else project_cart_derivative(
            gradient_target_row,
            rot_target_to_initial,
            aligned_L_target,
            n_at,
            masses,
        )[0]
    )
    d_i = harmonic_stationary_shift(omega_i, g_i)
    d_f = harmonic_stationary_shift(omega_f, g_f)
    transform = recenter_harmonic_transform(raw_transform, d_i, d_f)

    if excitation_energy is None:
        raise ValueError("excitation_energy is required.")
    zero_point_diff = (
        float(excitation_energy)
        + harmonic_relaxation_energy(omega_f, g_f)
        - harmonic_relaxation_energy(omega_i, g_i)
        - 0.5 * np.sum(np.abs(omega_i))
        + 0.5 * np.sum(np.abs(omega_f))
    )
    gap_derivative_reference = target_gap_derivative(raw_transform, g_i, g_f)
    properties = prepare_transition_properties(
        optical_activity,
        excitation_energy,
        transition_dipole,
        transition_dipole_harmonic_derivative,
        transition_magnetic_dipole,
        transition_magnetic_dipole_derivative,
        transition_quadrupole,
        transition_quadrupole_derivative,
        transition_dipole_cart_derivative,
        transition_dipole_cart_derivative_is_velocity,
        transition_magnetic_dipole_cart_derivative,
        transition_quadrupole_cart_derivative,
        aligned_L_target,
        rot_target_to_eckart,
        rot_target_to_initial,
        n_at,
        masses,
        gap_derivative_reference=gap_derivative_reference,
        target_shift=d_f,
        include_ht=include_ht,
    )
    maximum_geometry_displacement = float(
        np.max(
            np.linalg.norm(
                (coords_target_aligned - coords_initial_aligned).T, axis=1
            ),
            initial=0.0,
        )
    )
    diagnostics = HarmonicDiagnostics(
        maximum_geometry_displacement=maximum_geometry_displacement,
        maximum_gradient=max(
            maximum_atomic_gradient(gradient_initial, n_at),
            maximum_atomic_gradient(gradient_target, n_at),
        ),
        minimum_metric_eigenvalue=1.0,
        maximum_metric_eigenvalue=1.0,
    )
    return PreparedVibronicState(
        transform,
        properties,
        zero_point_diff,
        diagnostics=diagnostics,
        metadata={"source": "cartesian"},
    )
