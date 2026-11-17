"""Bridge internal-coordinate harmonic models and prepared spectroscopy input."""

import numpy as np

from ..transition_properties import (
    PreparedTransitionProperties,
    add_energy_denominator_derivative,
)
from ..geometry import rotate_quadrupole, rotate_vector
from ..vibrational.harmonic import (
    harmonic_relaxation_energy,
    harmonic_stationary_shift,
    recenter_harmonic_transform,
    target_gap_derivative,
)
from ..vibrational.state import (
    HarmonicDiagnostics,
    PreparedVibronicState,
    maximum_atomic_gradient,
)
from .pipeline import build_internal_coordinate_result


def _atom_major_coordinates(value, n_atoms, name):
    coordinates = np.asarray(value, dtype=float)
    if coordinates.shape == (n_atoms, 3):
        return coordinates
    raise ValueError(f"{name} must have atom-major shape (n_atoms, 3)")


def _atom_major_gradient(value, n_atoms, name):
    gradient = np.asarray(value, dtype=float)
    if gradient.shape == (3, n_atoms):
        return gradient.T.reshape(-1)
    if gradient.shape == (n_atoms, 3):
        return gradient.reshape(-1)
    if gradient.shape == (3 * n_atoms,):
        return gradient
    raise ValueError(f"{name} must contain 3*n_atoms Cartesian components")


def _property_derivative_in_modes(
    derivative, raw_mode_map, rotation, label, components, *, required
):
    if derivative is None:
        if required:
            raise ValueError(f"Internal-coordinate HT requires Cartesian {label} data.")
        return np.zeros((components, raw_mode_map.shape[1]), dtype=complex)
    derivative = np.asarray(derivative)
    if derivative.shape != (components, raw_mode_map.shape[0]):
        raise ValueError(f"Cartesian {label} must have shape ({components}, 3*n_atoms)")
    projected = derivative @ raw_mode_map
    if components == 3:
        return rotate_vector(rotation, projected)
    if components == 6:
        return np.stack(
            [rotate_quadrupole(rotation, projected[:, i]) for i in range(projected.shape[1])],
            axis=1,
        )
    raise ValueError(f"unsupported Cartesian property component count: {components}")


def build_internal_vibronic_state(
    symbols,
    masses,
    coords_initial,
    coords_target,
    hessian_initial,
    hessian_target,
    excitation_energy,
    transition_dipole,
    *,
    gradient_initial=None,
    gradient_target=None,
    transition_dipole_cart_derivative=None,
    transition_dipole_velocity=None,
    transition_dipole_velocity_cart_derivative=None,
    transition_magnetic_dipole=None,
    transition_magnetic_dipole_cart_derivative=None,
    transition_quadrupole=None,
    transition_quadrupole_cart_derivative=None,
    HT=False,
    optical_activity=False,
    coordinate_policy="conventional",
    reference_state="target",
    add_bonds=(),
    remove_bonds=(),
):
    """Prepare a general local internal-coordinate harmonic model.

    Geometries use atom-major ``(N, 3)``. The pipeline aligns the target
    endpoint once; target-frame property tensors and Cartesian derivatives are
    rotated into that same common frame before returning the prepared state.
    The returned state contains no primitive, Wilson-matrix, or optimization
    working arrays.
    """
    masses = np.asarray(masses, dtype=float)
    n_atoms = masses.size
    x_initial = _atom_major_coordinates(coords_initial, n_atoms, "coords_initial")
    x_target = _atom_major_coordinates(coords_target, n_atoms, "coords_target")
    if gradient_initial is not None:
        gradient_initial = _atom_major_gradient(
            gradient_initial, n_atoms, "gradient_initial"
        )
    if gradient_target is not None:
        gradient_target = _atom_major_gradient(
            gradient_target, n_atoms, "gradient_target"
        )

    built = build_internal_coordinate_result(
        symbols,
        masses,
        x_initial,
        x_target,
        hessian_initial,
        hessian_target,
        gradient_initial=gradient_initial,
        gradient_target=gradient_target,
        reference_state=reference_state,
        coordinate_policy=coordinate_policy,
        align=True,
        add_bonds=add_bonds,
        remove_bonds=remove_bonds,
    )
    transform = built.transform
    aligned_mode_map = np.asarray(
        built.model_target.cartesian_mode_vectors, dtype=float
    )
    n_modes = transform.J.shape[0]
    if aligned_mode_map.shape != (3 * n_atoms, n_modes):
        raise ArithmeticError("internal target-mode Cartesian map has an invalid shape")
    rotation = np.asarray(built.target_to_initial_rotation, dtype=float)
    cartesian_rotation = np.kron(np.eye(n_atoms), rotation)
    raw_mode_map = cartesian_rotation.T @ aligned_mode_map

    use_velocity = bool(optical_activity and transition_dipole_velocity is not None)
    dipole = np.asarray(
        transition_dipole_velocity if use_velocity else transition_dipole
    )
    dipole = rotate_vector(rotation, dipole)
    if HT:
        dipole_derivative = _property_derivative_in_modes(
            transition_dipole_velocity_cart_derivative
            if use_velocity
            else transition_dipole_cart_derivative,
            raw_mode_map,
            rotation,
            "transition-dipole derivative",
            3,
            required=True,
        )
    else:
        dipole_derivative = np.zeros((3, n_modes), dtype=complex)

    magnetic_dipole = np.asarray(
        np.zeros(3, dtype=complex)
        if transition_magnetic_dipole is None
        else transition_magnetic_dipole
    )
    quadrupole = np.asarray(
        np.zeros(6) if transition_quadrupole is None else transition_quadrupole
    )
    magnetic_dipole = rotate_vector(rotation, magnetic_dipole)
    quadrupole = rotate_quadrupole(rotation, quadrupole)
    if HT and optical_activity:
        magnetic_derivative = _property_derivative_in_modes(
            transition_magnetic_dipole_cart_derivative,
            raw_mode_map,
            rotation,
            "transition-magnetic-dipole derivative",
            3,
            required=True,
        )
        quadrupole_derivative = _property_derivative_in_modes(
            transition_quadrupole_cart_derivative,
            raw_mode_map,
            rotation,
            "transition-quadrupole derivative",
            6,
            required=True,
        )
    else:
        magnetic_derivative = np.zeros((3, n_modes), dtype=complex)
        quadrupole_derivative = np.zeros((6, n_modes), dtype=complex)

    initial_gradient_q = built.model_initial.L.T @ built.model_initial.gradient
    target_gradient_q = built.model_target.L.T @ built.model_target.gradient
    d_initial = harmonic_stationary_shift(transform.omega_initial, initial_gradient_q)
    d_target = harmonic_stationary_shift(transform.omega_target, target_gradient_q)
    raw_transform = transform
    transform = recenter_harmonic_transform(raw_transform, d_initial, d_target)
    excitation_energy = float(excitation_energy)
    gap_derivative = target_gap_derivative(
        raw_transform,
        initial_gradient=initial_gradient_q,
        target_gradient=target_gradient_q,
    )
    if HT and use_velocity:
        dipole_derivative = add_energy_denominator_derivative(
            dipole_derivative, dipole, gap_derivative, excitation_energy
        )
    if optical_activity and HT:
        quadrupole_derivative = add_energy_denominator_derivative(
            quadrupole_derivative, quadrupole, gap_derivative, excitation_energy
        )
    if HT:
        dipole = dipole + dipole_derivative @ d_target
        if optical_activity:
            magnetic_dipole = magnetic_dipole + magnetic_derivative @ d_target
            quadrupole = quadrupole + quadrupole_derivative @ d_target

    properties = PreparedTransitionProperties(
        dipole=dipole,
        dipole_derivative=dipole_derivative,
        magnetic_dipole=magnetic_dipole,
        magnetic_dipole_derivative=magnetic_derivative,
        quadrupole=quadrupole,
        quadrupole_derivative=quadrupole_derivative,
    )
    energy_diff = (
        excitation_energy
        + harmonic_relaxation_energy(raw_transform.omega_target, target_gradient_q)
        - harmonic_relaxation_energy(raw_transform.omega_initial, initial_gradient_q)
        - 0.5 * np.sum(np.abs(raw_transform.omega_initial))
        + 0.5 * np.sum(np.abs(raw_transform.omega_target))
    )
    diagnostics = HarmonicDiagnostics(
        maximum_geometry_displacement=built.metadata[
            "maximum_geometry_displacement"
        ],
        maximum_gradient=max(
            maximum_atomic_gradient(gradient_initial, n_atoms),
            maximum_atomic_gradient(gradient_target, n_atoms),
        ),
        minimum_metric_eigenvalue=built.metadata["minimum_metric_eigenvalue"],
        maximum_metric_eigenvalue=built.metadata["maximum_metric_eigenvalue"],
    )
    metadata = {
        "source": "internal",
        "coordinate_policy": coordinate_policy,
        "reference_state": built.metadata["reference_state"],
    }
    return PreparedVibronicState(
        transform,
        properties,
        energy_diff,
        diagnostics=diagnostics,
        metadata=metadata,
    )
