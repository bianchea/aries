"""Convert electronic-structure arrays into reusable vibronic model arrays."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aries.constants import amu_to_au, cm_1_to_au

from .geometry import (
    center_of_mass,
    inertia_axes,
    project_cart_derivative,
    rotate_l_matrix,
    rotate_vector,
    superpose,
)


@dataclass(frozen=True)
class ElectronicModel:
    """Converted harmonic model arrays.

    ``J`` and ``K`` follow the convention
    ``q_surface = J q_reference - K``.  This is intentionally different from
    a historical reversed coordinate-map convention.

    ``target_energy`` is the scalar energy used by the propagator.  Since the
    harmonic kernel supplies the target zero-point phase, the stored value is
    the target minimum energy relative to the reference zero-point energy.
    """

    reference_frequencies: np.ndarray
    target_frequencies: np.ndarray
    J: np.ndarray
    K: np.ndarray
    target_energy: complex
    transition_dipole: np.ndarray
    transition_dipole_derivative: np.ndarray
    zero_point_energy: complex
    reorganization_energy: complex
    mode: str

    def registry_arrays(self, reference_surface, target_surface):
        """Return arrays keyed for a generated :class:`DataRegistry` alias."""

        return {
            f"{reference_surface}/frequencies": self.reference_frequencies,
            f"{reference_surface}/displacement": np.zeros_like(self.reference_frequencies),
            f"{reference_surface}/energy": np.array([0.0]),
            f"{target_surface}/frequencies": self.target_frequencies,
            f"{target_surface}/J": self.J,
            f"{target_surface}/K": self.K,
            f"{target_surface}/energy": np.array([self.target_energy]),
            "transition_dipole/fc": self.transition_dipole,
            "transition_dipole/grad": self.transition_dipole_derivative,
            "metadata/zero_point_energy": np.array([self.zero_point_energy]),
            "metadata/reorganization_energy": np.array([self.reorganization_energy]),
        }


def _as_coords(value, name):
    coords = np.asarray(value, dtype=float)
    if coords.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional coordinate array")
    if coords.shape[0] != 3:
        coords = coords.T
    if coords.shape[0] != 3:
        raise ValueError(f"{name} must have shape (3, n_atoms) or (n_atoms, 3)")
    return coords


def _array(data, key, required=True, default=None):
    if key in data:
        return np.asarray(data[key])
    if required:
        raise KeyError(f"electronic data is missing {key!r}")
    return default


def _frequencies(values, frequency_units):
    values = np.asarray(values, dtype=float)
    if frequency_units.lower() in {"cm-1", "cm^-1", "wavenumber", "wavenumbers"}:
        return np.abs(values * cm_1_to_au)
    if frequency_units.lower() in {"au", "hartree", "atomic"}:
        return np.abs(values)
    raise ValueError("frequency_units must be 'cm-1' or 'au'")


def _mass_sqrt(masses):
    return np.sqrt(np.asarray(masses, dtype=float) * amu_to_au)


def _mass_normalize(modes, masses, n_atoms):
    """Return modes normalized to unit mass-weighted norm.

    Gaussian fchk normal-mode rows are usually normalized to unit plain
    Cartesian norm (``sum_i L^2 = 1``), while the harmonic model needs modes
    with unit mass-weighted norm (``sum_i m_i L_i^2 = 1``) so that Cartesian
    displacements and dimensionless normal coordinates are related by
    ``dR_i = sum_n L_{n,i} q_n / sqrt(omega_n)`` for mass-normalized ``L``.
    """
    mass_au = np.repeat(_mass_sqrt(masses) ** 2, 3)
    norms = np.sqrt(np.sum(modes**2 * mass_au[:, None], axis=0))
    norms = np.where(norms > 0, norms, 1.0)
    return modes / norms, norms


def _blocks(modes, n_atoms):
    return modes.reshape(n_atoms, 3, modes.shape[1]).transpose(1, 0, 2)


def _gradient_as_3xn(gradient, n_atoms):
    if gradient is None:
        return np.zeros((3, n_atoms), dtype=float)
    gradient = np.asarray(gradient, dtype=float)
    if gradient.shape[0] != 3:
        gradient = gradient.T
    if gradient.shape != (3, n_atoms):
        raise ValueError("gradient must have shape (3, n_atoms) or (n_atoms, 3)")
    return gradient


def _project_gradient(gradient, modes, masses, frequencies):
    """Project a Cartesian gradient onto mass-weighted normal coordinates.

    For mass-normalized mode patterns ``L`` (``dR_i/dQ_n = L_{n,i}``),
    ``dV/dQ_n = sum_i L_{n,i} g_i``.
    """
    n_atoms = masses.shape[0]
    blocks = _blocks(modes, n_atoms)
    return np.einsum("kin,ki->n", blocks, gradient)


def _project_displacement(displacement, modes, masses, frequencies):
    """Project a Cartesian displacement onto mass-weighted normal coordinates.

    Returns ``Q_n = sum_i m_i L_{n,i} dR_i`` for mass-normalized modes ``L``.
    """
    n_atoms = masses.shape[0]
    blocks = _blocks(modes, n_atoms)
    mass_au = np.repeat(_mass_sqrt(masses) ** 2, 3)
    flat = np.asarray(displacement).reshape(-1)
    weighted = (flat * mass_au).reshape(3, n_atoms)
    return np.einsum("kin,ki->n", blocks, weighted)


def _aligned_geometry(coords_initial, coords_target, masses, L_initial, L_target, mode):
    """Align geometries and modes for the adiabatic (AH) construction.

    VG/VH surfaces are described at one shared reference geometry, so their
    modes, gradients and properties stay in the raw input frame (a rigid
    rotation leaves every observable invariant).  AH needs the two equilibrium
    geometries superposed: the initial state is aligned to its principal
    inertia axes and the target is rotated onto it.
    """
    if mode != "AH":
        return (
            coords_initial,
            coords_target,
            L_initial,
            L_target,
            np.eye(3),
            np.eye(3),
        )
    com_initial = center_of_mass(coords_initial, masses)
    initial_centered = coords_initial - com_initial[:, None]
    rot_initial_to_axes = inertia_axes(initial_centered, masses).T
    initial_aligned_base = rot_initial_to_axes @ initial_centered

    rot_target_to_initial, shift_target = superpose(
        initial_aligned_base,
        coords_target,
        masses,
    )
    rot_target_to_eckart = rot_target_to_initial.T
    target_aligned = rot_target_to_eckart @ (coords_target - shift_target[:, None])
    aligned_L_initial = rotate_l_matrix(L_initial, rot_initial_to_axes, masses.shape[0])
    aligned_L_target = rotate_l_matrix(L_target, rot_target_to_eckart, masses.shape[0])
    return (
        initial_aligned_base,
        target_aligned,
        aligned_L_initial,
        aligned_L_target,
        rot_target_to_eckart,
        rot_target_to_initial,
    )


def electronic_model_to_arrays(
    data,
    mode="VG",
    frequency_units="cm-1",
):
    """Convert electronic arrays to a reusable harmonic model.

    Parameters
    ----------
    data : mapping
        Electronic arrays, e.g. an ``np.load(..., allow_pickle=False)`` result.
    mode : {"VG", "VH", "AS", "AH"}
        Vertical-gradient, vertical-Hessian, adiabatic-shift, or
        adiabatic-Hessian construction.
    frequency_units : {"cm-1", "au"}
        Units of ``freqs_initial`` and ``freqs_intermediate``.
    """

    mode = str(mode).upper()
    if mode not in {"VG", "VH", "AS", "AH"}:
        raise ValueError("mode must be one of VG, VH, AS, or AH")

    coords_initial = _as_coords(_array(data, "coords_initial"), "coords_initial")
    coords_target = _as_coords(_array(data, "coords_intermediate"), "coords_intermediate")
    masses = np.asarray(_array(data, "masses"), dtype=float)
    n_atoms = masses.shape[0]
    if coords_initial.shape[1] != n_atoms or coords_target.shape[1] != n_atoms:
        raise ValueError("coordinate and mass arrays disagree")

    L_initial = np.asarray(_array(data, "L_initial"), dtype=float)
    if L_initial.shape[0] != 3 * n_atoms:
        raise ValueError("L_initial must have shape (3*n_atoms, n_modes)")
    n_modes = L_initial.shape[1]
    # Normalize modes to unit mass-weighted norm so that Cartesian
    # displacements and dimensionless coordinates satisfy
    # dR_i = sum_n L_{n,i} q_n / sqrt(m_i omega_n).
    L_initial, _ = _mass_normalize(L_initial, masses, n_atoms)

    freqs_initial = _frequencies(_array(data, "freqs_initial"), frequency_units)
    if freqs_initial.shape != (n_modes,):
        raise ValueError("freqs_initial must have one value per mode")

    if mode in {"VH", "AH"}:
        L_target = np.asarray(_array(data, "L_intermediate"), dtype=float)
        if L_target.shape != (3 * n_atoms, n_modes):
            raise ValueError("L_intermediate must have shape (3*n_atoms, n_modes)")
        L_target, _ = _mass_normalize(L_target, masses, n_atoms)
        freqs_target = _frequencies(_array(data, "freqs_intermediate"), frequency_units)
        if freqs_target.shape != (n_modes,):
            raise ValueError("freqs_intermediate must have one value per mode")
    else:
        L_target = L_initial
        freqs_target = freqs_initial

    (
        initial_aligned,
        target_aligned,
        aligned_L_initial,
        aligned_L_target,
        rot_target_to_eckart,
        rot_target_to_initial,
    ) = _aligned_geometry(
        coords_initial,
        coords_target,
        masses,
        L_initial,
        L_target,
        mode,
    )

    if mode == "VH":
        # FCHK/log normal modes already share one raw Cartesian frame.  The
        # Duschinsky rotation for dimensionless coordinates is the overlap of
        # the mass-weighted mode patterns.
        mass_au = np.repeat(_mass_sqrt(masses) ** 2, 3)
        J = aligned_L_target.T @ (mass_au[:, None] * aligned_L_initial)
        gradient = _gradient_as_3xn(_array(data, "gradient", required=False), n_atoms)
        projected = _project_gradient(gradient, aligned_L_target, masses, freqs_target)
        K = -projected * freqs_target ** (-2)
    elif mode == "VG":
        J = np.eye(n_modes)
        gradient = _gradient_as_3xn(_array(data, "gradient", required=False), n_atoms)
        projected = _project_gradient(gradient, aligned_L_initial, masses, freqs_initial)
        K = -projected * freqs_initial ** (-2)
    else:
        displacement = target_aligned - initial_aligned
        if mode == "AH":
            mass_au = np.repeat(_mass_sqrt(masses) ** 2, 3)
            J = aligned_L_target.T @ (mass_au[:, None] * aligned_L_initial)
            K = _project_displacement(displacement, aligned_L_target, masses, freqs_target)
        else:
            J = np.eye(n_modes)
            K = _project_displacement(displacement, aligned_L_initial, masses, freqs_initial)

    excitation_energy = complex(np.asarray(_array(data, "excitation_energy")).reshape(-1)[0])
    reorganization = 0.0 + 0.0j
    if mode in {"VG", "VH"}:
        # K is the target equilibrium displacement in target normal
        # coordinates; the vertical-to-minimum energy drop is 1/2 sum w^2 K^2.
        reorganization = 0.5 * np.sum((freqs_target * K) ** 2)
    minimum_energy = excitation_energy - reorganization
    target_energy = minimum_energy - 0.5 * np.sum(freqs_initial)
    zero_point_energy = target_energy + 0.5 * np.sum(freqs_target)

    transition_dipole_raw = np.asarray(_array(data, "transition_dipole"), dtype=complex)
    if transition_dipole_raw.shape != (3,):
        raise ValueError("transition_dipole must have shape (3,)")
    transition_dipole = rotate_vector(rot_target_to_eckart, transition_dipole_raw)
    derivative_modes = aligned_L_target if mode == "AH" else aligned_L_initial
    derivative = _transition_dipole_derivative(
        data,
        derivative_modes,
        n_atoms,
        masses,
        property_rotation=rot_target_to_eckart,
        cartesian_derivative_rotation=rot_target_to_initial,
    )
    if mode == "AH":
        derivative = derivative @ np.linalg.inv(J.T)

    return ElectronicModel(
        reference_frequencies=freqs_initial,
        target_frequencies=freqs_target,
        J=np.asarray(J, dtype=complex),
        K=np.asarray(K, dtype=complex),
        target_energy=target_energy,
        transition_dipole=transition_dipole,
        transition_dipole_derivative=derivative,
        zero_point_energy=zero_point_energy,
        reorganization_energy=reorganization,
        mode=mode,
    )


def _project_property_derivative(cart_derivative, rotation, modes, n_atoms):
    """Project ``d(property)/dR`` onto mass-weighted normal coordinates.

    ``modes`` are mass-normalized Cartesian patterns; the result is
    ``d(mu)/dQ_n = sum_i L_{n,i} d(mu)/dR_i`` in the frame obtained by
    ``rotation``.
    """
    cart_derivative = np.asarray(cart_derivative)
    tmp = np.zeros((cart_derivative.shape[0], 3, n_atoms), dtype=cart_derivative.dtype)
    for atom_index in range(n_atoms):
        for axis_index in range(3):
            tmp[:, axis_index, atom_index] = cart_derivative[:, 3 * atom_index + axis_index]
    for comp_index in range(cart_derivative.shape[0]):
        tmp[comp_index] = rotation.T @ tmp[comp_index]
    rotated = np.zeros_like(cart_derivative)
    for atom_index in range(n_atoms):
        for axis_index in range(3):
            rotated[:, 3 * atom_index + axis_index] = tmp[:, axis_index, atom_index]
    return rotated @ modes


def _transition_dipole_derivative(
    data,
    derivative_modes,
    n_atoms,
    masses,
    *,
    property_rotation,
    cartesian_derivative_rotation,
):
    cart_derivative = _array(data, "transition_dipole_cart_derivative", required=False)
    derivative_modes = _mass_normalize(derivative_modes, masses, n_atoms)[0]
    if cart_derivative is None:
        harmonic = _array(data, "transition_dipole_harmonic_derivative", required=False)
        if harmonic is None:
            return np.zeros((3, derivative_modes.shape[1]), dtype=complex)
        return rotate_vector(property_rotation, np.asarray(harmonic, dtype=complex))
    derivative = _project_property_derivative(
        np.asarray(cart_derivative, dtype=complex),
        cartesian_derivative_rotation,
        derivative_modes,
        n_atoms,
    )
    return rotate_vector(property_rotation, derivative)


def electronic_model_from_npz(path, **kwargs):
    """Load an electronic ``.npz`` and convert it with :func:`electronic_model_to_arrays`."""

    with np.load(Path(path), allow_pickle=False) as data:
        return electronic_model_to_arrays(data, **kwargs)
