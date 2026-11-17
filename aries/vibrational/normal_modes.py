"""Vibrational modes from Cartesian force constants in atomic units."""

import numpy as np

from ..constants import amu_to_au, cm_1_to_au


def normal_modes_from_cartesian_hessian(
    hessian: np.ndarray,
    coords: np.ndarray,
    masses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return signed cm⁻¹ frequencies and mass-weighted modes from a Cartesian Hessian.

    Rigid translations and rotations are removed in mass-weighted Cartesian
    space before diagonalization. The returned mode columns use ARIES's
    ``L_initial`` convention and are suitable for the standard Cartesian
    vibronic-state builder. Coordinates are atom-major with shape ``(N, 3)``.
    """
    coords = np.asarray(coords, dtype=float)
    masses = np.asarray(masses, dtype=float)
    hessian = np.asarray(hessian, dtype=float)
    n_atoms = masses.size
    n_cart = 3 * n_atoms
    if coords.shape != (n_atoms, 3):
        raise ValueError("Cartesian coordinates must have atom-major shape (N, 3)")
    if masses.shape != (n_atoms,) or np.any(masses <= 0.0):
        raise ValueError("atomic masses must be a positive one-dimensional array")
    if hessian.shape != (n_cart, n_cart):
        raise ValueError("Cartesian Hessian shape does not match the atom count")
    if not (
        np.all(np.isfinite(coords))
        and np.all(np.isfinite(masses))
        and np.all(np.isfinite(hessian))
    ):
        raise ValueError("geometry, masses, and Cartesian Hessian must be finite")

    mass_sqrt = np.sqrt(np.repeat(masses * amu_to_au, 3))
    inv_mass_sqrt = 1.0 / mass_sqrt
    hessian_mw = (inv_mass_sqrt[:, None] * hessian) * inv_mass_sqrt[None, :]
    hessian_mw = 0.5 * (hessian_mw + hessian_mw.T)

    centered = coords - np.average(coords, axis=0, weights=masses)
    rigid = np.zeros((n_cart, 6), dtype=float)
    root_mass = np.sqrt(masses * amu_to_au)
    axes = np.eye(3)
    for axis_index, axis in enumerate(axes):
        translations = np.zeros_like(centered)
        translations[:, axis_index] = root_mass
        rotations = np.cross(np.broadcast_to(axis, centered.shape), centered)
        rotations *= root_mass[:, None]
        rigid[:, axis_index] = translations.reshape(-1)
        rigid[:, 3 + axis_index] = rotations.reshape(-1)

    # The rigid basis has at most six columns; its left singular vectors give
    # a stable orthonormal complement, including the five-dimensional linear
    # molecule case.
    rigid_vectors, singular_values, _ = np.linalg.svd(rigid, full_matrices=True)
    rank_tolerance = (
        np.finfo(float).eps * max(rigid.shape) * singular_values[0]
        if singular_values.size and singular_values[0] > 0.0
        else 0.0
    )
    external_rank = int(np.count_nonzero(singular_values > rank_tolerance))
    vibrational_basis = rigid_vectors[:, external_rank:]
    if vibrational_basis.shape[1] == 0:
        return np.empty(0, dtype=float), np.empty((n_cart, 0), dtype=float)

    reduced_hessian = vibrational_basis.T @ hessian_mw @ vibrational_basis
    reduced_hessian = 0.5 * (reduced_hessian + reduced_hessian.T)
    eigenvalues, eigenvectors = np.linalg.eigh(reduced_hessian)
    modes = vibrational_basis @ eigenvectors
    signs = np.sign(eigenvalues)
    frequencies = signs * np.sqrt(np.abs(eigenvalues)) / cm_1_to_au
    return frequencies, modes
