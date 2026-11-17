from __future__ import annotations

from typing import Tuple

import numpy as np

from .constants import amu_to_au


def center_of_mass(coords: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Return the mass-weighted center of coordinates stored as ``(3, n_atoms)``."""
    weights = masses / masses.sum()
    return (coords * weights).sum(axis=1)


def inertia_axes(coords: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Return principal inertia axes for Cartesian coordinates and atomic masses."""
    tensor = np.zeros((3, 3), dtype=float)
    for i in range(coords.shape[1]):
        mass = masses[i]
        x, y, z = coords[:, i]
        tensor[0, 0] += mass * (y * y + z * z)
        tensor[1, 1] += mass * (x * x + z * z)
        tensor[2, 2] += mass * (x * x + y * y)
        tensor[0, 1] -= mass * x * y
        tensor[0, 2] -= mass * x * z
        tensor[1, 2] -= mass * y * z
    tensor[1, 0] = tensor[0, 1]
    tensor[2, 0] = tensor[0, 2]
    tensor[2, 1] = tensor[1, 2]
    _, axes = np.linalg.eigh(tensor)
    return axes


def superpose(
    reference: np.ndarray,
    target: np.ndarray,
    masses: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mass-weight superpose ``target`` onto ``reference`` and return rotation and shift."""
    com_ref = center_of_mass(reference, masses)
    com_tar = center_of_mass(target, masses)
    ref_centered = reference - com_ref[:, None]
    tar_centered = target - com_tar[:, None]

    qmat = np.zeros((4, 4), dtype=float)
    for i in range(reference.shape[1]):
        weight = masses[i]
        xnew, ynew, znew = tar_centered[:, i]
        xref, yref, zref = ref_centered[:, i]

        xy = xnew * yref
        xz = xnew * zref
        yx = ynew * xref
        yz = ynew * zref
        zx = znew * xref
        zy = znew * yref

        diag0 = xnew * xnew + ynew * ynew + znew * znew + xref * xref + yref * yref + zref * zref
        diag1 = 2.0 * xnew * xref
        diag2 = 2.0 * ynew * yref
        diag3 = 2.0 * znew * zref

        qmat[0, 0] += weight * (diag0 - diag1 - diag2 - diag3)
        qmat[1, 1] += weight * (diag0 - diag1 + diag2 + diag3)
        qmat[2, 2] += weight * (diag0 + diag1 - diag2 + diag3)
        qmat[3, 3] += weight * (diag0 + diag1 + diag2 - diag3)

        qmat[1, 0] += weight * 2.0 * (yz - zy)
        qmat[2, 0] += weight * 2.0 * (zx - xz)
        qmat[3, 0] += weight * 2.0 * (xy - yx)
        qmat[2, 1] += weight * 2.0 * (-(xy + yx))
        qmat[3, 1] += weight * 2.0 * (-(xz + zx))
        qmat[3, 2] += weight * 2.0 * (-(yz + zy))

    for i in range(1, 4):
        for j in range(i):
            qmat[j, i] = qmat[i, j]

    eigvals, eigvecs = np.linalg.eigh(qmat)
    min_idx = int(np.argmin(eigvals))
    q0, q1, q2, q3 = eigvecs[:, min_idx]

    q0q0 = q0 * q0
    q1q1 = q1 * q1
    q2q2 = q2 * q2
    q3q3 = q3 * q3

    q0q1 = q0 * q1
    q0q2 = q0 * q2
    q0q3 = q0 * q3
    q1q2 = q1 * q2
    q1q3 = q1 * q3
    q2q3 = q2 * q3

    rot = np.array(
        [
            [q0q0 + q1q1 - q2q2 - q3q3, 2.0 * (q1q2 - q0q3), 2.0 * (q1q3 + q0q2)],
            [2.0 * (q1q2 + q0q3), q0q0 - q1q1 + q2q2 - q3q3, 2.0 * (q2q3 - q0q1)],
            [2.0 * (q1q3 - q0q2), 2.0 * (q2q3 + q0q1), q0q0 - q1q1 - q2q2 + q3q3],
        ],
        dtype=float,
    )

    trans_vec = com_tar - com_ref
    return rot, trans_vec


def rotate_L_matrix(L: np.ndarray, rotation: np.ndarray, n_atoms: int) -> np.ndarray:
    rotated = np.zeros_like(L)
    for i in range(n_atoms):
        sl = slice(3 * i, 3 * i + 3)
        rotated[sl, :] = rotation @ L[sl, :]
    return rotated


def rotate_vector(rotation: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return rotation @ vec


def rotate_matrix(rotation: np.ndarray, mat: np.ndarray) -> np.ndarray:
    return rotation @ mat @ rotation.T


def rotate_quadrupole(rotation: np.ndarray, quad: np.ndarray) -> np.ndarray:
    quad_mat = np.array(
        [
            [quad[0], quad[3], quad[4]],
            [quad[3], quad[1], quad[5]],
            [quad[4], quad[5], quad[2]],
        ],
        dtype=quad.dtype,
    )
    rotated = rotate_matrix(rotation, quad_mat)
    return np.array(
        [
            rotated[0, 0],
            rotated[1, 1],
            rotated[2, 2],
            rotated[0, 1],
            rotated[0, 2],
            rotated[1, 2],
        ],
        dtype=quad.dtype,
    )


def project_cart_derivative(
    cart_der: np.ndarray,
    rotation: np.ndarray,
    Lmat: np.ndarray,
    n_atoms: int,
    masses: np.ndarray,
) -> np.ndarray:
    cart_der = np.asarray(cart_der)
    tmp = np.zeros((cart_der.shape[0], 3, n_atoms), dtype=cart_der.dtype)
    for atom_idx in range(n_atoms):
        for axis_idx in range(3):
            tmp[:, axis_idx, atom_idx] = cart_der[:, 3 * atom_idx + axis_idx]
    for comp_idx in range(cart_der.shape[0]):
        tmp[comp_idx] = rotation.T @ tmp[comp_idx]
    rotated = np.zeros_like(cart_der)
    for atom_idx in range(n_atoms):
        for axis_idx in range(3):
            rotated[:, 3 * atom_idx + axis_idx] = tmp[:, axis_idx, atom_idx]
    L_scaled = Lmat.copy()
    for atom_idx in range(n_atoms):
        sl = slice(3 * atom_idx, 3 * atom_idx + 3)
        L_scaled[sl, :] /= np.sqrt(masses[atom_idx] * amu_to_au)
    return rotated @ L_scaled
