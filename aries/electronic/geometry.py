"""Geometry and Cartesian-derivative helpers for electronic inputs."""

import numpy as np

from aries.constants import amu_to_au


def center_of_mass(coords, masses):
    """Return the center of mass for coordinates shaped ``(3, n_atoms)``."""

    weights = masses / masses.sum()
    return (coords * weights).sum(axis=1)


def inertia_axes(coords, masses):
    """Return principal inertia axes for Cartesian coordinates."""

    tensor = np.zeros((3, 3), dtype=float)
    for atom_index in range(coords.shape[1]):
        mass = masses[atom_index]
        x, y, z = coords[:, atom_index]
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


def superpose(reference, target, masses):
    """Mass-weight superpose ``target`` onto ``reference``.

    Returns ``(rotation, translation)`` where ``rotation @ (target - translation)``
    is aligned to ``reference``.
    """

    com_ref = center_of_mass(reference, masses)
    com_target = center_of_mass(target, masses)
    ref_centered = reference - com_ref[:, None]
    target_centered = target - com_target[:, None]

    qmat = np.zeros((4, 4), dtype=float)
    for atom_index in range(reference.shape[1]):
        weight = masses[atom_index]
        xnew, ynew, znew = target_centered[:, atom_index]
        xref, yref, zref = ref_centered[:, atom_index]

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

    for row in range(1, 4):
        for col in range(row):
            qmat[col, row] = qmat[row, col]

    _eigvals, eigvecs = np.linalg.eigh(qmat)
    q0, q1, q2, q3 = eigvecs[:, int(np.argmin(_eigvals))]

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

    rotation = np.array(
        [
            [q0q0 + q1q1 - q2q2 - q3q3, 2.0 * (q1q2 - q0q3), 2.0 * (q1q3 + q0q2)],
            [2.0 * (q1q2 + q0q3), q0q0 - q1q1 + q2q2 - q3q3, 2.0 * (q2q3 - q0q1)],
            [2.0 * (q1q3 - q0q2), 2.0 * (q2q3 + q0q1), q0q0 - q1q1 - q2q2 + q3q3],
        ],
        dtype=float,
    )
    return rotation, com_target - com_ref


def rotate_l_matrix(modes, rotation, n_atoms):
    rotated = np.zeros_like(modes)
    for atom_index in range(n_atoms):
        block = slice(3 * atom_index, 3 * atom_index + 3)
        rotated[block, :] = rotation @ modes[block, :]
    return rotated


def rotate_vector(rotation, vector):
    vector = np.asarray(vector)
    if vector.ndim == 1:
        return rotation @ vector
    return rotation @ vector


def project_cart_derivative(cart_derivative, rotation, modes, n_atoms, masses):
    """Project ``d(property)/dx`` onto mass-weighted normal coordinates."""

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

    scaled_modes = modes.copy()
    for atom_index in range(n_atoms):
        block = slice(3 * atom_index, 3 * atom_index + 3)
        scaled_modes[block, :] /= np.sqrt(masses[atom_index] * amu_to_au)
    return rotated @ scaled_modes
