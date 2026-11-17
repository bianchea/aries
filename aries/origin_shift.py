from __future__ import annotations

from typing import Mapping

import numpy as np


def _copy_data(data: Mapping[str, object]) -> dict:
    copied = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            copied[key] = np.array(value, copy=True)
        else:
            copied[key] = value
    return copied


def _as_vector(value, key: str) -> np.ndarray:
    vector = np.asarray(value)
    if vector.shape != (3,):
        raise ValueError(f"{key} must have shape (3,), got {vector.shape}.")
    return vector


def _cross_columns(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    right = np.asarray(right)
    if right.ndim == 1:
        return np.cross(left, right)
    if right.ndim != 2 or right.shape[0] != 3:
        raise ValueError(f"Expected derivative shape (3, n), got {right.shape}.")
    return np.cross(left[np.newaxis, :], right.T).T


def symmetric_outer_components(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return six symmetric tensor components for left_i right_j + left_j right_i.

    The component order is Gaussian's full symmetric order:
    xx, yy, zz, xy, xz, yz. If ``right`` is shape ``(3, n)``, the result is
    shape ``(6, n)``.
    """
    left = _as_vector(left, "left")
    right = np.asarray(right)
    if right.shape[0] != 3:
        raise ValueError(f"right must have leading dimension 3, got {right.shape}.")
    return np.stack(
        [
            2.0 * left[0] * right[0],
            2.0 * left[1] * right[1],
            2.0 * left[2] * right[2],
            left[0] * right[1] + left[1] * right[0],
            left[0] * right[2] + left[2] * right[0],
            left[1] * right[2] + left[2] * right[1],
        ],
        axis=0,
    )


def shift_electronic_transition_origin(
    data: Mapping[str, object],
    origin_shift,
    *,
    inplace: bool = False,
) -> dict:
    """Shift Gaussian-style RROA transition properties to a new origin.

    ``origin_shift`` is the displacement, in bohr, from the old origin to the
    new origin. This keeps coordinates unchanged and shifts only the electronic
    transition multipoles. The quadrupole convention is the Gaussian velocity
    quadrupole convention used by the fchk parser: the stored six components are
    treated as a symmetric tensor converted with ``Q = -B / excitation_energy``.

    Required fields are ``excitation_energy`` and ``transition_dipole_velocity``.
    If magnetic or quadrupole derivative fields are present, the corresponding
    velocity-dipole derivative fields must also be present so the shifted data
    remain internally consistent.
    """
    result = data if inplace else _copy_data(data)
    shift = _as_vector(np.asarray(origin_shift, dtype=float), "origin_shift")

    if "excitation_energy" not in result:
        raise ValueError("excitation_energy is required for magnetic-dipole shift.")
    excitation_values = np.asarray(result["excitation_energy"], dtype=float)
    if excitation_values.size != 1:
        raise ValueError(
            "excitation_energy must contain exactly one value, "
            f"got shape {excitation_values.shape}."
        )
    excitation_energy = float(excitation_values.reshape(-1)[0])

    if "transition_dipole_velocity" not in result:
        raise ValueError("transition_dipole_velocity is required for origin shift.")
    velocity_dipole = _as_vector(
        result["transition_dipole_velocity"],
        "transition_dipole_velocity",
    )

    if "transition_magnetic_dipole" in result:
        magnetic = np.asarray(result["transition_magnetic_dipole"])
        result["transition_magnetic_dipole"] = (
            magnetic + 0.5j * excitation_energy * np.cross(shift, velocity_dipole)
        )

    if "transition_quadrupole" in result:
        quadrupole = np.asarray(result["transition_quadrupole"])
        if quadrupole.shape != (6,):
            raise ValueError(
                "transition_quadrupole must have shape (6,), "
                f"got {quadrupole.shape}."
            )
        result["transition_quadrupole"] = quadrupole - symmetric_outer_components(
            shift,
            velocity_dipole,
        )

    derivative_pairs = (
        (
            "transition_magnetic_dipole_cart_derivative",
            "transition_dipole_velocity_cart_derivative",
            lambda der: 0.5j * excitation_energy * _cross_columns(shift, der),
        ),
        (
            "transition_quadrupole_cart_derivative",
            "transition_dipole_velocity_cart_derivative",
            lambda der: -symmetric_outer_components(shift, der),
        ),
        (
            "transition_magnetic_dipole_derivative",
            "transition_dipole_velocity_derivative",
            lambda der: 0.5j * excitation_energy * _cross_columns(shift, der),
        ),
        (
            "transition_quadrupole_derivative",
            "transition_dipole_velocity_derivative",
            lambda der: -symmetric_outer_components(shift, der),
        ),
    )
    for target_key, velocity_key, shift_getter in derivative_pairs:
        if target_key not in result:
            continue
        if velocity_key not in result:
            raise ValueError(
                f"{velocity_key} is required when shifting {target_key}."
            )
        result[target_key] = np.asarray(result[target_key]) + shift_getter(
            np.asarray(result[velocity_key])
        )

    return result
