from __future__ import annotations

import re
from typing import Dict

import numpy as np

from .vibrational.normal_modes import normal_modes_from_cartesian_hessian

_FCHK_FIELDS = {
    "Number of atoms": ("I", np.int32),
    "Atomic numbers": ("I", np.int32),
    "Real atomic weights": ("R", np.float64),
    "Current cartesian coordinates": ("R", np.float64),
    "Cartesian Gradient": ("R", np.float64),
    "Cartesian Force Constants": ("R", np.float64),
    "SCF Energy": ("R", np.float64),
    "Total Energy": ("R", np.float64),
    "CIS Energy": ("R", np.float64),
    "ETran scalars": ("I", np.int32),
    "ETran state values": ("R", np.float64),
}


def _skip_fchk_array(fh, count: int, field_type: str, key: str) -> None:
    """Advance over an unused FCHK array without parsing or retaining it."""
    remaining = count
    while remaining > 0:
        line = fh.readline()
        if not line:
            raise ValueError(f"Truncated FCHK array: {key}")
        if field_type in {"C", "H"}:
            # Character entries occupy 12-column fields and may wrap over lines.
            width = len(line.rstrip("\r\n"))
            remaining -= max(1, (width + 11) // 12)
        else:
            remaining -= len(line.split())


def _read_fchk(path: str) -> Dict[str, list]:
    """Read only fields used by the ARIES FCHK-to-vibronic conversion."""
    blocks: Dict[str, list] = {}
    with open(path) as fh:
        while line := fh.readline():
            array_match = re.match(r"^(.+?)\s+([A-Z])\s+N=\s*(\d+)\s*$", line.rstrip())
            if array_match:
                key, field_type, count_text = array_match.groups()
                key, count = key.strip(), int(count_text)
                field = _FCHK_FIELDS.get(key)
                if field is None:
                    _skip_fchk_array(fh, count, field_type, key)
                    continue

                expected_type, dtype = field
                if field_type != expected_type:
                    raise ValueError(
                        f"FCHK field {key!r} has type {field_type}; "
                        f"expected {expected_type}."
                    )
                values = []
                while len(values) < count:
                    values_line = fh.readline()
                    if not values_line:
                        raise ValueError(f"Truncated FCHK array: {key}")
                    parts = values_line.split()[: count - len(values)]
                    values.extend(dtype(value).item() for value in parts)
                blocks[key] = values
                continue

            scalar_match = re.match(r"^(.+?)\s+([A-Z])\s+([^\s]+)\s*$", line.rstrip())
            if scalar_match:
                key, field_type, value = scalar_match.groups()
                key = key.strip()
                field = _FCHK_FIELDS.get(key)
                if field is None:
                    continue
                expected_type, dtype = field
                if field_type != expected_type:
                    raise ValueError(
                        f"FCHK field {key!r} has type {field_type}; "
                        f"expected {expected_type}."
                    )
                blocks[key] = [dtype(value).item()]
    return blocks


def _unpack_lower_triangle(values: np.ndarray, size: int) -> np.ndarray:
    """Return a symmetric matrix from Gaussian lower-triangular packed values."""
    expected = size * (size + 1) // 2
    if values.size != expected:
        raise ValueError(
            f"Expected {expected} packed lower-triangle values for size {size}, "
            f"got {values.size}."
        )
    matrix = np.zeros((size, size), dtype=float)
    index = 0
    for row in range(size):
        for col in range(row + 1):
            matrix[row, col] = values[index]
            matrix[col, row] = values[index]
            index += 1
    return matrix


def _extract_electrans(
    blocks: Dict[str, list],
    natoms: int,
    use_velocity_dipole: bool = False,
) -> Dict[str, np.ndarray] | None:
    if "ETran scalars" not in blocks or "ETran state values" not in blocks:
        return None

    scalars = blocks["ETran scalars"]
    nstates, ndata, nlr, _, iroot, _ = scalars[:6]
    etran = blocks["ETran state values"]

    energy0 = None
    if "SCF Energy" in blocks:
        energy0 = blocks["SCF Energy"][0]
    elif "Total Energy" in blocks:
        energy0 = blocks["Total Energy"][0]
    if energy0 is None:
        raise ValueError("Missing ground-state energy in fchk.")

    fstate = iroot
    idx0 = (fstate - 1) * ndata * nlr
    excitation_energy = etran[idx0] - energy0

    def read_prop(offset: int, size: int) -> np.ndarray:
        start = (fstate - 1) * ndata + offset
        return np.array(etran[start : start + size], dtype=float)

    def read_prop_der(offset: int, size: int) -> np.ndarray:
        offset0 = ndata * nstates * nlr + 3 * ndata + offset
        deriv = np.zeros((size, 3 * natoms), dtype=float)
        for i in range(3 * natoms):
            start = offset0 + i * ndata
            deriv[:, i] = etran[start : start + size]
        return deriv

    dipole_length = read_prop(offset=1, size=3)
    dipole_length_der = read_prop_der(offset=1, size=3)
    dipole_velocity = read_prop(offset=4, size=3) / (-excitation_energy)
    dipole_velocity_der = read_prop_der(offset=4, size=3) / (-excitation_energy)

    if use_velocity_dipole:
        if abs(excitation_energy) < 1.0e-12:
            raise ValueError("Excitation energy too close to zero for gauge scaling.")
        dipole = dipole_velocity
        dipole_der = dipole_velocity_der
    else:
        dipole = dipole_length
        dipole_der = dipole_length_der

    magnetic = 0.5j * read_prop(offset=7, size=3)
    magnetic_der = 0.5j * read_prop_der(offset=7, size=3)

    quad = -read_prop(offset=10, size=6) / excitation_energy
    quad_der = -read_prop_der(offset=10, size=6) / excitation_energy

    return {
        "excitation_energy": np.array(excitation_energy, dtype=float),
        "transition_dipole": dipole,
        "transition_dipole_cart_derivative": dipole_der,
        "transition_dipole_length": dipole_length,
        "transition_dipole_length_cart_derivative": dipole_length_der,
        "transition_dipole_velocity": dipole_velocity,
        "transition_dipole_velocity_cart_derivative": dipole_velocity_der,
        "transition_magnetic_dipole": magnetic,
        "transition_magnetic_dipole_cart_derivative": magnetic_der,
        "transition_quadrupole": quad,
        "transition_quadrupole_cart_derivative": quad_der,
    }


def parse_gaussian_fchk(
    path: str,
    use_velocity_dipole: bool = False,
) -> Dict[str, np.ndarray]:
    """Parse an FCHK and derive vibrational modes from its Cartesian Hessian.

    Gaussian's ``Vib-Modes`` and ``Vib-E2`` blocks are intentionally ignored;
    a Cartesian Force Constants block is required.
    """
    blocks = _read_fchk(path)

    natoms = int(blocks["Number of atoms"][0])
    masses = np.array(blocks["Real atomic weights"], dtype=float)
    coords = np.array(blocks["Current cartesian coordinates"], dtype=float).reshape(natoms, 3).T

    try:
        gradient_values = np.asarray(blocks["Cartesian Gradient"], dtype=float)
    except KeyError:
        raise ValueError(
            "FCHK input has no Cartesian Gradient block; the gradient is required "
            "to assess stationarity and construct the harmonic surface."
        ) from None
    if gradient_values.shape != (3 * natoms,) or not np.all(np.isfinite(gradient_values)):
        raise ValueError(
            "Cartesian Gradient must contain exactly 3*n_atoms finite values."
        )
    gradient = gradient_values.reshape(natoms, 3).T

    try:
        force_constants = blocks["Cartesian Force Constants"]
    except KeyError:
        raise ValueError(
            "FCHK input has no Cartesian Force Constants block; ARIES derives "
            "normal modes and frequencies from this Hessian."
        ) from None
    cartesian_hessian = _unpack_lower_triangle(
        np.asarray(force_constants, dtype=float), 3 * natoms
    )
    freqs, L_initial = normal_modes_from_cartesian_hessian(
        cartesian_hessian, coords.T, masses
    )

    etrans = _extract_electrans(
        blocks,
        natoms,
        use_velocity_dipole=use_velocity_dipole,
    )

    total_energy = None
    if "SCF Energy" in blocks:
        total_energy = blocks["SCF Energy"][0]
    elif "Total Energy" in blocks:
        total_energy = blocks["Total Energy"][0]

    target_state_energy = None
    if "CIS Energy" in blocks:
        target_state_energy = blocks["CIS Energy"][0]
    elif "Total Energy" in blocks:
        te = blocks["Total Energy"][0]
        if total_energy is not None and not np.isclose(te, total_energy):
            target_state_energy = te

    result: Dict[str, np.ndarray] = {
        "coords_initial": coords,
        "coords_intermediate": coords,
        "masses": masses,
        "atomic_numbers": np.array(blocks["Atomic numbers"], dtype=int),
        "freqs_initial": freqs,
        "L_initial": L_initial,
    }
    if total_energy is not None:
        result["total_energy"] = np.array(total_energy, dtype=float)
    if target_state_energy is not None:
        result["target_state_energy"] = np.array(target_state_energy, dtype=float)
    if gradient is not None:
        result["gradient"] = gradient
    result["cartesian_hessian"] = cartesian_hessian

    if etrans is not None:
        result.update(
            {
                "excitation_energy": etrans["excitation_energy"],
                "transition_dipole": etrans["transition_dipole"],
                "transition_dipole_cart_derivative": etrans[
                    "transition_dipole_cart_derivative"
                ],
                "transition_dipole_length": etrans["transition_dipole_length"],
                "transition_dipole_length_cart_derivative": etrans[
                    "transition_dipole_length_cart_derivative"
                ],
                "transition_dipole_velocity": etrans["transition_dipole_velocity"],
                "transition_dipole_velocity_cart_derivative": etrans[
                    "transition_dipole_velocity_cart_derivative"
                ],
                "transition_magnetic_dipole": etrans["transition_magnetic_dipole"],
                "transition_magnetic_dipole_cart_derivative": etrans[
                    "transition_magnetic_dipole_cart_derivative"
                ],
                "transition_quadrupole": etrans["transition_quadrupole"],
                "transition_quadrupole_cart_derivative": etrans[
                    "transition_quadrupole_cart_derivative"
                ],
            }
        )

    return result


def merge_fchk_data(
    initial: Dict[str, np.ndarray],
    intermediate: Dict[str, np.ndarray],
    transition_data: Dict[str, np.ndarray] | None = None,
) -> Dict[str, np.ndarray]:
    result: Dict[str, np.ndarray] = {}
    result["coords_initial"] = initial["coords_initial"]
    result["coords_intermediate"] = intermediate.get("coords_intermediate", initial["coords_initial"])
    result["masses"] = initial["masses"]
    result["atomic_numbers"] = initial["atomic_numbers"]
    if "atomic_numbers" in intermediate and not np.array_equal(
        result["atomic_numbers"], intermediate["atomic_numbers"]
    ):
        raise ValueError("Initial and intermediate fchk files have different atom ordering.")
    result["freqs_initial"] = initial["freqs_initial"]
    result["L_initial"] = initial["L_initial"]
    if "gradient" in initial:
        result["gradient_initial"] = initial["gradient"]
    if "gradient" in intermediate:
        result["gradient_target"] = intermediate["gradient"]

    if "freqs_initial" in intermediate:
        result["freqs_intermediate"] = intermediate["freqs_initial"]
    if "L_initial" in intermediate:
        result["L_intermediate"] = intermediate["L_initial"]
    if "cartesian_hessian" in initial:
        result["cartesian_hessian_initial"] = initial["cartesian_hessian"]
    if "cartesian_hessian" in intermediate:
        result["cartesian_hessian_intermediate"] = intermediate["cartesian_hessian"]

    excitation_energy = None
    if "target_state_energy" in intermediate and "total_energy" in initial:
        excitation_energy = intermediate["target_state_energy"] - initial["total_energy"]
    if excitation_energy is None:
        excitation_energy = intermediate.get("excitation_energy")
    if excitation_energy is None:
        if "total_energy" in intermediate and "total_energy" in initial:
            excitation_energy = intermediate["total_energy"] - initial["total_energy"]
    if excitation_energy is not None:
        result["excitation_energy"] = np.array(excitation_energy, dtype=float)
    if "target_state_energy" in intermediate:
        result["electronic_energy_target_state"] = intermediate["target_state_energy"]
    if "total_energy" in initial:
        result["electronic_energy_initial_state"] = initial["total_energy"]

    if transition_data is not None:
        result.update(transition_data)
    else:
        for key in (
            "transition_dipole",
            "transition_dipole_harmonic_derivative",
            "transition_dipole_cart_derivative",
            "transition_dipole_length",
            "transition_dipole_length_cart_derivative",
            "transition_dipole_velocity",
            "transition_dipole_velocity_cart_derivative",
            "transition_magnetic_dipole",
            "transition_magnetic_dipole_derivative",
            "transition_magnetic_dipole_cart_derivative",
            "transition_quadrupole",
            "transition_quadrupole_derivative",
            "transition_quadrupole_cart_derivative",
        ):
            if key in intermediate:
                result[key] = intermediate[key]

    return result
