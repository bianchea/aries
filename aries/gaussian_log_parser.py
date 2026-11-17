from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np

from .constants import amu_to_au, bohr_to_ang, cm_1_to_au


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"
_FLOAT_RE = re.compile(_NUMBER, re.IGNORECASE)
_FLOAT_TOKEN_RE = re.compile(rf"{_NUMBER}$", re.IGNORECASE)
_FINAL_BLOCK_RE = re.compile(
    r"^\s*## Final transition moments of Property\s+([A-Za-z])\s*##\s*$"
)
_FINAL_PROPERTY_RE = re.compile(
    r"^\s*(\d+)\.\s*-\s*(.*?)\s*\(\s*Len\s*:\s*(\d+)\s*\)\s*$",
    re.IGNORECASE,
)
_PROPERTY_SECTION_RE = re.compile(r"^\s*-\s*Property\s+(\d+)\s*-\s*$", re.IGNORECASE)


def _parse_floats(text: str) -> List[float]:
    return [float(raw.replace("D", "E").replace("d", "e")) for raw in _FLOAT_RE.findall(text)]


def _is_number(token: str) -> bool:
    return _FLOAT_TOKEN_RE.fullmatch(token) is not None


def _as_float(token: str) -> float:
    if not _is_number(token):
        raise ValueError(f"Expected a numeric Gaussian field, got {token!r}.")
    return float(token.replace("D", "E").replace("d", "e"))


def _find_line_index(lines: List[str], prefix: str, start: int = 0) -> int | None:
    for index in range(start, len(lines)):
        if lines[index].strip().startswith(prefix):
            return index
    return None


def _parse_separator_table(
    lines: List[str],
    title_prefix: str,
    min_columns: int,
    value_columns: slice,
    error_message: str,
) -> List[List[float]]:
    title_index = _find_line_index(lines, title_prefix)
    if title_index is None:
        raise ValueError(error_message)

    separators = []
    for index in range(title_index + 1, len(lines)):
        if "----" in lines[index]:
            separators.append(index)
            if len(separators) == 2:
                break
    if len(separators) < 2:
        raise ValueError(error_message)

    rows = []
    row_index = separators[1] + 1
    while row_index < len(lines) and "----" not in lines[row_index]:
        parts = lines[row_index].split()
        if len(parts) >= min_columns:
            selected = parts[value_columns]
            if all(_is_number(value) for value in selected):
                rows.append([_as_float(value) for value in selected])
        row_index += 1

    if not rows:
        raise ValueError(error_message)
    return rows


def _read_property_values(
    lines: List[str], start: int, value_count: int
) -> Tuple[np.ndarray, int]:
    """Read a labeled property row without treating numbers in its label as data."""
    values: List[float] = []
    index = start
    while len(values) < value_count:
        if index >= len(lines):
            raise ValueError("Truncated transition-property data in Gaussian log.")
        text = lines[index]
        if ":" in text:
            text = text.split(":", 1)[1]
        tokens = text.split()
        numeric = [token for token in tokens if _is_number(token)]
        if not numeric and values:
            raise ValueError("Truncated transition-property row in Gaussian log.")
        values.extend(_as_float(token) for token in numeric)
        index += 1
    return np.array(values[:value_count], dtype=float), index


def _parse_block_matrix(lines: List[str], marker: str, rows: int, cols: int) -> np.ndarray:
    marker_index = _find_line_index(lines, marker)
    if marker_index is None:
        raise ValueError(f"{marker} block not found in log file.")

    mat = np.zeros((rows, cols), dtype=float)
    filled = np.zeros(cols, dtype=bool)
    index = marker_index + 1
    while index < len(lines) and not np.all(filled):
        header = _integer_header(lines[index])
        if not header:
            index += 1
            continue
        if any(column < 1 or column > cols for column in header):
            index += 1
            continue
        index += 1
        row_count = 0
        while index < len(lines) and row_count < rows:
            parts = lines[index].split()
            if len(parts) >= len(header) + 1 and parts[0].isdigit() and all(
                _is_number(token) for token in parts[1 : len(header) + 1]
            ):
                row = int(parts[0]) - 1
                if not 0 <= row < rows:
                    raise ValueError(f"Malformed row index in {marker} block.")
                for column, token in zip(header, parts[1 : len(header) + 1]):
                    mat[row, column - 1] = _as_float(token)
                row_count += 1
            elif parts and all(part.isdigit() for part in parts):
                break
            index += 1
        if row_count != rows:
            raise ValueError(f"Incomplete matrix block after {marker}.")
        filled[np.asarray(header, dtype=int) - 1] = True
    if not np.all(filled):
        raise ValueError(f"Incomplete {marker} matrix: parsed {filled.sum()} of {cols} columns.")
    return mat


def _integer_header(line: str) -> List[int] | None:
    parts = line.split()
    if parts and all(part.isdigit() for part in parts):
        return [int(part) for part in parts]
    return None


def _parse_indexed_vector(lines: List[str], marker: str, size: int) -> np.ndarray:
    marker_index = _find_line_index(lines, marker)
    if marker_index is None:
        raise ValueError(f"{marker} block not found in log file.")

    values: Dict[int, float] = {}
    index = marker_index + 1
    while index < len(lines) and len(values) < size:
        parts = lines[index].split()
        if len(parts) == 2 and parts[0].isdigit() and _is_number(parts[1]):
            row = int(parts[0])
            if 1 <= row <= size:
                values[row] = _as_float(parts[1])
        index += 1

    if len(values) != size:
        raise ValueError(f"Expected {size} indexed values in {marker}, got {len(values)}.")
    return np.array([values[row] for row in range(1, size + 1)], dtype=float)


def _parse_intermediate_frequencies(lines: List[str], size: int) -> np.ndarray | None:
    target_sections = (
        "## Data for intermediate state ##",
        "## Data for intermediate ##",
        "## Data for final state ##",
        "## Final eigenvalues/vectors for final state ##",
    )
    for section_start, line in enumerate(lines):
        if not any(line.strip().startswith(header) for header in target_sections):
            continue
        section_end = next(
            (
                index
                for index in range(section_start + 1, len(lines))
                if lines[index].strip().startswith("## ")
            ),
            len(lines),
        )
        frequency_headers = [
            index
            for index in range(section_start + 1, section_end)
            if "Reading: Frequencies" in lines[index]
            or lines[index].strip().startswith("#### Frequencies")
        ]
        for read_index in frequency_headers:
            values: Dict[int, float] = {}
            for current in range(read_index + 1, section_end):
                stripped = lines[current].strip()
                if stripped.startswith("#### "):
                    break
                parts = stripped.split()
                if len(parts) >= 2 and parts[0].isdigit() and _is_number(parts[1]):
                    mode = int(parts[0])
                    if 1 <= mode <= size:
                        values[mode] = _as_float(parts[1])
                    if len(values) == size:
                        return np.array([values[mode] for mode in range(1, size + 1)])
    return None


def _parse_zero_zero_energy(lines: List[str]) -> float | None:
    for line in lines:
        match = re.search(
            rf"Energy of the 0-0 transition:\s*({_NUMBER})",
            line,
            re.IGNORECASE,
        )
        if match:
            return _as_float(match.group(1)) * cm_1_to_au
    return None


def _parse_standard_orientation(lines: List[str]) -> np.ndarray:
    coords = _parse_separator_table(
        lines,
        "Standard orientation:",
        min_columns=6,
        value_columns=slice(3, 6),
        error_message="Standard orientation block not found in log file.",
    )
    return np.array(coords, dtype=float).T


def _parse_masses(lines: List[str]) -> np.ndarray:
    masses: Dict[int, float] = {}
    for line in lines:
        match = re.search(
            rf"Atom\s+(\d+)\s+has atomic number\s+\d+\s+and mass\s+({_NUMBER})",
            line,
            re.IGNORECASE,
        )
        if match:
            idx = int(match.group(1))
            masses[idx] = _as_float(match.group(2))
    if not masses:
        raise ValueError("Atomic masses not found in Thermochemistry section.")
    expected_indices = list(range(1, max(masses) + 1))
    if sorted(masses) != expected_indices:
        raise ValueError("Gaussian atomic masses are not indexed contiguously from 1.")
    return np.array([masses[index] for index in expected_indices], dtype=float)


def _parse_frequencies_and_modes(
    lines: List[str], n_at: int
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Read Gaussian frequency tables, retaining separate harmonic analyses."""
    groups: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    active_group: int | None = None

    for line_index, line in enumerate(lines):
        if "Harmonic frequencies" in line:
            groups.append([])
            active_group = len(groups) - 1

        stripped = line.strip()
        if not stripped.startswith("Frequencies --"):
            continue
        if active_group is None:
            groups.append([])
            active_group = 0

        frequency_values = _parse_floats(stripped.split("--", 1)[1])
        if not frequency_values:
            raise ValueError("Empty Gaussian Frequencies -- row.")
        mode_header = next(
            (
                index
                for index in range(line_index + 1, min(len(lines), line_index + 12))
                if "Atom  AN" in lines[index]
            ),
            None,
        )
        if mode_header is None:
            raise ValueError("Normal-coordinate header missing after Gaussian frequencies.")

        n_modes = len(frequency_values)
        cart_modes = np.empty((3 * n_at, n_modes), dtype=float)
        atom = 0
        row_index = mode_header + 1
        while atom < n_at and row_index < len(lines):
            parts = lines[row_index].split()
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                coordinate_tokens = parts[2:]
                if len(coordinate_tokens) < 3 * n_modes or not all(
                    _is_number(token) for token in coordinate_tokens[: 3 * n_modes]
                ):
                    raise ValueError(
                        f"Malformed normal-coordinate row for atom {atom + 1}."
                    )
                for mode in range(n_modes):
                    xyz = [
                        _as_float(value)
                        for value in coordinate_tokens[3 * mode : 3 * mode + 3]
                    ]
                    cart_modes[3 * atom : 3 * atom + 3, mode] = xyz
                atom += 1
            elif parts and parts[0].isdigit():
                raise ValueError("Malformed atom labels in normal-coordinate table.")
            elif "Frequencies --" in lines[row_index] or "Harmonic frequencies" in lines[row_index]:
                break
            row_index += 1
        if atom != n_at:
            raise ValueError(
                f"Incomplete normal-coordinate table: read {atom} of {n_at} atoms."
            )
        groups[active_group].append((np.asarray(frequency_values, dtype=float), cart_modes))

    results = []
    for group in groups:
        if group:
            results.append(
                (
                    np.concatenate([block[0] for block in group]),
                    np.concatenate([block[1] for block in group], axis=1),
                )
            )
    if not results:
        raise ValueError("Normal mode data not found in log file.")
    return results


def _parse_transition_moments(
    lines: List[str],
    n_at: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    data: Dict[str, np.ndarray] = {}
    derivatives: Dict[str, np.ndarray] = {}
    start = _find_line_index(lines, "Transition moments")
    if start is None:
        raise ValueError("Transition moments block not found in log file.")

    current_key = None
    current_size = 0
    axis_map = {"X": 0, "Y": 1, "Z": 2}
    i = start + 1
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith(("## Final transition moments", "Information on Transitions")):
            break

        if stripped.startswith("#### Property:"):
            name = stripped.split("#### Property:", 1)[1].strip().strip("# ")
            current_key, current_size = _property_spec(name) or (None, 0)
            if current_key is not None:
                derivatives[current_key] = np.zeros((current_size, 3 * n_at), dtype=float)
            i += 1
            continue

        if current_key is not None and re.match(r"^Xeq\b", stripped):
            data[current_key], i = _read_property_values(lines, i, current_size)
            continue

        match = re.match(r"^d/d([XYZ])\(\s*(\d+)\s*\)", stripped)
        if current_key is not None and match:
            axis = axis_map[match.group(1)]
            atom = int(match.group(2))
            if not 1 <= atom <= n_at:
                raise ValueError(f"Transition derivative references invalid atom {atom}.")
            values, i = _read_property_values(lines, i, current_size)
            column = 3 * (atom - 1) + axis
            derivatives[current_key][:, column] = values
            continue

        i += 1

    if "transition_dipole" not in data:
        raise ValueError("Missing transition moments for: transition_dipole")

    for key, size in (
        ("transition_magnetic_dipole", 3),
        ("transition_quadrupole", 6),
    ):
        if key not in data:
            data[key] = np.zeros(size, dtype=float)
            derivatives[key] = np.zeros((size, 3 * n_at), dtype=float)

    return data, derivatives


def parse_gaussian_log(path: str) -> Dict[str, np.ndarray]:
    """Parse the harmonic transform and transition properties from a Gaussian log.

    Cartesian transition derivatives are projected onto the first printed
    normal-mode set as a fallback. If Gaussian's finalized Property A tables
    are present, those normal-mode values replace the corresponding properties
    independently. Printed Duschinsky matrices are returned without transposing.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        lines = handle.readlines()

    coords_ang = _parse_standard_orientation(lines)
    masses = _parse_masses(lines)
    n_at = masses.shape[0]
    if coords_ang.shape != (3, n_at):
        raise ValueError(
            f"Geometry contains {coords_ang.shape[1]} atoms but Gaussian lists {n_at} masses."
        )
    blocks = _parse_frequencies_and_modes(lines, n_at)
    L_initial = blocks[0][1]
    n_vib = blocks[0][0].size
    moments, derivatives = _parse_transition_moments(lines, n_at)

    final_moments = _parse_final_moment_data(lines, n_modes=n_vib)
    zero_zero_energy = _parse_zero_zero_energy(lines)
    if zero_zero_energy is None:
        raise ValueError("Energy of the 0-0 transition not found in log file.")
    excitation_energy = zero_zero_energy

    moments["transition_magnetic_dipole"] = -1j * moments["transition_magnetic_dipole"]
    derivatives["transition_magnetic_dipole"] = -1j * derivatives["transition_magnetic_dipole"]
    moments["transition_quadrupole"] = -moments["transition_quadrupole"] / excitation_energy
    derivatives["transition_quadrupole"] = -derivatives["transition_quadrupole"] / excitation_energy

    gradient: np.ndarray | None = None
    forces_start = _find_line_index(lines, "Forces in standard orientation")
    if forces_start is not None:
        try:
            forces = _parse_separator_table(
                lines[forces_start:],
                "Forces in standard orientation",
                min_columns=5,
                value_columns=slice(2, 5),
                error_message="Failed to parse forces in standard orientation.",
            )
        except ValueError:
            forces = []
        if len(forces) == n_at:
            gradient = -np.array(forces, dtype=float).T

    if L_initial.shape != (3 * n_at, n_vib):
        raise ValueError("Initial Cartesian normal-mode matrix has inconsistent dimensions.")
    coords_bohr = coords_ang / bohr_to_ang
    L_mass = L_initial.copy()
    for i in range(n_at):
        L_mass[3 * i : 3 * i + 3, :] /= np.sqrt(masses[i] * amu_to_au)

    dipole_der = derivatives["transition_dipole"] @ L_mass
    magnetic_der = derivatives["transition_magnetic_dipole"] @ L_mass
    quadrupole_der = derivatives["transition_quadrupole"] @ L_mass

    result: Dict[str, np.ndarray] = {
        "coords_initial": coords_bohr,
        "coords_intermediate": coords_bohr,
        "masses": masses,
        "freqs_initial": blocks[0][0],
        "L_initial": blocks[0][1],
        "excitation_energy": np.array(excitation_energy, dtype=float),
        "transition_dipole": moments["transition_dipole"],
        "transition_dipole_harmonic_derivative": dipole_der,
        "transition_magnetic_dipole": moments["transition_magnetic_dipole"],
        "transition_magnetic_dipole_derivative": magnetic_der,
        "transition_quadrupole": moments["transition_quadrupole"],
        "transition_quadrupole_derivative": quadrupole_der,
    }

    # Finalized Gaussian properties are already expressed in its normal-mode
    # basis. Apply them independently of optional Duschinsky data: some OPA/RROA
    # logs print the final property tables without a complete RR transform.
    if final_moments is not None:
        final_values, final_derivatives = final_moments
        if "transition_dipole" in final_values:
            result["transition_dipole"] = final_values["transition_dipole"]
        if "transition_magnetic_dipole" in final_values:
            result["transition_magnetic_dipole"] = -1j * final_values[
                "transition_magnetic_dipole"
            ]
        if "transition_quadrupole" in final_values:
            result["transition_quadrupole"] = (
                -final_values["transition_quadrupole"] / excitation_energy
            )

        if "transition_dipole" in final_derivatives:
            result["transition_dipole_harmonic_derivative"] = final_derivatives[
                "transition_dipole"
            ]
        if "transition_magnetic_dipole" in final_derivatives:
            result["transition_magnetic_dipole_derivative"] = -1j * final_derivatives[
                "transition_magnetic_dipole"
            ]
        if "transition_quadrupole" in final_derivatives:
            result["transition_quadrupole_derivative"] = (
                -final_derivatives["transition_quadrupole"] / excitation_energy
            )

    if _find_line_index(lines, "Duschinsky matrix") is not None:
        jmat = _parse_block_matrix(lines, "Duschinsky matrix", n_vib, n_vib)
        kvec = _parse_indexed_vector(lines, "Shift Vector", n_vib)
        target_freqs = _parse_intermediate_frequencies(lines, n_vib)
        if target_freqs is None and len(blocks) > 1:
            target_freqs = blocks[1][0]
        if target_freqs is None:
            raise ValueError("Intermediate frequencies not found in log file.")

        omega_initial = blocks[0][0] * cm_1_to_au
        omega_target = target_freqs * cm_1_to_au
        zero_point_diff = zero_zero_energy

        result.update(
            {
                "Duschinsky_matrix": jmat,
                "Duschinsky_vector": kvec,
                "zero_point_diff": np.array(zero_point_diff, dtype=float),
                "harmonic_energies_initial_state": omega_initial,
                "harmonic_energies_target_state": omega_target,
                "freqs_intermediate": target_freqs,
            }
        )

    if gradient is not None:
        result["gradient"] = gradient
    if len(blocks) > 1:
        result["freqs_intermediate"] = blocks[1][0]
        result["L_intermediate"] = blocks[1][1]
    return result


def _property_spec(name: str) -> Tuple[str, int] | None:
    normalized = " ".join(name.casefold().replace("_", " ").split())
    if "magnetic" in normalized and "dipole" in normalized:
        return "transition_magnetic_dipole", 3
    if "quadrupole" in normalized:
        return "transition_quadrupole", 6
    if "electric" in normalized and "dipole" in normalized:
        return "transition_dipole", 3
    return None


def _final_property_block(lines: List[str]) -> Tuple[int, int] | None:
    markers = [
        (index, match.group(1).upper())
        for index, line in enumerate(lines)
        if (match := _FINAL_BLOCK_RE.match(line))
    ]
    if not markers:
        return None

    # A is the reference-property set. Choose the last A when a log contains
    # repeated calculations; otherwise use the last available final block.
    selected = next((item for item in reversed(markers) if item[1] == "A"), markers[-1])
    start = selected[0]
    end = next((index for index, _ in markers if index > start), len(lines))
    return start, end


def _declared_final_properties(
    lines: List[str], start: int, end: int
) -> Dict[int, Tuple[str, int]]:
    properties: Dict[int, Tuple[str, int]] = {}
    for line in lines[start:end]:
        match = _FINAL_PROPERTY_RE.match(line)
        if match:
            spec = _property_spec(match.group(2))
            if spec is None:
                continue
            property_id = int(match.group(1))
            declared_size = int(match.group(3))
            if declared_size != spec[1]:
                raise ValueError(
                    f"Gaussian property {match.group(2)!r} declares length {declared_size}; "
                    f"expected {spec[1]}."
                )
            properties[property_id] = spec
    return properties


def _property_ranges(
    lines: List[str], start: int, end: int, property_ids: List[int]
) -> Dict[int, Tuple[int, int]]:
    markers = []
    for index in range(start, end):
        match = _PROPERTY_SECTION_RE.match(lines[index])
        if match:
            markers.append((index, int(match.group(1))))
    if markers:
        result: Dict[int, Tuple[int, int]] = {}
        for position, (index, property_id) in enumerate(markers):
            next_index = markers[position + 1][0] if position + 1 < len(markers) else end
            result[property_id] = (index + 1, next_index)
        return result
    if len(property_ids) == 1:
        return {property_ids[0]: (start, end)}
    return {}


def _parse_vector_groups(
    lines: List[str], start: int, end: int, expected_size: int
) -> List[np.ndarray]:
    groups: List[Dict[int, float]] = []
    current: Dict[int, float] = {}
    for line in lines[start:end]:
        parts = line.split()
        if len(parts) != 2 or not parts[0].isdigit() or not _is_number(parts[1]):
            continue
        row = int(parts[0])
        if not 1 <= row <= expected_size:
            continue
        if row == 1 and current:
            groups.append(current)
            current = {}
        current[row] = _as_float(parts[1])
    if current:
        groups.append(current)

    parsed = []
    for group in groups:
        if len(group) == expected_size:
            parsed.append(
                np.array([group[row] for row in range(1, expected_size + 1)], dtype=float)
            )
        elif group:
            raise ValueError(
                f"Incomplete Gaussian property vector: expected {expected_size} entries, "
                f"found {len(group)}."
            )
    return parsed


def _mode_header(line: str, n_modes: int | None = None) -> List[int] | None:
    columns = _integer_header(line)
    if not columns or len(columns) > 8 or min(columns) < 1:
        return None
    if any(right <= left for left, right in zip(columns, columns[1:])):
        return None
    if n_modes is not None and max(columns) > n_modes:
        return None
    return columns


def _infer_mode_count(lines: List[str], start: int, end: int) -> int | None:
    maxima = [
        max(columns)
        for line in lines[start:end]
        if (columns := _mode_header(line)) is not None
    ]
    return max(maxima) if maxima else None


def _parse_mode_matrix(
    lines: List[str],
    start: int,
    end: int,
    n_rows: int,
    n_modes: int,
) -> Tuple[np.ndarray | None, int]:
    matrix = np.zeros((n_rows, n_modes), dtype=float)
    filled = np.zeros((n_rows, n_modes), dtype=bool)
    started = False
    index = start
    while index < end:
        columns = _mode_header(lines[index], n_modes)
        if columns is None:
            index += 1
            continue
        started = True
        index += 1
        rows_read = 0
        while index < end and rows_read < n_rows:
            parts = lines[index].split()
            valid_row = (
                len(parts) >= len(columns) + 1
                and parts[0].isdigit()
                and all(_is_number(value) for value in parts[1 : len(columns) + 1])
            )
            if valid_row:
                row = int(parts[0])
                if not 1 <= row <= n_rows:
                    raise ValueError(f"Gaussian derivative matrix row {row} is out of range.")
                for column, token in zip(columns, parts[1 : len(columns) + 1]):
                    matrix[row - 1, column - 1] = _as_float(token)
                    filled[row - 1, column - 1] = True
                rows_read += 1
                index += 1
                continue
            if _mode_header(lines[index], n_modes) is not None:
                break
            index += 1
        if rows_read != n_rows:
            raise ValueError("Incomplete rows in Gaussian normal-mode property derivative.")
        if np.all(filled):
            return matrix, index

    if not started:
        return None, start
    if not np.all(filled):
        missing = int((~filled).sum())
        raise ValueError(
            f"Incomplete Gaussian normal-mode property derivative: {missing} entries are missing."
        )
    return matrix, index


def _parse_final_moment_data(
    lines: List[str], n_modes: int | None = None
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]] | None:
    """Parse Gaussian's finalized property A tables, independent of RR/RROA content."""
    bounds = _final_property_block(lines)
    if bounds is None:
        return None
    block_start, block_end = bounds
    properties = _declared_final_properties(lines, block_start, block_end)
    if not properties:
        raise ValueError("Final transition-moment block contains no recognized properties.")

    reference_header = _find_line_index(lines, "#### Reference geometry", block_start)
    if reference_header is None or reference_header >= block_end:
        raise ValueError("Final transition-moment reference geometry is missing.")
    derivative_header = _find_line_index(
        lines, "#### 1st derivatives", reference_header + 1
    )
    if derivative_header is not None and derivative_header >= block_end:
        derivative_header = None
    reference_end = derivative_header if derivative_header is not None else block_end
    derivative_start = derivative_header + 1 if derivative_header is not None else block_end
    property_ids = list(properties)

    values: Dict[str, np.ndarray] = {}
    ref_ranges = _property_ranges(lines, reference_header + 1, reference_end, property_ids)
    if ref_ranges:
        for property_id, (key, size) in properties.items():
            bounds_for_property = ref_ranges.get(property_id)
            if bounds_for_property is None:
                continue
            vectors = _parse_vector_groups(
                lines, bounds_for_property[0], bounds_for_property[1], size
            )
            if vectors:
                values[key] = vectors[0]
    else:
        cursor = reference_header + 1
        for property_id, (key, size) in properties.items():
            vectors = _parse_vector_groups(lines, cursor, reference_end, size)
            if not vectors:
                break
            values[key] = vectors[0]
            # In an unmarked multi-property table, vectors are printed in the
            # same order as the Stored properties list. Advance past this one.
            row_count = 0
            while cursor < reference_end and row_count < size:
                parts = lines[cursor].split()
                if len(parts) == 2 and parts[0].isdigit() and _is_number(parts[1]):
                    row_count += 1
                cursor += 1

    derivatives: Dict[str, np.ndarray] = {}
    if derivative_start < block_end:
        mode_count = n_modes or _infer_mode_count(lines, derivative_start, block_end)
        if mode_count is not None:
            derivative_ranges = _property_ranges(
                lines, derivative_start, block_end, property_ids
            )
            if derivative_ranges:
                for property_id, (key, size) in properties.items():
                    property_bounds = derivative_ranges.get(property_id)
                    if property_bounds is None:
                        continue
                    matrix, _ = _parse_mode_matrix(
                        lines,
                        property_bounds[0],
                        property_bounds[1],
                        size,
                        mode_count,
                    )
                    if matrix is not None:
                        derivatives[key] = matrix
            else:
                cursor = derivative_start
                for property_id, (key, size) in properties.items():
                    matrix, next_cursor = _parse_mode_matrix(
                        lines, cursor, block_end, size, mode_count
                    )
                    if matrix is None:
                        break
                    derivatives[key] = matrix
                    cursor = next_cursor

    return values, derivatives


def _standardize_final_moments(
    values: Dict[str, np.ndarray], derivatives: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    if "transition_dipole" not in values:
        raise ValueError("Missing final transition data for transition_dipole.")
    result: Dict[str, np.ndarray] = {
        "transition_dipole": values["transition_dipole"],
        "transition_magnetic_dipole": -1j * values.get(
            "transition_magnetic_dipole", np.zeros(3)
        ),
        "transition_quadrupole": values.get("transition_quadrupole", np.zeros(6)),
    }
    if "transition_dipole" in derivatives:
        result["transition_dipole_harmonic_derivative"] = derivatives[
            "transition_dipole"
        ]
    if "transition_magnetic_dipole" in derivatives:
        result["transition_magnetic_dipole_derivative"] = -1j * derivatives[
            "transition_magnetic_dipole"
        ]
    if "transition_quadrupole" in derivatives:
        result["transition_quadrupole_derivative"] = derivatives[
            "transition_quadrupole"
        ]
    return result


def parse_gaussian_log_final_moments(path: str) -> Dict[str, np.ndarray]:
    """Return finalized Gaussian moments in ARIES property conventions.

    Magnetic properties use ARIES' ``-1j`` convention. Quadrupole values are
    returned as printed here; the full log parser applies its energy scaling.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        parsed = _parse_final_moment_data(handle.read().splitlines())
    if parsed is None:
        raise ValueError("Final transition moments block not found in log file.")
    return _standardize_final_moments(*parsed)
