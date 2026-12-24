"""Small, explicit importer for ORCA Hessian and ESD text files.

The importer translates ORCA's printed initial/final dimensionless Duschinsky
relation into ARIES's physical mass-weighted coordinate convention.  It does
not invoke ORCA or attempt to parse arbitrary ORCA output.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from ..constants import cm_1_to_au


def _section_lines(path: Path, section: str) -> list[str]:
    lines = Path(path).read_text(errors="replace").splitlines()
    marker = f"${section}".lower()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip().lower() == marker)
    except StopIteration as exc:
        raise ValueError(f"ORCA Hessian has no ${section} section: {path}") from exc
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].lstrip().startswith("$")), len(lines))
    return lines[start + 1:end]


def read_orca_hessian_frequencies(path: str | Path, *, remove_external: bool = True) -> np.ndarray:
    """Read vibrational frequencies in cm^-1 from an ORCA ``.hess`` file."""
    lines = [line for line in _section_lines(Path(path), "vibrational_frequencies")
             if line.strip()]
    if not lines:
        raise ValueError("empty ORCA vibrational-frequency section")
    count = int(lines[0].split()[0])
    values = np.asarray([float(line.split()[1]) for line in lines[1:count + 1]])
    if values.size != count:
        raise ValueError(f"expected {count} ORCA frequencies, found {values.size}")
    if remove_external:
        if count < 7:
            raise ValueError("cannot remove six external modes from this Hessian")
        values = values[6:]
    return values


def _read_printed_matrix(text: str, heading: str, end_heading: str) -> np.ndarray:
    try:
        block = text.split(heading, 1)[1].split(end_heading, 1)[0]
    except IndexError as exc:
        raise ValueError(f"missing ORCA matrix block {heading!r}") from exc
    entries: dict[tuple[int, int], float] = {}
    columns: list[int] | None = None
    for line in block.splitlines():
        fields = line.split()
        if fields and all(re.fullmatch(r"\d+", item) for item in fields):
            columns = [int(item) for item in fields]
            continue
        if columns and len(fields) == len(columns) + 1 and re.fullmatch(r"\d+", fields[0]):
            try:
                row_values = [float(item) for item in fields[1:]]
            except ValueError:
                continue
            row = int(fields[0])
            entries.update({(row, column): value for column, value in zip(columns, row_values)})
    if not entries:
        raise ValueError(f"empty ORCA matrix block {heading!r}")
    dimension = 1 + max(max(row for row, _ in entries), max(column for _, column in entries))
    matrix = np.full((dimension, dimension), np.nan)
    for (row, column), value in entries.items():
        matrix[row, column] = value
    if not np.isfinite(matrix).all():
        raise ValueError(f"incomplete {dimension}x{dimension} ORCA matrix")
    return matrix


def read_orca_esd_j(text: str) -> np.ndarray:
    return _read_printed_matrix(text, "The J matrix is:", "The <|Jmax|>")


def read_orca_esd_k(text: str) -> np.ndarray:
    try:
        block = text.split("The K vector (dimensionless) is:", 1)[1].split(
            "The sum of K*K", 1)[0]
    except IndexError as exc:
        raise ValueError("missing ORCA dimensionless K vector") from exc
    values: dict[int, float] = {}
    for line in block.splitlines():
        match = re.match(r"\s*(\d+)\s+([-+0-9.Ee]+)", line)
        if match:
            values[int(match.group(1)) - 1] = float(match.group(2))
    if not values:
        raise ValueError("empty ORCA K vector")
    result = np.asarray([values[index] for index in range(max(values) + 1)])
    return result


def _required_float(pattern: str, text: str, label: str) -> float:
    match = re.search(pattern, text, re.MULTILINE)
    if not match:
        raise ValueError(f"missing ORCA {label}")
    return float(match.group(1))


@dataclass(frozen=True)
class OrcaESDData:
    """Molecular quantities extracted from one ORCA ESD calculation."""

    ground_frequencies_cm: np.ndarray
    excited_frequencies_cm: np.ndarray
    j_dimensionless: np.ndarray
    k_dimensionless: np.ndarray
    zero_zero_energy_cm: float
    transition_dipole_au: np.ndarray
    temperature_k: float
    coordinate_system: str

    @classmethod
    def read(cls, ground_hessian: str | Path, excited_hessian: str | Path,
             esd_output: str | Path) -> "OrcaESDData":
        text = Path(esd_output).read_text(errors="replace")
        dipole_match = re.search(
            r"Reference transition dipole \(x,y,z\):\s*"
            r"\(([-+0-9.eE]+)\s+[-+0-9.eE]+\),\s*"
            r"\(([-+0-9.eE]+)\s+[-+0-9.eE]+\),\s*"
            r"\(([-+0-9.eE]+)\s+[-+0-9.eE]+\)", text)
        if not dipole_match:
            # Older outputs still print the ordinary length-gauge spectrum.
            dipole_match = re.search(
                r"0-\S+\s+->\s+1-\S+\s+[-+0-9.]+\s+[-+0-9.]+\s+"
                r"[-+0-9.]+\s+[-+0-9.]+\s+[-+0-9.]+\s+"
                r"([-+0-9.]+)\s+([-+0-9.]+)\s+([-+0-9.]+)", text)
        if not dipole_match:
            raise ValueError("missing ORCA reference transition dipole")
        coordinate_match = re.search(r"Coordinate system:\s*\.\.\.\s*(.+)", text)
        return cls(
            read_orca_hessian_frequencies(ground_hessian),
            read_orca_hessian_frequencies(excited_hessian),
            read_orca_esd_j(text), read_orca_esd_k(text),
            _required_float(r"0-0 energy difference:\s*([-+0-9.]+)", text,
                            "0-0 energy"),
            np.asarray([float(value) for value in dipole_match.groups()]),
            _required_float(r"Temperature used:\s*([-+0-9.]+)", text,
                            "temperature"),
            coordinate_match.group(1).strip() if coordinate_match else "unknown")

    def aries_arrays(self, *, imaginary_frequencies: str = "absolute") -> dict[str, np.ndarray]:
        """Convert ORCA dimensionless ``Q_g = J Q_e + K`` to ARIES arrays.

        ARIES uses physical mass-weighted coordinates and
        ``q_e = J_aries q_g - K_aries``.  ORCA's ESD output labels its printed
        K as dimensionless, so the frequency scaling is part of this conversion.
        """
        if imaginary_frequencies not in {"absolute", "reject"}:
            raise ValueError("imaginary_frequencies must be 'absolute' or 'reject'")
        wg_cm = np.asarray(self.ground_frequencies_cm, float)
        we_cm = np.asarray(self.excited_frequencies_cm, float)
        if imaginary_frequencies == "reject" and (np.any(wg_cm <= 0) or np.any(we_cm <= 0)):
            raise ValueError("ORCA model contains non-positive vibrational frequencies")
        if imaginary_frequencies == "absolute":
            wg_cm, we_cm = np.abs(wg_cm), np.abs(we_cm)
        if np.any(wg_cm == 0) or np.any(we_cm == 0):
            raise ValueError("zero vibrational frequency cannot define dimensionless coordinates")
        wg, we = wg_cm * cm_1_to_au, we_cm * cm_1_to_au
        if self.j_dimensionless.shape != (wg.size, we.size) or wg.size != we.size:
            raise ValueError("ORCA J dimensions do not match the vibrational frequencies")
        inverse_j = np.linalg.inv(self.j_dimensionless)
        # sqrt(wg) Qg = J_orca sqrt(we) Qe + K_orca
        J = np.diag(1 / np.sqrt(we)) @ inverse_j @ np.diag(np.sqrt(wg))
        K = inverse_j @ self.k_dimensionless / np.sqrt(we)
        return {"ground_frequencies": wg, "excited_frequencies": we,
                "J": J, "K": K,
                "transition_dipole": self.transition_dipole_au.copy(),
                "zero_zero_energy": np.asarray(self.zero_zero_energy_cm * cm_1_to_au)}

    def write_aries_model(self, directory: str | Path, *,
                          imaginary_frequencies: str = "absolute") -> Path:
        """Write an NPZ-backed typed FC molecule declaration."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays = self.aries_arrays(imaginary_frequencies=imaginary_frequencies)
        energy = (arrays["zero_zero_energy"]
                  - 0.5 * np.sum(arrays["excited_frequencies"])
                  + 0.5 * np.sum(arrays["ground_frequencies"]))
        np.savez(directory / "orca_model.npz", **arrays,
                 transition_dipole_vector=arrays["transition_dipole"],
                 transition_dipole_collinear=np.asarray(
                     np.linalg.norm(arrays["transition_dipole"])),
                 surface_energy=np.asarray(energy))
        model = directory / "orca_model.md"
        model.write_text("""[model]
schema=vibronic-model/v1
[data_files]
d=orca_model.npz
[surface.g]
role=g
kind=harmonic
frequencies=d:ground_frequencies
energy=0.0
[surface.e]
role=e
kind=harmonic
reference=g
frequencies=d:excited_frequencies
J=d:J
K=d:K
coordinate_structure=general_linear
energy=d:surface_energy
[operator.mu]
role=optical_dipole
fc=d:transition_dipole_collinear
[operator.mu.transition.ge]
from_surface=g
to_surface=e
direction=raising
[operator.mu.transition.eg]
from_surface=e
to_surface=g
direction=lowering
[operator.incoming]
role=incoming_dipole
output_indices=b
fc=d:transition_dipole_vector
[operator.incoming.transition.ge]
from_surface=g
to_surface=e
direction=raising
[operator.incoming.transition.eg]
from_surface=e
to_surface=g
direction=lowering
[operator.outgoing]
role=outgoing_dipole
output_indices=a
fc=d:transition_dipole_vector
[operator.outgoing.transition.ge]
from_surface=g
to_surface=e
direction=raising
[operator.outgoing.transition.eg]
from_surface=e
to_surface=g
direction=lowering
""")
        return model


def read_orca_spectrum(path: str | Path) -> dict[str, np.ndarray]:
    """Read an ORCA ESD ``*.spectrum*`` ASCII table by its header names."""
    path = Path(path)
    lines = [line for line in path.read_text(errors="replace").splitlines()
             if line.strip()]
    if len(lines) < 2:
        raise ValueError(f"empty ORCA spectrum: {path}")
    names = lines[0].split()
    try:
        values = np.asarray([[float(item) for item in line.split()] for line in lines[1:]])
    except ValueError as exc:
        raise ValueError(f"non-numeric ORCA spectrum row: {path}") from exc
    if values.ndim != 2 or values.shape[1] != len(names):
        raise ValueError(f"ORCA spectrum header has {len(names)} columns but data has "
                         f"shape {values.shape}")
    return {name: values[:, index] for index, name in enumerate(names)}
