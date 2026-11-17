from pathlib import Path

import numpy as np
import pytest

from aries.constants import amu_to_au, cm_1_to_au
from aries.gaussian_log_parser import (
    _parse_block_matrix,
    _parse_zero_zero_energy,
    parse_gaussian_log,
    parse_gaussian_log_final_moments,
)


_NAPROXEN = Path(__file__).resolve().parent / "naproxen"


def _naproxen_file(name: str) -> Path:
    path = _NAPROXEN / name
    if not path.exists():
        pytest.skip(f"fixture not available: {path}")
    return path


def test_parse_log_emits_standard_aries_keys_for_vh_run():
    data = parse_gaussian_log(str(_naproxen_file("naproxen.TDRROA.FCHT.VH.log")))

    for key in (
        "Duschinsky_matrix",
        "Duschinsky_vector",
        "zero_point_diff",
        "harmonic_energies_initial_state",
        "harmonic_energies_target_state",
        "transition_dipole",
        "transition_dipole_harmonic_derivative",
        "transition_magnetic_dipole",
        "transition_magnetic_dipole_derivative",
        "transition_quadrupole",
        "transition_quadrupole_derivative",
    ):
        assert key in data


def test_parse_log_emits_standard_aries_keys_for_ah_run():
    data = parse_gaussian_log(str(_naproxen_file("naproxen.TDRROA.FC.AH.log")))

    assert "Duschinsky_matrix" in data
    assert "harmonic_energies_target_state" in data
    assert data["harmonic_energies_target_state"].shape == data[
        "harmonic_energies_initial_state"
    ].shape


def test_parse_log_uses_printed_duschinsky_orientation_without_transpose():
    path = _naproxen_file("naproxen.TDRROA.FCHT.VH.log")
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()

    data = parse_gaussian_log(str(path))
    printed_j = _parse_block_matrix(
        lines,
        "Duschinsky matrix",
        data["Duschinsky_matrix"].shape[0],
        data["Duschinsky_matrix"].shape[1],
    )

    np.testing.assert_allclose(data["Duschinsky_matrix"], printed_j)


def test_parse_log_zero_zero_energy_ignores_0_0_label():
    lines = ["Energy of the 0-0 transition:  30865.0837 cm^(-1)\n"]

    assert _parse_zero_zero_energy(lines) == 30865.0837 * cm_1_to_au


def test_parse_log_final_moment_conventions_match_aries_standard_input():
    data = parse_gaussian_log_final_moments(str(_naproxen_file("naproxen.TDRROA.FCHT.VH.log")))

    np.testing.assert_allclose(data["transition_magnetic_dipole"].real, 0.0)
    np.testing.assert_allclose(
        data["transition_magnetic_dipole"].imag,
        -np.array([0.01122, -0.00181303, 0.0410557]),
    )
    np.testing.assert_allclose(
        data["transition_quadrupole"],
        np.array([-1.20729, 0.721411, 0.114108, 2.2024, 0.383957, 0.0287528]),
    )


def test_parse_log_final_reference_moments_do_not_require_derivatives():
    data = parse_gaussian_log_final_moments(str(_naproxen_file("naproxen.TDRROA.FC.VH.log")))

    np.testing.assert_allclose(
        data["transition_quadrupole"],
        np.array([-1.20729, 0.721411, 0.114108, 2.2024, 0.383957, 0.0287528]),
    )
    assert "transition_quadrupole_derivative" not in data


def test_parse_rr_only_log_zero_fills_optical_rotation_properties():
    data = parse_gaussian_log(str(_naproxen_file("naproxen.TIRR.FCHT.AH.log")))

    np.testing.assert_allclose(
        data["transition_dipole"], np.array([0.117272, -0.868073, -0.1568])
    )
    np.testing.assert_allclose(data["transition_magnetic_dipole"], 0.0)
    np.testing.assert_allclose(data["transition_magnetic_dipole_derivative"], 0.0)
    np.testing.assert_allclose(data["transition_quadrupole"], 0.0)
    np.testing.assert_allclose(data["transition_quadrupole_derivative"], 0.0)


def _synthetic_gaussian_log(final_block: str) -> str:
    return f"""\
 Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic                     Coordinates (Angstroms)
 Number     Number                        X           Y           Z
 ---------------------------------------------------------------------
      1          6         0          0.000000    0.000000    0.000000
 ---------------------------------------------------------------------
 Atom 1 has atomic number 6 and mass 12.000000
 Harmonic frequencies (cm**-1)
 Frequencies -- 100.0 200.0
 Atom  AN      X      Y      Z        X      Y      Z
     1   6     0.10   0.20   0.30     0.40   0.50   0.60

 Transition moments
 ------------------
   #### Property: Electric dipole ####
 Xeq         :     1.0     2.0     3.0
 d/dX(     1):     0.1     0.2     0.3
 d/dY(     1):     0.4     0.5     0.6
 d/dZ(     1):     0.7     0.8     0.9
   #### Property: Magnetic dipole ####
 Xeq         :     0.01     0.02     0.03
 d/dX(     1):     0.001     0.002     0.003
 d/dY(     1):     0.004     0.005     0.006
 d/dZ(     1):     0.007     0.008     0.009
   #### Property: Electric quadrupole ####
 Xeq         :     1.0     2.0     3.0     4.0     5.0     6.0
 d/dX(     1):     0.1     0.2     0.3     0.4     0.5     0.6
 d/dY(     1):     0.7     0.8     0.9     1.0     1.1     1.2
 d/dZ(     1):     1.3     1.4     1.5     1.6     1.7     1.8
 Information on Transitions
 Energy of the 0-0 transition: 10000.0 cm^(-1)

 Duschinsky matrix
 -----------------
                 1             2
      1          1.0           0.0
      2          0.0           1.0
 Shift Vector
 ------------
                 1
      1          0.1
      2          0.2
 ## Data for intermediate state ##
   #### Frequencies ####
                 1
      1          110.0
      2          220.0
 {final_block}
"""


def _expanded_final_properties() -> str:
    properties = (
        (1, "Electric dipole", [3.0, 4.0, 5.0], [[0.11, 0.12], [0.21, 0.22], [0.31, 0.32]]),
        (2, "Magnetic dipole", [0.03, 0.04, 0.05], [[0.011, 0.012], [0.021, 0.022], [0.031, 0.032]]),
        (
            3,
            "Electric quadrupole",
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8], [0.9, 1.0], [1.1, 1.2]],
        ),
    )
    lines = ["## Final transition moments of Property A ##", "#### Stored properties ####"]
    for property_id, name, values, _ in properties:
        lines.append(f"{property_id}. - {name} (Len: {len(values)})")
    lines.append("#### Reference geometry ####")
    for property_id, _, values, _ in properties:
        lines.extend([f"- Property {property_id} -", "                 1"])
        lines.extend(f"      {index}   {value:.8f}" for index, value in enumerate(values, 1))
    lines.append("#### 1st derivatives wrt normal modes ####")
    for property_id, _, values, derivatives in properties:
        lines.extend([f"- Property {property_id} -", "                 1             2"])
        lines.extend(
            f"      {index}   {row[0]:.8f}   {row[1]:.8f}"
            for index, row in enumerate(derivatives, 1)
        )
    # Property B must not override the reference Property A table.
    lines.extend(
        [
            "## Final transition moments of Property B ##",
            "1. - Electric dipole (Len: 3)",
            "#### Reference geometry ####",
            "                 1",
            "      1   99.0",
            "      2   99.0",
            "      3   99.0",
        ]
    )
    return "\n".join(lines)


def test_compact_final_property_layout_overrides_cartesian_projection(tmp_path):
    compact = "\n".join(
        [
            "## Final transition moments of Property A ##",
            "1. - Electric dipole (Len: 3)",
            "#### Reference geometry ####",
            "                 1",
            "      1   -11.0",
            "      2     0.8",
            "      3     0.5",
            "#### 1st derivatives wrt normal modes ####",
            "                 1             2",
            "      1   0.01   0.02",
            "      2   0.03   0.04",
            "      3   0.05   0.06",
        ]
    )
    path = tmp_path / "compact.log"
    path.write_text(_synthetic_gaussian_log(compact), encoding="utf-8")

    data = parse_gaussian_log(str(path))

    np.testing.assert_allclose(data["transition_dipole"], [-11.0, 0.8, 0.5])
    np.testing.assert_allclose(
        data["transition_dipole_harmonic_derivative"],
        [[0.01, 0.02], [0.03, 0.04], [0.05, 0.06]],
    )


def test_cartesian_property_derivative_fallback_does_not_read_atom_labels_as_values(tmp_path):
    path = tmp_path / "cartesian-properties.log"
    path.write_text(_synthetic_gaussian_log(""), encoding="utf-8")

    data = parse_gaussian_log(str(path))
    derivative_cart = np.array([[0.1, 0.4, 0.7], [0.2, 0.5, 0.8], [0.3, 0.6, 0.9]])
    cartesian_modes = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])
    expected = derivative_cart @ (cartesian_modes / np.sqrt(12.0 * amu_to_au))

    np.testing.assert_allclose(data["transition_dipole"], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(data["transition_dipole_harmonic_derivative"], expected)
    np.testing.assert_allclose(data["transition_magnetic_dipole"], -1j * np.array([0.01, 0.02, 0.03]))


def test_expanded_final_property_layout_parses_rroa_values_and_derivatives(tmp_path):
    path = tmp_path / "rroa.log"
    path.write_text(_synthetic_gaussian_log(_expanded_final_properties()), encoding="utf-8")
    data = parse_gaussian_log(str(path))
    final = parse_gaussian_log_final_moments(str(path))
    e00_au = 10000.0 * cm_1_to_au

    np.testing.assert_allclose(data["transition_dipole"], [3.0, 4.0, 5.0])
    np.testing.assert_allclose(data["transition_magnetic_dipole"], -1j * np.array([0.03, 0.04, 0.05]))
    np.testing.assert_allclose(
        data["transition_quadrupole"], -np.array([1, 2, 3, 4, 5, 6]) / e00_au
    )
    np.testing.assert_allclose(
        data["transition_dipole_harmonic_derivative"],
        [[0.11, 0.12], [0.21, 0.22], [0.31, 0.32]],
    )
    np.testing.assert_allclose(
        data["transition_magnetic_dipole_derivative"],
        -1j * np.array([[0.011, 0.012], [0.021, 0.022], [0.031, 0.032]]),
    )
    np.testing.assert_allclose(
        data["transition_quadrupole_derivative"],
        -np.array(
            [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8], [0.9, 1.0], [1.1, 1.2]]
        ) / e00_au,
    )
    np.testing.assert_allclose(final["transition_quadrupole"], [1, 2, 3, 4, 5, 6])
    np.testing.assert_allclose(final["transition_magnetic_dipole"], -1j * np.array([0.03, 0.04, 0.05]))
    np.testing.assert_allclose(
        final["transition_magnetic_dipole_derivative"],
        -1j * np.array([[0.011, 0.012], [0.021, 0.022], [0.031, 0.032]]),
    )
    np.testing.assert_allclose(
        final["transition_quadrupole_derivative"],
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8], [0.9, 1.0], [1.1, 1.2]],
    )

    assert data["Duschinsky_matrix"].shape == (2, 2)
    np.testing.assert_allclose(data["Duschinsky_matrix"], np.eye(2))
    np.testing.assert_allclose(data["Duschinsky_vector"], [0.1, 0.2])
    np.testing.assert_allclose(
        data["harmonic_energies_target_state"], np.array([110, 220]) * cm_1_to_au
    )
