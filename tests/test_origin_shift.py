from pathlib import Path

import numpy as np
import pytest

from aries.gaussian_fchk_parser import merge_fchk_data, parse_gaussian_fchk
from aries.origin_shift import shift_electronic_transition_origin
from aries.resonance_raman import ResonanceRaman
from aries.tensor_eval_settings import TensorEvalSettings
from tests.vibronic_helpers import add_cartesian_state


_NAPROXEN = Path(__file__).resolve().parent / "naproxen"


def _symmetric_outer_components(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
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


def _naproxen_file(name: str) -> Path:
    path = _NAPROXEN / name
    if not path.exists():
        pytest.skip(f"fixture not available: {path}")
    return path


def _run_naproxen_vh_rroa(
    data: dict,
    out_path: Path,
    *,
    ht: bool,
) -> np.ndarray:
    rr = ResonanceRaman(
        do_optical_rotation=True,
        n_iter=8,
        integration_type="exponential",
        gamma=500,
        initial_state="0",
        final_state="1",
        temperature=None,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=ht,
        incident_frequency=None,
        print_tensors=False,
        out_filename=str(out_path),
        n_threads=1,
        tensor_eval_settings=TensorEvalSettings(),
        raman_backend="auto",
    )
    add_cartesian_state(rr,
        data["coords_initial"],
        data["coords_intermediate"],
        data["masses"],
        data["L_initial"],
        data["freqs_initial"],
        float(data["excitation_energy"]),
        data["transition_dipole_velocity"],
        data.get("transition_dipole_harmonic_derivative") if ht else None,
        data["transition_magnetic_dipole"],
        data.get("transition_magnetic_dipole_derivative") if ht else None,
        data["transition_quadrupole"],
        data.get("transition_quadrupole_derivative") if ht else None,
        include_ht=ht,
        gradient_initial=data.get("gradient_initial"),
        gradient_target=data.get("gradient_target"),
        L_target=data.get("L_intermediate"),
        freqs_target=data.get("freqs_intermediate"),
        freqs_in_cm=True,
        transition_dipole_cart_derivative=(
            data["transition_dipole_velocity_cart_derivative"] if ht else None
        ),
        transition_dipole_cart_derivative_is_velocity=True,
        transition_magnetic_dipole_cart_derivative=(
            data.get("transition_magnetic_dipole_cart_derivative") if ht else None
        ),
        transition_quadrupole_cart_derivative=(
            data.get("transition_quadrupole_cart_derivative") if ht else None
        ),
    )
    try:
        return rr.run()["resonance_Raman_transitions"]
    finally:
        rr.close()


def _run_naproxen_vh_rr_fc(data: dict, out_path: Path) -> np.ndarray:
    rr = ResonanceRaman(
        do_optical_rotation=False,
        n_iter=8,
        integration_type="exponential",
        gamma=500,
        initial_state="0",
        final_state="1",
        temperature=None,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=False,
        incident_frequency=None,
        print_tensors=False,
        out_filename=str(out_path),
        n_threads=1,
        tensor_eval_settings=TensorEvalSettings(),
        raman_backend="auto",
    )
    add_cartesian_state(rr,
        data["coords_initial"],
        data["coords_intermediate"],
        data["masses"],
        data["L_initial"],
        data["freqs_initial"],
        float(data["excitation_energy"]),
        data["transition_dipole_length"],
        None,
        np.zeros(3, dtype=complex),
        None,
        np.zeros(6),
        None,
        gradient_initial=data.get("gradient_initial"),
        gradient_target=data.get("gradient_target"),
        L_target=data.get("L_intermediate"),
        freqs_target=data.get("freqs_intermediate"),
        freqs_in_cm=True,
        transition_dipole_cart_derivative=None,
        transition_magnetic_dipole_cart_derivative=None,
        transition_quadrupole_cart_derivative=None,
    )
    try:
        return rr.run()["resonance_Raman_transitions"]
    finally:
        rr.close()


def test_origin_shift_uses_velocity_quadrupole_convention():
    excitation_energy = 0.25
    origin_shift = np.array([2.0, -3.0, 4.0])
    velocity_dipole = np.array([1.0, -2.0, 0.5])
    velocity_derivative = np.array(
        [
            [1.0, 2.0],
            [-1.0, 0.5],
            [0.25, -0.75],
        ]
    )
    data = {
        "excitation_energy": np.array(excitation_energy),
        "transition_dipole_velocity": velocity_dipole,
        "transition_dipole_velocity_cart_derivative": velocity_derivative,
        "transition_magnetic_dipole": np.array([1.0j, -2.0j, 0.5j]),
        "transition_magnetic_dipole_cart_derivative": np.zeros((3, 2), dtype=complex),
        "transition_quadrupole": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        "transition_quadrupole_cart_derivative": np.zeros((6, 2)),
    }

    shifted = shift_electronic_transition_origin(data, origin_shift)

    np.testing.assert_allclose(data["transition_magnetic_dipole"], [1.0j, -2.0j, 0.5j])
    np.testing.assert_allclose(
        shifted["transition_magnetic_dipole"],
        data["transition_magnetic_dipole"]
        + 0.5j * excitation_energy * np.cross(origin_shift, velocity_dipole),
    )
    np.testing.assert_allclose(
        shifted["transition_quadrupole"],
        data["transition_quadrupole"]
        - _symmetric_outer_components(origin_shift, velocity_dipole),
    )
    np.testing.assert_allclose(
        shifted["transition_magnetic_dipole_cart_derivative"],
        0.5j
        * excitation_energy
        * np.cross(origin_shift[np.newaxis, :], velocity_derivative.T).T,
    )
    np.testing.assert_allclose(
        shifted["transition_quadrupole_cart_derivative"],
        -_symmetric_outer_components(origin_shift, velocity_derivative),
    )


def test_shifted_fchk_rroa_fc_intensities_are_origin_invariant(tmp_path):
    initial = parse_gaussian_fchk(str(_naproxen_file("naproxen.S0.fchk")))
    target = parse_gaussian_fchk(str(_naproxen_file("naproxen.S1.fchk")))
    data = merge_fchk_data(initial, target)

    reference = _run_naproxen_vh_rroa(data, tmp_path / "reference.md", ht=False)
    shifted_data = shift_electronic_transition_origin(data, [20.0, -10.0, 30.0])
    shifted = _run_naproxen_vh_rroa(shifted_data, tmp_path / "shifted.md", ht=False)

    assert len(reference) == len(shifted)
    np.testing.assert_allclose(reference["frequency"], shifted["frequency"])
    np.testing.assert_allclose(reference["intensity"], shifted["intensity"])


def test_shifted_fchk_rr_fc_intensities_are_origin_invariant(tmp_path):
    initial = parse_gaussian_fchk(str(_naproxen_file("naproxen.S0.fchk")))
    target = parse_gaussian_fchk(str(_naproxen_file("naproxen.S1.fchk")))
    data = merge_fchk_data(initial, target)

    reference = _run_naproxen_vh_rr_fc(data, tmp_path / "rr_reference.md")
    shifted_data = shift_electronic_transition_origin(data, [20.0, -10.0, 30.0])
    shifted = _run_naproxen_vh_rr_fc(shifted_data, tmp_path / "rr_shifted.md")

    assert len(reference) == len(shifted)
    np.testing.assert_allclose(reference["frequency"], shifted["frequency"])
    np.testing.assert_allclose(reference["intensity"], shifted["intensity"])


def test_shifted_fchk_rroa_ht_intensities_change_with_origin(tmp_path):
    initial = parse_gaussian_fchk(str(_naproxen_file("naproxen.S0.fchk")))
    target = parse_gaussian_fchk(str(_naproxen_file("naproxen.S1.fchk")))
    data = merge_fchk_data(initial, target)

    reference = _run_naproxen_vh_rroa(data, tmp_path / "ht_reference.md", ht=True)
    shifted_data = shift_electronic_transition_origin(data, [20.0, -10.0, 30.0])
    shifted = _run_naproxen_vh_rroa(shifted_data, tmp_path / "ht_shifted.md", ht=True)

    assert len(reference) == len(shifted)
    np.testing.assert_allclose(reference["frequency"], shifted["frequency"])
    assert np.max(np.abs(reference["intensity"] - shifted["intensity"])) > 1.0e-8
