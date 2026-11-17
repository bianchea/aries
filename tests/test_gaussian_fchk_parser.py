from pathlib import Path

import numpy as np
import pytest

from aries.constants import amu_to_au
from aries.gaussian_fchk_parser import merge_fchk_data, parse_gaussian_fchk
from aries.gaussian_log_parser import parse_gaussian_log
from aries._argparse import parse_args
from aries.resonance_raman import ResonanceRaman
from aries.tensor_eval_settings import TensorEvalSettings
from tests.vibronic_helpers import add_cartesian_state, state_from_standard_arrays

_NAPROXEN = Path(__file__).resolve().parent / "naproxen"
_FLUOROBENZENE = Path(__file__).resolve().parent / "fluorobenzene"


def _naproxen_file(name: str) -> Path:
    path = _NAPROXEN / name
    if not path.exists():
        pytest.skip(f"fixture not available: {path}")
    return path


def _fluorobenzene_file(name: str) -> Path:
    path = _FLUOROBENZENE / name
    if not path.exists():
        pytest.skip(f"fixture not available: {path}")
    return path


def _run_standard_fc_reference(npz_path: Path) -> np.ndarray:
    data = np.load(npz_path)
    rr = ResonanceRaman(
        do_optical_rotation=False,
        n_iter=128,
        integration_type="exponential",
        gamma=100,
        initial_state="0",
        final_state="1",
        temperature=None,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=False,
        incident_frequency=30865.10,
        print_tensors=False,
        out_filename=str(npz_path.with_suffix(".md")),
        n_threads=1,
        tensor_eval_settings=TensorEvalSettings(),
        raman_backend="auto",
    )
    data = dict(data)
    data.update({
        "transition_dipole_harmonic_derivative": np.zeros((3, len(data["Duschinsky_vector"]))),
        "transition_magnetic_dipole": np.zeros(3),
        "transition_magnetic_dipole_derivative": np.zeros((3, len(data["Duschinsky_vector"]))),
        "transition_quadrupole": np.zeros(6),
        "transition_quadrupole_derivative": np.zeros((6, len(data["Duschinsky_vector"]))),
    })
    rr.add_state(state_from_standard_arrays(data))
    out = rr.run()["resonance_Raman_transitions"]
    rr.close()
    return out


def _run_standard_rroa(data: dict, out_path: Path) -> np.ndarray:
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
        HT=True,
        incident_frequency=None,
        print_tensors=False,
        out_filename=str(out_path),
        n_threads=1,
        tensor_eval_settings=TensorEvalSettings(),
        raman_backend="auto",
    )
    rr.add_state(state_from_standard_arrays(data))
    out = rr.run()["resonance_Raman_transitions"]
    rr.close()
    return out


def _run_electronic_rroa(data: dict, out_path: Path) -> np.ndarray:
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
        HT=True,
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
        data.get("transition_dipole_harmonic_derivative"),
        data["transition_magnetic_dipole"],
        data.get("transition_magnetic_dipole_derivative"),
        data["transition_quadrupole"],
        data.get("transition_quadrupole_derivative"),
        include_ht=True,
        gradient_initial=data.get("gradient_initial"),
        gradient_target=data.get("gradient_target"),
        L_target=data.get("L_intermediate"),
        freqs_target=data.get("freqs_intermediate"),
        freqs_in_cm=True,
        transition_dipole_cart_derivative=data["transition_dipole_velocity_cart_derivative"],
        transition_dipole_cart_derivative_is_velocity=True,
        transition_magnetic_dipole_cart_derivative=data.get(
            "transition_magnetic_dipole_cart_derivative"
        ),
        transition_quadrupole_cart_derivative=data.get(
            "transition_quadrupole_cart_derivative"
        ),
    )
    out = rr.run()["resonance_Raman_transitions"]
    rr.close()
    return out


def test_raw_fchk_modes_reproduce_reference_vh_fc_j_in_absolute_value():
    initial = parse_gaussian_fchk(str(_naproxen_file("naproxen.S0.fchk")))
    target = parse_gaussian_fchk(str(_naproxen_file("naproxen.S1.fchk")))
    merged = merge_fchk_data(initial, target)
    reference = np.load(_naproxen_file("naproxen.TIRR.FC.npz"))

    j_raw = merged["L_initial"].T @ merged["L_intermediate"]

    np.testing.assert_allclose(
        np.abs(j_raw),
        np.abs(reference["Duschinsky_matrix"]),
        atol=1e-6,
    )


def test_fchk_modes_are_orthonormal_after_conversion():
    data = parse_gaussian_fchk(str(_naproxen_file("naproxen.S0.fchk")))
    identity = np.eye(data["L_initial"].shape[1])

    np.testing.assert_allclose(
        data["L_initial"].T @ data["L_initial"],
        identity,
        atol=1e-8,
    )


def test_fchk_parser_stores_length_and_velocity_dipole_fields():
    default = parse_gaussian_fchk(str(_naproxen_file("naproxen.S1.fchk")))
    velocity = parse_gaussian_fchk(
        str(_naproxen_file("naproxen.S1.fchk")),
        use_velocity_dipole=True,
    )

    for key in (
        "transition_dipole_length",
        "transition_dipole_length_cart_derivative",
        "transition_dipole_velocity",
        "transition_dipole_velocity_cart_derivative",
    ):
        assert key in default

    np.testing.assert_allclose(default["transition_dipole"], default["transition_dipole_length"])
    np.testing.assert_allclose(
        velocity["transition_dipole"],
        velocity["transition_dipole_velocity"],
    )
    assert np.iscomplexobj(default["transition_magnetic_dipole"])


def test_fchk_parser_stores_cartesian_hessians():
    initial = parse_gaussian_fchk(str(_naproxen_file("naproxen.S0.fchk")))
    target = parse_gaussian_fchk(str(_naproxen_file("naproxen.S1.fchk")))
    merged = merge_fchk_data(initial, target)

    assert initial["gradient"].shape == (3, len(initial["masses"]))
    assert target["gradient"].shape == (3, len(target["masses"]))
    assert np.all(np.isfinite(initial["gradient"]))
    assert np.all(np.isfinite(target["gradient"]))
    assert initial["atomic_numbers"].shape == initial["masses"].shape
    np.testing.assert_array_equal(
        merged["atomic_numbers"], initial["atomic_numbers"]
    )
    n_cart = 3 * len(initial["masses"])
    assert initial["cartesian_hessian"].shape == (n_cart, n_cart)
    assert target["cartesian_hessian"].shape == (n_cart, n_cart)
    np.testing.assert_allclose(
        initial["cartesian_hessian"],
        initial["cartesian_hessian"].T,
    )
    np.testing.assert_allclose(
        target["cartesian_hessian"],
        target["cartesian_hessian"].T,
    )
    np.testing.assert_allclose(
        merged["cartesian_hessian_initial"],
        initial["cartesian_hessian"],
    )
    np.testing.assert_allclose(
        merged["cartesian_hessian_intermediate"],
        target["cartesian_hessian"],
    )


def test_fchk_parser_derives_orthonormal_modes_from_cartesian_hessian():
    initial = parse_gaussian_fchk(str(_naproxen_file("naproxen.S0.fchk")))
    target = parse_gaussian_fchk(str(_naproxen_file("naproxen.S1.fchk")))

    for data in (initial, target):
        assert data["L_initial"].shape[1] == 3 * len(data["masses"]) - 6
        assert data["freqs_initial"].shape == (data["L_initial"].shape[1],)
        assert np.all(np.isfinite(data["freqs_initial"]))
        np.testing.assert_allclose(
            data["L_initial"].T @ data["L_initial"],
            np.eye(data["L_initial"].shape[1]),
            atol=2e-12,
        )
        assert data["freqs_initial"].size == data["L_initial"].shape[1]

    merged = merge_fchk_data(initial, target)
    np.testing.assert_allclose(merged["freqs_initial"], initial["freqs_initial"])
    np.testing.assert_allclose(merged["freqs_intermediate"], target["freqs_initial"])


@pytest.mark.parametrize(
    "coords, expected_modes",
    [
        (np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), 3),
        (np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), 4),
    ],
)
def test_hessian_mode_recomputation_removes_rigid_body_directions(
    coords, expected_modes
):
    from aries.vibrational.normal_modes import normal_modes_from_cartesian_hessian

    masses = np.array([16.0, 12.0, 1.0])
    hessian = np.eye(3 * len(masses))
    freqs, modes = normal_modes_from_cartesian_hessian(hessian, coords, masses)

    assert freqs.shape == (expected_modes,)
    assert modes.shape == (3 * len(masses), expected_modes)
    np.testing.assert_allclose(modes.T @ modes, np.eye(expected_modes), atol=1e-12)
    root_mass = np.sqrt(masses * amu_to_au)
    centered = coords - np.average(coords, axis=0, weights=masses)
    rigid = np.zeros((3 * len(masses), 6))
    for axis_index, axis in enumerate(np.eye(3)):
        translation = np.zeros_like(centered)
        translation[:, axis_index] = root_mass
        rotation = np.cross(np.broadcast_to(axis, centered.shape), centered)
        rotation *= root_mass[:, None]
        rigid[:, axis_index] = translation.reshape(-1)
        rigid[:, 3 + axis_index] = rotation.reshape(-1)
    np.testing.assert_allclose(rigid.T @ modes, 0.0, atol=2e-12)


def test_fchk_parser_ignores_gaussian_vibrational_blocks(monkeypatch):
    import aries.gaussian_fchk_parser as parser

    packed_identity = [
        1.0 if row == col else 0.0
        for row in range(6)
        for col in range(row + 1)
    ]
    blocks = {
        "Number of atoms": [2],
        "Real atomic weights": [1.0, 1.0],
        "Current cartesian coordinates": [0.0, 0.0, -1.0, 0.0, 0.0, 1.0],
        "Atomic numbers": [1, 1],
        "Cartesian Gradient": [0.0, 0.0, 0.02, 0.0, 0.0, -0.02],
        "Cartesian Force Constants": packed_identity,
        # Deliberately inconsistent: parser output must come only from the Hessian.
        "Number of Normal Modes": [99],
        "Vib-Modes": [np.nan],
        "Vib-E2": [-999.0],
    }
    monkeypatch.setattr(parser, "_read_fchk", lambda _path: blocks)

    data = parser.parse_gaussian_fchk("hessian_only.fchk")

    assert data["freqs_initial"].shape == (1,)
    assert data["L_initial"].shape == (6, 1)
    assert data["freqs_initial"][0] > 0.0
    np.testing.assert_allclose(data["gradient"][:, 0], [0.0, 0.0, 0.02])


def test_fchk_parser_requires_a_finite_cartesian_gradient(monkeypatch):
    import aries.gaussian_fchk_parser as parser

    packed_identity = [
        1.0 if row == col else 0.0
        for row in range(6)
        for col in range(row + 1)
    ]
    blocks = {
        "Number of atoms": [2],
        "Real atomic weights": [1.0, 1.0],
        "Current cartesian coordinates": [0.0, 0.0, -1.0, 0.0, 0.0, 1.0],
        "Atomic numbers": [1, 1],
        "Cartesian Force Constants": packed_identity,
    }
    monkeypatch.setattr(parser, "_read_fchk", lambda _path: blocks)

    with pytest.raises(ValueError, match="Cartesian Gradient block"):
        parser.parse_gaussian_fchk("missing_gradient.fchk")

    blocks["Cartesian Gradient"] = [0.0] * 5
    with pytest.raises(ValueError, match=r"exactly 3\*n_atoms finite values"):
        parser.parse_gaussian_fchk("malformed_gradient.fchk")


def test_fchk_reader_skips_gaussian_vibrational_blocks(tmp_path):
    from aries.gaussian_fchk_parser import _read_fchk

    path = tmp_path / "hessian_only.fchk"
    path.write_text(
        "Number of Normal Modes I 2\n"
        "Vib-Modes R N= 6\n"
        " not-a-mode not-a-mode not-a-mode not-a-mode not-a-mode not-a-mode\n"
        "Vib-E2 R N= 2\n"
        " not-a-frequency not-a-frequency\n"
        "RotTr to input orientation R N= 12\n"
        " 1 0 0 0 1 0 0 0 1 0 0 0\n"
        "Unused FCHK array R N= 2\n"
        " 7.0 8.0\n"
        "Unused FCHK text C N= 2\n"
        "first       second      \n"
        "Cartesian Force Constants R N= 1\n"
        " 3.5\n"
    )

    blocks = _read_fchk(str(path))

    assert "Number of Normal Modes" not in blocks
    assert "Vib-Modes" not in blocks
    assert "Vib-E2" not in blocks
    assert "RotTr to input orientation" not in blocks
    assert "Unused FCHK array" not in blocks
    assert blocks["Cartesian Force Constants"] == [3.5]


def test_fchk_cli_writes_hessian_derived_modes(tmp_path):
    from aries.cli import _parse_fchk_inputs

    initial = _naproxen_file("naproxen.S0.fchk")
    target = _naproxen_file("naproxen.S1.fchk")
    output = tmp_path / "recomputed_modes.npz"
    args = parse_args(
        [
            str(initial),
            "--fchk-intermediate",
            str(target),
            "--parse-fchk",
            "--parse-output",
            str(output),
        ]
    )

    _parse_fchk_inputs(args)

    with np.load(output) as archive:
        assert archive["gradient_initial"].shape == (3, archive["masses"].size)
        assert archive["gradient_target"].shape == (3, archive["masses"].size)
        assert "rottr_matrix" not in archive
        assert "gaussian_freqs_initial" not in archive
        assert "gaussian_L_initial" not in archive
        assert archive["L_initial"].shape[1] == 3 * archive["masses"].size - 6
        assert archive["L_intermediate"].shape[1] == 3 * archive["masses"].size - 6


def test_fchk_merge_keeps_endpoint_gradients_explicit():
    common = {
        "coords_initial": np.zeros((3, 1)),
        "coords_intermediate": np.zeros((3, 1)),
        "masses": np.ones(1),
        "atomic_numbers": np.ones(1, dtype=int),
        "freqs_initial": np.array([100.0]),
        "L_initial": np.ones((3, 1)),
    }
    initial_gradient = np.array([1.0, 2.0, 3.0])
    target_gradient = np.array([-4.0, 5.0, 6.0])
    merged = merge_fchk_data(
        common | {"gradient": initial_gradient},
        common | {"gradient": target_gradient},
    )
    np.testing.assert_array_equal(merged["gradient_initial"], initial_gradient)
    np.testing.assert_array_equal(merged["gradient_target"], target_gradient)
    assert "gradient" not in merged


def test_fchk_electronic_vh_fc_matches_naproxen_reference_spectrum():
    initial = parse_gaussian_fchk(str(_naproxen_file("naproxen.S0.fchk")))
    target = parse_gaussian_fchk(str(_naproxen_file("naproxen.S1.fchk")))
    merged = merge_fchk_data(initial, target)
    reference = _run_standard_fc_reference(_naproxen_file("naproxen.TIRR.FC.npz"))

    rr = ResonanceRaman(
        do_optical_rotation=False,
        n_iter=128,
        integration_type="exponential",
        gamma=100,
        initial_state="0",
        final_state="1",
        temperature=None,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=False,
        incident_frequency=30865.10,
        print_tensors=False,
        out_filename=str(_naproxen_file("naproxen.TIRR.FC.npz").with_name("tmp_fc_from_fchk.md")),
        n_threads=1,
        tensor_eval_settings=TensorEvalSettings(),
        raman_backend="auto",
    )
    add_cartesian_state(rr,
        merged["coords_initial"],
        merged["coords_intermediate"],
        merged["masses"],
        merged["L_initial"],
        merged["freqs_initial"],
        float(merged["excitation_energy"]),
        merged["transition_dipole"],
        None,
        np.zeros(3, dtype=complex),
        None,
        np.zeros(6),
        None,
        gradient_initial=merged.get("gradient_initial"),
        gradient_target=merged.get("gradient_target"),
        L_target=merged["L_intermediate"],
        freqs_target=merged["freqs_intermediate"],
        freqs_in_cm=True,
        transition_dipole_cart_derivative=merged["transition_dipole_cart_derivative"],
        transition_magnetic_dipole_cart_derivative=None,
        transition_quadrupole_cart_derivative=None,
    )
    transitions = rr.run()["resonance_Raman_transitions"]
    rr.close()

    np.testing.assert_allclose(transitions["frequency"], reference["frequency"], atol=5e-3)
    np.testing.assert_allclose(transitions["intensity"], reference["intensity"], atol=1e-6)


def test_fchk_electronic_vh_rroa_matches_log_scalar_intensities(tmp_path):
    initial = parse_gaussian_fchk(str(_naproxen_file("naproxen.S0.fchk")))
    target = parse_gaussian_fchk(str(_naproxen_file("naproxen.S1.fchk")))
    fchk_data = merge_fchk_data(initial, target)
    log_data = parse_gaussian_log(str(_naproxen_file("naproxen.TDRROA.FCHT.VH.log")))

    fchk = _run_electronic_rroa(fchk_data, tmp_path / "fchk_vh.md")
    log = _run_standard_rroa(log_data, tmp_path / "log_vh.md")

    np.testing.assert_allclose(fchk["frequency"], log["frequency"], atol=5e-3)
    np.testing.assert_allclose(fchk["intensity"][:12], log["intensity"][:12], rtol=0.02, atol=1e-11)


def test_fchk_electronic_ah_rroa_matches_log_scalar_intensities(tmp_path):
    initial = parse_gaussian_fchk(str(_fluorobenzene_file("fluorobenzene.ethanediol.S0.CAM.JTZ.frq.fchk")))
    target = parse_gaussian_fchk(str(_fluorobenzene_file("fluorobenzene.ethanediol.S1.CAM.JTZ.frq.fchk")))
    fchk_data = merge_fchk_data(initial, target)
    log_data = parse_gaussian_log(str(_fluorobenzene_file("fluorobenzene.ethanediol.AH.log")))

    fchk = _run_electronic_rroa(fchk_data, tmp_path / "fchk_ah.md")
    log = _run_standard_rroa(log_data, tmp_path / "log_ah.md")

    np.testing.assert_allclose(fchk["frequency"], log["frequency"], atol=5e-3)
    np.testing.assert_allclose(fchk["intensity"][:12], log["intensity"][:12], rtol=0.02, atol=1e-11)
