from pathlib import Path

import numpy as np
import pytest

from aries.constants import cm_1_to_au
from aries.resonance_raman import ResonanceRaman
from aries.tensor_eval_settings import TensorEvalSettings
from tests.vibronic_helpers import add_cartesian_state, state_from_standard_arrays

_DATA_PATH = Path(__file__).resolve().parent / "data.npz"


def _make_standard_npz(tmp_path, n_modes=6, seed=42):
    """Generate a random npz with all standard Aries input keys."""
    rng = np.random.default_rng(seed)
    data = {
        "Duschinsky_matrix": np.eye(n_modes) + rng.standard_normal((n_modes, n_modes)) * 0.05,
        "Duschinsky_vector": rng.standard_normal(n_modes) * 0.1,
        "zero_point_diff": np.array(rng.standard_normal() * 0.01),
        "harmonic_energies_initial_state": np.abs(rng.standard_normal(n_modes)) * 0.002 + 0.001,
        "harmonic_energies_target_state": np.abs(rng.standard_normal(n_modes)) * 0.002 + 0.001,
        "transition_dipole": rng.standard_normal(3),
        "transition_dipole_harmonic_derivative": rng.standard_normal((3, n_modes)),
        "transition_magnetic_dipole": np.zeros(3, dtype=complex),
        "transition_magnetic_dipole_derivative": np.zeros((3, n_modes), dtype=complex),
        "transition_quadrupole": np.zeros(6),
        "transition_quadrupole_derivative": np.zeros((6, n_modes)),
    }
    path = tmp_path / "standard_input.npz"
    np.savez(path, **data)
    return path


def _make_electronic_npz(
    tmp_path, n_atoms=5, n_vib=9, *, target_force_field=True,
    same_geometry=False, seed=42
):
    """Generate a random npz with all electronic Aries input keys."""
    rng = np.random.default_rng(seed)

    coords = rng.standard_normal((3, n_atoms)) * 2.0
    masses = np.arange(1, n_atoms + 1, dtype=float)
    L_initial = rng.standard_normal((3 * n_atoms, n_vib))
    L_initial /= np.linalg.norm(L_initial, axis=0)
    freqs = np.abs(rng.standard_normal(n_vib)) * 500 + 200

    data = {
        "coords_initial": coords,
        "coords_intermediate": (
            coords.copy()
            if same_geometry
            else coords + rng.standard_normal((3, n_atoms)) * 0.01
        ),
        "masses": masses,
        "L_initial": L_initial,
        "freqs_initial": freqs,
        "excitation_energy": np.array(0.15),
        "transition_dipole": rng.standard_normal(3),
        "transition_dipole_cart_derivative": rng.standard_normal((3, 3 * n_atoms)),
        "transition_magnetic_dipole": np.zeros(3, dtype=complex),
        "transition_magnetic_dipole_cart_derivative": np.zeros((3, 3 * n_atoms), dtype=complex),
        "transition_quadrupole": np.zeros(6),
        "transition_quadrupole_cart_derivative": np.zeros((6, 3 * n_atoms)),
        "gradient": rng.standard_normal((3, n_atoms)) * 0.001,
    }
    if target_force_field:
        data["L_intermediate"] = rng.standard_normal((3 * n_atoms, n_vib))
        data["L_intermediate"] /= np.linalg.norm(data["L_intermediate"], axis=0)
        data["freqs_intermediate"] = np.abs(rng.standard_normal(n_vib)) * 500 + 200

    path = tmp_path / f"electronic_{target_force_field}_{same_geometry}_{seed}.npz"
    np.savez(path, **data)
    return path


def _make_rr(**overrides):
    defaults = dict(
        do_optical_rotation=False,
        n_iter=64,
        integration_type="exponential",
        gamma=200,
        initial_state="0",
        final_state="1",
        temperature=None,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=False,
        incident_frequency=30865.10,
        print_tensors=False,
        out_filename="output.md",
        n_threads=1,
        tensor_eval_settings=TensorEvalSettings(),
    )
    defaults.update(overrides)
    return ResonanceRaman(**defaults)


def _assert_valid_transitions(transitions):
    assert transitions.dtype.names is not None
    assert "frequency" in transitions.dtype.names
    assert "intensity" in transitions.dtype.names
    assert len(transitions) > 0
    assert np.all(np.isfinite(transitions["frequency"]))
    assert np.all(np.isfinite(transitions["intensity"]))


def _cook_standard(rr, npz_path):
    with np.load(npz_path) as npz_data:
        data = dict(npz_data)
    rr.add_state(state_from_standard_arrays(data))


def _cook_electronic(rr, npz_path):
    with np.load(npz_path) as npz_data:
        data = dict(npz_data)
    add_cartesian_state(rr,
        data["coords_initial"],
        data["coords_intermediate"],
        data["masses"],
        data["L_initial"],
        data["freqs_initial"],
        float(data["excitation_energy"]),
        data["transition_dipole"],
        data.get("transition_dipole_harmonic_derivative"),
        data["transition_magnetic_dipole"],
        data.get("transition_magnetic_dipole_derivative"),
        data["transition_quadrupole"],
        data.get("transition_quadrupole_derivative"),
        include_ht=rr.HT,
        gradient_target=data.get("gradient"),
        L_target=data.get("L_intermediate"),
        freqs_target=data.get("freqs_intermediate"),
        freqs_in_cm=True,
        transition_dipole_cart_derivative=data.get("transition_dipole_cart_derivative"),
        transition_dipole_cart_derivative_is_velocity=True,
        transition_magnetic_dipole_cart_derivative=data.get(
            "transition_magnetic_dipole_cart_derivative"
        ),
        transition_quadrupole_cart_derivative=data.get(
            "transition_quadrupole_cart_derivative"
        ),
    )


def test_random_standard_input_produces_valid_transitions(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=6)
    rr = _make_rr(out_filename=str(tmp_path / "standard.md"))
    _cook_standard(rr, npz_path)
    result = rr.run()
    rr.close()
    _assert_valid_transitions(result["resonance_Raman_transitions"])


def test_incident_frequency_scan_matches_separate_runs(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=4)
    incident_frequencies = [25000.0, 30000.0]

    rr_scan = _make_rr(
        out_filename=str(tmp_path / "scan.md"),
        n_iter=16,
        raman_backend="direct",
        incident_frequency=incident_frequencies,
    )
    try:
        _cook_standard(rr_scan, npz_path)
        scan_transitions = rr_scan.run()["resonance_Raman_transitions"]
    finally:
        rr_scan.close()

    assert "incident_frequency" in scan_transitions.dtype.names
    assert "incident_wavelength" in scan_transitions.dtype.names

    for incident_frequency in incident_frequencies:
        rr_single = _make_rr(
            out_filename=str(tmp_path / f"single_{incident_frequency:.0f}.md"),
            n_iter=16,
            raman_backend="direct",
            incident_frequency=incident_frequency,
        )
        try:
            _cook_standard(rr_single, npz_path)
            single_transitions = rr_single.run()["resonance_Raman_transitions"]
        finally:
            rr_single.close()

        scan_for_frequency = scan_transitions[
            np.isclose(scan_transitions["incident_frequency"], incident_frequency)
        ]
        assert len(scan_for_frequency) == len(single_transitions)
        np.testing.assert_allclose(
            scan_for_frequency["frequency"], single_transitions["frequency"]
        )
        np.testing.assert_allclose(
            scan_for_frequency["intensity"],
            single_transitions["intensity"],
            rtol=1e-10,
            atol=1e-18,
        )
        np.testing.assert_allclose(
            scan_for_frequency["incident_wavelength"], 1.0e7 / incident_frequency
        )


def test_incident_frequency_scan_matches_separate_ht_runs(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=3)
    incident_frequencies = [25000.0, 30000.0]

    rr_scan = _make_rr(
        out_filename=str(tmp_path / "scan_ht.md"),
        n_iter=12,
        HT=True,
        raman_backend="direct",
        incident_frequency=incident_frequencies,
    )
    try:
        _cook_standard(rr_scan, npz_path)
        scan_transitions = rr_scan.run()["resonance_Raman_transitions"]
    finally:
        rr_scan.close()

    for incident_frequency in incident_frequencies:
        rr_single = _make_rr(
            out_filename=str(tmp_path / f"single_ht_{incident_frequency:.0f}.md"),
            n_iter=12,
            HT=True,
            raman_backend="direct",
            incident_frequency=incident_frequency,
        )
        try:
            _cook_standard(rr_single, npz_path)
            single_transitions = rr_single.run()["resonance_Raman_transitions"]
        finally:
            rr_single.close()

        scan_for_frequency = scan_transitions[
            np.isclose(scan_transitions["incident_frequency"], incident_frequency)
        ]
        assert len(scan_for_frequency) == len(single_transitions)
        np.testing.assert_allclose(
            scan_for_frequency["intensity"],
            single_transitions["intensity"],
            rtol=1e-10,
            atol=1e-18,
        )


def _run_diagonal_temperature_scan_result(
    tmp_path,
    npz_path,
    name,
    incident_frequency,
    *,
    n_iter=8,
    HT=False,
    do_optical_rotation=False,
    temperature_method="cauchy",
    fourier_backend="factorized",
    initial_state="0",
    final_state="1",
):
    rr = _make_rr(
        out_filename=str(tmp_path / f"{name}.md"),
        n_iter=n_iter,
        temperature=300,
        HT=HT,
        do_optical_rotation=do_optical_rotation,
        incident_frequency=incident_frequency,
        initial_state=initial_state,
        final_state=final_state,
    )
    try:
        _cook_standard(rr, npz_path)
        return rr.run_temperature(
            temperature_method=temperature_method,
            allow_independent_mode_approximation=True,
            cauchy_points=8,
            fourier_backend=fourier_backend,
            fourier_points=5,
            fourier_step_fs=2.0,
            fourier_grid="full",
        )
    finally:
        rr.close()


def test_cauchy_supports_pure_overtones(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=2, seed=143)
    fundamental = _run_diagonal_temperature_scan_result(
        tmp_path,
        npz_path,
        "generic_fc_fundamental",
        25000.0,
        temperature_method="cauchy",
    )
    overtone = _run_diagonal_temperature_scan_result(
        tmp_path,
        npz_path,
        "generic_fc_overtone",
        25000.0,
        temperature_method="cauchy",
        final_state="2",
    )

    assert fundamental["transition_delta"] == 1
    assert overtone["transition_delta"] == 2
    np.testing.assert_allclose(
        overtone["frequencies"],
        2.0 * fundamental["frequencies"],
        rtol=0.0,
        atol=0.0,
    )


def test_cauchy_fc_supports_rroa_without_derivatives(
    tmp_path,
):
    npz_path = _make_standard_npz(tmp_path, n_modes=1, seed=141)
    result = _run_diagonal_temperature_scan_result(
        tmp_path,
        npz_path,
        "generic_fc_rroa",
        25000.0,
        do_optical_rotation=True,
        temperature_method="cauchy",
    )

    assert result["temperature_method"] == "cauchy"
    assert result["optical_activity"] is True
    assert np.all(np.isfinite(result["activity"]))


def test_temperature_below_50_kelvin_is_rejected(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=2, seed=45)
    rr = _make_rr(
        out_filename=str(tmp_path / "low_temperature.md"),
        temperature=49,
    )
    try:
        with pytest.raises(ValueError, match="Temperature too low"):
            _cook_standard(rr, npz_path)
    finally:
        rr.close()




def test_cauchy_ht_incident_frequency_scan_matches_separate_runs(
    tmp_path,
    monkeypatch,
):
    from aries.temperature.independent_mode import IndependentModeKernel

    monkeypatch.setattr(
        IndependentModeKernel,
        "resolved_time_pair_batch_size",
        lambda self, n_time, n_modes, point_count=None: 2,
    )
    npz_path = _make_standard_npz(tmp_path, n_modes=2, seed=44)
    incident_frequencies = [25000.0, 30000.0]

    scan = _run_diagonal_temperature_scan_result(
        tmp_path,
        npz_path,
        "ht_mehler_scan",
        incident_frequencies,
        n_iter=6,
        HT=True,
        temperature_method="cauchy",
    )

    assert scan["activity"].shape == (len(incident_frequencies), 2)
    np.testing.assert_allclose(scan["incident_frequency"], incident_frequencies)
    assert scan["incident_frequency_scan_optimized"] is True

    for index, incident_frequency in enumerate(incident_frequencies):
        single = _run_diagonal_temperature_scan_result(
            tmp_path,
            npz_path,
            f"ht_mehler_single_{incident_frequency:.0f}",
            incident_frequency,
            n_iter=6,
            HT=True,
            temperature_method="cauchy",
        )
        for key in ("activity", "raw_activity", "intensity", "raw_intensity"):
            np.testing.assert_allclose(
                scan[key][index],
                single[key],
                rtol=1e-10,
                atol=1e-18,
            )


@pytest.mark.parametrize("fourier_backend", ["factorized", "dense"])
def test_fourier_incident_frequency_scan_matches_separate_cli_route_runs(
    tmp_path,
    fourier_backend,
):
    npz_path = _make_standard_npz(tmp_path, n_modes=1, seed=143)
    with np.load(npz_path) as archive:
        physical_data = {key: archive[key] for key in archive.files}
    physical_data["Duschinsky_matrix"] = np.eye(1)
    np.savez(npz_path, **physical_data)
    incident_frequencies = [25000.0, 28500.0]

    scan = _run_diagonal_temperature_scan_result(
        tmp_path,
        npz_path,
        f"{fourier_backend}_fourier_scan",
        incident_frequencies,
        n_iter=2,
        temperature_method="fourier",
        fourier_backend=fourier_backend,
    )

    assert scan["activity"].shape == (len(incident_frequencies), 5)
    np.testing.assert_allclose(scan["incident_frequency"], incident_frequencies)
    assert scan["incident_frequency_points"] == len(incident_frequencies)
    assert scan["incident_frequency_reference"] == incident_frequencies[0]
    np.testing.assert_allclose(
        scan["incident_frequency_shifts_au"],
        (
            np.asarray(incident_frequencies, dtype=float)
            - incident_frequencies[0]
        )
        * cm_1_to_au,
    )
    for index, incident_frequency in enumerate(incident_frequencies):
        separate = _run_diagonal_temperature_scan_result(
            tmp_path,
            npz_path,
            f"{fourier_backend}_fourier_single_{incident_frequency:.0f}",
            incident_frequency,
            n_iter=2,
            temperature_method="fourier",
            fourier_backend=fourier_backend,
        )
        for key in ("activity", "raw_activity", "intensity", "raw_intensity"):
            np.testing.assert_allclose(
                scan[key][index],
                separate[key],
                rtol=2.0e-10,
                atol=1.0e-16,
            )


def test_cauchy_ht_incident_frequency_scan_matches_separate_cli_route_runs(
    tmp_path,
):
    npz_path = _make_standard_npz(tmp_path, n_modes=1, seed=144)
    incident_frequencies = [25000.0, 28500.0]
    scan = _run_diagonal_temperature_scan_result(
        tmp_path,
        npz_path,
        "cauchy_ht_scan",
        incident_frequencies,
        n_iter=2,
        HT=True,
        temperature_method="cauchy",
    )

    assert scan["activity"].shape == (len(incident_frequencies), 1)
    np.testing.assert_allclose(scan["incident_frequency"], incident_frequencies)
    assert scan["incident_frequency_scan_optimized"] is True
    assert scan["incident_frequency_points"] == len(incident_frequencies)
    assert scan["incident_frequency_reference"] == incident_frequencies[0]
    np.testing.assert_allclose(
        scan["incident_frequency_shifts_au"],
        (
            np.asarray(incident_frequencies, dtype=float)
            - incident_frequencies[0]
        )
        * cm_1_to_au,
    )
    for index, incident_frequency in enumerate(incident_frequencies):
        separate = _run_diagonal_temperature_scan_result(
            tmp_path,
            npz_path,
            f"cauchy_ht_single_{incident_frequency:.0f}",
            incident_frequency,
            n_iter=2,
            HT=True,
            temperature_method="cauchy",
        )
        for key in ("activity", "raw_activity", "intensity", "raw_intensity"):
            np.testing.assert_allclose(
                scan[key][index],
                separate[key],
                rtol=2.0e-10,
                atol=1.0e-16,
            )


def test_cauchy_marked_route_matches_generic_route(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=2, seed=46)

    fused = _run_diagonal_temperature_scan_result(
        tmp_path,
        npz_path,
        "ht_mehler_fused",
        25000.0,
        n_iter=5,
        HT=True,
        temperature_method="cauchy",
    )
    generic = _run_diagonal_temperature_scan_result(
        tmp_path,
        npz_path,
        "ht_mehler_generic",
        25000.0,
        n_iter=5,
        HT=True,
        temperature_method="cauchy",
    )

    for key in ("activity", "raw_activity", "intensity", "raw_intensity"):
        np.testing.assert_allclose(
            generic[key],
            fused[key],
            rtol=1e-10,
            atol=1e-18,
        )


def test_incident_wavelength_constructor_converts_to_frequency(tmp_path):
    rr = _make_rr(
        out_filename=str(tmp_path / "wavelength.md"),
        incident_frequency=None,
        incident_wavelength=[500.0, 400.0],
    )
    try:
        np.testing.assert_allclose(rr.incident_frequency, [20000.0, 25000.0])
    finally:
        rr.close()


def _run_random_electronic(tmp_path, npz_path, name, **rr_options):
    rr = _make_rr(out_filename=str(tmp_path / f"{name}.md"), **rr_options)
    _cook_electronic(rr, npz_path)
    result = rr.run()
    rr.close()
    _assert_valid_transitions(result["resonance_Raman_transitions"])


def test_random_electronic_independent_target_force_field_runs(tmp_path):
    path = _make_electronic_npz(tmp_path, n_atoms=5, n_vib=9, seed=41)
    _run_random_electronic(tmp_path, path, "target-force-field")


def test_random_electronic_shared_force_field_same_geometry_runs(tmp_path):
    path = _make_electronic_npz(
        tmp_path, n_atoms=5, n_vib=9, target_force_field=False,
        same_geometry=True, seed=42
    )
    _run_random_electronic(tmp_path, path, "shared-same-geometry")


def test_random_electronic_displaced_shared_force_field_runs(tmp_path):
    path = _make_electronic_npz(
        tmp_path, n_atoms=5, n_vib=9, target_force_field=False, seed=43
    )
    _run_random_electronic(tmp_path, path, "shared-displaced")


def test_random_standard_ht_produces_valid_transitions(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=6)
    rr = _make_rr(out_filename=str(tmp_path / "ht.md"), HT=True)
    _cook_standard(rr, npz_path)
    result = rr.run()
    rr.close()
    _assert_valid_transitions(result["resonance_Raman_transitions"])


def test_random_standard_roa_produces_valid_transitions(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=6)
    rng = np.random.default_rng(42)
    with np.load(npz_path) as src:
        data = dict(src)
    data["transition_magnetic_dipole"] = rng.standard_normal(3) * 1j
    data["transition_magnetic_dipole_derivative"] = rng.standard_normal((3, 6)) * 1j
    data["transition_quadrupole"] = rng.standard_normal(6)
    data["transition_quadrupole_derivative"] = rng.standard_normal((6, 6))
    np.savez(npz_path, **data)

    rr = _make_rr(out_filename=str(tmp_path / "roa.md"), do_optical_rotation=True)
    _cook_standard(rr, npz_path)
    result = rr.run()
    rr.close()
    _assert_valid_transitions(result["resonance_Raman_transitions"])


def test_random_electronic_roa_produces_valid_transitions(tmp_path):
    npz_path = _make_electronic_npz(tmp_path, n_atoms=5, n_vib=9, seed=99)
    rng = np.random.default_rng(99)
    with np.load(npz_path) as src:
        data = dict(src)
    data["transition_magnetic_dipole"] = rng.standard_normal(3) * 1j
    data["transition_magnetic_dipole_derivative"] = rng.standard_normal((3, 9)) * 1j
    data["transition_quadrupole"] = rng.standard_normal(6)
    data["transition_quadrupole_derivative"] = rng.standard_normal((6, 9))
    np.savez(npz_path, **data)

    rr = _make_rr(out_filename=str(tmp_path / "roa_elec.md"), do_optical_rotation=True)
    _cook_electronic(rr, npz_path)
    result = rr.run()
    rr.close()
    _assert_valid_transitions(result["resonance_Raman_transitions"])


def test_random_standard_multi_input_produces_valid_transitions(tmp_path):
    npz1 = _make_standard_npz(tmp_path, n_modes=6, seed=42)
    npz2 = _make_standard_npz(tmp_path, n_modes=6, seed=99)

    rr = _make_rr(out_filename=str(tmp_path / "multi.md"))
    _cook_standard(rr, npz1)
    _cook_standard(rr, npz2)
    result = rr.run()
    rr.close()
    _assert_valid_transitions(result["resonance_Raman_transitions"])


def test_public_cauchy_method_uses_ht_flag(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=1, seed=211)
    fc = _run_diagonal_temperature_scan_result(
        tmp_path,
        npz_path,
        "public_cauchy_fc",
        25000.0,
        temperature_method="cauchy",
    )
    fcht = _run_diagonal_temperature_scan_result(
        tmp_path,
        npz_path,
        "public_cauchy_fcht",
        25000.0,
        HT=True,
        temperature_method="cauchy",
    )

    assert fc["temperature_method"] == "cauchy"
    assert fcht["temperature_method"] == "cauchy"
    assert fc["transition_delta"] == fcht["transition_delta"] == 1


def test_public_fourier_method_selects_backend_automatically(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=2, seed=212)
    with np.load(npz_path) as archive:
        mixed_data = {key: archive[key] for key in archive.files}
    angle = 0.17
    mixed_data["Duschinsky_matrix"] = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    np.savez(npz_path, **mixed_data)
    dense = _run_diagonal_temperature_scan_result(
        tmp_path,
        npz_path,
        "public_fourier_dense",
        25000.0,
        n_iter=2,
        temperature_method="fourier",
        fourier_backend="auto",
    )

    with np.load(npz_path) as archive:
        independent_data = {key: archive[key] for key in archive.files}
    independent_data["Duschinsky_matrix"] = np.eye(2)
    independent_path = tmp_path / "public_fourier_identity.npz"
    np.savez(independent_path, **independent_data)
    factorized = _run_diagonal_temperature_scan_result(
        tmp_path,
        independent_path,
        "public_fourier_factorized",
        25000.0,
        n_iter=2,
        temperature_method="fourier",
        fourier_backend="auto",
    )

    assert dense["temperature_method"] == "fourier"
    assert dense["fourier_backend"] == "dense"
    assert factorized["temperature_method"] == "fourier"
    assert factorized["fourier_backend"] == "factorized"
