import numpy as np
import pytest

from aries.resonance_raman import ResonanceRaman
from aries.vibrational.cartesian import build_cartesian_vibronic_state
from tests.vibronic_helpers import state_from_standard_arrays


def _make_standard_npz(tmp_path, n_modes=6, seed=42):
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


def _make_electronic_npz(tmp_path, n_atoms=4, n_vib=6, seed=7):
    rng = np.random.default_rng(seed)
    coords = rng.standard_normal((3, n_atoms)) * 2.0
    masses = np.arange(1, n_atoms + 1, dtype=float)
    L_initial = rng.standard_normal((3 * n_atoms, n_vib))
    L_initial /= np.linalg.norm(L_initial, axis=0)
    freqs = np.abs(rng.standard_normal(n_vib)) * 500 + 200
    data = {
        "coords_initial": coords,
        "coords_intermediate": coords + rng.standard_normal((3, n_atoms)) * 0.01,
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
        "L_intermediate": rng.standard_normal((3 * n_atoms, n_vib)),
        "freqs_intermediate": np.abs(rng.standard_normal(n_vib)) * 500 + 200,
    }
    data["L_intermediate"] /= np.linalg.norm(data["L_intermediate"], axis=0)
    path = tmp_path / "electronic.npz"
    np.savez(path, **data)
    return path


def _cook_standard(rr, npz_path):
    with np.load(npz_path) as npz_data:
        data = dict(npz_data)
    rr.add_state(state_from_standard_arrays(data))


def _make_rr_detuning(tmp_path, name, *, incident_frequency=None, incident_detuning=None):
    rr = ResonanceRaman(
        do_optical_rotation=False,
        n_iter=2,
        integration_type="exponential",
        gamma=200,
        initial_state="0",
        final_state="1",
        temperature=300,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=False,
        incident_frequency=incident_frequency,
        incident_detuning=incident_detuning,
        print_tensors=False,
        raman_backend="auto",
        out_filename=str(tmp_path / f"{name}.md"),
        n_threads=1,
    )
    return rr


def _run_tau(tmp_path, npz_path, name, *, j_identity=False, fourier_backend="factorized",
             **kwargs):
    if j_identity:
        with np.load(npz_path) as archive:
            data = {key: archive[key] for key in archive.files}
        data["Duschinsky_matrix"] = np.eye(data["Duschinsky_matrix"].shape[0])
        np.savez(npz_path, **data)
    rr = _make_rr_detuning(tmp_path, name=name, **kwargs)
    try:
        _cook_standard(rr, npz_path)
        return rr.run_temperature(
            temperature_method="fourier",
            fourier_backend=fourier_backend,
            allow_independent_mode_approximation=True,
            fourier_points=5,
            fourier_step_fs=2.0,
            fourier_grid="full",
        )
    finally:
        rr.close()


def _run_tau_model(tmp_path, path, label, *, target_force_field, displaced):
    with np.load(path) as archive:
        data = {key: archive[key] for key in archive.files}
    if not displaced:
        data["coords_intermediate"] = data["coords_initial"].copy()
    if not target_force_field:
        data.pop("L_intermediate")
        data.pop("freqs_intermediate")
    model_path = tmp_path / f"{label}.npz"
    np.savez(model_path, **data)
    rr = ResonanceRaman(
        do_optical_rotation=False,
        n_iter=1,
        integration_type="exponential",
        gamma=100,
        initial_state="0",
        final_state="1",
        temperature=300,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=False,
        incident_frequency=None,
        incident_detuning=[0.0],
        print_tensors=False,
        raman_backend="auto",
        out_filename=str(tmp_path / f"{label}.md"),
        n_threads=1,
    )
    try:
        with np.load(model_path) as archive:
            d = {key: archive[key] for key in archive.files}
        state = build_cartesian_vibronic_state(
            d["coords_initial"],
            d["coords_intermediate"],
            d["masses"],
            d["L_initial"],
            d["freqs_initial"],
            float(d["excitation_energy"]),
            d["transition_dipole"],
            d.get("transition_dipole_harmonic_derivative"),
            d["transition_magnetic_dipole"],
            d.get("transition_magnetic_dipole_derivative"),
            d["transition_quadrupole"],
            d.get("transition_quadrupole_derivative"),
            include_ht=False,
            gradient_target=d.get("gradient"),
            L_target=d.get("L_intermediate"),
            freqs_target=d.get("freqs_intermediate"),
            freqs_in_cm=True,
            transition_dipole_cart_derivative=d.get(
                "transition_dipole_cart_derivative"
            ),
            transition_dipole_cart_derivative_is_velocity=True,
            transition_magnetic_dipole_cart_derivative=d.get(
                "transition_magnetic_dipole_cart_derivative"
            ),
            transition_quadrupole_cart_derivative=d.get(
                "transition_quadrupole_cart_derivative"
            ),
            optical_activity=rr.do_optical_rotation,
        )
        rr.add_state(state)
        return rr.run_temperature(
            temperature_method="fourier",
            fourier_backend="factorized",
            allow_independent_mode_approximation=True,
            fourier_points=5,
            fourier_step_fs=2.0,
            fourier_grid="full",
        )
    finally:
        rr.close()


def test_default_e00_equals_detuning_zero(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=2, seed=221)

    default = _run_tau(tmp_path, npz_path, "default", incident_frequency=None)
    det0 = _run_tau(tmp_path, npz_path, "det0", incident_detuning=[0.0])

    assert default["model_e00_cm"] == pytest.approx(det0["model_e00_cm"], rel=1.0e-10)
    np.testing.assert_allclose(
        default["incident_frequency_cm"],
        default["model_e00_cm"],
        rtol=1.0e-9,
        atol=1.0e-9,
    )
    for key in ("activity", "raw_activity", "intensity", "raw_intensity"):
        np.testing.assert_allclose(
            det0[key], default[key], rtol=2.0e-10, atol=1.0e-16
        )


def test_detuning_scan_mapping_matches_absolute_frequencies(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=1, seed=3)
    detunings = [-100.0, 0.0, 250.0]

    scan = _run_tau(tmp_path, npz_path, "det_scan", incident_detuning=detunings)
    e00 = scan["model_e00_cm"]
    expected_freq = np.asarray(detunings, dtype=float) + e00
    np.testing.assert_allclose(
        scan["incident_frequency_cm"], expected_freq, rtol=1.0e-9, atol=1.0e-9
    )
    np.testing.assert_allclose(
        scan["incident_detuning_cm"],
        np.asarray(detunings, dtype=float),
        rtol=1.0e-9,
        atol=1.0e-12,
    )

    absolute = _run_tau(
        tmp_path, npz_path, "abs", incident_frequency=expected_freq.tolist()
    )
    np.testing.assert_allclose(absolute["model_e00_cm"], e00, rtol=1.0e-9)
    np.testing.assert_allclose(
        absolute["incident_detuning_cm"],
        np.asarray(detunings, dtype=float),
        rtol=1.0e-9,
        atol=1.0e-9,
    )
    assert scan["activity"].shape == (3, 5)
    for index in range(3):
        for key in ("activity", "raw_activity", "intensity", "raw_intensity"):
            np.testing.assert_allclose(
                scan[key][index], absolute[key][index], rtol=5.0e-10, atol=1.0e-15
            )


def test_endpoint_data_determine_model_e00(tmp_path):
    npz_path = _make_electronic_npz(tmp_path, n_atoms=4, n_vib=6, seed=7)
    models = {
        "same_shared": {"target_force_field": False, "displaced": False},
        "same_target": {"target_force_field": True, "displaced": False},
        "displaced_target": {"target_force_field": True, "displaced": True},
    }
    e00 = {}
    for label, inputs in models.items():
        result = _run_tau_model(tmp_path, npz_path, label, **inputs)
        e00[label] = float(result["model_e00_cm"])
        np.testing.assert_allclose(
            result["incident_frequency_cm"],
            result["incident_detuning_cm"] + result["model_e00_cm"],
            rtol=1.0e-12,
        )
        np.testing.assert_allclose(
            result["incident_detuning_cm"], 0.0, rtol=0.0, atol=1.0e-9
        )
        np.testing.assert_allclose(
            result["incident_frequency_cm"], result["model_e00_cm"], rtol=1.0e-12
        )

    assert len({round(v, 6) for v in e00.values()}) > 1


def test_incident_detuning_mutually_exclusive_with_frequency():
    with pytest.raises(ValueError, match="Use either incident_frequency or incident_detuning"):
        ResonanceRaman(
            do_optical_rotation=False,
            n_iter=8,
            gamma=100,
            initial_state="0",
            final_state="1",
            temperature=None,
            temperature_order=None,
            temperature_min_percentage=None,
            vibrational_progression=None,
            HT=False,
            incident_frequency=30000,
            incident_detuning=[0.0],
            print_tensors=False,
            out_filename="out.md",
        )


def test_detuning_range_parses(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=1, seed=41)

    class _FakeArgs:
        def __init__(self, range_args):
            self.incident_frequency = None
            self.incident_wavelength = None
            self.incident_detuning = None
            self.incident_detuning_range = range_args

    def run(range_args):
        from aries.cli import _incident_detuning_from_args

        detunings = _incident_detuning_from_args(_FakeArgs(range_args))
        rr = ResonanceRaman(
            do_optical_rotation=False,
            n_iter=2,
            gamma=100,
            initial_state="0",
            final_state="1",
            temperature=300,
            temperature_order=None,
            temperature_min_percentage=None,
            vibrational_progression=None,
            HT=False,
            incident_frequency=None,
            incident_detuning=detunings,
            print_tensors=False,
            out_filename=str(tmp_path / "r.md"),
        )
        try:
            _cook_standard(rr, npz_path)
            return rr.run_temperature(
                temperature_method="fourier",
                    fourier_backend="factorized",
                fourier_points=5,
                fourier_step_fs=2.0,
                fourier_grid="full",
            )
        finally:
            rr.close()

    result = run(([-50.0, 50.0, 25.0]))
    np.testing.assert_allclose(
        result["incident_detuning_cm"], [-50.0, -25.0, 0.0, 25.0]
    )


def test_dense_and_factorized_detuning_agree_for_j_identity(tmp_path):
    npz_path = _make_standard_npz(tmp_path, n_modes=1, seed=5)
    detunings = [-80.0, 0.0, 180.0]

    factorized = _run_tau(
        tmp_path, npz_path, "fac", j_identity=True,
        fourier_backend="factorized", incident_detuning=detunings,
    )
    dense = _run_tau(
        tmp_path, npz_path, "den", j_identity=True,
        fourier_backend="dense", incident_detuning=detunings,
    )

    np.testing.assert_allclose(
        dense["model_e00_cm"], factorized["model_e00_cm"], rtol=1.0e-9, atol=1.0e-9
    )
    np.testing.assert_allclose(
        dense["incident_detuning_cm"], factorized["incident_detuning_cm"], rtol=1.0e-9
    )
    for key in ("activity", "raw_activity", "intensity", "raw_intensity"):
        np.testing.assert_allclose(
            dense[key], factorized[key], rtol=5.0e-9, atol=1.0e-14
        )
