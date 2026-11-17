import numpy as np
import pytest

from aries.resonance_raman import ResonanceRaman
from aries.tensor_eval_settings import TensorEvalSettings
from tests.vibronic_helpers import state_from_standard_arrays

_TRANSITION_TYPES = [
    pytest.param("fundamental", "0", "1", id="fundamental"),
    pytest.param("overtone", "0", "2", id="overtone"),
    pytest.param("combination", "0-0", "1-1", id="combination"),
    pytest.param("hot_band", "1", "2", id="hot_band"),
    pytest.param("hot_overtone", "1", "3", id="hot_overtone"),
    pytest.param("anti_stokes", "1", "0", id="anti_stokes"),
]


def _make_standard_npz_data(n_modes=4, seed=42):
    rng = np.random.default_rng(seed)
    return {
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


def _build_rr(
    data, initial_state, final_state, raman_backend, tmp_path, *, workers=1, HT=False
):
    if raman_backend == "symbolic":
        pytest.importorskip("symengine")
    rr = ResonanceRaman(
        do_optical_rotation=False,
        n_iter=64,
        integration_type="exponential",
        gamma=500,
        initial_state=initial_state,
        final_state=final_state,
        temperature=None,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=HT,
        incident_frequency=30865.10,
        print_tensors=False,
        raman_backend=raman_backend,
        out_filename=str(tmp_path / f"{raman_backend}_{workers}.md"),
        n_threads=1,
        workers=workers,
        tensor_eval_settings=TensorEvalSettings(einsum_engine="numpy"),
    )
    rr.add_state(state_from_standard_arrays(data))
    return rr


@pytest.mark.parametrize("name,initial_state,final_state", _TRANSITION_TYPES)
def test_symbolic_vs_direct_random_data(name, initial_state, final_state, tmp_path):
    data = _make_standard_npz_data(n_modes=4)

    sym_rr = _build_rr(data, initial_state, final_state, "symbolic", tmp_path)
    sym_result = sym_rr.run()["resonance_Raman_transitions"]
    sym_rr.close()

    dir_rr = _build_rr(data, initial_state, final_state, "direct", tmp_path)
    dir_result = dir_rr.run()["resonance_Raman_transitions"]
    dir_rr.close()

    assert len(sym_result["frequency"]) == len(dir_result["frequency"]), (
        f"Transition count mismatch: symbolic={len(sym_result['frequency'])} "
        f"vs direct={len(dir_result['frequency'])}"
    )

    np.testing.assert_allclose(
        sym_result["frequency"], dir_result["frequency"],
        atol=5e-3, err_msg=f"Frequency mismatch for {name}",
    )
    np.testing.assert_allclose(
        sym_result["intensity"], dir_result["intensity"],
        atol=1e-6, rtol=0.02,
        err_msg=f"Intensity mismatch for {name}",
    )


@pytest.mark.parametrize("HT", [False, True], ids=["fc", "ht"])
@pytest.mark.parametrize(
    "initial_state,final_state",
    [("0", "1"), ("0-0", "1-1")],
    ids=["fundamental", "combination"],
)
@pytest.mark.parametrize("backend", ["direct", "symbolic"])
def test_worker_results_match_serial(
    initial_state, final_state, HT, backend, tmp_path
):
    data = _make_standard_npz_data(n_modes=3, seed=73)
    results = []
    calculators = []
    try:
        for workers in (1, 2):
            rr = _build_rr(
                data,
                initial_state,
                final_state,
                backend,
                tmp_path,
                workers=workers,
                HT=HT,
            )
            calculators.append(rr)
            results.append(rr.run()["resonance_Raman_transitions"])
    finally:
        for rr in calculators:
            rr.close()

    assert len(results[0]) == len(results[1])
    np.testing.assert_allclose(
        results[0]["frequency"], results[1]["frequency"], rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        results[0]["intensity"], results[1]["intensity"], rtol=1e-11, atol=1e-13
    )


@pytest.mark.parametrize("name,initial_state,final_state", _TRANSITION_TYPES)
def test_symbolic_vs_direct_h2co_data(name, initial_state, final_state, tmp_path):
    try:
        import importlib.resources
        from pathlib import Path
        h2co_path = Path(__file__).resolve().parents[1] / "test" / "H2CO" / "H2CO.FC.npz"
        if not h2co_path.exists():
            pytest.skip(f"H2CO fixture not found: {h2co_path}")
        data = dict(np.load(h2co_path))
    except (FileNotFoundError, KeyError):
        pytest.skip("H2CO fixture not available")

    ee = float(data["electronic_energy_target_state"]) - float(data["electronic_energy_initial_state"])
    omega_i = np.array(data["harmonic_energies_initial_state"])
    omega_f = np.array(data["harmonic_energies_target_state"])
    data["zero_point_diff"] = np.array(ee - 0.5 * sum(omega_i) + 0.5 * sum(omega_f))

    sym_rr = _build_rr(data, initial_state, final_state, "symbolic", tmp_path)
    sym_result = sym_rr.run()["resonance_Raman_transitions"]
    sym_rr.close()

    dir_rr = _build_rr(data, initial_state, final_state, "direct", tmp_path)
    dir_result = dir_rr.run()["resonance_Raman_transitions"]
    dir_rr.close()

    assert len(sym_result["frequency"]) == len(dir_result["frequency"])
    np.testing.assert_allclose(sym_result["frequency"], dir_result["frequency"], atol=5e-3)
    np.testing.assert_allclose(sym_result["intensity"], dir_result["intensity"], atol=1e-6, rtol=0.02)


def test_direct_rayleigh_transition(tmp_path):
    data = _make_standard_npz_data(n_modes=4)
    rr = _build_rr(data, "0", "0", "direct", tmp_path)
    try:
        result = rr.run()["resonance_Raman_transitions"]
    finally:
        rr.close()

    assert len(result) == 1
    assert result["frequency"][0] == pytest.approx(0.0)
    assert np.isfinite(result["intensity"][0])


@pytest.mark.parametrize("HT", [False, True], ids=["fc", "ht"])
def test_direct_rroa_matches_symbolic(tmp_path, HT):
    pytest.importorskip("symengine")
    data = _make_standard_npz_data(n_modes=2, seed=17)
    rng = np.random.default_rng(18)
    data["transition_dipole"] = rng.normal(size=3) + 0.2j * rng.normal(size=3)
    data["transition_dipole_harmonic_derivative"] = (
        rng.normal(size=(3, 2)) + 0.2j * rng.normal(size=(3, 2))
    )
    data["transition_magnetic_dipole"] = (
        0.1 * rng.normal(size=3) + 0.1j * rng.normal(size=3)
    )
    data["transition_magnetic_dipole_derivative"] = (
        0.1 * rng.normal(size=(3, 2)) + 0.1j * rng.normal(size=(3, 2))
    )
    data["transition_quadrupole"] = (
        0.1 * rng.normal(size=6) + 0.1j * rng.normal(size=6)
    )
    data["transition_quadrupole_derivative"] = (
        0.1 * rng.normal(size=(6, 2)) + 0.1j * rng.normal(size=(6, 2))
    )

    def build(backend):
        rr = _build_rr(data, "0", "1", backend, tmp_path)
        rr.do_optical_rotation = True
        rr.HT = HT
        # Re-add the standard state after enabling RROA property handling.
        rr.all_input_data.clear()
        rr.add_state(state_from_standard_arrays(data))
        return rr

    direct_rr = build("direct")
    symbolic_rr = build("symbolic")
    assignments = [(0,), (1,)]
    try:
        direct = direct_rr._integrate_direct_moment_assignments(
            assignments, (0,), (1,), direct_rr.all_input_data[0],
            direct_rr._make_integrator(
                tensor_eval_settings=direct_rr.tensor_eval_settings
            ),
        )
        symbolic = symbolic_rr._evaluate_invariants(
            (0,), (1,)
        )
        for name in ("alpha", "G", "G_cal", "A", "A_cal"):
            direct_tensor = np.stack(
                [direct[name][assignment] for assignment in assignments], axis=2
            )
            np.testing.assert_allclose(
                direct_tensor, symbolic[name], rtol=2e-10, atol=2e-10
            )

        direct_transitions = direct_rr.get_transitions((0,), (1,), 1)
        symbolic_transitions = symbolic_rr.get_transitions((0,), (1,), 1)
        np.testing.assert_allclose(
            direct_transitions["frequency"], symbolic_transitions["frequency"]
        )
        np.testing.assert_allclose(
            direct_transitions["intensity"],
            symbolic_transitions["intensity"],
            rtol=2e-10,
            atol=2e-10,
        )
    finally:
        direct_rr.close()
        symbolic_rr.close()
