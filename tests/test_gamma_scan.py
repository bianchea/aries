"""CLI damping scans share Gaussian work; Γ is not a laser-frequency shift."""

import csv
import numpy as np
import pytest

import aries.cli as cli
from aries.constants import cm_1_to_au
from aries.resonance_raman import ResonanceRaman
from aries.temperature.incident_scan import build_branch_phases, pair_phase_vector
from tests.test_integrator import _model
from tests.vibronic_helpers import state_from_standard_arrays


def _data(n_modes=6, independent=False):
    model = _model(200.0, n_modes)
    rng = np.random.default_rng(337)
    return {
        "Duschinsky_matrix": np.eye(n_modes) if independent else model["J"],
        "Duschinsky_vector": model["K"],
        "zero_point_diff": np.array(0.12),
        "harmonic_energies_initial_state": model["omega_initial"],
        "harmonic_energies_target_state": model["omega_target"],
        "transition_dipole": model["dip"],
        "transition_dipole_harmonic_derivative": model["ddip"],
        "transition_magnetic_dipole": 0.01j * np.array([0.1, 0.3, -0.2]),
        "transition_magnetic_dipole_derivative": 0.001j * rng.normal(size=(3, n_modes)),
        "transition_quadrupole": 0.01 * np.arange(1.0, 7.0),
        "transition_quadrupole_derivative": 0.001 * rng.normal(size=(6, n_modes)),
    }


def _rr(tmp_path, gamma, *, method="direct", ht=True, optical=False,
        independent=False, n_modes=6, incident=(0.0, 100.0), **overrides):
    if method == "symbolic":
        pytest.importorskip("symengine")
    options = dict(
        do_optical_rotation=optical, n_iter=4, integration_type="exponential",
        gamma=gamma, initial_state="0", final_state="1", temperature=300.0,
        temperature_order=None, temperature_min_percentage=None,
        vibrational_progression=None, HT=ht, incident_frequency=None,
        incident_detuning=incident, print_tensors=False,
        raman_backend="symbolic" if method == "symbolic" else "direct",
        out_filename=str(tmp_path / "rr.md"),
    )
    options.update(overrides)
    rr = ResonanceRaman(**options)
    rr.add_state(state_from_standard_arrays(_data(n_modes, independent)))
    return rr


def _run(rr, method, workers=1):
    if method in {"direct", "symbolic"}:
        return rr.run()
    return rr.run_temperature(
        temperature_method="cauchy" if method == "cauchy" else "fourier",
        fourier_backend="dense" if method == "dense" else "factorized",
        fourier_points=8, cauchy_points=8, workers=workers,
    )


def _fix_grid(rr, times, weights):
    make_integrator = rr._make_integrator

    def make(*args, **kwargs):
        q = make_integrator(*args, **kwargs)
        q.n_points = len(times)
        q.build_time_grid = lambda _data: (times, weights)
        return q

    rr._make_integrator = make


def test_cli_accepts_gamma_list_and_preserves_input_order():
    assert cli.parse_args([]).gamma == [200.0]
    assert cli.parse_args(["--gamma", "400", "200", "800"]).gamma == [400.0, 200.0, 800.0]


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf"])
def test_cli_rejects_invalid_damping_before_input_loading(value, capsys):
    with pytest.raises(SystemExit):
        cli.parse_args(["not-loaded.npz", "--gamma", value])
    assert "gamma" in capsys.readouterr().err


def test_damping_uses_sum_and_laser_phase_uses_difference_of_times():
    shifts = np.array([0.0, 0.001, -0.002])
    dampings = np.array([0.003, 0.0, 0.001])
    times = np.array([0.3, 10.0, 4000.0])
    branches = build_branch_phases(shifts, times, dampings)
    for left in range(times.size):
        for right in range(times.size):
            expected = np.exp(
                1j * shifts * (times[left] - times[right])
                - dampings * (times[left] + times[right])
            )
            np.testing.assert_allclose(
                branches[:, left] * branches[:, right].conj(), expected,
                rtol=2e-15, atol=1e-16,
            )
            np.testing.assert_allclose(
                pair_phase_vector(shifts, times[left], times[right], dampings), expected
            )


@pytest.mark.parametrize("damping", [[-1.0, 0.0], [np.nan, 0.0], [np.inf, 0.0], [0.0], [1.0j, 0.0]])
def test_branch_damping_validation(damping):
    with pytest.raises(ValueError, match="damping shifts"):
        build_branch_phases([0.0, 0.1], [1.0, 2.0], damping)
    with pytest.raises(ValueError, match="damping shifts"):
        pair_phase_vector([0.0, 0.1], 1.0, 2.0, damping)


@pytest.mark.parametrize("method", ["direct", "symbolic", "cauchy", "factorized", "dense"])
@pytest.mark.parametrize("ht", [False, True])
def test_gamma_laser_scan_matches_separate_runs_on_identical_grid(tmp_path, method, ht):
    independent = method in {"cauchy", "factorized"}
    gammas = [400.0, 200.0, 800.0]
    scan = _rr(tmp_path, gammas, method=method, ht=ht, independent=independent)
    try:
        times, weights = scan.electronic_time_grid(scan.all_input_data[0], scan._make_integrator())
        result = _run(scan, method)
    finally:
        scan.close()
    np.testing.assert_array_equal(result["gamma_cm"], np.repeat(gammas, 2))
    assert result["gamma_reference_cm"] == 200.0
    assert result["gamma_scan_optimized"]
    for gi, gamma in enumerate(gammas):
        for fi, detuning in enumerate([0.0, 100.0]):
            single = _rr(tmp_path, gamma, method=method, ht=ht,
                         independent=independent, incident=[detuning])
            _fix_grid(single, times, weights * np.exp(-(gamma - 200.0) * cm_1_to_au * times))
            try:
                reference = _run(single, method)
            finally:
                single.close()
            if method in {"direct", "symbolic"}:
                records = result["resonance_Raman_transitions"]
                selected = records[records["scan_index"] == gi * 2 + fi]
                assert len(selected) == 6
                for key in ("frequency", "intensity", "weight"):
                    np.testing.assert_allclose(selected[key], reference["resonance_Raman_transitions"][key], rtol=1e-10, atol=1e-14)
                assert "gamma_cm" not in reference["resonance_Raman_transitions"].dtype.names
            else:
                keys = ["raw_activity", "activity", "raw_intensity", "intensity"]
                if method != "cauchy":
                    keys += ["raw_correlation_tau", "correlation_tau", "activity_complex"]
                for key in keys:
                    actual = result[key][gi * 2 + fi]
                    expected = reference[key]
                    error = np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-300)
                    assert error < 1e-10, (method, key, error)
                assert reference["intensity"].ndim == 1
                assert result["partition_function"] == reference["partition_function"]


@pytest.mark.parametrize("method", ["direct", "symbolic", "cauchy", "factorized", "dense"])
def test_rroa_gamma_scan_matches_separate_signals(tmp_path, method):
    independent = method in {"cauchy", "factorized"}
    rr = _rr(tmp_path, [200.0, 600.0], method=method, optical=True,
             independent=independent, n_modes=1, incident=[0.0])
    try:
        times, weights = rr.electronic_time_grid(rr.all_input_data[0], rr._make_integrator())
        result = _run(rr, method)
    finally:
        rr.close()
    for index, gamma in enumerate([200.0, 600.0]):
        single = _rr(tmp_path, gamma, method=method, optical=True,
                     independent=independent, n_modes=1, incident=[0.0])
        _fix_grid(single, times, weights * np.exp(-(gamma - 200.0) * cm_1_to_au * times))
        try:
            reference = _run(single, method)
        finally:
            single.close()
        if method in {"direct", "symbolic"}:
            actual = result["resonance_Raman_transitions"]["intensity"][index]
            expected = reference["resonance_Raman_transitions"]["intensity"][0]
        else:
            actual, expected = result["intensity"][index], reference["intensity"]
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-18)


@pytest.mark.parametrize("method", ["factorized", "dense", "cauchy"])
def test_temperature_gamma_scan_is_independent_of_worker_count(tmp_path, method):
    rr = _rr(tmp_path, [200.0, 500.0], method=method,
             independent=method != "dense", n_modes=2)
    try:
        serial = _run(rr, method, workers=1)
        parallel = _run(rr, method, workers=2)
    finally:
        rr.close()
    for key in ("activity", "intensity"):
        np.testing.assert_allclose(parallel[key], serial[key], rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("method", ["direct", "symbolic", "cauchy", "factorized", "dense"])
def test_expensive_gaussian_count_does_not_scale_with_gamma_count(tmp_path, monkeypatch, method):
    import aries.integrator as integration
    import aries.resonance_raman as direct
    import aries.temperature.preparation as preparation
    from aries.temperature.fourier.dense import correlation as dense

    module, name = (
        (dense, "_evaluate_contracted_dense_system") if method == "dense"
        else (preparation, "get_intermediates") if method in {"cauchy", "factorized"}
        else (integration, "get_intermediates") if method == "symbolic"
        else (direct, "get_intermediates")
    )
    original = getattr(module, name)
    count = 0

    def counted(*args, **kwargs):
        nonlocal count
        count += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    counts = []
    for gamma in (200.0, [400.0, 200.0, 800.0]):
        rr = _rr(tmp_path, gamma, method=method,
                 independent=method in {"cauchy", "factorized"})
        count = 0
        try:
            _run(rr, method)
            counts.append(count)
        finally:
            rr.close()
    assert counts[0] > 0
    assert counts[1] == counts[0]


@pytest.mark.parametrize("ht", [False, True])
def test_direct_scan_preserves_complete_complex_polarizabilities(tmp_path, ht):
    scan = _rr(tmp_path, [400.0, 200.0, 800.0], ht=ht)
    assignments = [(mode,) for mode in range(6)]
    try:
        frequencies = scan._active_incident_frequencies()
        times, weights = scan.electronic_time_grid(scan.all_input_data[0], scan._make_integrator())
        values = scan._integrate_direct_moment_assignments_incident_scan(
            assignments, (0,), (1,), scan.all_input_data[0], scan._make_integrator(), frequencies,
        )
    finally:
        scan.close()
    for gi, gamma in enumerate([400.0, 200.0, 800.0]):
        for fi, detuning in enumerate([0.0, 100.0]):
            single = _rr(tmp_path, gamma, ht=ht, incident=[detuning])
            _fix_grid(single, times, weights * np.exp(-(gamma - 200.0) * cm_1_to_au * times))
            try:
                expected = single._integrate_direct_moment_assignments(
                    assignments, (0,), (1,), single.all_input_data[0], single._make_integrator(),
                )
            finally:
                single.close()
            for assignment in assignments:
                np.testing.assert_allclose(
                    values[frequencies[fi]][assignment][gi], expected[assignment],
                    rtol=1e-11, atol=1e-12,
                )


@pytest.mark.parametrize("overrides", [
    {"temperature_order": 3}, {"vibrational_progression": 3},
    {"final_state": "2"}, {"final_state": "1-1"},
    {"initial_state": "1", "final_state": "0"},
])
def test_gamma_scan_preserves_thermal_and_nonfundamental_transitions(tmp_path, overrides):
    scan = _rr(tmp_path, [200.0, 500.0], n_modes=2, incident=[0.0], **overrides)
    try:
        times, weights = scan.electronic_time_grid(scan.all_input_data[0], scan._make_integrator())
        actual = scan.run()["resonance_Raman_transitions"]
        partition = scan.selected_state_partition_function
    finally:
        scan.close()
    for gi, gamma in enumerate([200.0, 500.0]):
        rr = _rr(tmp_path, gamma, n_modes=2, incident=[0.0], **overrides)
        _fix_grid(rr, times, weights * np.exp(-(gamma - 200.0) * cm_1_to_au * times))
        try:
            expected = rr.run()["resonance_Raman_transitions"]
            assert rr.selected_state_partition_function == partition
        finally:
            rr.close()
        selected = actual[actual["scan_index"] == gi]
        for key in ("frequency", "intensity", "weight"):
            np.testing.assert_allclose(selected[key], expected[key], rtol=1e-10, atol=1e-14)


def test_gamma_and_laser_reordering_preserves_channels(tmp_path):
    def calculate(gamma, incident):
        rr = _rr(tmp_path, gamma, incident=incident, n_modes=2)
        try:
            return rr.run()
        finally:
            rr.close()

    reference = calculate([200.0, 500.0], [0.0, 100.0])
    reordered = calculate([500.0, 200.0], [100.0, 0.0])
    for result, permutation in [(reordered, [3, 2, 1, 0])]:
        records = result["resonance_Raman_transitions"]
        expected = reference["resonance_Raman_transitions"]
        for channel, old_channel in enumerate(permutation):
            np.testing.assert_allclose(
                records[records["scan_index"] == channel]["intensity"],
                expected[expected["scan_index"] == old_channel]["intensity"], rtol=1e-11,
            )


def test_repeated_gamma_channels_are_not_combined_during_broadening(tmp_path):
    from aries.spectral_broadening import SpectrumSettings, apply_spectrum_settings

    rr = _rr(tmp_path, [200.0, 500.0, 200.0], n_modes=2, incident=[0.0])
    try:
        result = rr.run()
        apply_spectrum_settings(result, SpectrumSettings(), rr=rr)
    finally:
        rr.close()
    density = result["spectrum_intensity_density"]
    assert density.shape[0] == 3
    np.testing.assert_array_equal(density[0], density[2])


@pytest.mark.parametrize("optical", [False, True])
def test_direct_gamma_scan_is_independent_of_thread_count(tmp_path, optical):
    results = []
    for workers in [1, 2]:
        rr = _rr(tmp_path, [200.0, 500.0], n_modes=2, optical=optical, workers=workers)
        try:
            results.append(rr.run()["resonance_Raman_transitions"])
        finally:
            rr.close()
    np.testing.assert_allclose(results[0]["intensity"], results[1]["intensity"], rtol=1e-12)


def test_multistate_dense_gamma_scan_preserves_coherent_interference(tmp_path):
    def make(gamma):
        rr = _rr(tmp_path, gamma, n_modes=2, incident=[0.0])
        state = _data(n_modes=2)
        state["zero_point_diff"] = np.array(0.121)
        state["transition_dipole"] *= 0.8 + 0.1j
        rr.add_state(state_from_standard_arrays(state))
        return rr

    scan = make([200.0, 500.0])
    try:
        times, weights = scan.electronic_time_grid(scan.all_input_data[0], scan._make_integrator())
        result = _run(scan, "dense")
    finally:
        scan.close()
    for index, gamma in enumerate([200.0, 500.0]):
        rr = make(gamma)
        _fix_grid(rr, times, weights * np.exp(-(gamma - 200.0) * cm_1_to_au * times))
        try:
            reference = _run(rr, "dense")
        finally:
            rr.close()
        np.testing.assert_allclose(result["raw_correlation_tau"][index], reference["raw_correlation_tau"], rtol=1e-11)


def test_shared_sinh_spectra_agree_with_independent_single_gamma_grids(tmp_path):
    scan = _rr(tmp_path, [200.0, 400.0, 800.0], incident=[0.0],
               integration_type="sinh", integration_density=12.0)
    try:
        records = scan.run()["resonance_Raman_transitions"]
    finally:
        scan.close()
    for index, gamma in enumerate([200.0, 400.0, 800.0]):
        rr = _rr(tmp_path, gamma, incident=[0.0], integration_type="sinh", integration_density=12.0)
        try:
            reference = rr.run()["resonance_Raman_transitions"]["intensity"]
        finally:
            rr.close()
        actual = records[records["scan_index"] == index]["intensity"]
        assert np.linalg.norm(actual - reference) / np.linalg.norm(reference) < 5e-4


def test_dense_pair_weight_cutoff_applies_to_each_damping_channel(tmp_path):
    scan = _rr(tmp_path, [200.0, 800.0], n_modes=2, incident=[0.0])
    times, weights = scan.electronic_time_grid(scan.all_input_data[0], scan._make_integrator())
    cutoff = 0.3 * weights[0] ** 2

    def calculate(rr):
        return rr.run_temperature(
            temperature_method="fourier", fourier_backend="dense", fourier_points=8,
            fourier_pair_weight_cutoff=cutoff,
        )

    try:
        result = calculate(scan)
    finally:
        scan.close()
    for index, gamma in enumerate([200.0, 800.0]):
        rr = _rr(tmp_path, gamma, n_modes=2, incident=[0.0])
        _fix_grid(rr, times, weights * np.exp(-(gamma - 200.0) * cm_1_to_au * times))
        try:
            reference = calculate(rr)
        finally:
            rr.close()
        np.testing.assert_allclose(result["raw_correlation_tau"][index], reference["raw_correlation_tau"], rtol=1e-11)


@pytest.mark.parametrize("method", ["fourier", "cauchy"])
def test_temperature_function_entry_points_do_not_ignore_gamma_scans(tmp_path, method):
    from aries.temperature.runner import TemperatureOptions, run_cauchy, run_fourier

    rr = _rr(tmp_path, [200.0, 800.0], n_modes=2, independent=True, incident=[0.0])
    options = TemperatureOptions(method=method, fourier_points=8, cauchy_points=8)
    try:
        result = (run_fourier if method == "fourier" else run_cauchy)(
            rr, options, rr._active_incident_frequencies(),
        )
    finally:
        rr.close()
    assert result["intensity"].shape[0] == 2
    assert result["gamma_points"] == 2


@pytest.mark.parametrize("method", ["direct", "symbolic", "cauchy", "factorized", "dense"])
@pytest.mark.parametrize("lineshape", ["lorentzian", "none"])
def test_real_cli_gamma_scan_writes_unambiguous_outputs(tmp_path, monkeypatch, method, lineshape):
    if method == "symbolic":
        pytest.importorskip("symengine")
    path = tmp_path / "six_mode.npz"
    np.savez(path, **_data(independent=method in {"cauchy", "factorized"}))
    args = [str(path), "--gamma", "400", "200", "800", "--HT",
            "--integration-type", "exponential", "--integration-exponential-points", "4",
            "--incident-detuning", "0", "100", "--spectrum-lineshape", lineshape,
            "--data-filename", str(tmp_path / "data.npz"), "--report-transitions"]
    if method in {"direct", "symbolic"}:
        args += ["--raman-backend", method]
    else:
        args += ["--temperature", "300", "--temperature-method",
                 "cauchy" if method == "cauchy" else "fourier"]
        if method == "cauchy":
            args += ["--temperature-cauchy-points", "8"]
        else:
            args += ["--temperature-fourier-backend", "dense" if method == "dense" else "factorized",
                     "--temperature-fourier-points", "8"]
    monkeypatch.setattr(cli, "parse_args", lambda: cli_parse(args))
    cli.main()
    report = path.with_suffix(".md").read_text()
    assert "400, 200, 800 cm⁻¹" in report
    with path.with_suffix(".csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert set(float(row["gamma_cm-1"]) for row in rows) == {200.0, 400.0, 800.0}
    with np.load(tmp_path / "data.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["gamma_values_cm"], [400.0, 200.0, 800.0])
        if lineshape == "lorentzian" or method in {"factorized", "dense"}:
            values = archive["spectrum_intensity_density"]
            grid = archive["spectrum_grid_cm"]
            assert values.shape[0] == 6
            assert len(rows) == 6 * grid.size
            expected = values.ravel()
            key = "intensity_density_cm3_mol_sr_per_cm-1"
        elif method == "cauchy":
            expected = archive["intensity"].ravel()
            key = "intensity_cm3_mol_sr"
        else:
            expected = archive["resonance_Raman_transitions"]["intensity"]
            key = "intensity_cm3_mol_sr"
        np.testing.assert_allclose([float(row[key]) for row in rows], expected, rtol=1e-15)


@pytest.mark.parametrize("method", ["direct", "symbolic"])
def test_gamma_tensor_report_identifies_damping_and_laser(tmp_path, monkeypatch, method):
    if method == "symbolic":
        pytest.importorskip("symengine")
    path = tmp_path / "tensors.npz"
    np.savez(path, **_data(n_modes=2))
    args = [str(path), "--HT", "--gamma", "200", "500", "--report-tensors",
            "--incident-detuning", "0", "100", "--raman-backend", method,
            "--integration-type", "exponential", "--integration-exponential-points", "4"]
    monkeypatch.setattr(cli, "parse_args", lambda: cli_parse(args))
    cli.main()
    report = path.with_suffix(".md").read_text()
    assert "## 8. Response tensors" in report
    assert report.count("### Electronic damping Γ = 200 cm⁻¹; incident =") == 2
    assert report.count("### Electronic damping Γ = 500 cm⁻¹; incident =") == 2


# Keep the real parser when monkeypatching cli.parse_args in integration tests.
cli_parse = cli.parse_args
