import csv
import json

import numpy as np
import pytest

import aries.cli as cli
from aries.constants import cm_1_to_au
from aries.scientific_output import (
    resolve_output_paths,
    write_npz,
    write_spectrum_csv,
)
from aries.transition_results import transition_dtype


class _ReportRR:
    def __init__(self, report_path):
        self.out_file = open(report_path, "w", encoding="utf-8")
        self.all_input_data = [
            {
                "omega_initial": np.array([1000.0 * cm_1_to_au]),
                "omega_target": np.array([1100.0 * cm_1_to_au]),
                "J": np.array([[1.1]]),
                "K": np.array([0.2]),
                "dip": np.array([1.0, 0.0, 0.0]),
                "model E00": 18000.0 * cm_1_to_au,
            }
        ]
        self.temperature_kelvin = None
        self.temperature = None
        self.do_optical_rotation = False
        self.HT = False
        self.selected_state_partition_function = None
        self.vibrational_progression_partition_function = None
        self.full_harmonic_partition_function = None
        self.retained_population_fraction = None
        self.retained_occupation_class_count = 0
        self._resolved_integration_points = 0
        self._incident_frequency_was_explicit = True
        self.state_metadata = [{"source": "arrays"}]
        self.harmonic_diagnostics = [None]
        self._tensor_report_lines = []
        self._warnings = {}
        self._report_written = False
        self.integration_type = "exponential"
        self.n_iter = 8
        self.gamma = 200.0
        self.workers = 1
        self.initial_state = (0,)
        self.final_state = (1,)

    def add_state(self, _state):
        pass

    def print(self, *parts):
        self.out_file.write("".join(map(str, parts)) + "\n")

    def _active_incident_frequencies(self):
        return np.array([20000.0 * cm_1_to_au])

    def _uses_direct_backend(self, _n_modes):
        return True

    def run(self):
        transitions = np.zeros(1, dtype=transition_dtype(1))
        transitions["frequency"] = 1000.0
        transitions["incident_frequency"] = 20000.0
        transitions["incident_wavelength"] = 500.0
        transitions["intensity"] = 2.5
        transitions["weight"] = 1.0
        transitions["n_modes"] = 1
        transitions["mode_indices"] = 0
        transitions["initial_quanta"] = 0
        transitions["final_quanta"] = 1
        return {"resonance_Raman_transitions": transitions}

    def close(self):
        if not self.out_file.closed:
            self.out_file.close()


def test_cli_default_outputs_report_and_csv_only(tmp_path, monkeypatch, capsys):
    source = tmp_path / "sample.npz"
    source.touch()
    args = cli.parse_args([str(source)])
    report_path = tmp_path / "sample.md"
    rr = _ReportRR(report_path)
    monkeypatch.setattr(cli, "parse_args", lambda: args)
    monkeypatch.setattr(cli, "_build_resonance_raman", lambda *_: rr)
    monkeypatch.setattr(cli, "prepare_input_file", lambda *_args, **_kwargs: object())

    cli.main()

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "sample.csv", "sample.md", "sample.npz"
    ]
    report = report_path.read_text(encoding="utf-8")
    assert report.startswith("# ARIES — RR Calculation\n")
    assert report.count("\n# ") == 0
    assert "## 1. Calculation overview" in report
    assert "Duschinsky orthogonality residual" in report
    assert "## 7. Resolved transitions" not in report
    with (tmp_path / "sample.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) > 1
    assert rows[0]["intensity_density_cm3_mol_sr_per_cm-1"]
    shifts = [float(row["raman_shift_cm-1"]) for row in rows]
    assert shifts[0] == pytest.approx(500.0)
    assert shifts[-1] == pytest.approx(1500.0)
    assert np.diff(shifts) == pytest.approx(np.full(len(shifts) - 1, 2.0))
    assert "sample.csv" in capsys.readouterr().out


def test_cli_transition_details_are_opt_in(tmp_path, monkeypatch):
    source = tmp_path / "detail.npz"
    source.touch()
    args = cli.parse_args([str(source), "--report-transitions"])
    rr = _ReportRR(tmp_path / "detail.md")
    monkeypatch.setattr(cli, "parse_args", lambda: args)
    monkeypatch.setattr(cli, "_build_resonance_raman", lambda *_: rr)
    monkeypatch.setattr(cli, "prepare_input_file", lambda *_args, **_kwargs: object())
    cli.main()
    report = (tmp_path / "detail.md").read_text(encoding="utf-8")
    assert "Resolved transitions" in report
    assert "mode 1: 0->1" in report


def test_cli_unbroadened_direct_report_and_stick_csv(tmp_path, monkeypatch):
    source = tmp_path / "sticks.npz"
    source.touch()
    args = cli.parse_args([str(source), "--spectrum-lineshape", "none"])
    rr = _ReportRR(tmp_path / "sticks.md")
    monkeypatch.setattr(cli, "parse_args", lambda: args)
    monkeypatch.setattr(cli, "_build_resonance_raman", lambda *_: rr)
    monkeypatch.setattr(cli, "prepare_input_file", lambda *_args, **_kwargs: object())

    cli.main()

    report = (tmp_path / "sticks.md").read_text(encoding="utf-8")
    assert "Spectrum spacing | Not applicable (stick spectrum)" in report
    with (tmp_path / "sticks.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["intensity_cm3_mol_sr"]


def test_cli_empty_direct_spectrum_writes_report_and_header_only_csv(
    tmp_path, monkeypatch
):
    source = tmp_path / "empty.npz"
    source.touch()
    args = cli.parse_args([str(source)])
    rr = _ReportRR(tmp_path / "empty.md")
    rr.run = lambda: {
        "resonance_Raman_transitions": np.empty(0, dtype=transition_dtype(1))
    }
    monkeypatch.setattr(cli, "parse_args", lambda: args)
    monkeypatch.setattr(cli, "_build_resonance_raman", lambda *_: rr)
    monkeypatch.setattr(cli, "prepare_input_file", lambda *_args, **_kwargs: object())

    cli.main()

    report = (tmp_path / "empty.md").read_text(encoding="utf-8")
    assert "Resolved transitions | 0" in report
    assert "Empty spectrum (no spectral samples)" in report
    assert "Spectrum spacing | Not applicable (no spectral samples)" in report
    with (tmp_path / "empty.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert "raman_shift_cm-1" in reader.fieldnames
        assert list(reader) == []


@pytest.mark.parametrize("backend", ["factorized", "dense"])
@pytest.mark.parametrize("lineshape", ["lorentzian", "none"])
def test_cli_fourier_report_and_csv_use_native_fft_spacing(
    tmp_path, monkeypatch, backend, lineshape
):
    import aries.temperature as temperature

    from aries.temperature.fourier.core import fft_tau_correlation, tau_grid_from_fs

    source = tmp_path / f"fourier_{backend}_{lineshape}.npz"
    source.touch()
    report_path = tmp_path / f"fourier_{backend}_{lineshape}.md"
    args = cli.parse_args(
        [
            str(source),
            "--temperature", "300",
            "--temperature-method",
            "fourier",
            "--temperature-fourier-points",
            "4096",
            "--temperature-fourier-backend",
            backend,
            "--spectrum-lineshape",
            lineshape,
            "-o",
            str(report_path),
        ]
    )
    rr = _ReportRR(report_path)
    tau = tau_grid_from_fs(4096, 2.0)
    shifts, _, _ = fft_tau_correlation(np.zeros(tau.size), tau)
    result = {
        "temperature_method": "fourier",
        "temperature_K": 300.0,
        "optical_activity": False,
        "incident_frequency": np.array([20000.0]),
        "incident_wavelength": np.array([500.0]),
        "shift_frequencies_cm": shifts,
        "activity": np.ones(shifts.size),
        "intensity": np.ones(shifts.size),
        "tau_grid": tau,
        "tau_points": tau.size,
        "tau_dtau_fs": 2.0,
        "tau_eta_fs": 1.0,
        "tau_window": "lorentzian" if lineshape != "none" else "none",
        "tau_window_width_cm": 10.0,
        "fourier_backend": backend,
        "tau_grid_mode": "positive",
        "partition_function": 1.0,
    }
    monkeypatch.setattr(cli, "parse_args", lambda: args)
    monkeypatch.setattr(cli, "_build_resonance_raman", lambda *_: rr)
    monkeypatch.setattr(cli, "prepare_input_file", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(temperature, "run_temperature", lambda *_args, **_kwargs: result)

    cli.main()

    expected_spacing = shifts[1] - shifts[0]
    assert result["spectrum_step_cm_actual"] == pytest.approx(expected_spacing)
    report = report_path.read_text(encoding="utf-8")
    assert f"Spectrum spacing | {expected_spacing:.6g} cm⁻¹" in report
    assert "Native Fourier resolution" in report
    with report_path.with_suffix(".csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    assert len(rows) == shifts.size
    assert float(rows[1]["raman_shift_cm-1"]) - float(
        rows[0]["raman_shift_cm-1"]
    ) == pytest.approx(expected_spacing)


@pytest.mark.parametrize("lineshape", ["gaussian", "none"])
def test_cli_cauchy_report_and_csv_spacing_contract(tmp_path, monkeypatch, lineshape):
    import aries.temperature as temperature

    source = tmp_path / f"cauchy_{lineshape}.npz"
    source.touch()
    report_path = tmp_path / f"cauchy_{lineshape}.md"
    args = cli.parse_args(
        [
            str(source),
            "--temperature", "300",
            "--temperature-method",
            "cauchy",
            "--spectrum-lineshape",
            lineshape,
            "-o",
            str(report_path),
        ]
    )
    rr = _ReportRR(report_path)
    result = {
        "temperature_method": "cauchy",
        "temperature_K": 300.0,
        "incident_frequency": np.array([20000.0]),
        "incident_wavelength": np.array([500.0]),
        "frequencies": np.array([1000.0, 2000.0]),
        "transition_delta": 1,
        "activity": np.array([0.5, 0.75]),
        "intensity": np.array([1.5, 2.0]),
        "coefficient_points": 32,
        "coefficient_radius": 0.5,
        "partition_function": 1.2,
    }
    monkeypatch.setattr(cli, "parse_args", lambda: args)
    monkeypatch.setattr(cli, "_build_resonance_raman", lambda *_: rr)
    monkeypatch.setattr(cli, "prepare_input_file", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(temperature, "run_temperature", lambda *_args, **_kwargs: result)

    cli.main()

    report = report_path.read_text(encoding="utf-8")
    with report_path.with_suffix(".csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    if lineshape == "none":
        assert "Spectrum spacing | Not applicable (selected bands)" in report
        assert len(rows) == 2
        assert "intensity_cm3_mol_sr" in rows[0]
    else:
        spacing = result["spectrum_step_cm_actual"]
        assert spacing > 0.0
        assert f"Spectrum spacing | {spacing:.6g} cm⁻¹" in report
        assert len(rows) > 2
        assert "intensity_density_cm3_mol_sr_per_cm-1" in rows[0]


def test_temperature_fourier_csv_is_long_form_and_full_precision(tmp_path):
    result = {
        "temperature_method": "fourier",
        "optical_activity": False,
        "incident_frequency": np.array([20000.0, 21000.0]),
        "incident_wavelength": np.array([500.0, 1.0e7 / 21000.0]),
        "shift_frequencies_cm": np.array([-100.0, 0.0, 100.0]),
        "activity": np.arange(6, dtype=float).reshape(2, 3) + 0.123456789012345,
        "intensity": np.arange(6, dtype=float).reshape(2, 3) + 1.0,
    }
    path = tmp_path / "fourier.csv"
    write_spectrum_csv(path, result)
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert float(rows[0]["raman_shift_cm-1"]) == -100.0
    assert float(rows[3]["incident_frequency_cm-1"]) == 21000.0
    assert float(rows[0]["activity_density_bohr6_per_cm-1"]) == pytest.approx(
        0.123456789012345, rel=1e-15
    )
    assert "intensity_density_cm3_mol_sr_per_cm-1" in rows[0]


def test_cauchy_csv_labels_integrated_bands(tmp_path):
    result = {
        "temperature_method": "cauchy",
        "optical_activity": False,
        "incident_frequency": np.array([20000.0]),
        "incident_wavelength": np.array([500.0]),
        "frequencies": np.array([2000.0, 3000.0]),
        "transition_delta": 2,
        "activity": np.array([1.0, 2.0]),
        "intensity": np.array([3.0, 4.0]),
    }
    path = tmp_path / "cauchy.csv"
    write_spectrum_csv(path, result)
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["quantum_change"] == "2"
    assert float(rows[1]["raman_shift_cm-1"]) == 3000.0
    assert float(rows[1]["intensity_cm3_mol_sr"]) == 4.0


def test_rroa_fourier_csv_does_not_label_signal_as_raman_activity(tmp_path):
    result = {
        "temperature_method": "fourier",
        "optical_activity": True,
        "incident_frequency": np.array([20000.0]),
        "incident_wavelength": np.array([500.0]),
        "shift_frequencies_cm": np.array([-100.0, 100.0]),
        "activity": np.array([0.1, -0.2]),
        "intensity": np.array([1.0e-9, -2.0e-9]),
    }
    path = tmp_path / "rroa.csv"
    write_spectrum_csv(path, result, optical_activity=True)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        assert reader.fieldnames == [
            "incident_frequency_cm-1",
            "incident_wavelength_nm",
            "raman_shift_cm-1",
            "rroa_signal_density_cm3_mol_sr_per_cm-1",
        ]
    assert float(rows[0]["raman_shift_cm-1"]) == -100.0
    assert float(rows[0]["rroa_signal_density_cm3_mol_sr_per_cm-1"]) == 1.0e-9


def test_npz_output_is_optional_and_readable_without_pickle(tmp_path):
    path = tmp_path / "result.npz"
    write_npz(
        path,
        {"activity": np.array([1.0, 2.0]), "partition_function": 1.5},
        metadata={"temperature_K": 300.0},
    )
    with np.load(path, allow_pickle=False) as saved:
        assert np.array_equal(saved["activity"], [1.0, 2.0])
        metadata = json.loads(str(saved["metadata_json"]))
        assert metadata["temperature_K"] == 300.0


def test_output_path_validation_rejects_collisions_and_bad_extensions(tmp_path):
    source = tmp_path / "input.csv"
    source.touch()
    with pytest.raises(ValueError, match="must not overwrite"):
        resolve_output_paths([source], spectrum_filename=str(source))
    with pytest.raises(ValueError, match=".csv"):
        resolve_output_paths([source], spectrum_filename="wrong.txt")
