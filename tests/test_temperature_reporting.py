import csv

import numpy as np
import pytest

from aries.intensities import IntensityGetter
from aries.scientific_output import (
    resolve_output_paths,
    write_spectrum_csv,
    write_transition_report,
)
from aries.transition_results import transition_dtype


def make_transition(shift, start, stop, intensity, population):
    transition = np.zeros(1, dtype=transition_dtype(1))
    transition["frequency"] = shift
    transition["intensity"] = intensity
    transition["weight"] = population
    transition["n_modes"] = 1
    transition["mode_indices"] = 0
    transition["initial_quanta"] = start
    transition["final_quanta"] = stop
    return transition[0]


def test_transition_report_uses_actual_signed_transition_shift():
    incident_cm = 20000.0
    transitions = np.array(
        [
            make_transition(1000.0, 0, 1, 2.0, 0.5),
            make_transition(2000.0, 0, 2, 4.0, 0.25),
            make_transition(3000.0, 0, 3, 1.0, 0.25),
            make_transition(1000.0, 1, 2, 8.0, 0.125),
            make_transition(-1000.0, 1, 0, 3.0, 0.125),
        ],
        dtype=transition_dtype(1),
    )
    lines = []
    transitions["incident_frequency"] = incident_cm
    transitions["incident_wavelength"] = 500.0
    write_transition_report(
        transitions,
        lines.append,
        selected_partition=2.0,
        population_normalized=True,
    )

    table = [line for line in lines if line.startswith("| ") and "mode " in line]
    assert len(table) == len(transitions)
    by_transition = {
        (float(line.split("|")[2]), line.split("|")[3].strip()): line
        for line in table
    }
    for shift, label, intrinsic, population in (
        (1000.0, "mode 1: 0->1", 2.0, 0.5),
        (2000.0, "mode 1: 0->2", 4.0, 0.25),
        (3000.0, "mode 1: 0->3", 1.0, 0.25),
        (1000.0, "mode 1: 1->2", 8.0, 0.125),
        (-1000.0, "mode 1: 1->0", 3.0, 0.125),
    ):
        conversion = IntensityGetter.raman_activity_to_intensity(
            1.0, shift, incident_frequency=incident_cm
        )
        expected_activity = intrinsic * population / conversion
        cells = by_transition[(shift, label)].split("|")
        assert float(cells[7]) == pytest.approx(intrinsic / conversion, rel=1e-12)
        assert float(cells[8]) == pytest.approx(expected_activity, rel=1e-12)
    assert "| 20000.00000000 | -1000.00000000 | mode 1: 1->0 |" in by_transition[(-1000.0, "mode 1: 1->0")]


def test_rroa_summary_does_not_apply_raman_activity_conversion():
    transition = np.array([make_transition(-1000.0, 1, 0, -2.5, 0.4)])
    lines = []
    transition["incident_frequency"] = 20000.0
    transition["incident_wavelength"] = 500.0
    write_transition_report(
        transition,
        lines.append,
        selected_partition=1.0,
        population_normalized=True,
        optical_activity=True,
    )
    assert any("reported_RROA_signal" in line for line in lines)
    assert any("-1.000000000000e+00" in line for line in lines)


def test_antistokes_conversion_uses_positive_scattered_frequency():
    from_antistokes = IntensityGetter.raman_activity_to_intensity(
        1.0, -1000.0, incident_frequency=20000.0
    )
    same_scattered_frequency = IntensityGetter.raman_activity_to_intensity(
        1.0, 0.0, incident_frequency=21000.0
    )
    assert from_antistokes == pytest.approx(same_scattered_frequency, rel=1e-14)


def test_output_paths_derive_csv_and_leave_npz_optional(tmp_path):
    source = tmp_path / "sample.npz"
    source.touch()
    paths = resolve_output_paths([source])
    assert paths["report"] == tmp_path / "sample.md"
    assert paths["spectrum"] == tmp_path / "sample.csv"
    assert paths["data"] is None
    assert paths["report"].parent.exists()


def test_output_defaults_preserve_dotted_input_stem(tmp_path):
    source = tmp_path / "molecule.v2.npz"
    paths = resolve_output_paths([source])
    assert paths["report"] == tmp_path / "molecule.v2.md"
    assert paths["spectrum"] == tmp_path / "molecule.v2.csv"


def test_transition_csv_preserves_signed_shift_and_population(tmp_path):
    transitions = np.array(
        [
            make_transition(-1000.0, 1, 0, 3.0, 0.25),
            make_transition(2000.0, 0, 2, 4.0, 0.75),
        ],
        dtype=transition_dtype(1),
    )
    transitions["incident_frequency"] = 20000.0
    transitions["incident_wavelength"] = 500.0
    target = tmp_path / "spectrum.csv"
    write_spectrum_csv(
        target,
        {"resonance_Raman_transitions": transitions},
        selected_partition=2.0,
    )
    with target.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert float(rows[0]["raman_shift_cm-1"]) == -1000.0
    assert float(rows[0]["normalized_population"]) == 0.25
    assert float(rows[0]["intensity_cm3_mol_sr"]) == 0.75
    assert float(rows[0]["intrinsic_intensity_cm3_mol_sr"]) == 3.0
    assert float(rows[0]["unnormalized_boltzmann_weight"]) == 0.5
