import csv
import numpy as np
import pytest

from aries.scientific_output import write_npz, write_spectrum_csv
from aries.spectral_broadening import (
    SpectrumSettings,
    apply_spectrum_settings,
    broaden_bands,
    build_spectrum_grid,
    normalized_line_shape,
    resolve_spectrum_settings,
)
from aries.transition_results import transition_dtype
from aries.temperature.fourier.core import (
    fft_tau_correlation,
    tau_grid_from_fs,
    tau_window,
)
from aries._argparse import parse_args
from aries.constants import cm_1_to_au
from aries.intensities import IntensityGetter


def _integral(values, grid):
    return np.sum(np.diff(grid) * (values[1:] + values[:-1]) * 0.5)


@pytest.mark.parametrize("kind", ["lorentzian", "gaussian"])
def test_unit_area_line_shapes_use_the_same_hwhm(kind):
    offsets = np.array([0.0, 10.0])
    values = normalized_line_shape(offsets, kind, 10.0)
    assert values[1] == pytest.approx(values[0] / 2.0)

    grid = np.linspace(-1000.0, 1000.0, 400_001)
    area = _integral(normalized_line_shape(grid, kind, 10.0), grid)
    if kind == "lorentzian":
        expected = 2.0 / np.pi * np.arctan(1000.0 / 10.0)
        assert area == pytest.approx(expected, rel=1e-8)
    else:
        assert area == pytest.approx(1.0, abs=1e-12)


def test_auto_grid_resolves_and_pads_bands_and_keeps_signed_shifts():
    settings = SpectrumSettings("lorentzian", 10.0)
    stokes = build_spectrum_grid([500.0, 1000.0], settings)
    assert stokes[0] == 0.0
    assert stokes[-1] == 1500.0
    assert np.diff(stokes).max() <= 2.0

    anti = build_spectrum_grid([-100.0, 1000.0], settings)
    assert anti[0] < -100.0
    assert anti[-1] == 1500.0


def test_explicit_grid_does_not_extend_requested_interval():
    settings = SpectrumSettings("gaussian", 10.0, range_cm=(-2.0, 3.0), step_cm=2.0)
    grid = build_spectrum_grid([-100.0, 100.0], settings)
    np.testing.assert_array_equal(grid, [-2.0, 0.0, 2.0])


def test_fourier_output_range_crops_native_bins_without_resampling(tmp_path):
    fourier_result = {
        "temperature_method": "fourier",
        "tau_grid": tau_grid_from_fs(32, 2.0),
        "shift_frequencies_cm": np.arange(-16.0, 16.0),
        "activity": np.ones(32),
        "intensity": np.ones(32),
        "incident_frequency": np.array([20000.0]),
        "incident_wavelength": np.array([500.0]),
    }
    apply_spectrum_settings(
        fourier_result,
        SpectrumSettings("lorentzian", 10.0, range_cm=(0.0, 5.0)),
    )
    np.testing.assert_array_equal(fourier_result["spectrum_grid_cm"], np.arange(6.0))
    assert fourier_result["spectrum_intensity_density"].shape == (6,)
    assert fourier_result["spectrum_step_cm_actual"] == 1.0
    assert fourier_result["intensity"].shape == (32,)
    assert fourier_result["shift_frequencies_cm"].shape == (32,)
    csv_path = tmp_path / "positive_fourier.csv"
    write_spectrum_csv(csv_path, fourier_result)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert [float(row["raman_shift_cm-1"]) for row in rows] == list(
        np.arange(6.0)
    )

    with pytest.raises(ValueError, match="spectrum-step-cm applies only"):
        apply_spectrum_settings(
            {
                "temperature_method": "fourier",
                "tau_grid": tau_grid_from_fs(32, 2.0),
                "shift_frequencies_cm": np.arange(-16.0, 16.0),
                "activity": np.ones(32),
                "intensity": np.ones(32),
            },
            SpectrumSettings("lorentzian", 10.0, step_cm=0.5),
        )

    with pytest.raises(ValueError, match="require Lorentzian or Gaussian"):
        apply_spectrum_settings(
            _direct_result(),
            SpectrumSettings("none", 10.0, range_cm=(0.0, 20.0)),
        )


def test_fourier_scan_range_crops_each_frequency_row_consistently():
    grid = np.stack([np.arange(-4.0, 5.0), np.arange(-4.0, 5.0) + 0.25])
    result = {
        "temperature_method": "fourier",
        "tau_grid": tau_grid_from_fs(grid.shape[1], 2.0),
        "shift_frequencies_cm": grid,
        "activity": np.ones_like(grid),
        "intensity": np.ones_like(grid),
    }
    apply_spectrum_settings(
        result, SpectrumSettings("none", 10.0, range_cm=(0.0, 2.5))
    )
    np.testing.assert_array_equal(
        result["spectrum_grid_cm"],
        np.array([[0.0, 1.0, 2.0], [0.25, 1.25, 2.25]]),
    )
    assert result["spectrum_intensity_density"].shape == (2, 3)
    assert result["spectrum_step_cm_actual"] == 1.0


def test_band_broadening_preserves_integrated_strength_and_sign():
    grid = np.linspace(-3000.0, 3000.0, 120_001)
    settings = SpectrumSettings("gaussian", 10.0)
    density = broaden_bands(grid, [-1000.0, 1000.0], [-2.0, 3.0], settings)
    assert _integral(density, grid) == pytest.approx(1.0, abs=1e-12)
    assert density[np.argmin(abs(grid + 1000.0))] < 0.0
    assert density[np.argmin(abs(grid - 1000.0))] > 0.0


def _direct_result(intensities=(2.0, 4.0), shifts=(1000.0, 2000.0), weights=(0.5, 0.25)):
    records = np.zeros(2, dtype=transition_dtype(1))
    records["frequency"] = shifts
    records["incident_frequency"] = 20000.0
    records["incident_wavelength"] = 500.0
    records["intensity"] = intensities
    records["weight"] = weights
    records["n_modes"] = 1
    records["mode_indices"] = 0
    records["initial_quanta"] = 0
    records["final_quanta"][:, 0] = [1, 2]
    return {"resonance_Raman_transitions": records}


def test_direct_postprocessing_weights_once_and_leaves_transitions_unchanged():
    result = _direct_result()
    intrinsic_before = result["resonance_Raman_transitions"]["intensity"].copy()
    settings = SpectrumSettings("gaussian", 10.0, range_cm=(0.0, 3000.0), step_cm=1.0)
    apply_spectrum_settings(result, settings, population_normalized=True)
    assert result["spectrum_representation"] == "broadened_density"
    assert result["spectrum_step_cm_actual"] == pytest.approx(1.0)
    assert _integral(result["spectrum_intensity_density"], result["spectrum_grid_cm"]) == pytest.approx(2.0, abs=1e-8)
    np.testing.assert_array_equal(
        result["resonance_Raman_transitions"]["intensity"], intrinsic_before
    )


def test_rroa_broadening_preserves_signed_signal_and_csv_labels_density(tmp_path):
    result = _direct_result(intensities=(-2.0, 4.0), shifts=(-1000.0, 2000.0))
    apply_spectrum_settings(
        result,
        SpectrumSettings("lorentzian", 10.0, range_cm=(-2000.0, 3000.0), step_cm=2.0),
        optical_activity=True,
    )
    assert np.min(result["spectrum_intensity_density"]) < 0.0
    path = tmp_path / "rroa.csv"
    write_spectrum_csv(path, result, optical_activity=True)
    header = path.read_text().splitlines()[0]
    assert "rroa_signal_density_cm3_mol_sr_per_cm-1" in header
    assert "intensity_density" not in header


def test_none_keeps_direct_stick_representation():
    result = _direct_result()
    apply_spectrum_settings(result, SpectrumSettings("none", 10.0))
    assert result["spectrum_representation"] == "sticks"
    assert result["spectrum_step_cm_actual"] is None
    assert "spectrum_grid_cm" not in result


def test_empty_direct_result_has_no_spacing_or_csv_data_rows(tmp_path):
    result = {
        "resonance_Raman_transitions": np.empty(0, dtype=transition_dtype(1))
    }
    apply_spectrum_settings(result, SpectrumSettings("lorentzian", 10.0))
    assert result["spectrum_representation"] == "empty"
    assert result["spectrum_step_cm_actual"] is None

    path = tmp_path / "empty.csv"
    write_spectrum_csv(path, result)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "raman_shift_cm-1" in lines[0]


def test_cauchy_unbroadened_bands_have_no_grid_spacing_and_keep_csv_rows(tmp_path):
    result = {
        "temperature_method": "cauchy",
        "incident_frequency": np.array([20000.0]),
        "incident_wavelength": np.array([500.0]),
        "frequencies": np.array([1000.0, 2000.0]),
        "transition_delta": 1,
        "activity": np.array([1.0, 2.0]),
        "intensity": np.array([3.0, 4.0]),
    }
    apply_spectrum_settings(result, SpectrumSettings("none", 10.0))
    assert result["spectrum_representation"] == "selected_bands"
    assert result["spectrum_step_cm_actual"] is None

    path = tmp_path / "bands.csv"
    write_spectrum_csv(path, result)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3


def test_fourier_spacing_comes_from_regular_raman_shift_axis():
    tau = tau_grid_from_fs(32, 2.0)
    shifts, _, _ = fft_tau_correlation(np.zeros(tau.size), tau)
    shifts = np.stack([shifts, shifts + 0.25])
    result = {
        "temperature_method": "fourier",
        "tau_grid": tau,
        "shift_frequencies_cm": shifts,
        "activity": np.ones_like(shifts),
        "intensity": np.ones_like(shifts),
    }
    apply_spectrum_settings(result, SpectrumSettings("none", 10.0))
    expected_spacing = 2.0 * np.pi / (
        tau.size * (tau[1] - tau[0]) * cm_1_to_au
    )
    assert result["spectrum_step_cm_actual"] == pytest.approx(expected_spacing)
    assert result["fourier_resolution_cm"] > 0.0

    result["shift_frequencies_cm"] = np.array([-10.0, -6.0, -1.0, 3.0])
    with pytest.raises(ValueError, match="regularly sampled"):
        apply_spectrum_settings(result, SpectrumSettings("none", 10.0))


def test_cauchy_thermally_averaged_bands_are_broadened_once_per_scan():
    result = {
        "temperature_method": "cauchy",
        "frequencies": np.array([1000.0, 2000.0]),
        "incident_frequency": np.array([20000.0, 21000.0]),
        "incident_wavelength": np.array([500.0, 1.0e7 / 21000.0]),
        "activity": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "intensity": np.array([[2.0, 3.0], [4.0, 5.0]]),
        "transition_delta": 1,
    }
    settings = SpectrumSettings("gaussian", 10.0, range_cm=(0.0, 3000.0), step_cm=1.0)
    apply_spectrum_settings(result, settings)
    assert result["spectrum_intensity_density"].shape == (2, 3001)
    np.testing.assert_allclose(
        [_integral(row, result["spectrum_grid_cm"]) for row in result["spectrum_intensity_density"]],
        [5.0, 9.0],
        atol=1e-8,
    )
    np.testing.assert_allclose(
        [
            _integral(row, result["spectrum_grid_cm"])
            for row in result["spectrum_activity_density"]
        ],
        [3.0, 7.0],
        atol=1e-8,
    )
    assert result["spectrum_step_cm_actual"] == pytest.approx(1.0)


def test_empty_cauchy_result_is_an_explicit_empty_spectrum(tmp_path):
    result = {
        "temperature_method": "cauchy",
        "incident_frequency": np.array([20000.0]),
        "incident_wavelength": np.array([500.0]),
        "frequencies": np.empty(0),
        "activity": np.empty(0),
        "intensity": np.empty(0),
    }
    apply_spectrum_settings(result, SpectrumSettings("gaussian", 10.0))
    assert result["spectrum_representation"] == "empty"
    assert result["spectrum_step_cm_actual"] is None
    path = tmp_path / "empty_bands.csv"
    write_spectrum_csv(path, result)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_spectrum_settings_defaults_and_explicit_controls():
    default = resolve_spectrum_settings()
    assert (default.lineshape, default.hwhm_cm) == ("lorentzian", 10.0)
    gaussian = resolve_spectrum_settings(lineshape="gaussian", hwhm_cm=20.0)
    assert (gaussian.lineshape, gaussian.hwhm_cm) == ("gaussian", 20.0)
    no_window = resolve_spectrum_settings(lineshape="none", hwhm_cm=20.0)
    assert (no_window.lineshape, no_window.hwhm_cm) == ("none", 20.0)


def test_cli_exposes_common_broadening_controls():
    args = parse_args([
        "input.npz",
        "--spectrum-lineshape", "gaussian",
        "--spectrum-hwhm-cm", "12",
        "--spectrum-range-cm", "-500", "3000",
        "--spectrum-step-cm", "1.5",
    ])
    assert args.spectrum_lineshape == "gaussian"
    assert args.spectrum_hwhm_cm == 12.0
    assert args.spectrum_range_cm == [-500.0, 3000.0]
    assert args.spectrum_step_cm == 1.5


def test_fourier_windows_use_the_shared_vibrational_hwhm_convention():
    tau = np.array([0.0, 1.0 / (10.0 * cm_1_to_au)])
    lorentz = tau_window(tau, kind="lorentzian", width_cm=10.0)
    assert lorentz[1] == pytest.approx(np.exp(-1.0))
    gaussian = tau_window(tau, kind="gaussian", width_cm=10.0)
    assert gaussian[1] == pytest.approx(np.exp(-1.0 / (4.0 * np.log(2.0))))


def test_cauchy_rroa_uses_signed_activity_to_intensity_conversion(tmp_path):
    from types import SimpleNamespace

    from aries.temperature.runner import _add_temperature_intensities

    incident_cm = 26336.96
    rr = SimpleNamespace(
        do_optical_rotation=True,
        _incident_frequency_au=incident_cm * cm_1_to_au,
    )
    shifts = np.array([-400.0, 800.0])
    activity = np.array([-2.0, 0.5])
    raw_activity = np.array([3.0, -0.75])
    result = {"activity": activity.copy(), "raw_activity": raw_activity.copy()}
    _add_temperature_intensities(rr, result, shifts)

    factors = np.array(
        [
            IntensityGetter.raman_activity_to_intensity(
                1.0, shift, incident_frequency=incident_cm
            )
            for shift in shifts
        ]
    )
    np.testing.assert_allclose(result["intensity"], activity * factors, rtol=1e-14)
    np.testing.assert_allclose(
        result["raw_intensity"], raw_activity * factors, rtol=1e-14
    )
    np.testing.assert_array_equal(result["activity"], activity)
    np.testing.assert_array_equal(result["raw_activity"], raw_activity)
    assert result["activity_kind"] == "RROA"
    assert result["intensity_units"] == "cm^3 mol^-1 sr^-1"

    result.update(
        temperature_method="cauchy",
        incident_frequency=np.array([incident_cm]),
        incident_wavelength=np.array([1.0e7 / incident_cm]),
        optical_activity=True,
        transition_delta=1,
    )
    csv_path = tmp_path / "cauchy_rroa.csv"
    write_spectrum_csv(csv_path, result, optical_activity=True)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [float(row["rroa_signal_cm3_mol_sr"]) for row in rows] == pytest.approx(
        result["intensity"]
    )
    npz_path = tmp_path / "cauchy_rroa.npz"
    write_npz(npz_path, result)
    with np.load(npz_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["activity"], activity)
        np.testing.assert_allclose(saved["intensity"], result["intensity"])


def test_fourier_rroa_scan_conversion_uses_each_incident_and_shift(tmp_path):
    from types import SimpleNamespace

    from aries.temperature.runner import _add_temperature_intensities

    incident_cm = np.array([22000.0, 27000.0])
    incident_au = incident_cm * cm_1_to_au
    shifts = np.array([-1000.0, 0.0, 1000.0])
    activity = np.array([[-2.0, 0.5, 3.0], [1.5, -4.0, -0.25]])
    raw_activity = activity * -1.75
    original_activity = activity.copy()
    original_raw = raw_activity.copy()
    rr = SimpleNamespace(
        do_optical_rotation=True,
        _incident_frequency_au=incident_au[0],
    )
    result = {"activity": activity, "raw_activity": raw_activity}
    _add_temperature_intensities(
        rr, result, shifts, incident_au, spectral_density=True
    )

    factors = np.array(
        [
            [
                IntensityGetter.raman_activity_to_intensity(
                    1.0, shift, incident_frequency=laser
                )
                for shift in shifts
            ]
            for laser in incident_cm
        ]
    )
    np.testing.assert_allclose(result["intensity"], original_activity * factors)
    np.testing.assert_allclose(result["raw_intensity"], original_raw * factors)
    np.testing.assert_array_equal(result["activity"], original_activity)
    np.testing.assert_array_equal(result["raw_activity"], original_raw)
    assert result["intensity_units"] == "cm^3 mol^-1 sr^-1 per cm^-1"

    result.update(
        temperature_method="fourier",
        shift_frequencies_cm=shifts,
        tau_grid=tau_grid_from_fs(shifts.size, 2.0),
        incident_frequency=incident_cm,
        incident_wavelength=1.0e7 / incident_cm,
    )
    apply_spectrum_settings(
        result, SpectrumSettings("none", 10.0), optical_activity=True
    )
    csv_path = tmp_path / "fourier_rroa.csv"
    write_spectrum_csv(csv_path, result, optical_activity=True)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == activity.size
    np.testing.assert_allclose(
        [float(row["rroa_signal_density_cm3_mol_sr_per_cm-1"]) for row in rows],
        result["intensity"].ravel(),
    )
    npz_path = tmp_path / "fourier_rroa.npz"
    write_npz(npz_path, result)
    with np.load(npz_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["activity"], original_activity)
        np.testing.assert_allclose(saved["intensity"], result["intensity"])


def test_temperature_rroa_conversion_broadcasts_over_leading_spectral_axes():
    from types import SimpleNamespace

    from aries.temperature.runner import _add_temperature_intensities

    incident_cm = np.array([21000.0, 26500.0])
    incident_au = incident_cm * cm_1_to_au
    shifts = np.array([-500.0, 1000.0])
    activity = np.arange(12.0).reshape(2, 3, 2) - 5.0
    raw_activity = -activity / 2.0
    rr = SimpleNamespace(
        do_optical_rotation=True,
        _incident_frequency_au=incident_au[0],
    )
    result = {"activity": activity.copy(), "raw_activity": raw_activity.copy()}
    _add_temperature_intensities(rr, result, shifts, incident_au)

    expected = np.empty_like(activity)
    for laser_index, laser in enumerate(incident_cm):
        for extra_axis in range(activity.shape[1]):
            for shift_index, shift in enumerate(shifts):
                factor = IntensityGetter.raman_activity_to_intensity(
                    1.0, shift, incident_frequency=laser
                )
                expected[laser_index, extra_axis, shift_index] = (
                    activity[laser_index, extra_axis, shift_index] * factor
                )
    np.testing.assert_allclose(result["intensity"], expected)


def test_fourier_resolution_is_reported_and_warned_when_undersampled():
    class WarningSink:
        def __init__(self):
            self.warnings = []

        def add_warning(self, *warning):
            self.warnings.append(warning)

    result = {
        "temperature_method": "fourier",
        "tau_grid": tau_grid_from_fs(32, 2.0),
        "shift_frequencies_cm": np.arange(32.0),
        "activity": np.ones(32),
        "intensity": np.ones(32),
        "tau_window": "lorentzian",
    }
    rr = WarningSink()
    apply_spectrum_settings(
        result, SpectrumSettings("lorentzian", 10.0), rr=rr
    )
    assert result["fourier_resolution_cm"] > 0.0
    assert result["fourier_nyquist_cm"] > result["fourier_resolution_cm"]
    assert rr.warnings
    assert "fewer than four samples" in rr.warnings[0][2]


def test_automatic_grid_limit_has_actionable_error():
    with pytest.raises(ValueError, match="spectrum-range-cm"):
        build_spectrum_grid(
            [0.0, 1000.0], SpectrumSettings("lorentzian", 0.001)
        )
