"""Spectral line shapes and post-processing for completed RR results.

Linewidths in this module are vibrational spectral HWHM values in cm⁻¹. They
are independent of the electronic resonance damping used by the RR solvers.
"""

from dataclasses import dataclass

import numpy as np

from .constants import au_to_s, cm_1_to_au
from .intensities import IntensityGetter


_MAX_AUTOMATIC_POINTS = 250_000
_MAX_EXPLICIT_POINTS = 2_000_000
_MAX_KERNEL_ELEMENTS = 2_000_000
_MAX_SPECTRUM_VALUES = 5_000_000
DEFAULT_LINESHAPE = "lorentzian"
DEFAULT_HWHM_CM = 10.0


@dataclass(frozen=True)
class SpectrumSettings:
    lineshape: str = DEFAULT_LINESHAPE
    hwhm_cm: float = DEFAULT_HWHM_CM
    range_cm: tuple[float, float] | None = None
    step_cm: float | None = None


def resolve_spectrum_settings(
    *,
    lineshape=None,
    hwhm_cm=None,
    range_cm=None,
    step_cm=None,
):
    """Validate spectrum controls and fill in defaults."""
    shape = DEFAULT_LINESHAPE if lineshape is None else str(lineshape).lower()
    if shape not in {"lorentzian", "gaussian", "none"}:
        raise ValueError("spectrum lineshape must be lorentzian, gaussian, or none")
    width = DEFAULT_HWHM_CM if hwhm_cm is None else float(hwhm_cm)
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError("spectrum HWHM must be finite and positive")

    if range_cm is not None:
        if len(range_cm) != 2:
            raise ValueError("spectrum range requires START and STOP")
        lower, upper = map(float, range_cm)
        if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
            raise ValueError("spectrum range must be finite with START < STOP")
        range_cm = (lower, upper)
    if step_cm is not None:
        step_cm = float(step_cm)
        if not np.isfinite(step_cm) or step_cm <= 0.0:
            raise ValueError("spectrum step must be finite and positive")
    return SpectrumSettings(shape, width, range_cm, step_cm)


def normalized_line_shape(offset_cm, lineshape, hwhm_cm):
    """Evaluate a unit-area Lorentzian or Gaussian using HWHM convention."""
    offsets = np.asarray(offset_cm, dtype=float)
    width = float(hwhm_cm)
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError("line-shape HWHM must be finite and positive")
    kind = str(lineshape).lower()
    if kind == "lorentzian":
        return width / (np.pi * (offsets * offsets + width * width))
    if kind == "gaussian":
        return (
            np.sqrt(np.log(2.0))
            / (width * np.sqrt(np.pi))
            * np.exp(-np.log(2.0) * (offsets / width) ** 2)
        )
    raise ValueError("line shape must be 'lorentzian' or 'gaussian'")


def build_spectrum_grid(shifts_cm, settings):
    """Build a deterministic grid that resolves all supplied band centers."""
    shifts = np.asarray(shifts_cm, dtype=float).ravel()
    if shifts.size == 0 or not np.all(np.isfinite(shifts)):
        raise ValueError("at least one finite Raman shift is required")
    width = settings.hwhm_cm
    step = settings.step_cm or width / 5.0
    if settings.range_cm is None:
        padding = (50.0 if settings.lineshape == "lorentzian" else 5.0) * width
        lower = float(np.min(shifts) - padding)
        upper = float(np.max(shifts) + padding)
        if np.min(shifts) >= 0.0:
            lower = max(0.0, lower)
    else:
        lower, upper = settings.range_cm
    count = int(np.floor((upper - lower) / step)) + 1
    if count < 2:
        raise ValueError("spectrum grid must contain at least two points; reduce the step")
    if settings.range_cm is None and count > _MAX_AUTOMATIC_POINTS:
        raise ValueError(
            f"spectrum grid would contain {count:,} points; set "
            "--spectrum-range-cm and/or --spectrum-step-cm explicitly"
        )
    if count > _MAX_EXPLICIT_POINTS:
        raise ValueError(
            f"spectrum grid would contain {count:,} points; reduce the requested "
            "range or increase --spectrum-step-cm"
        )
    grid = lower + np.arange(count, dtype=float) * step
    # Include an explicit upper endpoint only when the requested interval lands
    # on it to floating-point precision; never extend a requested range.
    if settings.range_cm is not None and np.isclose(
        grid[-1], upper, rtol=0.0, atol=8.0 * np.spacing(abs(upper) or 1.0)
    ):
        grid[-1] = upper
    return grid


def broaden_bands(grid_cm, centers_cm, integrated_strengths, settings):
    """Accumulate broadened bands in bounded tiles without an Nband×Ngrid cube."""
    centers = np.asarray(centers_cm, dtype=float).ravel()
    strengths = np.asarray(integrated_strengths).ravel()
    grid = np.asarray(grid_cm, dtype=float)
    if centers.shape != strengths.shape:
        raise ValueError("band centers and integrated strengths must have matching shapes")
    if settings.lineshape == "none":
        raise ValueError("cannot broaden bands when lineshape is 'none'")
    if not np.all(np.isfinite(centers)) or not np.all(np.isfinite(strengths)):
        raise ValueError("band centers and strengths must be finite")
    output = np.zeros(grid.size, dtype=np.result_type(strengths.dtype, np.float64))
    bands_per_tile = max(1, _MAX_KERNEL_ELEMENTS // max(grid.size, 1))
    for start in range(0, centers.size, bands_per_tile):
        stop = min(start + bands_per_tile, centers.size)
        kernels = normalized_line_shape(
            grid[None, :] - centers[start:stop, None],
            settings.lineshape,
            settings.hwhm_cm,
        )
        output += np.asarray(strengths[start:stop]) @ kernels
    return output


def _scan_values(result, count):
    incident = np.asarray(result.get("incident_frequency", []), dtype=float).ravel()
    wavelength = np.asarray(result.get("incident_wavelength", []), dtype=float).ravel()
    if incident.size != count:
        if count != 1:
            raise ValueError("result lacks incident-frequency coordinates for its scan")
        incident = np.asarray([np.nan])
    if wavelength.size != count:
        wavelength = 1.0e7 / incident
    return incident, wavelength


def _broaden_direct(result, settings, *, optical_activity, population_normalized):
    records = np.asarray(result["resonance_Raman_transitions"])
    if records.size == 0:
        result["spectrum_representation"] = "empty"
        return
    if records.dtype.names is None:
        raise ValueError("direct transition records must use the ARIES transition dtype")
    shifts = np.asarray(records["frequency"], dtype=float)
    grid = build_spectrum_grid(shifts, settings)
    incident = np.asarray(records["incident_frequency"], dtype=float)
    damping_scan = "gamma_cm" in records.dtype.names
    incident_values = (
        np.asarray(result["incident_frequency"]).tolist() if damping_scan
        else list(dict.fromkeys(incident.tolist()))
    )
    _validate_spectrum_size(len(incident_values), grid.size)
    wavelength_values = (1.0e7 / np.asarray(incident_values)).tolist() if damping_scan else [
        float(records["incident_wavelength"][np.flatnonzero(incident == value)[0]])
        for value in incident_values
    ]
    densities = np.zeros((len(incident_values), grid.size), dtype=float)
    activity_densities = None if optical_activity else np.zeros_like(densities)
    for scan, (frequency, wavelength) in enumerate(zip(incident_values, wavelength_values)):
        selected = records[records["scan_index"] == scan] if damping_scan else records[incident == frequency]
        strength = np.asarray(selected["intensity"], dtype=float)
        weights = np.asarray(selected["weight"], dtype=float)
        if population_normalized:
            strength = strength * weights
        densities[scan] = broaden_bands(
            grid, selected["frequency"], strength, settings
        )
        if activity_densities is not None:
            activity = IntensityGetter.raman_intensity_to_activity(
                np.asarray(selected["intensity"], dtype=float),
                np.asarray(selected["frequency"], dtype=float),
                incident_frequency=frequency,
            )
            if population_normalized:
                activity = activity * weights
            activity_densities[scan] = broaden_bands(
                grid, selected["frequency"], activity, settings
            )
    result.update(
        {
            "spectrum_grid_cm": grid,
            "spectrum_intensity_density": densities[0] if len(incident_values) == 1 else densities,
            "spectrum_activity_density": (
                None if activity_densities is None else
                activity_densities[0] if len(incident_values) == 1 else activity_densities
            ),
            "spectrum_incident_frequency": np.asarray(incident_values),
            "spectrum_incident_wavelength": np.asarray(wavelength_values),
            "spectrum_representation": "broadened_density",
        }
    )


def _broaden_cauchy(result, settings, *, optical_activity):
    signal = np.asarray(result["intensity"])
    activity = np.asarray(result["activity"])
    if signal.ndim == 1:
        signal = signal[None, :]
        activity = activity[None, :]
    shifts = np.asarray(result.get("frequencies", result.get("shift_frequencies_cm")), dtype=float)
    if shifts.ndim == 1:
        shifts = np.broadcast_to(shifts, signal.shape)
    if signal.shape[-1] == 0 or shifts.size == 0:
        result["spectrum_representation"] = "empty"
        return
    grid = build_spectrum_grid(shifts, settings)
    _validate_spectrum_size(signal.shape[0], grid.size)
    intensities = np.empty((signal.shape[0], grid.size), dtype=float)
    activities = None if optical_activity else np.empty_like(intensities)
    for row in range(signal.shape[0]):
        intensities[row] = broaden_bands(grid, shifts[row], signal[row], settings)
        if activities is not None:
            activities[row] = broaden_bands(grid, shifts[row], activity[row], settings)
    incident, wavelength = _scan_values(result, signal.shape[0])
    result.update(
        {
            "spectrum_grid_cm": grid,
            "spectrum_intensity_density": intensities[0] if signal.shape[0] == 1 else intensities,
            "spectrum_activity_density": None if activities is None else activities[0] if signal.shape[0] == 1 else activities,
            "spectrum_incident_frequency": incident,
            "spectrum_incident_wavelength": wavelength,
            "spectrum_representation": "broadened_density",
        }
    )


def _fourier_resolution(result, settings):
    tau = np.asarray(result["tau_grid"], dtype=float)
    if tau.size < 2:
        return None, None, None
    dt = float(tau[1] - tau[0])
    span = float(tau.size * dt)
    resolution = 2.0 * np.pi / (span * cm_1_to_au)
    nyquist = np.pi / (dt * cm_1_to_au)
    return resolution, nyquist, float(span * au_to_s / 1.0e-15)


def apply_spectrum_settings(
    result,
    settings,
    *,
    optical_activity=False,
    population_normalized=False,
    rr=None,
):
    """Construct direct/Cauchy spectra or annotate an already finalized Fourier spectrum."""
    method = str(result.get("temperature_method", "direct")).lower()
    if method not in {"direct", "cauchy", "fourier"}:
        raise ValueError(f"unsupported spectrum result method: {method}")
    if method == "fourier" and settings.step_cm is not None:
        raise ValueError(
            "--spectrum-step-cm applies only to direct/Cauchy spectra; "
            "Fourier frequency sampling is set by its Raman-time grid"
        )
    if (
        method != "fourier"
        and (settings.range_cm is not None or settings.step_cm is not None)
        and settings.lineshape == "none"
    ):
        raise ValueError(
            "spectrum grid overrides require Lorentzian or Gaussian broadening"
        )
    if method == "direct" and np.asarray(
        result["resonance_Raman_transitions"]
    ).size == 0:
        result["spectrum_representation"] = "empty"
    elif method == "cauchy" and np.asarray(result["intensity"]).size == 0:
        result["spectrum_representation"] = "empty"
    elif method == "fourier":
        result["spectrum_representation"] = "sampled_spectral_density"
    elif settings.lineshape == "none":
        result["spectrum_representation"] = "sticks" if method == "direct" else "selected_bands"
    elif method == "direct":
        _broaden_direct(
            result,
            settings,
            optical_activity=optical_activity,
            population_normalized=population_normalized,
        )
    elif method == "cauchy":
        _broaden_cauchy(result, settings, optical_activity=optical_activity)
    result["spectrum_lineshape"] = settings.lineshape
    result["spectrum_hwhm_cm"] = float(settings.hwhm_cm)
    result["spectrum_range_cm"] = settings.range_cm
    result["spectrum_requested_step_cm"] = settings.step_cm
    if method == "fourier":
        native_grid = np.asarray(result["shift_frequencies_cm"], dtype=float)
        if settings.range_cm is None:
            spectrum_grid = native_grid
            spectrum_intensity = np.asarray(result["intensity"])
            spectrum_activity = np.asarray(result["activity"])
        else:
            lower, upper = settings.range_cm
            selected = (native_grid >= lower) & (native_grid <= upper)
            counts = np.count_nonzero(selected, axis=-1)
            if np.any(counts < 2):
                raise ValueError(
                    "--spectrum-range-cm must include at least two native Fourier bins"
                )
            if np.any(counts != counts.flat[0]):
                raise ValueError(
                    "--spectrum-range-cm must select the same number of native "
                    "Fourier bins for every incident frequency"
                )
            if native_grid.ndim == 1:
                spectrum_grid = native_grid[selected]
                spectrum_intensity = np.asarray(result["intensity"])[..., selected]
                spectrum_activity = np.asarray(result["activity"])[..., selected]
            else:
                indices = np.stack(
                    [np.flatnonzero(row) for row in selected], axis=0
                )
                spectrum_grid = np.take_along_axis(native_grid, indices, axis=-1)

                def crop_spectral_axis(values):
                    values = np.asarray(values)
                    if values.ndim < 2 or values.shape[0] != native_grid.shape[0]:
                        raise ValueError(
                            "scan-resolved Fourier values must have a leading "
                            "incident-frequency axis matching their grid"
                        )
                    index_shape = (indices.shape[0],) + (1,) * (values.ndim - 2) + (
                        indices.shape[1],
                    )
                    indices_for_values = np.broadcast_to(
                        indices.reshape(index_shape),
                        values.shape[:-1] + (indices.shape[1],),
                    )
                    return np.take_along_axis(values, indices_for_values, axis=-1)

                spectrum_intensity = crop_spectral_axis(result["intensity"])
                spectrum_activity = crop_spectral_axis(result["activity"])
        result["spectrum_grid_cm"] = spectrum_grid
        result["spectrum_step_cm_actual"] = _regular_grid_spacing(
            result["spectrum_grid_cm"]
        )
        result["spectrum_intensity_density"] = spectrum_intensity
        result["spectrum_activity_density"] = (
            None
            if optical_activity
            else spectrum_activity
        )
        resolution, nyquist, span_fs = _fourier_resolution(result, settings)
        result.update(
            {
                "fourier_resolution_cm": resolution,
                "fourier_nyquist_cm": nyquist,
                "fourier_time_span_fs": span_fs,
            }
        )
        if settings.lineshape != "none" and resolution is not None:
            fwhm = 2.0 * settings.hwhm_cm
            if fwhm / resolution < 4.0:
                warning = (
                    f"Fourier frequency spacing ({resolution:.4g} cm⁻¹) provides fewer "
                    f"than four samples across the requested {fwhm:.4g} cm⁻¹ FWHM. "
                    "The finite Raman-time grid, not zero padding, sets the resolving power."
                )
                result.setdefault("spectrum_warnings", []).append(warning)
                if rr is not None:
                    rr.add_warning("fourier_broadening_resolution", "Fourier resolution below requested linewidth", warning)
        if settings.lineshape == "none":
            result["tau_window"] = "none"
    elif result["spectrum_representation"] == "broadened_density":
        result["spectrum_step_cm_actual"] = _regular_grid_spacing(
            result["spectrum_grid_cm"]
        )
    else:
        result["spectrum_step_cm_actual"] = None
    result.setdefault("metadata", {}).update(
        {
            "spectrum_lineshape": settings.lineshape,
            "spectrum_hwhm_cm": float(settings.hwhm_cm),
            "spectrum_representation": result.get("spectrum_representation"),
        }
    )
    return result


def _validate_spectrum_size(n_scans, n_points):
    values = int(n_scans) * int(n_points)
    if values > _MAX_SPECTRUM_VALUES:
        raise ValueError(
            f"sampled spectrum would contain {values:,} scan-point values; "
            "reduce the Raman-shift range or the number of incident frequencies"
        )


def _regular_grid_spacing(grid):
    """Return the positive spacing of a regular 1-D or scan-resolved grid."""
    values = np.asarray(grid, dtype=float)
    if values.ndim == 1:
        rows = values[None, :]
    elif values.ndim == 2:
        rows = values
    else:
        raise ValueError("Raman-shift grid must be one- or two-dimensional")
    if rows.shape[0] == 0 or rows.shape[1] < 2 or not np.all(np.isfinite(rows)):
        raise ValueError("sampled Raman-shift grid must contain finite samples")
    steps = np.diff(rows, axis=-1)
    spacing = float(steps[0, 0])
    if spacing <= 0.0 or not np.allclose(
        steps, spacing, rtol=1.0e-9, atol=1.0e-12
    ):
        raise ValueError(
            "Raman-shift grid must be regularly sampled with positive spacing"
        )
    return spacing


__all__ = [
    "SpectrumSettings",
    "DEFAULT_HWHM_CM",
    "DEFAULT_LINESHAPE",
    "apply_spectrum_settings",
    "broaden_bands",
    "build_spectrum_grid",
    "normalized_line_shape",
    "resolve_spectrum_settings",
]
