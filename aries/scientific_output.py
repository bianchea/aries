"""Small serializers for completed RR calculation results.

Numerical engines return transition records or temperature result arrays.  This
module owns filenames and serialization only; it never evaluates spectroscopy.
"""

import csv
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .constants import cm_1_to_au
from .intensities import IntensityGetter
from .transition_results import format_transition_assignment


def resolve_output_paths(
    input_files,
    *,
    report_filename=None,
    spectrum_filename=None,
    data_filename=None,
):
    """Resolve defaults and reject ambiguous or destructive output paths."""
    if not input_files:
        raise ValueError("at least one input file is required to derive output names")
    input_path = Path(input_files[0])
    default_stem = (
        input_path.name.rsplit(".", 1)[0]
        if input_path.suffix
        else input_path.name
    )
    report = (
        Path(report_filename)
        if report_filename is not None
        else input_path.parent / f"{default_stem}.md"
    )
    spectrum = (
        Path(spectrum_filename)
        if spectrum_filename is not None
        else report.with_suffix(".csv")
    )
    data = Path(data_filename) if data_filename is not None else None

    if report.suffix.lower() != ".md":
        raise ValueError("the calculation report filename must use the .md extension")
    if spectrum.suffix.lower() != ".csv":
        raise ValueError("the spectrum filename must use the .csv extension")
    if data is not None and data.suffix.lower() != ".npz":
        raise ValueError("--data-filename must use the .npz extension")

    generated = [report, spectrum] + ([data] if data is not None else [])
    resolved = [path.resolve() for path in generated]
    if len(set(resolved)) != len(resolved):
        raise ValueError("report, spectrum, and numerical output paths must be distinct")
    input_resolved = {Path(path).resolve() for path in input_files}
    if any(path in input_resolved for path in resolved):
        raise ValueError("an output path must not overwrite an input file")
    for path in generated:
        path.parent.mkdir(parents=True, exist_ok=True)
    return {
        "report": report,
        "spectrum": spectrum,
        "data": data,
    }


def _write_transition_csv(
    writer,
    transitions,
    *,
    optical_activity,
    selected_partition,
    population_normalized,
    population_denominators,
):
    transitions = np.asarray(transitions)
    gamma_header = ["gamma_cm-1"] if "gamma_cm" in transitions.dtype.names else []
    if optical_activity:
        writer.writerow(
            gamma_header + [
                "incident_frequency_cm-1",
                "incident_wavelength_nm",
                "raman_shift_cm-1",
                "transition",
                "rroa_signal_cm3_mol_sr",
                "intrinsic_rroa_signal_cm3_mol_sr",
                "normalized_population",
                "unnormalized_boltzmann_weight",
            ]
        )
    else:
        writer.writerow(
            gamma_header + [
                "incident_frequency_cm-1",
                "incident_wavelength_nm",
                "raman_shift_cm-1",
                "transition",
                "intensity_cm3_mol_sr",
                "intrinsic_intensity_cm3_mol_sr",
                "normalized_population",
                "unnormalized_boltzmann_weight",
                "intrinsic_activity_bohr6",
                "reported_activity_bohr6",
            ]
        )
    for record in transitions:
        incident = float(record["incident_frequency"])
        shift = float(record["frequency"])
        intensity = float(record["intensity"])
        population = float(record["weight"])
        if population_denominators is not None and int(record["n_modes"]) > 0:
            mode = int(record["mode_indices"][0])
            denominator = float(population_denominators[mode])
            raw_weight = population * denominator
        elif selected_partition is not None:
            raw_weight = population * selected_partition
        else:
            raw_weight = population
        normalized_population = population if population_normalized else ""
        reported_intensity = (
            intensity * population if population_normalized else intensity
        )
        common = [
            format(incident, ".17g"),
            format(float(record["incident_wavelength"]), ".17g"),
            format(shift, ".17g"),
            format_transition_assignment(record),
        ]
        if gamma_header:
            common.insert(0, format(float(record["gamma_cm"]), ".17g"))
        if optical_activity:
            writer.writerow(
                common
                + [
                    format(reported_intensity, ".17g"),
                    format(intensity, ".17g"),
                    format(normalized_population, ".17g") if population_normalized else "",
                    format(raw_weight, ".17g"),
                ]
            )
            continue
        activity = IntensityGetter.raman_intensity_to_activity(
            intensity, shift, incident_frequency=incident
        )
        writer.writerow(
            common
            + [
                format(reported_intensity, ".17g"),
                format(intensity, ".17g"),
                format(normalized_population, ".17g") if population_normalized else "",
                format(raw_weight, ".17g"),
                format(float(activity), ".17g"),
                format(
                    float(
                        activity * population if population_normalized else activity
                    ),
                    ".17g",
                ),
            ]
        )


def _scan_incident_values(result, frequency_count):
    incident = np.asarray(result.get("incident_frequency", []), dtype=float)
    wavelength = np.asarray(result.get("incident_wavelength", []), dtype=float)
    if incident.size == frequency_count:
        return incident, wavelength
    if frequency_count == 1:
        return np.asarray([np.nan]), np.asarray([np.nan])
    raise ValueError("temperature result is missing incident-frequency scan metadata")


def _gamma_coordinates(result, count):
    if result.get("gamma_points", 1) == 1:
        return None
    gamma = np.asarray(result["gamma_cm"], dtype=float)
    if gamma.shape != (count,):
        raise ValueError("gamma scan coordinates must match the spectral channels")
    return gamma


def _write_temperature_csv(writer, result):
    method = str(result["temperature_method"]).lower()
    fourier = method == "fourier"
    signal = np.asarray(result["intensity"])
    activity = np.asarray(result["activity"])
    if signal.ndim == 1:
        signal = signal[np.newaxis, :]
        activity = activity[np.newaxis, :]
    n_incident = signal.shape[0]
    gamma = _gamma_coordinates(result, n_incident)
    gamma_header = [] if gamma is None else ["gamma_cm-1"]
    incident, wavelength = _scan_incident_values(result, n_incident)
    shifts = np.asarray(
        result.get("shift_frequencies_cm", result.get("frequencies")), dtype=float
    )
    if shifts.ndim == 1 or shifts.shape != signal.shape:
        shifts = np.broadcast_to(shifts, signal.shape)

    optical = bool(result.get("optical_activity", False))
    shift_name = "raman_shift_cm-1"
    if fourier:
        header = ["incident_frequency_cm-1", "incident_wavelength_nm", shift_name]
        if optical:
            header.append("rroa_signal_density_cm3_mol_sr_per_cm-1")
        else:
            header.append("activity_density_bohr6_per_cm-1")
            header.append("intensity_density_cm3_mol_sr_per_cm-1")
        writer.writerow(gamma_header + header)
        for scan in range(n_incident):
            for point in range(signal.shape[1]):
                row = [incident[scan], wavelength[scan], shifts[scan, point]]
                if gamma is not None:
                    row.insert(0, gamma[scan])
                if optical:
                    row.append(signal[scan, point])
                else:
                    row.append(activity[scan, point])
                    row.append(signal[scan, point])
                writer.writerow([format(float(value), ".17g") for value in row])
        return

    header = [
        "incident_frequency_cm-1",
        "incident_wavelength_nm",
        "mode_index",
        "raman_shift_cm-1",
        "quantum_change",
    ]
    if optical:
        header.append("rroa_signal_cm3_mol_sr")
    else:
        header.extend(["activity_bohr6", "intensity_cm3_mol_sr"])
    writer.writerow(gamma_header + header)
    delta = int(result.get("transition_delta", 1))
    for scan in range(n_incident):
        for mode in range(signal.shape[1]):
            row = [
                format(float(incident[scan]), ".17g"),
                format(float(wavelength[scan]), ".17g"),
                mode + 1,
                format(float(shifts[scan, mode]), ".17g"),
                delta,
            ]
            if gamma is not None:
                row.insert(0, format(float(gamma[scan]), ".17g"))
            if optical:
                row.append(format(float(signal[scan, mode]), ".17g"))
            else:
                row.extend(
                    [
                        format(float(activity[scan, mode]), ".17g"),
                        format(float(signal[scan, mode]), ".17g"),
                    ]
                )
            writer.writerow(row)


def _write_sampled_spectrum_csv(writer, result, *, optical_activity):
    density = np.asarray(result["spectrum_intensity_density"])
    if density.ndim == 1:
        density = density[None, :]
    grid = np.asarray(result["spectrum_grid_cm"], dtype=float)
    if grid.ndim == 1:
        grid = np.broadcast_to(grid, density.shape)
    if grid.shape != density.shape:
        raise ValueError("sampled spectrum grid and density shapes do not match")
    count = density.shape[0]
    gamma = _gamma_coordinates(result, count)
    gamma_header = [] if gamma is None else ["gamma_cm-1"]
    incident = np.asarray(
        result.get("spectrum_incident_frequency", result.get("incident_frequency", [])),
        dtype=float,
    ).ravel()
    wavelength = np.asarray(
        result.get("spectrum_incident_wavelength", result.get("incident_wavelength", [])),
        dtype=float,
    ).ravel()
    if incident.size != count:
        if count == 1:
            incident = np.asarray([np.nan])
        else:
            raise ValueError("sampled spectrum lacks incident-frequency coordinates")
    if wavelength.size != count:
        wavelength = 1.0e7 / incident

    activity = result.get("spectrum_activity_density")
    if optical_activity:
        writer.writerow(
            gamma_header + [
                "incident_frequency_cm-1",
                "incident_wavelength_nm",
                "raman_shift_cm-1",
                "rroa_signal_density_cm3_mol_sr_per_cm-1",
            ]
        )
    else:
        writer.writerow(
            gamma_header + [
                "incident_frequency_cm-1",
                "incident_wavelength_nm",
                "raman_shift_cm-1",
                "intensity_density_cm3_mol_sr_per_cm-1",
                "activity_density_bohr6_per_cm-1",
            ]
        )
        if activity is not None:
            activity = np.asarray(activity)
            if activity.ndim == 1:
                activity = activity[None, :]
            if activity.shape != density.shape:
                raise ValueError("sampled activity and intensity density shapes do not match")
    for scan in range(count):
        for point, shift in enumerate(grid[scan]):
            row = [incident[scan], wavelength[scan], shift, density[scan, point]]
            if gamma is not None:
                row.insert(0, gamma[scan])
            if not optical_activity:
                row.append(
                    "" if activity is None else activity[scan, point]
                )
            writer.writerow(
                [value if isinstance(value, str) else format(float(value), ".17g") for value in row]
            )


def write_spectrum_csv(
    path,
    result,
    *,
    optical_activity=False,
    selected_partition=None,
    population_normalized=None,
    population_denominators=None,
):
    """Serialize the completed spectral representation in long form."""
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        representation = result.get("spectrum_representation")
        if representation in {"broadened_density", "sampled_spectral_density"}:
            _write_sampled_spectrum_csv(
                writer, result, optical_activity=optical_activity
            )
        elif "resonance_Raman_transitions" in result:
            _write_transition_csv(
                writer,
                result["resonance_Raman_transitions"],
                optical_activity=optical_activity,
                selected_partition=selected_partition,
                population_normalized=(
                    selected_partition is not None
                    if population_normalized is None
                    else bool(population_normalized)
                ),
                population_denominators=population_denominators,
            )
        else:
            _write_temperature_csv(writer, result)


def write_transition_report(
    transitions,
    output,
    *,
    selected_partition=None,
    optical_activity=False,
    population_normalized=False,
):
    """Render resolved transition records without recalculating responses."""
    transitions = np.asarray(transitions)
    output("## 7. Resolved transitions")
    output("Intrinsic intensities and the reported state weight are kept separate.")
    weight_label = (
        "normalized_population" if population_normalized
        else "initial_state_weight_not_ensemble_normalized"
    )
    gamma_header = " gamma_cm-1 |" if "gamma_cm" in transitions.dtype.names else ""
    gamma_rule = "---:|" if gamma_header else ""
    if optical_activity:
        output(f"|{gamma_header} incident_cm-1 | shift_cm-1 | transition | {weight_label} | reported_RROA_signal_cm3_mol_sr |")
        output(f"|{gamma_rule}---:|---:|:---|---:|---:|")
    else:
        output(f"|{gamma_header} incident_cm-1 | shift_cm-1 | transition | intrinsic_intensity | {weight_label} | reported_intensity | intrinsic_activity_bohr6 | reported_activity_bohr6 |")
        output(f"|{gamma_rule}---:|---:|:---|---:|---:|---:|---:|---:|")
    for record in transitions:
        intensity = float(record["intensity"])
        population = float(record["weight"])
        reported_intensity = intensity * population if population_normalized else intensity
        incident = float(record["incident_frequency"])
        shift = float(record["frequency"])
        gamma_prefix = f" {float(record['gamma_cm']):g} |" if gamma_header else ""
        if optical_activity:
            output(
                f"|{gamma_prefix} {incident:.8f} | {shift:.8f} | {format_transition_assignment(record)} | "
                f"{population:.12e} | {reported_intensity:.12e} |"
            )
        else:
            activity = IntensityGetter.raman_intensity_to_activity(
                intensity, shift, incident_frequency=incident
            )
            output(
                f"|{gamma_prefix} {incident:.8f} | {shift:.8f} | {format_transition_assignment(record)} | "
                f"{intensity:.12e} | {population:.12e} | "
                f"{reported_intensity:.12e} | {activity:.12e} | "
                f"{activity * population if population_normalized else activity:.12e} |"
            )
    if selected_partition is not None:
        output(f"Normalization denominator: selected-state partition = {selected_partition:.12e}")
    output("")


def _json_safe(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "c":
            return {"real": value.real.tolist(), "imag": value.imag.tolist()}
        return value.tolist()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    if isinstance(value, (Path, datetime)):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def write_npz(path, result, metadata=None):
    """Save available result arrays; nested metadata is stored as JSON text."""
    payload = {}
    for key, value in result.items():
        if key == "metadata":
            continue
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                if subvalue is not None:
                    payload[f"{key}__{subkey}"] = np.asarray(subvalue)
        elif value is not None:
            array = np.asarray(value)
            if array.dtype.kind != "O":
                payload[key] = array
    full_metadata = dict(metadata or {})
    if "metadata" in result:
        full_metadata.update(result["metadata"])
    payload["metadata_json"] = np.asarray(
        json.dumps(_json_safe(full_metadata), sort_keys=True)
    )
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **payload)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def append_calculation_context(
    rr,
    *,
    input_files,
    args,
    result,
    report_path,
    spectrum_path,
    data_path=None,
):
    """Write the final scientific report in a stable, reader-oriented order."""
    try:
        aries_version = version("aries")
    except PackageNotFoundError:
        aries_version = "development"

    temp_method = result.get("temperature_method")
    if temp_method:
        method = str(temp_method).lower()
        if method == "cauchy":
            backend = "independent-mode Cauchy extraction"
        elif method == "fourier":
            backend = f"{result['fourier_backend']} Fourier"
        else:
            raise ValueError(f"unsupported temperature result method: {method}")
    else:
        n_modes = len(rr.all_input_data[0]["omega_initial"])
        method = "Direct RR" if rr._uses_direct_backend(n_modes) else "Symbolic RR"
        backend = "direct Gaussian moments" if method == "Direct RR" else "canonical symbolic equations"
    if args.temperature_method == "enumeration":
        method = f"Enumeration ({method})"
    response_name = "RROA" if rr.do_optical_rotation else "RR"
    incident_cm = np.asarray(rr._active_incident_frequencies(), dtype=float).ravel() / cm_1_to_au
    reference_e00_cm = float(rr.all_input_data[0]["model E00"]) / cm_1_to_au
    gamma_text = ", ".join(f"{value:g}" for value in result.get("gamma_values_cm", [rr.gamma]))
    coordinate_sources = [item.get("source", "unknown") for item in rr.state_metadata]
    settings = result["spectrum_lineshape"]
    hwhm = result["spectrum_hwhm_cm"]
    representation = result["spectrum_representation"]
    if representation == "broadened_density":
        representation_label = f"{settings.capitalize()}-broadened intensity density"
    elif representation == "sampled_spectral_density":
        representation_label = "Fourier-sampled spectral density"
    elif representation == "sticks":
        representation_label = "Unbroadened stick spectrum"
    elif representation == "selected_bands":
        representation_label = "Unbroadened thermally averaged bands"
    elif representation == "empty":
        representation_label = "Empty spectrum (no spectral samples)"
    else:
        raise ValueError(f"unsupported spectrum representation: {representation}")

    lines = [
        f"# ARIES — {response_name} Calculation",
        "",
        "## 1. Calculation overview",
        "",
        "| Property | Value |",
        "|:--|:--|",
        "| Status | Completed |",
        f"| Input file(s) | {', '.join(map(str, input_files))} |",
        f"| Spectroscopy | {response_name} |",
        f"| Method | {method} |",
        f"| Numerical backend | {backend} |",
        f"| Vibronic treatment | {'Linear FCHT' if rr.HT else 'Franck–Condon'} |",
        f"| Electronic states | {len(rr.all_input_data)} |",
        f"| Vibrational modes | {len(rr.all_input_data[0]['omega_initial'])} |",
        f"| Coordinates | {', '.join(coordinate_sources)} |",
        f"| Temperature | {f'{rr.temperature_kelvin:g} K' if rr.temperature_kelvin is not None else 'Not enabled'} |",
        f"| ARIES version | {aries_version} |",
        f"| Calculation time (UTC) | {datetime.now(UTC).isoformat()} |",
        "",
        "## 2. Electronic and resonance parameters",
        "",
        "| Scan point | Model E₀₀ (cm⁻¹) | Incident (cm⁻¹) | Wavelength (nm) | Detuning (cm⁻¹) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for index, frequency in enumerate(incident_cm, start=1):
        lines.append(
            f"| {index} | {reference_e00_cm:.8f} | {frequency:.8f} | "
            f"{1.0e7 / frequency:.8f} | {frequency - reference_e00_cm:.8f} |"
        )
    for index, metadata in enumerate(rr.state_metadata, start=1):
        if metadata.get("assumptions"):
            lines.extend(["", f"**State {index} input assumptions**", ""])
            lines.extend(f"- {note}" for note in metadata["assumptions"])
    if not rr._incident_frequency_was_explicit:
        lines.extend([
            "",
            "*The incident frequency was not specified and was automatically set to the model 0–0 transition energy.*",
        ])
    lines.extend([
        "",
        f"Electronic damping Γ: **{gamma_text} cm⁻¹**. This controls the resonant electronic response and is distinct from the vibrational spectral linewidth below.",
        "",
    ])
    for state_index, state in enumerate(rr.all_input_data, start=1):
        dip = np.asarray(state["dip"]).ravel()
        dip_text = ", ".join(
            f"μ{axis} = {value.real:.6f}{value.imag:+.6f}i"
            if np.iscomplexobj(dip) and abs(value.imag) > 0.0
            else f"μ{axis} = {value.real:.6f}"
            for axis, value in zip(("ₓ", "ᵧ", "z"), dip[:3])
        )
        lines.extend([
            f"### Electronic state {state_index}",
            "",
            f"- Model E₀₀: {float(state['model E00']) / cm_1_to_au:.8f} cm⁻¹ (prepared state-specific 0–0 energy).",
            f"- Electric transition dipole: {dip_text} a.u.",
            f"- HT dipole derivatives available: {'yes' if 'ddip' in state else 'no'}; HT enabled: {'yes' if rr.HT else 'no'}.",
            f"- Magnetic dipole and quadrupole available: {'yes' if 'mdip' in state and 'quad' in state else 'no'}.",
            f"- RROA response: {'enabled' if rr.do_optical_rotation else 'disabled'}.",
            "",
        ])

    lines.extend(["## 3. Vibrational model", ""])
    for state_index, state in enumerate(rr.all_input_data, start=1):
        omega_i = np.asarray(state["omega_initial"], dtype=float) / cm_1_to_au
        omega_f = np.asarray(state["omega_target"], dtype=float) / cm_1_to_au
        J = np.asarray(state["J"])
        offdiag = J - np.diag(np.diag(J))
        lines.extend([
            f"### State {state_index} frequencies",
            "",
            "| Mode | Initial (cm⁻¹) | Target (cm⁻¹) |",
            "|---:|---:|---:|",
        ])
        for mode, (initial, final) in enumerate(zip(omega_i, omega_f), start=1):
            lines.append(f"| {mode} | {initial:.8f} | {final:.8f} |")
        hr = 0.5 * np.abs(np.asarray(state["omega_initial"])) * np.asarray(state["K"]) ** 2
        max_hr = float(np.max(hr)) if hr.size else 0.0
        max_hr_mode = int(np.argmax(hr)) + 1 if hr.size else 0
        diagnostics = rr.harmonic_diagnostics
        diagnostic = diagnostics[state_index - 1] if state_index <= len(diagnostics) else None
        lines.extend([
            "",
            "Duschinsky diagnostics (K is expressed in the model normal-coordinate convention):",
            "",
            "| Diagnostic | Value |",
            "|:--|--:|",
            f"| ‖K‖ | {np.linalg.norm(state['K']):.8g} |",
            f"| Off-diagonal ‖J‖F | {np.linalg.norm(offdiag):.8g} |",
            f"| Duschinsky orthogonality residual ‖JᵀJ−I‖F | {np.linalg.norm(J.T @ J - np.eye(J.shape[1])):.8g} |",
            f"| Maximum Huang–Rhys factor | {max_hr:.8g} (mode {max_hr_mode}) |",
            "",
        ])
        if diagnostic is not None:
            minimum = float(diagnostic.minimum_metric_eigenvalue)
            maximum = float(diagnostic.maximum_metric_eigenvalue)
            lines.extend([
                "Harmonic-model quality:",
                "",
                "| Diagnostic | Value |",
                "|:--|--:|",
                f"| Maximum Cartesian displacement | {_format_report_value(diagnostic.maximum_geometry_displacement, '.6g', ' bohr')} |",
                f"| Maximum Cartesian gradient | {_format_report_value(diagnostic.maximum_gradient, '.6g', ' Eh/bohr')} |",
                f"| Kinetic metric eigenvalue range | {minimum:.6g}–{maximum:.6g} |" if np.isfinite(minimum) else "| Kinetic metric eigenvalue range | n/a |",
                f"| Coordinate representation | {coordinate_sources[state_index - 1]} |",
                "",
            ])

    lines.extend(["## 4. Numerical settings", "", "| Parameter | Value |", "|:--|:--|"])
    lines.append(f"| Electronic damping Γ | {gamma_text} cm⁻¹ |")
    if result.get("gamma_points", 1) > 1:
        lines.extend([
            f"| Shared quadrature reference Γmin | {result['gamma_reference_cm']:g} cm⁻¹ |",
            "| Damping scan | Shared electronic-time grid and Gaussian evaluations; Γ-major / laser-minor spectral channels |",
        ])
    lines.append(
        f"| Vibrational broadening | {'disabled' if settings == 'none' else settings.capitalize()} |"
    )
    lines.append(
        f"| Vibrational HWHM | {'not applied' if settings == 'none' else f'{float(hwhm):g} cm⁻¹ (FWHM {2.0 * float(hwhm):g} cm⁻¹)'} |"
    )
    lines.append(
        f"| Spectrum spacing | {_spectrum_spacing_text(result)} |"
    )
    lines.append(f"| Spectrum range | {_format_range(result.get('spectrum_grid_cm'))} |")
    lines.append(
        f"| Integration | {rr.integration_type}; "
        f"{rr._resolved_integration_points} resolved points |"
    )
    lines.append(f"| Workers | {rr.workers} |")
    lines.append(f"| Requested transition | {rr.initial_state} → {rr.final_state} |")
    if temp_method:
        if method == "fourier":
            window_name = result["tau_window"]
            window_summary = (
                "none (not applied)"
                if window_name == "none"
                else f"{window_name} ({result['tau_window_width_cm']} cm⁻¹ HWHM)"
            )
            lines.extend([
                f"| Fourier grid | {result['tau_points']} points; Δτ={result['tau_dtau_fs']} fs |",
                f"| Fourier time span | {_format_report_value(result.get('fourier_time_span_fs'), '.6g', ' fs')} |",
                f"| Fourier resolution | {_format_report_value(result.get('fourier_resolution_cm'), '.6g', ' cm⁻¹')} |",
                f"| Spectral Nyquist range | ±{_format_report_value(result.get('fourier_nyquist_cm'), '.6g', ' cm⁻¹')} |",
                f"| Fourier η | {result['tau_eta_fs']} fs |",
                f"| Fourier time window | {window_summary} |",
                f"| Fourier backend / grid | {result['fourier_backend']} / {result['tau_grid_mode']} |",
            ])
            if "fourier_computed_samples" in result:
                lines.extend([
                    f"| Newly computed Raman delays | {result['fourier_computed_samples']} |",
                    f"| Reused Raman delays | {result['fourier_reused_samples']} |",
                    "| Checkpoint convention | Raw complex samples are assembled by physical delay; normalization, windowing and FFT are applied once. |",
                ])
        else:
            lines.extend([
                f"| Cauchy contour points | {result.get('coefficient_points', 'n/a')} |",
                f"| Cauchy contour radius | {result.get('coefficient_radius', 'automatic')} |",
                "| Model assumption | Independent-mode thermal bands |",
            ])
    lines.append("")

    if rr.temperature_kelvin is not None or temp_method:
        lines.extend(["## 5. Temperature and partition function", ""])
        temperature = rr.temperature_kelvin if rr.temperature_kelvin is not None else result.get("temperature_K")
        lines.append(f"- Temperature: {temperature:g} K." if temperature is not None else "- Temperature: not specified.")
        if rr.selected_state_partition_function is not None:
            lines.extend([
                f"- Maximum initial-state order: {rr.temperature_order if rr.temperature_order is not None else 'not specified' }.",
                f"- Population screening threshold: {rr.temperature_min_percentage if rr.temperature_min_percentage is not None else 'not specified'}% of the ground-state population.",
                f"- Retained occupation classes: {rr.retained_occupation_class_count}.",
                f"- Selected-state partition function: {rr.selected_state_partition_function:.16g}.",
                f"- Full harmonic partition function: {rr.full_harmonic_partition_function:.16g}.",
                f"- Retained equilibrium population: {rr.retained_population_fraction:.8%}.",
                "- Intensity normalization denominator: selected-state partition function.",
            ])
        elif rr.vibrational_progression_partition_function is not None:
            lines.extend([
                f"- Vibrational progression order: {rr.vibrational_progression}.",
                "- Explicit progression intensities are normalized mode-by-mode; this is not a complete coupled-mode ensemble trace.",
                f"- Full harmonic partition function: {rr.full_harmonic_partition_function:.16g}.",
            ])
        elif temp_method:
            lines.extend([
                f"- Thermal partition function used: {result.get('partition_function', 'n/a')}.",
                "- The temperature backend applies its thermal-trace normalization to the reported result.",
            ])
        else:
            lines.append("- No ensemble partition normalization was applied to this selected transition.")
        lines.append("")

    lines.extend(["## 6. Spectral results", "", "| Property | Value |", "|:--|:--|"])
    if "resonance_Raman_transitions" in result:
        lines.append(f"| Resolved transitions | {len(result['resonance_Raman_transitions'])} |")
    elif temp_method == "cauchy":
        lines.append(f"| Selected thermal bands | {np.asarray(result.get('intensity', [])).shape[-1]} |")
    shifts = result.get("spectrum_grid_cm")
    if shifts is None:
        if "resonance_Raman_transitions" in result:
            shifts = np.asarray(result["resonance_Raman_transitions"]["frequency"])
        else:
            shifts = result.get("shift_frequencies_cm", result.get("frequencies", []))
    shift_array = np.asarray(shifts, dtype=float)
    if shift_array.size:
        lines.append(f"| Raman-shift interval | {np.min(shift_array):.6g} to {np.max(shift_array):.6g} cm⁻¹ |")
    lines.append(f"| Representation | {representation_label} |")
    if representation == "broadened_density":
        lines.extend([
            f"| Vibrational HWHM | {float(hwhm):g} cm⁻¹ |",
            f"| Output spacing | {_spectrum_spacing_text(result)} |",
        ])
        if rr.do_optical_rotation:
            lines.extend([
                "| Signal units | Signed RROA signal per cm⁻¹ |",
                "| RROA convention | The signed integrated RROA signal is broadened directly; no ordinary Raman intensity conversion is applied. |",
            ])
        else:
            lines.extend([
                "| Intensity units | cm³ mol⁻¹ sr⁻¹ per cm⁻¹ |",
                "| Scattered-frequency factor | Included in each integrated transition/band intensity at its actual Raman shift before convolution; activity is broadened independently. |",
            ])
        if settings == "lorentzian":
            lines.append("| Finite-window tails | Lorentzian tails outside the selected output range are truncated and are not renormalized. |")
    elif representation == "sticks":
        lines.append("| Intensity units | cm³ mol⁻¹ sr⁻¹ (integrated stick strength) |")
    elif representation == "selected_bands":
        lines.append("| Intensity units | cm³ mol⁻¹ sr⁻¹ (integrated band strength) |")
    elif representation == "empty":
        lines.append("| Intensity units | Not applicable (no spectral samples) |")
    elif method == "fourier":
        lines.extend([
            f"| Fourier frequency samples | {shift_array.shape[-1] if shift_array.ndim else 0} |",
            f"| Native Fourier resolution | {_format_report_value(result.get('fourier_resolution_cm'), '.6g', ' cm⁻¹')} |",
            (
                "| Signal units | Signed RROA signal per cm⁻¹ |"
                if rr.do_optical_rotation
                else "| Intensity units | cm³ mol⁻¹ sr⁻¹ per cm⁻¹ |"
            ),
            "| Broadening convention | The time-domain window is applied before the native FFT. The existing Fourier finalizer then applies the scattered-frequency factor on that grid; direct/Cauchy line intensities include it at their band centers before convolution. The methods approach one another for narrow lines but need not match exactly at finite linewidth. |",
        ])
    else:
        lines.append("| Intensity units | cm³ mol⁻¹ sr⁻¹ |")
    lines.extend([f"| CSV spectrum | `{spectrum_path}` |", ""])

    if args.report_transitions or args.report_tensors:
        if "resonance_Raman_transitions" in result:
            lines.extend(["", "Intrinsic transition strengths are unchanged by spectrum broadening; reported weights are shown separately.", ""])
            write_transition_report(
                result["resonance_Raman_transitions"],
                lines.append,
                selected_partition=rr.selected_state_partition_function,
                optical_activity=bool(rr.do_optical_rotation),
                population_normalized=(
                    rr.selected_state_partition_function is not None
                    or rr.vibrational_progression_partition_function is not None
                ),
            )
        elif temp_method == "cauchy":
            intensity = np.atleast_2d(result["intensity"])
            gamma = _gamma_coordinates(result, intensity.shape[0])
            gamma_header = " Γ (cm⁻¹) |" if gamma is not None else ""
            gamma_rule = "---:|" if gamma is not None else ""
            lines.extend([
                "## 7. Thermally averaged selected bands", "",
                "These are integrated thermal bands, not individually resolved initial-state transitions.", "",
                f"|{gamma_header} Incident (cm⁻¹) | Mode | Raman shift (cm⁻¹) | Quantum change | Integrated intensity |",
                f"|{gamma_rule}---:|---:|---:|---:|---:|",
            ])
            frequencies = np.asarray(result["frequencies"])
            incident = np.asarray(result["incident_frequency"])
            for scan, strengths in enumerate(intensity):
                prefix = f" {gamma[scan]:g} |" if gamma is not None else ""
                for mode, (frequency, value) in enumerate(zip(frequencies, strengths), start=1):
                    lines.append(f"|{prefix} {incident[scan]:.8g} | {mode} | {frequency:.8g} | {result.get('transition_delta', 1)} | {value:.12e} |")
        else:
            lines.extend(["## 7. Transition assignments", "", "The Fourier method returns a complete sampled spectral density and does not resolve individual vibrational transitions.", ""])

    if args.report_tensors:
        lines.extend(["## 8. Response tensors", ""])
        tensor_lines = rr._tensor_report_lines
        if "resonance_Raman_transitions" in result and tensor_lines:
            lines.extend(tensor_lines)
        else:
            lines.append("Individual transition response tensors are not available from this calculation method.")
        lines.append("")

    warnings_list = [message for _, message in rr._warnings.values()]
    warnings_list.extend(result.get("spectrum_warnings", []))
    warnings_list = list(dict.fromkeys(warnings_list))
    if warnings_list:
        lines.extend(["## 9. Warnings", ""])
        for warning in warnings_list:
            lines.append(f"- {warning}")
        lines.append("")

    lines.extend(["## 10. Output files", "", "| File | Contents |", "|:--|:--|"])
    lines.append(f"| `{report_path}` | Scientific calculation report |")
    lines.append(f"| `{spectrum_path}` | {'Sampled spectral density' if representation in {'broadened_density', 'sampled_spectral_density'} else 'Stick or integrated-band spectrum'} |")
    if data_path is not None:
        lines.append(f"| `{data_path}` | Optional numerical archive |")

    report_text = "\n".join(lines).rstrip() + "\n"
    report_file = rr.out_file
    if report_file.closed:
        Path(report_path).write_text(report_text, encoding="utf-8")
    else:
        report_file.seek(0)
        report_file.truncate()
        report_file.write(report_text)
        report_file.flush()
    rr._report_written = True


def _format_report_value(value, spec, suffix=""):
    if value is None or not np.isfinite(float(value)):
        return "n/a"
    return format(float(value), spec) + suffix


def write_partial_report(rr, result, report_path, data_path):
    """A checkpoint is not a completed spectrum; never report padded samples as results."""
    from .temperature.fourier.checkpoint import PREFIX, manifest
    meta = manifest(result)
    part = meta["part"]
    target = meta["target"]
    rows = [
        "# ARIES — Fourier Checkpoint", "", "## Partial calculation", "",
        "This archive contains unnormalized complex correlation samples, not a finalized spectrum.", "",
        "| Parameter | Value |", "|:--|:--|",
        f"| Part | {part[0]}/{part[1]} |",
        f"| Backend | {meta['physics']['backend']} |",
        f"| Temperature | {meta['physics']['temperature_K']:g} K |",
        f"| Target FFT | {target['points']} points; {target['step_fs']:g} fs |",
        f"| Grid mode | {target['mode']} |",
        f"| Newly computed delays in this archive | {result[PREFIX + 'tau_au'].size} |",
        f"| Reusable delays in the reference archive | {meta['reused_samples']} |",
        f"| Calculation identity | `{meta['identity']}` |", "",
        "Merge every part (and the original reference archive for a refinement) before the FFT.",
        "No interpolation, zero-filled missing samples, or additional thermal normalization is used.", "",
        "## Output files", "", f"- Raw numerical checkpoint: `{data_path}`",
        f"- Checkpoint report: `{report_path}`", "",
    ]
    if rr._warnings:
        rows += ["## Warnings", ""] + [f"- {message}" for _, message in rr._warnings.values()]
    rr.out_file.seek(0)
    rr.out_file.truncate()
    rr.out_file.write("\n".join(rows) + "\n")
    rr.out_file.flush()
    rr._report_written = True


def _spectrum_spacing_text(result):
    spacing = result["spectrum_step_cm_actual"]
    if spacing is not None:
        spacing = float(spacing)
        if not np.isfinite(spacing) or spacing <= 0.0:
            raise ValueError("sampled spectrum spacing must be finite and positive")
        return f"{spacing:.6g} cm⁻¹"
    labels = {
        "sticks": "Not applicable (stick spectrum)",
        "selected_bands": "Not applicable (selected bands)",
        "empty": "Not applicable (no spectral samples)",
    }
    try:
        return labels[result["spectrum_representation"]]
    except KeyError as exc:
        raise ValueError(
            "sampled spectrum spacing is required for this representation"
        ) from exc


def _format_range(grid):
    if grid is None:
        return "n/a"
    values = np.asarray(grid, dtype=float)
    if values.size == 0:
        return "n/a"
    return f"{float(np.min(values)):.6g} to {float(np.max(values)):.6g} cm⁻¹"


__all__ = [
    "append_calculation_context",
    "resolve_output_paths",
    "write_npz",
    "write_spectrum_csv",
    "write_transition_report",
]
