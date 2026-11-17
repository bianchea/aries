"""Cauchy and Fourier thermal kernels; explicit state enumeration uses RR transitions."""

from dataclasses import dataclass
import json
import numpy as np

from ..constants import au_to_s, cm_1_to_au
from .incident_scan import build_branch_phases
from .cauchy import evaluate_active_bands
from .independent_mode import IndependentModeKernel
from ..intensities import IntensityGetter
from ..rroa_correlation import RROA_CHANNELS, roa_activity_from_channels
from ..spectral_broadening import DEFAULT_HWHM_CM, DEFAULT_LINESHAPE
from ..transition_states import normalize_transition_states
from .contracts import validate_prepared_states
from .preparation import effective_independent_mode_input_data, prepare_temperature_trace_data
from .fourier.checkpoint import (
    HEADER, assemble_samples, make_checkpoint, manifest, read_checkpoint, with_samples,
)
from .fourier import (
    TauCorrelationBundle,
    build_tau_grid_plan,
    dense_correlation,
    factorized_correlation,
    finalize_tau_fft,
)


def _incident_wavelength_nm(incident_frequency_cm):
    return 1.0e7 / incident_frequency_cm


@dataclass(frozen=True)
class TemperatureOptions:
    """User-facing controls for one finite-temperature evaluation."""

    method: str
    cauchy_points: int = 32
    cauchy_radius: float | None = None
    fourier_points: int = 512
    fourier_step_fs: float = 2.0
    eta_fraction: float | None = 0.05
    eta_fs: float | None = None
    backend: str = "auto"
    grid: str = "positive"
    workers: int = 1
    pair_weight_cutoff: float = 0.0
    use_effective_independent_mode_frequencies: bool = False
    allow_independent_mode_approximation: bool = False
    offdiagonal_coupling_warning_threshold: float = 0.1
    spectrum_lineshape: str = DEFAULT_LINESHAPE
    spectrum_hwhm_cm: float = DEFAULT_HWHM_CM
    part: tuple[int, int] | None = None
    refine_from: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "method", str(self.method).lower())
        if self.spectrum_lineshape not in {"lorentzian", "gaussian", "none"}:
            raise ValueError("spectrum_lineshape must be lorentzian, gaussian, or none")
        hwhm = float(self.spectrum_hwhm_cm)
        if not np.isfinite(hwhm) or hwhm <= 0.0:
            raise ValueError("spectrum_hwhm_cm must be finite and positive")
        object.__setattr__(self, "spectrum_hwhm_cm", hwhm)
        if not np.isfinite(self.fourier_step_fs) or self.fourier_step_fs <= 0:
            raise ValueError("fourier_step_fs must be finite and positive")
        if self.part is not None:
            if (len(self.part) != 2 or any(isinstance(x, bool) or int(x) != x for x in self.part)
                    or not 1 <= self.part[0] <= self.part[1]):
                raise ValueError("part must specify I/N with 1 <= I <= N")
            object.__setattr__(self, "part", tuple(map(int, self.part)))
        if self.method != "fourier" and (self.part is not None or self.refine_from is not None):
            raise ValueError("partial execution and refinement currently support Fourier only")


def cauchy_transition_delta(rr):
    """Return the positive one-mode quantum change selected for Cauchy output."""

    initial_state, final_state = normalize_transition_states(
        rr.initial_state, rr.final_state
    )
    active_pairs = [
        (initial, final)
        for initial, final in zip(initial_state, final_state)
        if initial != final
    ]
    if len(active_pairs) != 1:
        raise NotImplementedError(
            "The independent-mode Cauchy path currently supports one active mode "
            "(a fundamental or pure overtone), not elastic or combination transitions"
        )
    transition_delta = active_pairs[0][1] - active_pairs[0][0]
    if transition_delta < 1:
        raise NotImplementedError(
            "The independent-mode Cauchy path currently supports positive Stokes "
            "fundamentals and pure overtones only"
        )
    return int(transition_delta)


def _raman_activity_to_intensity_factor(rr, frequency_cm, incident_frequency_au=None):
    if incident_frequency_au is None:
        incident_frequency_au = rr._incident_frequency_au
    return IntensityGetter.raman_activity_to_intensity(
        1.0,
        frequency_cm,
        incident_frequency=incident_frequency_au / cm_1_to_au,
    )


def _add_temperature_intensities(
    rr, result, frequencies, incident_frequencies=None, *, spectral_density=False
):
    frequencies = np.asarray(frequencies, dtype=float)
    activity = np.asarray(result["activity"])
    raw_activity = np.asarray(result["raw_activity"])
    if activity.ndim == 0 or activity.shape != raw_activity.shape:
        raise ValueError("temperature activity arrays must have matching spectral axes")
    if activity.shape[-1] != frequencies.size:
        raise ValueError("temperature activity axis must match the Raman-shift grid")
    result["frequencies"] = frequencies
    if incident_frequencies is None:
        factors = np.asarray(
            [_raman_activity_to_intensity_factor(rr, freq) for freq in frequencies],
            dtype=float,
        )
        conversion = factors.reshape((1,) * (activity.ndim - 1) + (frequencies.size,))
    else:
        incident_frequencies = np.asarray(incident_frequencies, dtype=float).reshape(-1)
        if activity.ndim == 1:
            if incident_frequencies.size != 1:
                raise ValueError(
                    "a multi-frequency temperature scan requires a leading "
                    "incident-frequency activity axis"
                )
            conversion = np.asarray(
                [
                    _raman_activity_to_intensity_factor(
                        rr, freq, incident_frequencies[0]
                    )
                    for freq in frequencies
                ],
                dtype=float,
            )
        else:
            if activity.shape[0] != incident_frequencies.size:
                raise ValueError(
                    "temperature activity incident-frequency axis does not match "
                    "the requested scan"
            )
            factors = np.asarray(
                [
                    [
                        _raman_activity_to_intensity_factor(
                            rr, freq, incident_frequency
                        )
                        for freq in frequencies
                    ]
                    for incident_frequency in incident_frequencies
                ],
                dtype=float,
            )
            conversion = factors.reshape(
                (incident_frequencies.size,)
                + (1,) * (activity.ndim - 2)
                + (frequencies.size,)
            )
    result["intensity"] = activity * conversion
    result["raw_intensity"] = raw_activity * conversion
    if rr.do_optical_rotation:
        result["activity_kind"] = "RROA"
        result["intensity_units"] = "cm^3 mol^-1 sr^-1"
        if spectral_density:
            result["intensity_units"] += " per cm^-1"
    return result


def _apply_rroa_temperature_channels(rr, result, frequencies, incident_frequencies=None):
    frequencies = np.asarray(frequencies, dtype=float)
    if incident_frequencies is None:
        incident_cm = rr._incident_frequency_au / cm_1_to_au
    else:
        incident_cm = np.asarray(incident_frequencies, dtype=float) / cm_1_to_au
        incident_cm = incident_cm[:, np.newaxis]
    if "rroa_channels" in result:
        raw_channels = result["rroa_channels"]
        partition = result["partition_function"]
        channels = {
            key: np.asarray(raw_channels[key]) / partition for key in RROA_CHANNELS
        }
    else:
        raw_channels = {
            key: np.asarray(result[f"raw_activity_{key}_density_complex"])
            for key in RROA_CHANNELS
        }
        channels = {
            key: np.asarray(result[f"activity_{key}_density_complex"])
            for key in RROA_CHANNELS
        }
    result["raw_activity"] = roa_activity_from_channels(
        raw_channels, frequencies, incident_cm, "SCP(180)"
    )
    result["activity"] = roa_activity_from_channels(
        channels, frequencies, incident_cm, "SCP(180)"
    )
    result["optical_activity"] = True
    result["activity_kind"] = "RROA"
    return result


def _run_cauchy_scan(
    rr, traced_data, kernel, incident_frequencies, frequencies, evaluate_kwargs,
    electronic_damping_shifts=None,
):
    reference_incident = float(incident_frequencies[0])
    if len(incident_frequencies) > 1:
        for incident_frequency in incident_frequencies:
            incident_frequency_cm = incident_frequency / cm_1_to_au
            rr.print(
                "## Incident frequency scan point: "
                f"{incident_frequency_cm:.8f} cm⁻¹ "
                f"({_incident_wavelength_nm(incident_frequency_cm):.8f} nm)"
            )

    rr._set_active_incident_frequency(reference_incident)
    incident_shifts = incident_frequencies - reference_incident
    phase_corrections = (
        None
        if len(incident_frequencies) == 1 and electronic_damping_shifts is None
        else build_branch_phases(
            incident_shifts, traced_data["times"], electronic_damping_shifts
        )
    )
    result = evaluate_active_bands(
        kernel,
        traced_data,
        setup="SCP(180)",
        normalize=True,
        incident_branch_phases=phase_corrections,
        **evaluate_kwargs,
    )
    scan_frequencies = incident_frequencies if len(incident_frequencies) > 1 else None
    if rr.do_optical_rotation:
        _apply_rroa_temperature_channels(
            rr,
            result,
            frequencies,
            scan_frequencies,
        )
    _add_temperature_intensities(rr, result, frequencies, scan_frequencies)

    incident_frequency_cm = incident_frequencies / cm_1_to_au
    result["incident_frequency"] = incident_frequency_cm
    result["incident_wavelength"] = _incident_wavelength_nm(incident_frequency_cm)
    if len(incident_frequencies) > 1:
        result.update(
            {
                "incident_frequency_reference": float(incident_frequency_cm[0]),
                "incident_frequency_shifts_au": incident_shifts,
                "incident_frequency_points": int(len(incident_frequencies)),
                "incident_frequency_scan_optimized": True,
            }
        )
    rr._set_active_incident_frequency(float(incident_frequencies[-1]))
    return result


def _electronic_scan_channels(rr, incident_frequencies):
    """Flatten the Γ/laser product without adding Gaussian work per channel."""
    channels = np.tile(incident_frequencies, rr.gamma_values.size)
    damping = (
        None if rr.gamma_values.size == 1
        else np.repeat(
            (rr.gamma_values - rr.gamma) * cm_1_to_au, len(incident_frequencies)
        )
    )
    return channels, damping


def _finish_damping_scan(rr, result, incident_frequencies):
    metadata = rr.damping_scan_metadata(incident_frequencies)
    metadata["incident_frequency_points"] = len(incident_frequencies)
    metadata["incident_frequency_scan_optimized"] = len(incident_frequencies) > 1
    result.update(metadata)
    result.setdefault("metadata", {}).update(metadata)
    return result


def run_cauchy(rr, options, incident_frequencies):
    """Evaluate resolved finite-temperature bands by Cauchy extraction."""

    if len(rr.all_input_data) != 1:
        raise NotImplementedError(
            "Cauchy evaluation supports one resonant electronic state; "
            "use temperature_method='fourier' for multistate input"
        )
    transition_delta = cauchy_transition_delta(rr)
    frequencies = rr.all_input_data[0]["omega_initial"] / cm_1_to_au * transition_delta
    traced_data = prepare_temperature_trace_data(
        rr,
        rr.all_input_data[0],
        use_effective_independent_mode_frequencies=(
            options.use_effective_independent_mode_frequencies
        ),
        allow_independent_mode_approximation=options.allow_independent_mode_approximation,
        offdiagonal_coupling_warning_threshold=(
            options.offdiagonal_coupling_warning_threshold
        ),
    )
    kernel = IndependentModeKernel(
        len(traced_data["prefactor"]),
    )
    channels, electronic_damping_shifts = _electronic_scan_channels(rr, incident_frequencies)
    result = _run_cauchy_scan(
        rr,
        traced_data,
        kernel,
        channels,
        frequencies,
        {
            "include_ht": bool(rr.HT),
            "optical_activity": rr.do_optical_rotation,
            "transition_delta": transition_delta,
            "coefficient_points": int(options.cauchy_points),
            "coefficient_radius": options.cauchy_radius,
            "cpu_workers": options.workers,
        },
        electronic_damping_shifts=electronic_damping_shifts,
    )
    result["temperature_method"] = "cauchy"
    return _finish_damping_scan(rr, result, incident_frequencies)


def _finish_fourier_result(rr, result, incident_frequencies, points, step_fs, model, grid):
    result["tau_dtau_fs"] = step_fs
    result["tau_eta_fs"] = result["tau_eta"] * au_to_s / 1.0e-15
    result["tau_eta_fraction"] = (
        None if rr.temperature_kelvin == 0 else result["tau_eta"] * rr.temperature
    )
    result["tau_points"] = points
    result["electronic_time_points"] = int(rr._resolved_integration_points)
    if rr.do_optical_rotation:
        _apply_rroa_temperature_channels(
            rr,
            result,
            result["shift_frequencies_cm"],
            incident_frequencies if len(incident_frequencies) > 1 else None,
        )
    _add_temperature_intensities(
        rr,
        result,
        result["shift_frequencies_cm"],
        incident_frequencies,
        spectral_density=True,
    )
    incident_cm = incident_frequencies / cm_1_to_au
    result["incident_frequency"] = incident_cm
    result["incident_wavelength"] = _incident_wavelength_nm(incident_cm)
    if len(incident_frequencies) > 1:
        shifts = incident_frequencies - float(incident_frequencies[0])
        result.update(
            {
                "incident_frequency_reference": float(incident_cm[0]),
                "incident_frequency_shifts_au": shifts,
                "incident_frequency_points": len(incident_frequencies),
                "incident_frequency_scan_optimized": True,
            }
        )
        result["metadata"]["incident_frequency_shifts_au"] = shifts
        rr._set_active_incident_frequency(float(incident_frequencies[-1]))
    result["intensity_units"] = "cm^3 mol^-1 sr^-1 per cm^-1"
    reference = rr.all_input_data[0]
    model_e00_cm = float(reference["model E00"]) / cm_1_to_au
    incident_frequency_cm = np.asarray(incident_frequencies, dtype=float) / cm_1_to_au
    metadata = {
        "model_e00_cm": model_e00_cm,
        "incident_frequency_cm": incident_frequency_cm,
        "incident_detuning_cm": incident_frequency_cm - model_e00_cm,
        "temperature_K": rr.temperature_kelvin,
        "gamma_cm": float(rr.gamma),
        "n_iter": int(rr.n_iter),
        "fourier_points": int(points),
        "fourier_step_fs": float(step_fs),
        "fourier_eta_fs": result["tau_eta_fs"],
        "fourier_backend": str(model),
        "fourier_grid": str(grid),
        "optical_activity": bool(rr.do_optical_rotation),
        "ht_enabled": bool(rr.HT),
        "source_input": rr.source_input,
    }
    result.update(metadata)
    result["metadata"].update(metadata)
    result["temperature_method"] = "fourier"
    result["fourier_backend"] = model
    return result


def resolve_fourier_backend(states, backend):
    """Resolve the requested thermal Fourier kernel from the prepared model."""
    model = str(backend).lower()
    if model not in {"auto", "factorized", "dense"}:
        raise ValueError("fourier backend must be 'auto', 'factorized', or 'dense'")
    if model == "auto":
        state = states[0]
        independent = len(states) == 1 and np.allclose(
            state["J"], np.diag(np.diag(state["J"])), rtol=1.0e-10, atol=1.0e-12
        )
        model = "factorized" if independent else "dense"
    if model == "factorized" and len(states) != 1:
        raise ValueError("the factorized Fourier backend supports one input state")

    return model


def run_fourier(rr, options, incident_frequencies):
    """Evaluate the complete finite-temperature spectrum by FFT."""

    reference = rr.all_input_data[0]
    for state in rr.all_input_data[1:]:
        if state["omega_initial"].shape != reference["omega_initial"].shape or not np.allclose(
            state["omega_initial"], reference["omega_initial"], rtol=1e-12, atol=1e-14
        ):
            raise ValueError(
                "multistate Fourier evaluation requires all input states to share omega_initial"
            )

    model = resolve_fourier_backend(rr.all_input_data, options.backend)

    points = int(options.fourier_points)
    if points < 3:
        raise ValueError("Fourier requires at least three tau points")
    step_fs = float(options.fourier_step_fs)
    beta = float("inf") if rr.temperature == 0 else 1.0 / float(rr.temperature)
    eta_au = (
        None
        if options.eta_fs is None
        else float(options.eta_fs) * 1.0e-15 / au_to_s
    )
    if eta_au is None:
        if options.eta_fraction is None:
            raise ValueError("Fourier requires eta_fraction or eta_fs")
        if not 0.0 <= float(options.eta_fraction) < 1.0:
            raise ValueError("eta_fraction must satisfy 0 <= eta_fraction < 1")
        eta = 0.0 if not np.isfinite(beta) else float(options.eta_fraction) * beta
    else:
        eta = eta_au
    if not np.isfinite(eta) or eta < 0.0:
        raise ValueError("Fourier eta must be finite and non-negative")
    if model == "dense" and eta == 0.0:
        raise ValueError(
            "dense Fourier requires positive eta regularization; "
            "select --temperature-fourier-eta-fs explicitly at zero temperature"
        )
    grid = "full" if rr.do_optical_rotation else str(options.grid).lower()
    plan = build_tau_grid_plan(points, step_fs, grid)
    requested_incidents = incident_frequencies
    incident_frequencies, electronic_damping_shifts = _electronic_scan_channels(rr, requested_incidents)
    incident_shifts = incident_frequencies - float(incident_frequencies[0])

    sources = list(rr.all_input_data)
    if model == "factorized" and options.use_effective_independent_mode_frequencies:
        sources[0] = effective_independent_mode_input_data(
            rr, sources[0], options.offdiagonal_coupling_warning_threshold
        )
    quadratures = [rr.electronic_time_grid(source, rr._make_integrator()) for source in sources]
    rr._resolved_integration_points = max(len(times) for times, _ in quadratures)
    checkpoint = make_checkpoint(rr, options, model, eta, quadratures, plan, sources)
    caches = [checkpoint]
    generation = 0
    if options.refine_from is not None:
        previous = read_checkpoint(options.refine_from)
        caches.append(previous)
        generation = manifest(previous)["generation"] + 1
    correlation, present = assemble_samples(caches, plan)
    missing = np.flatnonzero(~present)
    selected = missing
    if options.part is not None:
        index, count = options.part
        selected = missing[index - 1::count]
    evaluated = plan.evaluated_grid[selected]
    print(
        f"Fourier samples: target={present.size}, reused={np.count_nonzero(present)}, "
        f"new_this_job={selected.size}, part={options.part or 'all'}, backend={model}",
        flush=True,
    )
    if selected.size:
        common = dict(
            tau_grid=evaluated, eta=eta, include_ht=bool(rr.HT),
            optical_activity=rr.do_optical_rotation, incident_frequency_shifts=incident_shifts,
            electronic_damping_shifts=electronic_damping_shifts, cpu_workers=options.workers,
        )
        if model == "factorized":
            data = prepare_temperature_trace_data(
                rr, sources[0], time_grid=quadratures[0],
                allow_independent_mode_approximation=options.allow_independent_mode_approximation,
                offdiagonal_coupling_warning_threshold=options.offdiagonal_coupling_warning_threshold,
            )
            calculated = factorized_correlation(data, **common)
        else:
            states = []
            for source, (times, weights) in zip(sources, quadratures):
                if rr.HT and "ddip" not in source:
                    raise ValueError("dense Fourier FCHT requires dipole derivative data")
                state = dict(source, times=times, weights=weights)
                if "ddip" not in state:
                    state["ddip"] = np.zeros((state["dip"].shape[0], state["omega_initial"].size), dtype=complex)
                states.append(state)
            data = {"omega_initial": reference["omega_initial"], "states": states}
            calculated = dense_correlation(
                data, beta=beta, pair_weight_cutoff=options.pair_weight_cutoff, **common
            )
    else:
        calculated = TauCorrelationBundle(
            correlation.raw_correlation[..., :0], correlation.partition_function,
            {name: value[..., :0] for name, value in correlation.components.items()},
        )
    meta = manifest(checkpoint)
    meta["report"]["warnings"] = rr._warnings
    checkpoint[HEADER] = np.asarray(json.dumps(meta, sort_keys=True))
    shard = with_samples(
        checkpoint, evaluated, calculated, partial=options.part is not None,
        generation=generation, part=options.part, computed_samples=int(selected.size),
        reused_samples=int(np.count_nonzero(present)), refine_source=options.refine_from,
    )
    if options.part is not None:
        return {"temperature_method": "fourier", "fourier_partial": True, **shard}
    correlation, covered = assemble_samples(caches + [shard], plan)
    if not np.all(covered):
        raise ValueError("Fourier refinement did not cover every requested Raman delay")
    checkpoint = with_samples(
        shard, plan.evaluated_grid, correlation, partial=False,
    )
    return finalize_checkpoint(rr, options, checkpoint, correlation, plan)


def finalize_checkpoint(rr, options, checkpoint, correlation, plan):
    """Finalize an assembled correlation; no Gaussian preparation or evaluation."""
    meta = manifest(checkpoint)
    meta["options"].update(
        spectrum_lineshape=options.spectrum_lineshape,
        spectrum_hwhm_cm=options.spectrum_hwhm_cm,
        workers=options.workers,
    )
    checkpoint = dict(checkpoint, **{HEADER: np.asarray(json.dumps(meta, sort_keys=True))})
    target = meta["target"]
    requested_incidents = np.asarray(meta["physics"]["incident_frequencies_au"])
    incident_frequencies, _ = _electronic_scan_channels(rr, requested_incidents)
    eta = meta["physics"]["eta_au"]
    model = meta["physics"]["backend"]
    result = finalize_tau_fft(
        correlation,
        plan,
        eta=eta,
        normalize=True,
        window_kind=options.spectrum_lineshape,
        window_width_cm=options.spectrum_hwhm_cm,
        model=model,
        include_ht=bool(rr.HT),
    )
    result = _finish_fourier_result(
        rr, result, incident_frequencies, target["points"], target["step_fs"], model, target["mode"]
    )
    result = _finish_damping_scan(rr, result, requested_incidents)
    result.update(checkpoint)
    result["fourier_computed_samples"] = meta["computed_samples"]
    result["fourier_reused_samples"] = meta["reused_samples"]
    result["metadata"].update(
        fourier_computed_samples=meta["computed_samples"], fourier_reused_samples=meta["reused_samples"]
    )
    return result


def run_temperature(rr, options):
    """Validate and run one of the two supported temperature methods."""

    if not isinstance(options, TemperatureOptions):
        raise TypeError("options must be a TemperatureOptions")
    if options.method not in {"cauchy", "fourier"}:
        raise ValueError("temperature_method must be 'cauchy' or 'fourier'")
    validate_prepared_states(rr.all_input_data)
    if rr.temperature is None:
        raise ValueError(
            "%s evaluation requires a temperature" % options.method.capitalize()
        )
    incident_frequencies = rr._active_incident_frequencies()
    rr._set_active_incident_frequency(float(incident_frequencies[0]))
    if options.method == "cauchy":
        return run_cauchy(rr, options, incident_frequencies)
    return run_fourier(rr, options, incident_frequencies)


__all__ = [
    "TemperatureOptions",
    "run_cauchy",
    "run_fourier",
    "run_temperature",
]
