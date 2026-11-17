import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from ._argparse import parse_args
from .constants import cm_1_to_au
from .input_preparation import prepare_input_file
from .tensor_eval_settings import TensorEvalSettings
from .scientific_output import (
    append_calculation_context,
    resolve_output_paths,
    write_npz,
    write_spectrum_csv,
    write_partial_report,
)
from .spectral_broadening import apply_spectrum_settings, resolve_spectrum_settings


def build_tensor_eval_settings_from_args(args):
    return TensorEvalSettings(
        einsum_engine=args.einsum_engine or "auto",
        evaluation_strategy=args.evaluation_strategy or "einsum",
        cache_einsum_path=(
            True if args.cache_einsum_path is None else args.cache_einsum_path
        ),
    )


def _incident_frequency_from_args(args):
    if args.incident_wavelength is not None:
        if args.incident_frequency is not None:
            raise ValueError(
                "Use either --incident-frequency or --incident-wavelength, not both."
            )
        wavelengths = np.asarray(args.incident_wavelength, dtype=float)
        if np.any(wavelengths <= 0.0):
            raise ValueError("incident wavelengths must be positive")
        return (1.0e7 / wavelengths).tolist()
    return args.incident_frequency


def _incident_detuning_from_args(args):
    if args.incident_frequency is not None:
        if (
            args.incident_detuning is not None
            or args.incident_detuning_range is not None
        ):
            raise ValueError(
                "Use either --incident-frequency or --incident-detuning, not both."
            )
        return None
    if args.incident_wavelength is not None:
        if (
            args.incident_detuning is not None
            or args.incident_detuning_range is not None
        ):
            raise ValueError(
                "Use either --incident-wavelength or --incident-detuning, not both."
            )
        return None
    if args.incident_detuning_range is not None:
        if args.incident_detuning is not None:
            raise ValueError(
                "Use either --incident-detuning or --incident-detuning-range, not both."
            )
        start, stop, step = (float(value) for value in args.incident_detuning_range)
        if step == 0.0:
            raise ValueError("--incident-detuning-range step must be nonzero")
        return tuple(np.arange(start, stop, step, dtype=float).tolist())
    if args.incident_detuning is not None:
        return [float(value) for value in args.incident_detuning]
    return None


def _parse_output_path(input_file, explicit_output):
    if explicit_output is not None:
        return explicit_output
    base, _ = os.path.splitext(input_file)
    return f"{base}.npz"


def _save_npz(output_path, data):
    np.savez(output_path, **{key: np.asarray(value) for key, value in data.items()})


def _parse_log_inputs(args):
    from .gaussian_log_parser import parse_gaussian_log

    for file in args.files:
        if args.log_intermediate:
            initial_data = parse_gaussian_log(file)
            intermediate_data = parse_gaussian_log(args.log_intermediate)
            data = {**initial_data}
            data.pop("gradient", None)
            if "gradient" in initial_data:
                data["gradient_initial"] = initial_data["gradient"]
            if "gradient" in intermediate_data:
                data["gradient_target"] = intermediate_data["gradient"]
            data["freqs_intermediate"] = intermediate_data["freqs_initial"]
            data["L_intermediate"] = intermediate_data["L_initial"]
            data["coords_intermediate"] = intermediate_data["coords_initial"]
        else:
            data = parse_gaussian_log(file)
        _save_npz(_parse_output_path(file, args.parse_output), data)


def _parse_fchk_inputs(args):
    from .gaussian_fchk_parser import merge_fchk_data, parse_gaussian_fchk

    for file in args.files:
        if args.fchk_intermediate:
            initial_data = parse_gaussian_fchk(
                file, use_velocity_dipole=args.optical_rotation
            )
            intermediate_data = parse_gaussian_fchk(
                args.fchk_intermediate, use_velocity_dipole=args.optical_rotation
            )
            data = merge_fchk_data(initial_data, intermediate_data)
        else:
            data = parse_gaussian_fchk(file, use_velocity_dipole=args.optical_rotation)
        _save_npz(_parse_output_path(file, args.parse_output), data)


def _build_resonance_raman(args, tensor_eval_settings):
    from .resonance_raman import ResonanceRaman

    return ResonanceRaman(
        do_optical_rotation=args.optical_rotation,
        n_iter=args.n_iter,
        integration_type=args.integration_type,
        integration_density=args.integration_density,
        integration_eps=args.integration_eps,
        gamma=args.gamma,
        initial_state=args.initial_state,
        final_state=args.final_state,
        temperature=args.temperature,
        temperature_order=args.temperature_order,
        temperature_min_percentage=args.temperature_min_percentage,
        vibrational_progression=args.vibrational_progression,
        HT=args.HT,
        incident_frequency=_incident_frequency_from_args(args),
        incident_detuning=_incident_detuning_from_args(args),
        source_input=args.files[0] if args.files else None,
        print_tensors=args.report_tensors,
        raman_backend=args.raman_backend,
        out_filename=args.out_filename,
        workers=args.workers,
        tensor_eval_settings=tensor_eval_settings,
        j_block_threshold=args.j_block_threshold,
    )


def print_calculation_summary(args, rr, thermal_options=None):
    """Show the settings actually selected after input/checkpoint preparation."""
    method = args.temperature_method
    if method == "enumeration":
        limits = []
        if args.temperature_order is not None:
            limits.append(f"maximum initial excitation order {args.temperature_order}")
        if args.temperature_min_percentage is not None:
            limits.append(
                f"minimum population {args.temperature_min_percentage:g}% of ground state"
            )
        thermal = "enumeration, " + ", ".join(limits)
    else:
        thermal = method or "none (assigned transitions)"
    print(f"Thermal method: {thermal}")
    if args.temperature is not None:
        print(f"Temperature: {args.temperature:g} K")
    if method == "fourier":
        from .temperature.runner import resolve_fourier_backend

        requested = (
            args.fourier_backend if thermal_options is None else thermal_options.backend
        )
        backend = resolve_fourier_backend(rr.all_input_data, requested) + " Fourier"
        print(f"Backend: {backend}")
        print(
            f"Raman-time grid: {args.fourier_points} points, step {args.fourier_step_fs:g} fs"
        )
    elif method == "cauchy":
        print("Backend: independent-mode Cauchy")
        print(
            f"Cauchy contour: {args.cauchy_points} points, radius "
            + ("automatic" if args.cauchy_radius is None else f"{args.cauchy_radius:g}")
        )
    else:
        modes = len(rr.all_input_data[0]["omega_initial"])
        print(
            "Backend: " + ("direct" if rr._uses_direct_backend(modes) else "symbolic")
        )
    if rr.integration_type == "sinh":
        print(
            f"Electronic integration: sinh, density {rr.integration_density:g}, "
            f"tail cutoff {rr.integration_eps:g}"
        )
    else:
        print(f"Electronic integration: exponential, {rr.n_iter} points")
    if args.refine_from or args.merge_parts:
        print("Checkpoint reuse: saved Gaussian samples are reused where available")
    print(f"Workers: {rr.workers}")


def main():
    args = parse_args()
    tensor_eval_settings = build_tensor_eval_settings_from_args(args)

    checkpoint = None
    merged = None
    if args.merge_parts:
        from .temperature.fourier.checkpoint import merge_checkpoints

        checkpoint, bundle, plan = merge_checkpoints(args.merge_parts)
        merged = (bundle, plan)
    elif args.refine_from:
        from .temperature.fourier.checkpoint import read_checkpoint

        checkpoint = read_checkpoint(args.refine_from)
    input_files = (
        args.files
        or args.merge_parts
        or ([args.refine_from] if args.refine_from else [])
    )
    if not input_files:
        raise ValueError("Provide input files.")

    ext = os.path.splitext(args.files[0])[1].lower() if args.files else ""
    is_log = ext == ".log"
    is_fchk = ext in {".fchk", ".fch"}

    if (args.part or args.refine_from or args.merge_parts) and (
        args.parse_log or args.parse_fchk or is_log or is_fchk
    ):
        raise ValueError(
            "Fourier checkpoints require prepared NPZ models; parse Gaussian input first"
        )

    if args.parse_log or is_log:
        _parse_log_inputs(args)
        return

    if args.parse_fchk or is_fchk:
        _parse_fchk_inputs(args)
        return

    archive_only = not args.files and checkpoint is not None
    saved_options = {}
    if checkpoint is not None:
        from .temperature.fourier.checkpoint import manifest

        saved_options = manifest(checkpoint)["options"]
    if args.fourier_points is None:
        args.fourier_points = saved_options.get("fourier_points", 512)
    if args.fourier_step_fs is None:
        args.fourier_step_fs = saved_options.get("fourier_step_fs", 2.0)
    if archive_only:
        args.temperature_method = "fourier"
    cache_workflow = (
        args.part is not None
        or args.refine_from is not None
        or args.merge_parts is not None
    )
    if cache_workflow and args.out_filename is None:
        stem = Path(input_files[0]).with_suffix("")
        suffix = (
            ".refined" if args.refine_from else ".merged" if args.merge_parts else ""
        )
        if args.part:
            suffix += f".part{args.part[0]}of{args.part[1]}"
        args.out_filename = str(stem) + suffix + ".md"
    if cache_workflow and args.data_filename is None:
        args.data_filename = str(Path(args.out_filename).with_suffix(".npz"))
    protected_inputs = list(args.files) + list(args.merge_parts or [])
    if args.refine_from:
        protected_inputs.append(args.refine_from)
    paths = resolve_output_paths(
        protected_inputs,
        report_filename=args.out_filename,
        spectrum_filename=args.spectrum_filename,
        data_filename=args.data_filename,
    )
    args.out_filename = str(paths["report"])
    spectrum_settings = resolve_spectrum_settings(
        lineshape=(
            saved_options.get("spectrum_lineshape")
            if args.spectrum_lineshape is None
            else args.spectrum_lineshape
        ),
        hwhm_cm=(
            saved_options.get("spectrum_hwhm_cm")
            if args.spectrum_hwhm_cm is None
            else args.spectrum_hwhm_cm
        ),
        range_cm=args.spectrum_range_cm,
        step_cm=args.spectrum_step_cm,
    )
    if args.temperature_method == "fourier" and spectrum_settings.step_cm is not None:
        raise ValueError(
            "--spectrum-step-cm applies only to direct/Cauchy spectra; "
            "Fourier frequency sampling is set by its Raman-time grid"
        )

    if archive_only:
        from .temperature.fourier.checkpoint import restore_calculation

        rr, restored_options = restore_calculation(
            checkpoint, paths["report"], args.workers
        )
        args.temperature = rr.temperature_kelvin
        args.HT = rr.HT
        args.optical_rotation = rr.do_optical_rotation
    else:
        rr = _build_resonance_raman(args, tensor_eval_settings)
    try:
        for file in args.files:
            rr.add_state(
                prepare_input_file(
                    file,
                    internal_coordinates=args.internal_coordinates,
                    internal_coordinate_policy=args.internal_coordinate_policy,
                    internal_coordinate_reference_state=(
                        args.internal_coordinate_reference_state
                    ),
                    optical_rotation=args.optical_rotation,
                    ht=args.HT,
                )
            )

        print_calculation_summary(args, rr, restored_options if archive_only else None)

        if merged is not None:
            from .temperature.runner import finalize_checkpoint

            options = replace(
                restored_options,
                spectrum_lineshape=spectrum_settings.lineshape,
                spectrum_hwhm_cm=spectrum_settings.hwhm_cm,
            )
            result = finalize_checkpoint(rr, options, checkpoint, *merged)
        elif archive_only:
            from .temperature import run_temperature

            options = replace(
                restored_options,
                fourier_points=args.fourier_points,
                fourier_step_fs=args.fourier_step_fs,
                part=args.part,
                refine_from=args.refine_from,
                spectrum_lineshape=spectrum_settings.lineshape,
                spectrum_hwhm_cm=spectrum_settings.hwhm_cm,
            )
            result = run_temperature(rr, options)
        elif args.temperature_method in {"cauchy", "fourier"}:
            from .temperature import TemperatureOptions, run_temperature

            result = run_temperature(
                rr,
                TemperatureOptions(
                    method=args.temperature_method,
                    cauchy_points=args.cauchy_points,
                    cauchy_radius=args.cauchy_radius,
                    fourier_points=args.fourier_points,
                    fourier_step_fs=args.fourier_step_fs,
                    eta_fraction=args.fourier_eta_fraction,
                    eta_fs=args.fourier_eta_fs,
                    spectrum_lineshape=spectrum_settings.lineshape,
                    spectrum_hwhm_cm=spectrum_settings.hwhm_cm,
                    backend=args.fourier_backend,
                    allow_independent_mode_approximation=args.allow_independent_mode_approximation,
                    grid=args.fourier_grid,
                    workers=args.workers,
                    pair_weight_cutoff=args.fourier_pair_weight_cutoff,
                    part=args.part,
                    refine_from=args.refine_from,
                ),
            )
        else:
            result = rr.run()

        if result.get("fourier_partial", False):
            write_npz(paths["data"], result)
            write_partial_report(rr, result, paths["report"], paths["data"])
            print(f"Fourier partial archive: {paths['data']}")
            print(
                f"Checkpoint report: {paths['report']} (no FFT or spectral CSV for a partial run)"
            )
            return

        population_normalized = (
            rr.selected_state_partition_function is not None
            or rr.vibrational_progression_partition_function is not None
        )
        apply_spectrum_settings(
            result,
            spectrum_settings,
            optical_activity=bool(args.optical_rotation),
            population_normalized=population_normalized,
            rr=rr,
        )

        write_spectrum_csv(
            paths["spectrum"],
            result,
            optical_activity=bool(args.optical_rotation),
            selected_partition=rr.selected_state_partition_function,
            population_normalized=population_normalized,
            population_denominators=rr.vibrational_progression_partition_function,
        )
        if paths["data"] is not None:
            write_npz(
                paths["data"],
                result,
                metadata={
                    "input_files": input_files,
                    "report_file": str(paths["report"]),
                    "spectrum_file": str(paths["spectrum"]),
                    "temperature_K": args.temperature,
                    "temperature_method": args.temperature_method,
                    "raman_backend": args.raman_backend,
                    "optical_activity": bool(args.optical_rotation),
                    "ht_enabled": bool(args.HT),
                    "incident_frequency_cm-1": (
                        rr._active_incident_frequencies() / cm_1_to_au
                    ),
                    "temperature_order": args.temperature_order,
                    "temperature_min_percentage": args.temperature_min_percentage,
                    "selected_state_partition_function": rr.selected_state_partition_function,
                    "full_harmonic_partition_function": rr.full_harmonic_partition_function,
                    "retained_population_fraction": rr.retained_population_fraction,
                },
            )
        append_calculation_context(
            rr,
            input_files=input_files,
            args=args,
            result=result,
            report_path=paths["report"],
            spectrum_path=paths["spectrum"],
            data_path=paths["data"],
        )
    finally:
        rr.close()
    print(f"Markdown report: {paths['report']}")
    print(f"CSV spectrum: {paths['spectrum']}")
    if paths["data"] is not None:
        print(f"Numerical data: {paths['data']}")
