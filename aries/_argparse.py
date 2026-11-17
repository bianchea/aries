import argparse
import math
import sys

from importlib.metadata import PackageNotFoundError, version


def _aries_version():
    try:
        return version("aries")
    except PackageNotFoundError:
        return "0+unknown"


def _positive_gamma(value):
    gamma = float(value)
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise argparse.ArgumentTypeError("gamma values must be finite and positive")
    return gamma


def _part(value):
    try:
        first, total = value.split("/")
        first, total = int(first), int(total)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("part must be I/N, for example 1/4") from exc
    if not 1 <= first <= total:
        raise argparse.ArgumentTypeError("part requires 1 <= I <= N")
    return first, total


def _nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return number


def _positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return number


def _unit_fraction(value):
    number = float(value)
    if not math.isfinite(number) or not 0 < number < 1:
        raise argparse.ArgumentTypeError("must be between zero and one")
    return number


def _percentage(value):
    number = float(value)
    if not math.isfinite(number) or not 0 < number <= 100:
        raise argparse.ArgumentTypeError("must be greater than zero and at most 100")
    return number


def _validate_calculation_options(parser, args, argv, archive_only):
    provided = {token.split("=", 1)[0] for token in argv if token.startswith("--")}
    method = args.temperature_method
    if not archive_only:
        if method is not None and args.temperature is None:
            parser.error("--temperature-method requires --temperature in kelvin")
        if args.temperature is not None and method is None:
            parser.error(
                "--temperature requires --temperature-method enumeration, cauchy, or fourier"
            )
        if (
            method == "enumeration"
            and args.temperature_order is None
            and args.temperature_min_percentage is None
        ):
            parser.error(
                "enumeration requires --temperature-enumeration-max-order or --temperature-enumeration-min-percentage"
            )
    for option in sorted(provided):
        if option.startswith("--temperature-enumeration-") and method != "enumeration":
            parser.error(f"{option} requires --temperature-method enumeration")
        if option.startswith("--temperature-cauchy-") and method != "cauchy":
            parser.error(f"{option} requires --temperature-method cauchy")
        if (
            option.startswith("--temperature-fourier-")
            and method != "fourier"
            and not archive_only
        ):
            parser.error(f"{option} requires --temperature-method fourier")
        if (
            option == "--integration-exponential-points"
            and args.integration_type != "exponential"
        ):
            parser.error(f"{option} requires --integration-type exponential")
        if option.startswith("--integration-sinh-") and args.integration_type != "sinh":
            parser.error(f"{option} requires --integration-type sinh")
        if option.startswith("--symbolic-") and args.raman_backend != "symbolic":
            parser.error(f"{option} requires --raman-backend symbolic")
    if method in {"cauchy", "fourier"}:
        if "--raman-backend" in provided:
            parser.error(
                "--raman-backend applies to assigned transitions and enumeration, not Cauchy/Fourier kernels"
            )
        if args.vibrational_progression is not None:
            parser.error(
                "--vibrational-progression cannot be combined with Cauchy/Fourier"
            )
    if method == "enumeration" and args.vibrational_progression is not None:
        parser.error("enumeration cannot be combined with --vibrational-progression")
    if method == "fourier" and ({"--initial-state", "--final-state"} & provided):
        parser.error(
            "--initial-state and --final-state select resolved transitions; Fourier returns a complete spectrum"
        )
    if args.allow_independent_mode_approximation and method not in {
        "cauchy",
        "fourier",
    }:
        parser.error(
            "--allow-independent-mode-approximation requires Cauchy or Fourier"
        )
    if (
        args.fourier_eta_fs is not None
        and "--temperature-fourier-eta-fraction" in provided
    ):
        parser.error(
            "choose either --temperature-fourier-eta-fs or --temperature-fourier-eta-fraction"
        )


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="aries",
        description="Simulate resonance Raman and RROA spectra.",
        allow_abbrev=False,
    )
    inputs = parser.add_argument_group("Input preparation")
    transitions = parser.add_argument_group("Transitions and laser settings")
    temperature = parser.add_argument_group("Temperature calculations")
    integration = parser.add_argument_group("Electronic-time integration")
    output = parser.add_argument_group("Outputs and spectra")
    parallel = parser.add_argument_group("Parallelism")
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s " + _aries_version(),
    )

    inputs.add_argument(
        "files",
        nargs="*",
        help="Input files containing data in npz format.",
    )
    inputs.add_argument(
        "--internal-coordinates",
        action="store_true",
        help="Build the harmonic transform from endpoint Cartesian Hessians using a shared internal-coordinate chart.",
    )
    inputs.add_argument(
        "--internal-coordinate-policy",
        choices=("conventional", "optimized_harmonic"),
        default=None,
        help="Internal-coordinate chart policy; also enables internal-coordinate preprocessing.",
    )
    inputs.add_argument(
        "--internal-coordinate-reference-state",
        choices=("initial", "target"),
        default=None,
        help="Reference state for internal-coordinate preprocessing (default: target).",
    )
    inputs.add_argument(
        "--parse-log",
        dest="parse_log",
        action="store_true",
        help="Parse a Gaussian .log file and output .npz",
    )
    inputs.add_argument(
        "--log-intermediate",
        dest="log_intermediate",
        type=str,
        help="Intermediate-state log file to merge with initial-state log",
    )
    inputs.add_argument(
        "--parse-fchk",
        dest="parse_fchk",
        action="store_true",
        help="Parse a Gaussian .fchk file and output .npz",
    )
    inputs.add_argument(
        "--fchk-intermediate",
        dest="fchk_intermediate",
        type=str,
        help="Intermediate-state fchk file to merge with initial-state fchk",
    )
    inputs.add_argument(
        "--parse-output",
        dest="parse_output",
        type=str,
        default=None,
        help="Output filename for parsed data (default: derived from input filename)",
    )

    transitions.add_argument(
        "-op",
        "-oa",
        "--optical-rotation",
        "--optical-activity",
        dest="optical_rotation",
        action="store_true",
        help="Perform a Resonance Raman Optical Activity/Rotation calculation (flag)",
    )

    output.add_argument(
        "-o",
        "--out-filename",
        dest="out_filename",
        type=str,
        default=None,
        help="Markdown calculation report (default: input stem with .md extension)",
    )
    output.add_argument(
        "--spectrum-filename",
        type=str,
        default=None,
        help="CSV spectrum path (default: report stem with .csv extension)",
    )
    output.add_argument(
        "--spectrum-lineshape",
        choices=("lorentzian", "gaussian", "none"),
        default=None,
        help="Vibrational spectrum broadening (default: Lorentzian, 10 cm⁻¹ HWHM).",
    )
    output.add_argument(
        "--spectrum-hwhm-cm",
        type=float,
        default=None,
        metavar="CM-1",
        help="Vibrational line-shape HWHM in cm⁻¹ (default: 10).",
    )
    output.add_argument(
        "--spectrum-range-cm",
        type=float,
        nargs=2,
        default=None,
        metavar=("START", "STOP"),
        help=(
            "Raman-shift output interval; Fourier selects native FFT bins without "
            "interpolation."
        ),
    )
    output.add_argument(
        "--spectrum-step-cm",
        type=float,
        default=None,
        metavar="STEP",
        help="Explicit Raman-shift output spacing for direct/Cauchy spectra.",
    )
    output.add_argument(
        "--data-filename",
        type=str,
        default=None,
        help="Optional .npz archive of available numerical results (off by default)",
    )
    temperature.add_argument(
        "--part",
        type=_part,
        metavar="I/N",
        help="Compute only shard I of N Raman-delay subsets (Fourier only, one-based).",
    )
    temperature.add_argument(
        "--refine-from",
        metavar="NPZ",
        help="Reuse a verified Fourier archive and evaluate only missing target delays.",
    )
    temperature.add_argument(
        "--merge-parts",
        nargs="+",
        metavar="NPZ",
        help="Assemble disjoint Fourier samples and finalize without Gaussian calculations.",
    )
    output.add_argument(
        "--report-transitions",
        action="store_true",
        help="Include resolved transition details in the Markdown report when available",
    )

    integration.add_argument(
        "--integration-exponential-points",
        dest="n_iter",
        metavar="N",
        type=_positive_int,
        default=1024,
        help="Exponential integration node count (default: 1024); sinh uses --integration-sinh-density.",
    )
    integration.add_argument(
        "--integration-type",
        dest="integration_type",
        type=str,
        choices=["exponential", "sinh"],
        default="sinh",
        help="Type of integration to use (default: sinh)",
    )
    integration.add_argument(
        "--integration-sinh-density",
        dest="integration_density",
        metavar="DENSITY",
        type=_positive_float,
        default=10.0,
        help="Sinh-grid density factor C (default: 10.0)",
    )
    integration.add_argument(
        "--integration-sinh-tail-cutoff",
        dest="integration_eps",
        metavar="EPS",
        type=_unit_fraction,
        default=1e-10,
        help="Sinh-grid tail cutoff epsilon (default: 1e-10)",
    )
    transitions.add_argument(
        "--gamma",
        type=_positive_gamma,
        nargs="+",
        default=[200.0],
        help="One or more electronic dampings Γ in cm⁻¹ (default: 200); shared electronic-time sampling, independent of vibrational broadening.",
    )
    transitions.add_argument(
        "--initial-state",
        dest="initial_state",
        type=str,
        default="0",
        help="Initial state of the transition (default: '0'). During explicit temperature enumeration, initial and final states define the signed quantum-change pattern.",
    )
    transitions.add_argument(
        "--final-state",
        dest="final_state",
        type=str,
        default="1",
        help="Final state of the transition (default: '1', expected format: '1-1' for one quantum in each of two distinct modes).",
    )
    temperature.add_argument(
        "--temperature",
        type=_nonnegative_float,
        metavar="K",
        help="Temperature in kelvin; requires --temperature-method",
    )
    temperature.add_argument(
        "--temperature-enumeration-max-order",
        dest="temperature_order",
        metavar="ORDER",
        type=_nonnegative_int,
        help="Maximum total initial excitation order for enumeration (non-negative integer)",
    )
    temperature.add_argument(
        "--temperature-enumeration-min-percentage",
        dest="temperature_min_percentage",
        metavar="PERCENT",
        type=_percentage,
        help="Minimum initial-state population relative to the ground state in percent when enumerating temperature effects (optional)",
    )
    transitions.add_argument(
        "--vibrational-progression",
        dest="vibrational_progression",
        type=int,
        help="Vibrational progression order (0->1, 1->2, 2->3, etc.) (optional)",
    )
    transitions.add_argument(
        "--HT", action="store_true", help="Include Herzberg–Teller effects (flag)"
    )
    transitions.add_argument(
        "--incident-frequency",
        dest="incident_frequency",
        type=float,
        nargs="+",
        help="Incident frequency of the light in cm⁻¹; accepts one or more values (optional)",
    )
    transitions.add_argument(
        "--incident-wavelength",
        dest="incident_wavelength",
        type=float,
        nargs="+",
        help="Incident wavelength of the light in nm; accepts one or more values (optional)",
    )
    transitions.add_argument(
        "--incident-detuning",
        dest="incident_detuning",
        type=float,
        nargs="+",
        help=(
            "Incident detuning from the model-specific 0-0 energy E00(model) in "
            "cm⁻¹. For each value the incident frequency is omega_L = E00(model) + "
            "detuning. Accepts one or more values; mutually exclusive with "
            "--incident-frequency and --incident-wavelength (optional)."
        ),
    )
    transitions.add_argument(
        "--incident-detuning-range",
        dest="incident_detuning_range",
        type=float,
        nargs=3,
        metavar=("START", "STOP", "STEP"),
        help=(
            "Incident detuning range START STOP STEP in cm⁻¹. Generates detunings "
            "START, START+STEP, ... up to STOP from the model-specific E00(model). "
            "Mutually exclusive with --incident-frequency and "
            "--incident-wavelength (optional)."
        ),
    )
    output.add_argument(
        "--report-tensors",
        dest="report_tensors",
        action="store_true",
        help="Include calculated response tensors in the report when available",
    )
    transitions.add_argument(
        "--raman-backend",
        dest="raman_backend",
        choices=["auto", "direct", "symbolic"],
        default="direct",
        help=(
            "Backend for Raman and RROA response-tensor evaluation: 'direct' uses dense "
            "numerical Gaussian moments, 'symbolic' generates and contracts the "
            "symbolic RR equations (requires .[symbolic]), and 'auto' uses direct moments for "
            "small non-ROA systems or when SymEngine is absent; otherwise it uses symbolic equations. Default: direct."
        ),
    )
    symbolic = parser.add_argument_group(
        "Symbolic evaluation", "Requires pip install '.[symbolic]'."
    )
    symbolic.add_argument(
        "--symbolic-einsum-engine",
        dest="einsum_engine",
        choices=["auto", "numpy", "opt_einsum"],
        default=None,
        help="Einsum engine for symbolic tensor evaluation (default: auto).",
    )
    symbolic.add_argument(
        "--symbolic-evaluation-strategy",
        dest="evaluation_strategy",
        choices=["einsum", "einsum_dag"],
        default=None,
        help="Symbolic tensor evaluation strategy (default: einsum).",
    )
    cache = symbolic.add_mutually_exclusive_group()
    cache.add_argument(
        "--symbolic-cache-einsum-path",
        dest="cache_einsum_path",
        action="store_true",
        help="Cache symbolic tensor contraction paths and expressions (default).",
    )
    cache.add_argument(
        "--symbolic-no-cache-einsum-path",
        dest="cache_einsum_path",
        action="store_false",
        help="Disable symbolic tensor contraction caching.",
    )
    parser.set_defaults(cache_einsum_path=None)

    temperature.add_argument(
        "--temperature-method",
        choices=("enumeration", "cauchy", "fourier"),
        metavar="METHOD",
        default=None,
        help="Thermal averaging: enumeration for resolved transitions, cauchy for independent-mode "
        "transitions or fourier for the complete Raman-shift spectrum. "
        "Add --HT to include linear Herzberg--Teller terms.",
    )
    temperature.add_argument(
        "--temperature-cauchy-points",
        dest="cauchy_points",
        metavar="N",
        type=_positive_int,
        default=32,
        help="Number of Cauchy contour points (typical range: 8–64; default: 32).",
    )
    temperature.add_argument(
        "--temperature-cauchy-radius",
        dest="cauchy_radius",
        metavar="R",
        type=float,
        default=None,
        help="Cauchy contour radius. It must lie above every relevant Boltzmann "
        "weight and below one; by default it is selected automatically.",
    )
    temperature.add_argument(
        "--temperature-fourier-points",
        dest="fourier_points",
        metavar="N",
        type=_positive_int,
        default=None,
        help="Number of centered Raman-time points (default: 512).",
    )
    temperature.add_argument(
        "--temperature-fourier-step-fs",
        dest="fourier_step_fs",
        metavar="FS",
        type=float,
        default=None,
        help="Raman-time grid spacing in femtoseconds (default: 2.0 fs).",
    )
    temperature.add_argument(
        "--temperature-fourier-eta-fraction",
        dest="fourier_eta_fraction",
        metavar="FRACTION",
        type=float,
        default=0.05,
        help="Imaginary-time regularization as a fraction of beta (default: 0.05).",
    )
    temperature.add_argument(
        "--temperature-fourier-eta-fs",
        dest="fourier_eta_fs",
        metavar="FS",
        type=float,
        default=None,
        help="Explicit imaginary-time regularization in femtoseconds; overrides "
        "--temperature-fourier-eta-fraction.",
    )
    temperature.add_argument(
        "--temperature-fourier-backend",
        dest="fourier_backend",
        choices=("auto", "factorized", "dense"),
        default="auto",
        help="Fourier backend: auto selects factorized or dense from the supplied coupling (default: auto).",
    )
    temperature.add_argument(
        "--allow-independent-mode-approximation",
        action="store_true",
        help="Explicitly allow Cauchy/factorized evaluation to discard coupled-J "
        "off-diagonal Gaussian correlations; emits an approximation warning.",
    )
    temperature.add_argument(
        "--temperature-fourier-grid",
        dest="fourier_grid",
        choices=("positive", "full"),
        default="positive",
        help="Advanced Raman-time grid override (default: positive; signed RROA "
        "automatically uses the full centered grid).",
    )
    parallel.add_argument(
        "--workers",
        metavar="N",
        type=_positive_int,
        default=1,
        help=(
            "CPU worker count for direct, symbolic, Fourier, and Cauchy "
            "calculations (default: 1)."
        ),
    )
    temperature.add_argument(
        "--temperature-fourier-pair-weight-cutoff",
        dest="fourier_pair_weight_cutoff",
        metavar="WEIGHT",
        type=float,
        default=0.0,
        help="Advanced dense-Fourier branch-pair screening cutoff (default: 0).",
    )
    transitions.add_argument(
        "--j-block-threshold",
        dest="j_block_threshold",
        type=float,
        default=None,
        help="Threshold for direct J matrix block decomposition (default: disabled). "
        "Set to 0 to disable, 0.07-0.10 for typical systems.",
    )
    args = parser.parse_args(argv)
    # Archive-only commands inherit physical parameters from their saved model;
    # reject overrides rather than silently ignoring a requested calculation.
    archive_only = args.merge_parts or (args.refine_from and not args.files)
    if archive_only:
        allowed = {
            "--merge-parts",
            "--refine-from",
            "--out-filename",
            "-o",
            "--data-filename",
            "--spectrum-filename",
            "--spectrum-lineshape",
            "--spectrum-hwhm-cm",
            "--spectrum-range-cm",
            "--spectrum-step-cm",
            "--workers",
            "--report-transitions",
            "--report-tensors",
        }
        if not args.merge_parts:
            allowed.update(
                {
                    "--part",
                    "--temperature-fourier-points",
                    "--temperature-fourier-step-fs",
                }
            )
        for token in argv:
            option = token.split("=", 1)[0]
            if (
                option.startswith("--") or option in {"-o", "-op", "-oa"}
            ) and option not in allowed:
                parser.error(
                    f"{option} cannot override the physical settings of an archive-only command"
                )
    if args.merge_parts and (args.files or args.part or args.refine_from):
        parser.error(
            "--merge-parts cannot be combined with input models, --part or --refine-from"
        )
    if args.part and not args.refine_from and args.temperature_method != "fourier":
        parser.error("--part requires --temperature-method fourier")
    if args.refine_from and args.files and args.temperature_method != "fourier":
        parser.error(
            "--refine-from with input models requires --temperature-method fourier"
        )
    _validate_calculation_options(parser, args, argv, bool(archive_only))
    return args
