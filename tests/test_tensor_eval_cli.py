from importlib.metadata import version

import numpy as np
import pytest

from aries.cli import build_tensor_eval_settings_from_args, parse_args
from aries.input_preparation import (
    is_electronic_input,
    prepare_electronic_state,
    prepare_input_file,
    prepare_internal_coordinate_state,
    prepare_standard_state,
)
from aries.cli import _incident_frequency_from_args


def test_cli_reports_installed_version(capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(["--version"])

    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == "aries %s" % version("aries")


def test_cli_tensor_eval_flags_override_runtime_defaults():
    args = parse_args(
        [
            "--raman-backend", "symbolic",
            "--symbolic-einsum-engine",
            "opt_einsum",
            "--symbolic-evaluation-strategy",
            "einsum_dag",
            "--symbolic-cache-einsum-path",
            "--workers",
            "2",
        ]
    )

    settings = build_tensor_eval_settings_from_args(args)

    assert args.workers == 2
    assert settings.einsum_engine == "opt_einsum"
    assert settings.evaluation_strategy == "einsum_dag"
    assert settings.cache_einsum_path is True
    uncached = parse_args(["--raman-backend", "symbolic", "--symbolic-no-cache-einsum-path"])
    assert build_tensor_eval_settings_from_args(uncached).cache_einsum_path is False


def test_cli_tensor_eval_settings_defaults():
    args = parse_args([])
    settings = build_tensor_eval_settings_from_args(args)

    assert settings.einsum_engine == "auto"
    assert settings.evaluation_strategy == "einsum"
    assert settings.cache_einsum_path is True


def test_cli_output_controls_and_report_tensors():
    args = parse_args(
        [
            "model.npz",
            "--out-filename",
            "results/job.md",
            "--spectrum-filename",
            "results/spectrum.csv",
            "--data-filename",
            "results/data.npz",
            "--report-transitions",
            "--report-tensors",
        ]
    )
    assert args.out_filename == "results/job.md"
    assert args.spectrum_filename == "results/spectrum.csv"
    assert args.data_filename == "results/data.npz"
    assert args.report_transitions
    assert args.report_tensors
    assert parse_args(["model.npz"]).out_filename is None


def test_cli_parses_temperature_min_percentage():
    args = parse_args(["--temperature", "300", "--temperature-method", "enumeration", "--temperature-enumeration-min-percentage", "1.5"])

    assert args.temperature == 300.0
    assert args.temperature_min_percentage == 1.5


def test_cli_parses_public_temperature_methods_and_options():
    cauchy = parse_args(
        ["--temperature", "300", "--temperature-method", "cauchy", "--temperature-cauchy-points", "48", "--temperature-cauchy-radius", "0.4"]
    )
    assert cauchy.temperature_method == "cauchy"
    assert cauchy.cauchy_points == 48
    assert cauchy.cauchy_radius == 0.4

    fourier = parse_args(
        ["--temperature", "300", "--temperature-method", "fourier", "--temperature-fourier-points", "256", "--temperature-fourier-step-fs", "3.5"]
    )
    assert fourier.temperature_method == "fourier"
    assert fourier.fourier_points == 256
    assert fourier.fourier_step_fs == 3.5
    assert fourier.fourier_backend == "auto"


def test_cli_parses_internal_coordinate_options():
    conventional = parse_args(["--internal-coordinates"])
    assert conventional.internal_coordinates is True
    assert conventional.internal_coordinate_policy is None
    assert conventional.internal_coordinate_reference_state is None

    optimized = parse_args(
        ["--internal-coordinate-policy", "optimized_harmonic"]
    )
    assert optimized.internal_coordinates is False
    assert optimized.internal_coordinate_policy == "optimized_harmonic"

    reference = parse_args(
        ["--internal-coordinate-reference-state", "initial"]
    )
    assert reference.internal_coordinate_reference_state == "initial"


def test_internal_coordinate_policy_routes_npz_to_internal_preprocessor(
    tmp_path, monkeypatch
):
    import aries.input_preparation as input_preparation

    path = tmp_path / "electronic.npz"
    np.savez(path, marker=np.array(1))
    args = parse_args(
        [str(path), "--internal-coordinate-policy", "optimized_harmonic"]
    )
    calls = []
    monkeypatch.setattr(
        input_preparation,
        "prepare_internal_coordinate_state",
        lambda data, **kwargs: calls.append((int(data["marker"]), kwargs)) or "state",
    )

    state = prepare_input_file(
        str(path),
        internal_coordinate_policy=args.internal_coordinate_policy,
    )

    assert calls == [
        (
            1,
            {
                "ht": False,
                "optical_rotation": False,
                "coordinate_policy": "optimized_harmonic",
                "reference_state": None,
            },
        )
    ]
    assert state == "state"


def test_cli_ingests_prepared_states_through_one_method(tmp_path, monkeypatch):
    import aries.cli as cli

    input_path = tmp_path / "input.npz"
    input_path.touch()
    args = parse_args([str(input_path), "-o", str(tmp_path / "out.md")])
    prepared_state = object()

    class CaptureRR:
        def __init__(self):
            self.added = []
            self.closed = False
            self.selected_state_partition_function = None
            self.vibrational_progression_partition_function = None

        def add_state(self, state):
            self.added.append(state)

        def run(self):
            return {"resonance_Raman_transitions": np.empty(0)}

        def close(self):
            self.closed = True

    rr = CaptureRR()
    monkeypatch.setattr(cli, "print_calculation_summary", lambda *_: None)
    monkeypatch.setattr(cli, "parse_args", lambda: args)
    monkeypatch.setattr(cli, "build_tensor_eval_settings_from_args", lambda _args: None)
    monkeypatch.setattr(cli, "_build_resonance_raman", lambda *_args: rr)
    monkeypatch.setattr(
        cli, "prepare_input_file", lambda _path, **_kwargs: prepared_state
    )
    monkeypatch.setattr(cli.np, "save", lambda *_args: None)
    monkeypatch.setattr(cli, "write_spectrum_csv", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cli, "append_calculation_context", lambda *_args, **_kwargs: None)

    cli.main()

    assert rr.added == [prepared_state]
    assert rr.closed


def test_standard_arrays_are_packaged_as_prepared_vibronic_state():
    from aries.vibrational import HarmonicTransform, PreparedVibronicState

    data = {
        "Duschinsky_matrix": np.array([[1.2]]),
        "Duschinsky_vector": np.array([0.3]),
        "zero_point_diff": np.array(0.08),
        "harmonic_energies_initial_state": np.array([0.01]),
        "harmonic_energies_target_state": np.array([0.02]),
        "transition_dipole": np.array([1.0, 2.0, 3.0]),
        "transition_dipole_harmonic_derivative": np.zeros((3, 1)),
        "transition_magnetic_dipole": np.zeros(3, dtype=complex),
        "transition_magnetic_dipole_derivative": np.zeros((3, 1), dtype=complex),
        "transition_quadrupole": np.zeros(6),
        "transition_quadrupole_derivative": np.zeros((6, 1)),
    }

    state = prepare_standard_state(data)

    assert isinstance(state, PreparedVibronicState)
    assert isinstance(state.transform, HarmonicTransform)
    np.testing.assert_array_equal(state.transform.J, data["Duschinsky_matrix"])
    np.testing.assert_array_equal(state.transform.K, data["Duschinsky_vector"])
    np.testing.assert_array_equal(state.properties.dipole, data["transition_dipole"])
    assert state.energy_diff == 0.08
    assert state.metadata == {"source": "arrays"}


def test_internal_coordinate_input_projects_cartesian_ht_derivative(
    monkeypatch,
):
    from types import SimpleNamespace

    import aries.internal_coordinates.vibronic as vibronic
    from aries.vibrational import HarmonicTransform

    transform = HarmonicTransform([0.1], [0.2], [[1.2]], [0.3])
    mode_map = np.arange(1.0, 7.0)[:, None]
    built = SimpleNamespace(
        transform=transform,
        model_target=SimpleNamespace(
            cartesian_mode_vectors=mode_map, L=np.eye(1), gradient=np.zeros(1)
        ),
        model_initial=SimpleNamespace(
            L=np.eye(1), gradient=np.zeros(1)
        ),
        target_to_initial_rotation=np.eye(3),
        metadata={
            "reference_state": "target",
            "minimum_metric_eigenvalue": 0.8,
            "maximum_metric_eigenvalue": 1.2,
            "maximum_geometry_displacement": 0.4,
        },
    )
    build_calls = {}

    def fake_build(*args, **kwargs):
        build_calls["args"] = args
        build_calls["kwargs"] = kwargs
        return built

    monkeypatch.setattr(vibronic, "build_internal_coordinate_result", fake_build)

    args = parse_args(["--HT", "--internal-coordinates"])
    derivative = np.arange(18.0).reshape(3, 6)
    data = {
        "symbols": np.array(["H", "H"]),
        "coords_initial": np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
        "coords_intermediate": np.array([[0.2, 0.4], [0.5, 0.7], [0.8, 1.0]]),
        "masses": np.ones(2),
        "cartesian_hessian_initial": np.eye(6),
        "cartesian_hessian_intermediate": 2.0 * np.eye(6),
        "excitation_energy": np.array(1.0),
        "transition_dipole": np.array([1.0, 2.0, 3.0]),
        "transition_dipole_cart_derivative": derivative,
    }
    state = prepare_internal_coordinate_state(
        data,
        ht=args.HT,
        optical_rotation=args.optical_rotation,
        coordinate_policy=args.internal_coordinate_policy,
        reference_state=args.internal_coordinate_reference_state,
    )

    assert build_calls["kwargs"]["coordinate_policy"] == "conventional"
    assert build_calls["kwargs"]["reference_state"] == "target"
    assert build_calls["kwargs"]["align"] is True
    np.testing.assert_array_equal(build_calls["args"][2], data["coords_initial"].T)
    np.testing.assert_array_equal(
        build_calls["args"][3], data["coords_intermediate"].T
    )
    for name in ("omega_initial", "omega_target", "J", "K"):
        np.testing.assert_array_equal(
            getattr(state.transform, name), getattr(transform, name)
        )
    np.testing.assert_allclose(state.properties.dipole_derivative, derivative @ mode_map)
    np.testing.assert_allclose(state.energy_diff, 1.05)
    assert state.diagnostics.minimum_metric_eigenvalue == 0.8
    assert state.diagnostics.maximum_metric_eigenvalue == 1.2
    assert state.diagnostics.maximum_geometry_displacement == 0.4
    assert state.diagnostics.maximum_gradient == 0.0
    assert state.metadata == {
        "source": "internal",
        "coordinate_policy": "conventional",
        "reference_state": "target",
        "assumptions": ["Initial gradient assumed zero.", "Target gradient assumed zero."],
    }











@pytest.mark.parametrize("option", [
    "--mode",
    "--diagonal-traced-temperature",
    "--diagonal-temperature-method",
    "--mehler-coefficient-points",
    "--tau-fft-points",
    "--perturbative-mode-mixing",
    "--three-time-tt",
    "--tt-max-rank",
])
def test_removed_cli_options_are_rejected(option):
    with pytest.raises(SystemExit):
        parse_args([option])


def test_removed_alpha2_debug_option_is_an_unrecognized_argument(capsys):
    with pytest.raises(SystemExit) as error:
        parse_args(["model.npz", "--debug-alpha2"])
    assert error.value.code == 2
    assert "unrecognized arguments: --debug-alpha2" in capsys.readouterr().err

@pytest.mark.parametrize("method", [
    "enumerated",
    "tau-fft",
    "generic-independent-mode-ht-mehler",
    "diagonal-fc-thermal-series",
    "perturbative-mehler",
])
def test_removed_temperature_method_values_are_rejected(method):
    with pytest.raises(SystemExit):
        parse_args(["--temperature-method", method])


def test_cli_converts_incident_wavelengths_to_frequencies():
    args = parse_args(["--incident-wavelength", "500", "400"])

    np.testing.assert_allclose(_incident_frequency_from_args(args), [20000.0, 25000.0])


def test_cli_rejects_frequency_and_wavelength_together():
    args = parse_args(
        ["--incident-frequency", "20000", "--incident-wavelength", "500"]
    )

    try:
        _incident_frequency_from_args(args)
    except ValueError as exc:
        assert "either --incident-frequency or --incident-wavelength" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_cli_auto_detects_electronic_npz_inputs():
    data = {
        "coords_initial": np.array([[0., 0.], [0., 0.], [-1., 1.]]),
        "coords_intermediate": np.array([[0., 0.], [0., 0.], [-1.1, 1.1]]),
        "masses": np.ones(2),
        "atomic_numbers": np.array([1, 1]),
        "cartesian_hessian_initial": np.eye(6),
        "cartesian_hessian_intermediate": np.eye(6),
        "excitation_energy": np.array(1.0),
        "transition_dipole": np.zeros(3),
        "transition_magnetic_dipole": np.zeros(3, dtype=complex),
        "transition_quadrupole": np.zeros(6),
        "transition_dipole_cart_derivative": np.zeros((3, 6)),
        "transition_magnetic_dipole_cart_derivative": np.zeros((3, 6), dtype=complex),
        "transition_quadrupole_cart_derivative": np.zeros((6, 6)),
    }

    assert is_electronic_input(data) is True


def test_cli_does_not_misclassify_standard_inputs_as_electronic():
    data = {
        "Duschinsky_matrix": np.eye(2),
        "Duschinsky_vector": np.zeros(2),
        "zero_point_diff": np.array(1.0),
        "harmonic_energies_initial_state": np.ones(2),
        "harmonic_energies_target_state": np.ones(2),
        "transition_dipole": np.zeros(3),
        "transition_dipole_harmonic_derivative": np.zeros((3, 2)),
        "transition_magnetic_dipole": np.zeros(3, dtype=complex),
        "transition_magnetic_dipole_derivative": np.zeros((3, 2), dtype=complex),
        "transition_quadrupole": np.zeros(6),
        "transition_quadrupole_derivative": np.zeros((6, 2)),
    }

    assert is_electronic_input(data) is False


def test_cli_uses_velocity_dipole_fields_for_optical_rotation(monkeypatch):
    data = {
        "coords_initial": np.array([[0., 0.], [0., 0.], [-1., 1.]]),
        "coords_intermediate": np.array([[0., 0.], [0., 0.], [-1.1, 1.1]]),
        "masses": np.ones(2),
        "atomic_numbers": np.array([1, 1]),
        "cartesian_hessian_initial": np.eye(6),
        "cartesian_hessian_intermediate": np.eye(6),
        "excitation_energy": np.array(1.0),
        "transition_dipole": np.array([1.0, 2.0, 3.0]),
        "transition_dipole_cart_derivative": np.ones((3, 6)),
        "transition_dipole_velocity": np.array([4.0, 5.0, 6.0]),
        "transition_dipole_velocity_cart_derivative": np.full((3, 6), 2.0),
        "transition_magnetic_dipole": np.zeros(3, dtype=complex),
        "transition_magnetic_dipole_cart_derivative": np.zeros((3, 6), dtype=complex),
        "transition_quadrupole": np.zeros(6),
        "transition_quadrupole_cart_derivative": np.zeros((6, 6)),
    }
    args = parse_args(["--optical-rotation"])
    import aries.vibrational.cartesian as cartesian

    from unittest.mock import Mock

    capture = Mock(wraps=cartesian.build_cartesian_vibronic_state)
    monkeypatch.setattr(cartesian, "build_cartesian_vibronic_state", capture)
    state = prepare_electronic_state(
        data, ht=args.HT, optical_rotation=args.optical_rotation
    )

    assert state is not None
    np.testing.assert_allclose(capture.call_args.args[6], data["transition_dipole_velocity"])
    np.testing.assert_allclose(
        capture.call_args.kwargs["transition_dipole_cart_derivative"],
        data["transition_dipole_velocity_cart_derivative"],
    )
    assert capture.call_args.kwargs["transition_dipole_cart_derivative_is_velocity"] is True


@pytest.mark.parametrize(
    "flag", ("-op", "-oa", "--optical-rotation", "--optical-activity")
)
def test_optical_activity_cli_aliases(flag):
    assert parse_args([flag]).optical_rotation is True


@pytest.mark.parametrize("flag", [
    "--transitions-filename", "--fourier-window", "--fourier-window-width-cm",
    "--print-tensors", "--n-threads", "--symbolic-n-threads", "--einsum-engine",
    "--evaluation-strategy", "--cache-einsum-path", "--no-cache-einsum-path",
])
def test_legacy_and_unprefixed_symbolic_options_are_rejected(flag, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args([flag])
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
