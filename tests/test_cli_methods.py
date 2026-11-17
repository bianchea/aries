"""Explicit method selection, scoped controls, and startup settings."""

import json

import numpy as np
import pytest

import aries.cli as cli
from aries._argparse import parse_args
from tests.vibronic_helpers import small_standard_input_data


@pytest.mark.parametrize(
    "arguments, message",
    [
        (
            ["--integration-exponential-points", "32"],
            "requires --integration-type exponential",
        ),
        (
            ["--integration-type", "exponential", "--integration-sinh-density", "12"],
            "requires --integration-type sinh",
        ),
        (
            [
                "--integration-type",
                "exponential",
                "--integration-sinh-tail-cutoff",
                "1e-9",
            ],
            "requires --integration-type sinh",
        ),
        (["--temperature", "300"], "requires --temperature-method"),
        (["--temperature-method", "cauchy"], "requires --temperature"),
        (
            ["--temperature", "300", "--temperature-method", "enumeration"],
            "enumeration requires",
        ),
        (
            ["--temperature-enumeration-max-order", "2"],
            "requires --temperature-method enumeration",
        ),
        (
            [
                "--temperature",
                "300",
                "--temperature-method",
                "cauchy",
                "--temperature-enumeration-max-order",
                "2",
            ],
            "requires --temperature-method enumeration",
        ),
        (
            [
                "--temperature",
                "300",
                "--temperature-method",
                "fourier",
                "--temperature-cauchy-points",
                "16",
            ],
            "requires --temperature-method cauchy",
        ),
        (
            [
                "--temperature",
                "300",
                "--temperature-method",
                "cauchy",
                "--temperature-fourier-points",
                "16",
            ],
            "requires --temperature-method fourier",
        ),
        (["--symbolic-einsum-engine", "numpy"], "requires --raman-backend symbolic"),
        (
            [
                "--temperature",
                "300",
                "--temperature-method",
                "fourier",
                "--final-state",
                "2",
            ],
            "Fourier returns a complete spectrum",
        ),
        (["--workers", "0"], "positive integer"),
        (
            [
                "--integration-type",
                "exponential",
                "--integration-exponential-points",
                "0",
            ],
            "positive integer",
        ),
        (
            ["--temperature", "nan", "--temperature-method", "cauchy"],
            "finite and non-negative",
        ),
        (
            [
                "--temperature",
                "300",
                "--temperature-method",
                "enumeration",
                "--temperature-enumeration-max-order",
                "-1",
            ],
            "non-negative integer",
        ),
    ],
)
def test_mismatched_or_invalid_options_fail_before_calculation(
    arguments, message, capsys
):
    with pytest.raises(SystemExit) as exc:
        parse_args(arguments)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "option",
    [
        "--n-iter",
        "--integration-density",
        "--integration-eps",
        "--temperature-order",
        "--temperature-min-percentage",
        "--cauchy-points",
        "--cauchy-radius",
        "--fourier-points",
        "--fourier-step-fs",
        "--fourier-eta-fraction",
        "--fourier-backend",
    ],
)
def test_old_option_names_are_removed(option, capsys):
    with pytest.raises(SystemExit):
        parse_args([option, "1"])
    assert "unrecognized arguments" in capsys.readouterr().err


def test_direct_is_the_cli_default():
    assert parse_args([]).raman_backend == "direct"


def test_explicit_enumeration_routes_through_transitions_and_reports_settings(
    tmp_path, monkeypatch, capsys
):
    source = tmp_path / "model.npz"
    np.savez(source, **small_standard_input_data(False))
    transitions = []
    for method in ("assigned", "enumeration"):
        data_path = tmp_path / f"{method}.npz"
        report_path = tmp_path / f"{method}.md"
        arguments = [
            str(source),
            "--integration-type",
            "exponential",
            "--integration-exponential-points",
            "9",
            "--HT",
            "--workers",
            "2",
            "--data-filename",
            str(data_path),
            "--out-filename",
            str(report_path),
        ]
        if method == "enumeration":
            arguments += [
                "--temperature",
                "300",
                "--temperature-method",
                "enumeration",
                "--temperature-enumeration-max-order",
                "0",
            ]
        monkeypatch.setattr(cli, "parse_args", lambda: parse_args(arguments))
        cli.main()
        output = capsys.readouterr().out
        assert "Backend: direct" in output
        assert "Electronic integration: exponential, 9 points" in output
        assert "Workers: 2" in output
        with np.load(data_path) as archive:
            transitions.append(archive["resonance_Raman_transitions"].copy())
            metadata = json.loads(str(archive["metadata_json"]))
        if method == "enumeration":
            assert (
                "Thermal method: enumeration, maximum initial excitation order 0"
                in output
            )
            assert "Enumeration (Direct RR)" in report_path.read_text()
            assert metadata["temperature_method"] == "enumeration"
    np.testing.assert_allclose(
        transitions[0]["intensity"], transitions[1]["intensity"], rtol=1e-12
    )
