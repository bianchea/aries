import numpy as np
import pytest

from aries.transition_properties import PreparedTransitionProperties
from aries.vibrational import (
    HarmonicDiagnostics,
    HarmonicTransform,
    PreparedVibronicState,
)
from tests.test_harmonic_transform import make_rr


def _cook(rr, omega, displacement):
    n_modes = len(omega)
    transform = HarmonicTransform(
        np.asarray(omega, dtype=float), np.asarray(omega, dtype=float),
        np.eye(n_modes), np.asarray(displacement, dtype=float),
    )
    properties = PreparedTransitionProperties(
        np.array([1.0, 0.2, -0.1]), np.zeros((3, n_modes)), np.zeros(3),
        np.zeros((3, n_modes)), np.zeros(6), np.zeros((6, n_modes)),
    )
    rr.add_state(PreparedVibronicState(transform, properties, 0.08))


def _contents(rr, path):
    rr.close()
    return path.read_text()


def _add_metric_state(rr, minimum, maximum):
    properties = PreparedTransitionProperties(
        np.zeros(3),
        np.zeros((3, 1)),
        np.zeros(3, dtype=complex),
        np.zeros((3, 1), dtype=complex),
        np.zeros(6),
        np.zeros((6, 1)),
    )
    rr.add_state(
        PreparedVibronicState(
            HarmonicTransform([0.02], [0.02], [[1.0]], [0.0]),
            properties,
            0.08,
            diagnostics=HarmonicDiagnostics(
                minimum_metric_eigenvalue=minimum,
                maximum_metric_eigenvalue=maximum,
            ),
        )
    )


def test_no_warnings_and_double_close_are_clean(tmp_path):
    path = tmp_path / "rr.txt"
    rr = make_rr(tmp_path)
    _cook(rr, [0.02], [np.sqrt(50.0)])  # S = 0.5
    rr.close()
    rr.close()
    text = path.read_text()
    assert "Maximum Huang–Rhys factor:          0.500 (mode 1)" in text
    assert "Maximum geometry displacement:      n/a" in text
    assert "Maximum Cartesian gradient:         n/a" in text
    assert "Kinetic metric eigenvalue range:    n/a" in text
    assert "[Warning]" not in text
    assert "## Warnings" not in text


def test_manual_state_reports_unavailable_diagnostics_as_na(tmp_path):
    path = tmp_path / "rr.txt"
    rr = make_rr(tmp_path)
    properties = PreparedTransitionProperties(
        np.zeros(3), np.zeros((3, 1)), np.zeros(3), np.zeros((3, 1)),
        np.zeros(6), np.zeros((6, 1)),
    )
    rr.add_state(
        PreparedVibronicState(
            HarmonicTransform([0.02], [0.02], [[1.0]], [0.0]),
            properties,
            0.08,
        )
    )
    text = _contents(rr, path)
    assert text.count("Maximum geometry displacement:      n/a") == 1
    assert text.count("Maximum Cartesian gradient:         n/a") == 1
    assert text.count("Kinetic metric eigenvalue range:    n/a") == 1
    assert "Harmonic model:" not in text
    assert "## Warnings" not in text


def test_cartesian_unit_metric_is_reported_without_warning(tmp_path):
    path = tmp_path / "rr.txt"
    rr = make_rr(tmp_path)
    properties = PreparedTransitionProperties(
        np.zeros(3), np.zeros((3, 1)), np.zeros(3), np.zeros((3, 1)),
        np.zeros(6), np.zeros((6, 1)),
    )
    rr.add_state(
        PreparedVibronicState(
            HarmonicTransform([0.02], [0.02], [[1.0]], [0.0]),
            properties,
            0.08,
            diagnostics=HarmonicDiagnostics(0.018421, 2.731e-5, 1.0, 1.0),
        )
    )
    text = _contents(rr, path)
    assert "Maximum geometry displacement:      1.842100e-02 bohr" in text
    assert "Maximum Cartesian gradient:         2.731000e-05 Eh/bohr" in text
    assert "Kinetic metric eigenvalue range:    1.000 - 1.000" in text
    assert "[Warning]" not in text


def test_displacement_threshold_is_inclusive_and_mode_number_is_one_based(tmp_path):
    path = tmp_path / "rr.txt"
    rr = make_rr(tmp_path)
    _cook(rr, [-0.02, 0.02], [100.0, np.sqrt(500.0)])
    text = _contents(rr, path)
    assert "Maximum Huang–Rhys factor:          5.000 (mode 2) [Warning]" in text
    assert text.count("## Warnings") == 1
    assert text.count("### [Warning] Large vibrational displacement") == 1
    assert "higher vibrational excitations important" in text


@pytest.mark.parametrize(
    ("minimum", "maximum", "warned"),
    [
        (0.5, 2.0, False),
        (0.19, 2.0, True),
        (0.5, 5.1, True),
        (0.2, 1.0, True),
        (0.5, 5.0, True),
    ],
)
def test_metric_warning_uses_symmetric_factor_five_threshold(
    tmp_path, minimum, maximum, warned
):
    path = tmp_path / "rr.txt"
    rr = make_rr(tmp_path)
    _add_metric_state(rr, minimum, maximum)
    text = _contents(rr, path)
    assert "Kinetic metric eigenvalue range:" in text
    summary_line = text.split("Kinetic metric eigenvalue range:", 1)[1].splitlines()[0]
    assert (" [Warning]" in summary_line) == warned
    assert ("### [Warning] Large kinetic-metric variation" in text) == warned


def test_warning_collector_deduplicates_and_preserves_order(tmp_path):
    path = tmp_path / "rr.txt"
    rr = make_rr(tmp_path)
    rr.add_warning(
        "large_displacement", "Large vibrational displacement", "first"
    )
    rr.add_warning(
        "large_displacement", "Large vibrational displacement", "duplicate"
    )
    rr.add_warning(
        "large_kinetic_metric_variation", "Large kinetic-metric variation", "second"
    )
    assert rr.out_file.tell() > 0
    rr.out_file.flush()
    assert path.read_text().startswith("# ARIES resonance Raman calculation")
    text = _contents(rr, path)
    assert text.count("## Warnings") == 1
    assert text.count("### [Warning]") == 2
    assert text.index("Large vibrational displacement") < text.index(
        "Large kinetic-metric variation"
    )
    assert "first" in text
    assert "duplicate" not in text
    assert "second" in text


def test_both_warnings_are_at_the_end_after_local_markers(tmp_path):
    path = tmp_path / "rr.txt"
    rr = make_rr(tmp_path)
    _cook(rr, [0.02], [np.sqrt(500.0)])
    _add_metric_state(rr, 0.1, 6.0)
    text = _contents(rr, path)
    assert "Maximum Huang–Rhys factor:          5.000 (mode 1) [Warning]" in text
    assert "Kinetic metric eigenvalue range:    0.100 - 6.000 [Warning]" in text
    assert text.count("### [Warning]") == 2
    assert text.index("Large vibrational displacement") < text.index(
        "Large kinetic-metric variation"
    )
    assert text.rstrip().endswith(
        "The frozen harmonic coordinate description is strongly geometry dependent "
        "and should be interpreted with care."
    )


def test_close_does_not_mask_an_active_exception(tmp_path):
    path = tmp_path / "rr.txt"
    rr = make_rr(tmp_path)
    with pytest.raises(RuntimeError, match="original failure"):
        with rr:
            rr.add_warning("test", "Test warning", "details")
            raise RuntimeError("original failure")
    assert "## Warnings" in path.read_text()
