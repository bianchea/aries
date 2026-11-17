import subprocess
import sys

import numpy as np
import pytest

from aries.resonance_raman import ResonanceRaman, _build_ht_derivatives
from aries.temperature.runner import TemperatureOptions
from aries.transition_properties import PreparedTransitionProperties
from aries.vibrational.cartesian import transform_from_cartesian_modes
from aries.vibrational.harmonic import (
    HarmonicTransform,
    harmonic_curvatures,
    harmonic_relaxation_energy,
    harmonic_stationary_shift,
    recenter_harmonic_transform,
    target_gap_derivative,
)
from aries.vibrational.state import HarmonicDiagnostics, maximum_atomic_gradient


def make_rr(tmp_path, *, ht=False, temperature=0.0, optical_rotation=False):
    return ResonanceRaman(
        do_optical_rotation=optical_rotation,
        n_iter=3,
        integration_type="exponential",
        gamma=100,
        initial_state="0",
        final_state="1",
        temperature=temperature,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=ht,
        incident_frequency=12000.0,
        print_tensors=False,
        raman_backend="direct",
        out_filename=str(tmp_path / "rr.txt"),
    )


def properties(n, ht=False):
    return PreparedTransitionProperties(
        np.array([1.0, 0.2, -0.1]),
        np.full((3, n), 0.005 if ht else 0.0),
        np.zeros(3),
        np.zeros((3, n)),
        np.zeros(6),
        np.zeros((6, n)),
    )


def test_transform_round_trip_and_portable_convention(tmp_path):
    t = HarmonicTransform.from_arrays(
        [0.005, 0.006], [0.007, 0.008], [[1.1, 0.2], [-0.05, 0.85]], [0.2, -0.1]
    )
    inverse = t.inverse()
    q = np.array([0.3, -0.4])
    np.testing.assert_allclose(inverse.J @ (t.J @ q + t.K) + inverse.K, q, atol=1e-15)
    np.testing.assert_allclose(inverse.inverse().J, t.J, atol=1e-15)
    assert t.orthogonality_residual > 0.1
    assert t.abs_det_J != pytest.approx(1.0)
    assert not t.J.flags.writeable
    path = tmp_path / "transform.npz"
    t.to_npz(path)
    restored = HarmonicTransform.from_npz(path)
    np.testing.assert_array_equal(restored.J, t.J)
    assert restored.convention == "Q_initial = J @ Q_target + K"
    np.savez(path, **(t.to_arrays() | {"convention": "opposite"}))
    with pytest.raises(ValueError, match="convention"):
        HarmonicTransform.from_npz(path)


@pytest.mark.parametrize(
    "J",
    [[[0.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1e-14]], [[np.nan, 0.0], [0.0, 1.0]]],
)
def test_invalid_transform_is_rejected(J):
    with pytest.raises(ValueError):
        HarmonicTransform([0.1, 0.2], [0.1, 0.2], J, [0.0, 0.0])


def test_harmonic_diagnostics_validation_and_gradient_shapes():
    diagnostics = HarmonicDiagnostics(
        0.2, 0.03, 0.5, 2.0
    )
    assert diagnostics.maximum_geometry_displacement == 0.2
    assert np.isnan(HarmonicDiagnostics().minimum_metric_eigenvalue)
    with pytest.raises(ValueError, match="both be finite or both be NaN"):
        HarmonicDiagnostics(minimum_metric_eigenvalue=1.0)
    with pytest.raises(ValueError, match="positive and ordered"):
        HarmonicDiagnostics(minimum_metric_eigenvalue=2.0, maximum_metric_eigenvalue=1.0)
    with pytest.raises(ValueError, match="finite or NaN"):
        HarmonicDiagnostics(maximum_gradient=np.inf)
    with pytest.raises(ValueError, match="nonnegative"):
        HarmonicDiagnostics(maximum_geometry_displacement=-1.0)

    grad = np.array([[3.0, 0.0], [4.0, 0.0], [0.0, 2.0]])
    assert maximum_atomic_gradient(grad, 2) == pytest.approx(5.0)
    assert maximum_atomic_gradient(grad.T, 2) == pytest.approx(5.0)
    assert maximum_atomic_gradient(grad.T.reshape(-1), 2) == pytest.approx(5.0)
    assert maximum_atomic_gradient(None, 2) == 0.0


def test_cartesian_builder_uses_existing_direction():
    angle = 0.3
    initial = np.eye(3)[:, :2]
    target = initial @ np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    displacement = np.array([0.2, -0.1, 0.05])
    t = transform_from_cartesian_modes(
        [0.1, 0.2], [0.3, 0.4], initial, target, displacement
    )
    np.testing.assert_array_equal(t.J, initial.T @ target)
    np.testing.assert_array_equal(t.K, initial.T @ displacement)


def test_nonorthogonal_ht_derivatives_use_inverse_direction():
    J = np.array([[1.1, 0.2], [-0.05, 0.85]])
    derivative = np.array([[0.2, 0.3], [-0.1, 0.4], [0.6, -0.2]])
    result = _build_ht_derivatives(
        {"J": J},
        derivative,
        np.zeros((3, 2)),
        np.zeros((6, 2)),
        False,
    )
    np.testing.assert_allclose(result["ddip"] @ J, derivative, atol=1e-15)
    assert not np.allclose(result["ddip"], derivative @ J.T)


def test_harmonic_target_gap_derivative_matches_nonorthogonal_finite_difference():
    J = np.array([[1.10, 0.20], [-0.05, 0.85]])
    K = np.array([0.3, -0.2])
    omega_i = np.array([-0.7, 1.2])
    omega_f = np.array([0.8, 0.9])
    gi = np.array([0.13, -0.21])
    gf = np.array([-0.07, 0.19])
    transform = HarmonicTransform(omega_i, omega_f, J, K)

    def gap(qf):
        qi = J @ qf + K
        vi = gi @ qi + 0.5 * np.sum(harmonic_curvatures(omega_i) * qi**2)
        vf = gf @ qf + 0.5 * np.sum(harmonic_curvatures(omega_f) * qf**2)
        return vf - vi

    step = 1e-6
    finite_difference = np.array([
        (gap(np.eye(2)[i] * step) - gap(-np.eye(2)[i] * step)) / (2 * step)
        for i in range(2)
    ])
    result = target_gap_derivative(transform, gi, gf)
    np.testing.assert_allclose(result, finite_difference, rtol=1e-9, atol=1e-10)
    assert not np.allclose(result, gf - np.linalg.solve(J.T, gi + omega_i**2 * K))
    assert not np.allclose(result, gf - J @ (gi + omega_i**2 * K))


def test_stationary_target_gap_derivative_is_initial_harmonic_restoring_force():
    transform = HarmonicTransform(
        [0.4, -0.8], [0.6, 0.7], [[1.10, 0.20], [-0.05, 0.85]], [0.3, -0.2]
    )
    expected = -transform.J.T @ (
        harmonic_curvatures(transform.omega_initial) * transform.K
    )
    np.testing.assert_allclose(target_gap_derivative(transform), expected)


def test_signed_curvature_stationary_shift_and_relaxation_energy():
    frequencies = np.array([0.5, -0.25])
    gradient = np.array([0.1, -0.05])
    curvature = np.array([0.25, -0.0625])
    shift = -gradient / curvature
    np.testing.assert_array_equal(harmonic_curvatures(frequencies), curvature)
    np.testing.assert_allclose(harmonic_stationary_shift(frequencies, gradient), shift)
    np.testing.assert_allclose(
        harmonic_relaxation_energy(frequencies, gradient), 0.5 * gradient @ shift
    )


def test_zero_curvature_is_accepted_only_for_zero_gradient():
    np.testing.assert_allclose(
        harmonic_stationary_shift([0.0, 0.4], [0.0, 0.08]), [0.0, -0.5]
    )
    with pytest.raises(ValueError, match="negligible curvature and nonzero gradient"):
        harmonic_stationary_shift([0.0], [1e-4])


def test_recentering_applies_raw_affine_coordinate_relation():
    raw = HarmonicTransform(
        [0.5, 0.7], [0.4, 0.8], [[1.1, 0.2], [-0.1, 0.9]], [0.3, -0.2]
    )
    di = np.array([0.1, -0.05])
    df = np.array([-0.2, 0.07])
    canonical = recenter_harmonic_transform(raw, di, df)
    np.testing.assert_allclose(canonical.J, raw.J)
    np.testing.assert_allclose(canonical.K, raw.K + raw.J @ df - di)


def test_user_arrays_run_without_molecular_data(tmp_path):
    from aries.vibrational.state import PreparedVibronicState

    rr = make_rr(tmp_path, ht=True)
    try:
        transform = HarmonicTransform([0.005], [0.006], [[1.3]], [0.3])
        rr.add_state(PreparedVibronicState(transform, properties(1, True), 0.08))
        result = rr.run()
        assert "resonance_Raman_transitions" in result
        np.testing.assert_array_equal(rr.all_input_data[-1]["J"], transform.J)
        np.testing.assert_array_equal(rr.all_input_data[-1]["K"], transform.K)
    finally:
        rr.close()


def test_prepared_state_is_the_engine_ingestion_path(tmp_path):
    from aries.vibrational import PreparedVibronicState

    transform = HarmonicTransform(
        [0.005, 0.006],
        [0.007, 0.008],
        [[1.1, 0.2], [-0.05, 0.85]],
        [0.2, -0.1],
    )
    prepared = properties(2, True)
    rr = make_rr(tmp_path, ht=True, temperature=300.0, optical_rotation=True)
    try:
        rr.add_state(PreparedVibronicState(transform, prepared, 0.08))
        assert len(rr.all_input_data) == 1
        np.testing.assert_array_equal(rr.all_input_data[-1]["J"], transform.J)
        np.testing.assert_array_equal(rr.all_input_data[-1]["K"], transform.K)
        np.testing.assert_array_equal(rr.all_input_data[-1]["dip"], prepared.dipole)
        np.testing.assert_allclose(
            rr.all_input_data[-1]["ddip"],
            np.linalg.solve(transform.J.T, prepared.dipole_derivative.T).T,
        )
        result = rr.run()["resonance_Raman_transitions"]
        assert result.dtype.names is not None
    finally:
        rr.close()


def test_base_import_and_user_transform_do_not_import_geometric():
    source = """
import sys
import numpy as np
class Block:
    def find_spec(self, name, *args):
        if name == "geometric" or name.startswith("geometric."):
            raise ImportError("geometric deliberately unavailable")
sys.meta_path.insert(0,Block())
import aries
from aries.transition_properties import PreparedTransitionProperties
from aries.vibrational.harmonic import HarmonicTransform
from aries.vibrational.state import PreparedVibronicState
from aries.vibrational.cartesian import build_cartesian_vibronic_state
from tests.test_harmonic_transform import make_rr
import tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as directory:
    rr = make_rr(Path(directory))
    try:
        transform = HarmonicTransform([.005],[.006],[[1.3]],[.2])
        properties = PreparedTransitionProperties(
            np.array([1.0, .2, -.1]), np.zeros((3, 1)), np.zeros(3),
            np.zeros((3, 1)), np.zeros(6), np.zeros((6, 1)),
        )
        rr.add_state(PreparedVibronicState(transform, properties, .08))
        rr.run()
    finally:
        rr.close()

with tempfile.TemporaryDirectory() as directory:
    rr = make_rr(Path(directory))
    try:
        state = build_cartesian_vibronic_state(
            np.zeros((3, 1)), np.zeros((3, 1)), [1.0],
            np.array([[1.0], [0.0], [0.0]]), [1000.0], .08,
            np.array([1.0, .2, -.1]), np.zeros((3, 1)),
            np.zeros(3), np.zeros((3, 1)), np.zeros(6), np.zeros((6, 1)),
            include_ht=True, L_target=np.array([[1.0], [0.0], [0.0]]),
            freqs_target=[1000.0],
        )
        rr.add_state(state)
        rr.run()
    finally:
        rr.close()
assert not any(name.startswith("geometric") for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", source], check=True)


def test_temperature_auto_and_explicit_independent_mode_policy(tmp_path):
    from aries.temperature.runner import run_temperature

    rr = make_rr(tmp_path)
    try:
        t = HarmonicTransform(
            [0.005, 0.006], [0.006, 0.007], [[1.1, 0.2], [-0.05, 0.85]], [0.2, -0.1]
        )
        from aries.vibrational.state import PreparedVibronicState

        rr.add_state(PreparedVibronicState(t, properties(2), 0.08))
        result = run_temperature(
            rr,
            TemperatureOptions(
                method="fourier", backend="auto", fourier_points=5, eta_fs=0.5
            ),
        )
        assert result["fourier_backend"] == "dense"
        assert result["tau_window"] == "lorentzian"
        assert result["tau_window_width_cm"] == pytest.approx(10.0)
        for method in ("fourier", "cauchy"):
            with pytest.raises(ValueError, match="coupled J"):
                run_temperature(
                    rr,
                    TemperatureOptions(
                        method=method,
                        backend="factorized",
                        fourier_points=5,
                        eta_fs=0.5,
                    ),
                )
        with pytest.warns(RuntimeWarning, match="discards off-diagonal"):
            approximate = run_temperature(
                rr,
                TemperatureOptions(
                    method="fourier",
                    backend="factorized",
                    fourier_points=5,
                    eta_fs=0.5,
                    allow_independent_mode_approximation=True,
                ),
            )
        assert approximate["fourier_backend"] == "factorized"
    finally:
        rr.close()
