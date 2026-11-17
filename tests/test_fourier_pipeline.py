import numpy as np
import pytest

from aries.temperature.fourier import (
    TauCorrelationBundle,
    factorized_correlation,
    final_tau_marker,
    final_tau_markers,
    finalize_tau_fft,
    partition_function_from_boltzmann,
)
from aries.temperature.fourier.core import (
    build_tau_grid_plan,
    fft_tau_correlation,
    validate_tau_grid_and_shifts,
)
from aries.temperature.fourier.dense.thermal_markers import (
    build_thermal_marker_batch,
)
from aries.resonance_raman import ResonanceRaman


@pytest.mark.parametrize("points", [5, 6])
def test_positive_grid_reconstruction_matches_analytic_hermitian_signal(points):
    plan = build_tau_grid_plan(points, 2.0, "positive")
    frequency = 0.0037
    positive = np.exp(-1j * frequency * plan.evaluated_grid)
    restored = plan.restore(positive)
    expected = np.exp(-1j * frequency * plan.full_grid)

    np.testing.assert_allclose(restored, expected, rtol=1.0e-14, atol=1.0e-14)


def test_common_tau_finalizer_supports_incident_frequency_batch_axis():
    plan = build_tau_grid_plan(8, 2.0, "full")
    first = np.exp(-0.002j * plan.full_grid)
    raw = np.stack((first, 0.4 * first, -0.2j * first))
    result = finalize_tau_fft(
        TauCorrelationBundle(raw_correlation=raw, partition_function=2.0),
        plan,
        eta=0.0,
    )

    assert result["raw_correlation_tau"].shape == (3, 8)
    assert result["activity_complex"].shape == (3, 8)
    for index in range(3):
        _, _, expected = fft_tau_correlation(raw[index], plan.full_grid)
        np.testing.assert_allclose(result["activity_complex"][index], expected / 2.0)


def test_common_finalizer_normalizes_primary_and_component_channels():
    plan = build_tau_grid_plan(8, 2.0, "full")
    raw = np.exp(-0.002j * plan.evaluated_grid)
    component = 0.25 * raw
    result = finalize_tau_fft(
        TauCorrelationBundle(
            raw_correlation=raw,
            partition_function=2.0,
            components={"reference": component},
        ),
        plan,
        eta=0.0,
        window_kind="lorentzian",
        window_width_cm=10.0,
    )

    assert result["tau_window_values"].shape == raw.shape
    np.testing.assert_allclose(result["correlation_tau"], raw / 2.0)
    np.testing.assert_allclose(
        result["correlation_tau_reference"],
        component / 2.0,
    )
    assert result["temperature_method"] == "fourier"
    assert result["fourier_backend"] == "factorized"
    assert "activity_reference_complex" in result


def test_tau_inputs_are_validated_at_the_function_boundary():
    tau_grid, shifts = validate_tau_grid_and_shifts([0.0, 1.0], 0.25)
    assert tau_grid.dtype == float
    np.testing.assert_array_equal(shifts, [0.0])

    with pytest.raises(ValueError, match="one-dimensional evaluated grid"):
        validate_tau_grid_and_shifts([], 0.25)
    single_tau, _ = validate_tau_grid_and_shifts([0.0], 0.25)
    np.testing.assert_array_equal(single_tau, [0.0])
    with pytest.raises(ValueError, match="eta must be non-negative"):
        validate_tau_grid_and_shifts([0.0, 1.0], -0.25)


def test_dense_and_factorized_use_same_final_tau_marker_convention():
    omega = np.array([0.7, 1.1])
    tau = np.array([0.0, 0.3, 0.8])
    eta = 0.2
    common = final_tau_markers(omega, tau, eta)
    dense = build_thermal_marker_batch(
        omega,
        beta=4.0,
        eta=eta,
        tau=tau,
    )

    np.testing.assert_allclose(dense.z_final, common)
    np.testing.assert_allclose(final_tau_marker(omega, tau[1], eta), common[1])


def test_shared_partition_function_uses_per_mode_boltzmann_factors():
    boltzmann = np.array([0.0, 0.2, 0.4])
    expected = np.prod(1.0 / (1.0 - boltzmann))

    assert partition_function_from_boltzmann(boltzmann) == pytest.approx(expected)




def test_factorized_model_rejects_dense_state_bundle():
    with pytest.raises(ValueError, match="prepared traced-mode data"):
        factorized_correlation(
            {"omega_initial": np.ones(1), "states": [{}]},
            tau_grid=np.arange(5.0),
            eta=1.0,
        )


@pytest.mark.parametrize("method", ["tau-fc-fft", "dense-tau-fft", "tau-fft"])
def test_removed_temperature_methods_are_rejected(method):
    rr = object.__new__(ResonanceRaman)
    rr.all_input_data = [{}]
    with pytest.raises(ValueError, match="temperature_method must be"):
        rr.run_temperature(temperature_method=method)
