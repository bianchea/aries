import numpy as np
import pytest

from aries.resonance_raman import ResonanceRaman
from aries.temperature.preparation import prepare_temperature_trace_data
from tests.vibronic_helpers import state_from_standard_arrays


def make_test_data(n=3):
    rng = np.random.default_rng(12345)
    data1 = {
        "Duschinsky_matrix": np.eye(n),
        "Duschinsky_vector": rng.random(n) * 0.1,
        "zero_point_diff": 2.0 / 219474.63,
        "harmonic_energies_initial_state": np.array([1000.0, 1500.0, 2000.0]) / 219474.63,
        "harmonic_energies_target_state": np.array([950.0, 1450.0, 1950.0]) / 219474.63,
        "transition_dipole": np.array([1.0, 0.0, 0.0]),
        "transition_dipole_harmonic_derivative": rng.random((3, n)) * 0.01,
        "transition_magnetic_dipole": np.array([0.0, 1.0, 0.0]) * 1j,
        "transition_magnetic_dipole_derivative": rng.random((3, n)) * 0.01j,
        "transition_quadrupole": np.zeros(6),
        "transition_quadrupole_derivative": np.zeros((6, n)),
    }
    data2 = dict(data1)
    data2["zero_point_diff"] = 3.0 / 219474.63
    return data1, data2


def make_rr(
    out_filename,
    incident_frequency=None,
    temperature=None,
    HT=False,
    n_iter=1024,
    initial_state="0-0-0",
    final_state="1-0-0",
    raman_backend="auto",
    integration_type="exponential",
    integration_density=10.0,
):
    return ResonanceRaman(
        do_optical_rotation=False,
        n_iter=n_iter,
        integration_type=integration_type,
        integration_density=integration_density,
        gamma=200,
        initial_state=initial_state,
        final_state=final_state,
        temperature=temperature,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=HT,
        incident_frequency=incident_frequency,
        print_tensors=False,
        raman_backend=raman_backend,
        out_filename=out_filename,
    )


def test_summing_tensors(tmp_path):
    data1, data2 = make_test_data()

    rr_single = make_rr(str(tmp_path / "test_out1.md"), incident_frequency=2.0)
    rr_single.add_state(state_from_standard_arrays(data1))
    t_single1 = rr_single.run()["resonance_Raman_transitions"]

    rr_single2 = make_rr(str(tmp_path / "test_out2.md"), incident_frequency=2.0)
    rr_single2.add_state(state_from_standard_arrays(data2))
    t_single2 = rr_single2.run()["resonance_Raman_transitions"]

    rr_multi = make_rr(str(tmp_path / "test_out_multi.md"), incident_frequency=2.0)
    rr_multi.add_state(state_from_standard_arrays(data1))
    rr_multi.add_state(state_from_standard_arrays(data2))
    t_multi = rr_multi.run()["resonance_Raman_transitions"]

    assert np.allclose(t_single1["frequency"], t_multi["frequency"])

    sum_intensities = t_single1["intensity"] + t_single2["intensity"]

    diff = np.max(np.abs(sum_intensities - t_multi["intensity"]))
    assert diff > 1e-10, "Intensities should not simply sum, there should be cross terms!"


def test_multi_input_requires_explicit_incident_frequency(tmp_path):
    data1, data2 = make_test_data()

    rr_multi = make_rr(str(tmp_path / "test_out_multi_default.md"), incident_frequency=None)
    rr_multi.add_state(state_from_standard_arrays(data1))

    with pytest.raises(ValueError, match="explicit incident_frequency"):
        rr_multi.add_state(state_from_standard_arrays(data2))


def test_multi_input_is_order_independent_with_explicit_incident_frequency(tmp_path):
    data1, data2 = make_test_data()

    rr_12 = make_rr(str(tmp_path / "test_out_12.md"), incident_frequency=2.5)
    rr_12.add_state(state_from_standard_arrays(data1))
    rr_12.add_state(state_from_standard_arrays(data2))
    t_12 = rr_12.run()["resonance_Raman_transitions"]

    rr_21 = make_rr(str(tmp_path / "test_out_21.md"), incident_frequency=2.5)
    rr_21.add_state(state_from_standard_arrays(data2))
    rr_21.add_state(state_from_standard_arrays(data1))
    t_21 = rr_21.run()["resonance_Raman_transitions"]

    assert np.allclose(t_12["frequency"], t_21["frequency"])
    assert np.allclose(t_12["intensity"], t_21["intensity"])


def test_explicit_incident_frequency_matches_implicit_single_state_default(tmp_path):
    data1, _ = make_test_data()

    rr_implicit = make_rr(str(tmp_path / "test_out_implicit.md"), incident_frequency=None)
    rr_implicit.add_state(state_from_standard_arrays(data1))
    t_implicit = rr_implicit.run()["resonance_Raman_transitions"]

    rr_explicit = make_rr(str(tmp_path / "test_out_explicit.md"), incident_frequency=2.0)
    rr_explicit.add_state(state_from_standard_arrays(data1))
    t_explicit = rr_explicit.run()["resonance_Raman_transitions"]

    assert np.allclose(t_implicit["frequency"], t_explicit["frequency"])
    assert np.allclose(t_implicit["intensity"], t_explicit["intensity"])


def test_public_cauchy_rejects_multiple_input_states(tmp_path):
    data1, data2 = make_test_data()
    rr = make_rr(
        str(tmp_path / "test_multi_cauchy.md"),
        incident_frequency=2.5,
        temperature=300,
        HT=True,
        n_iter=2,
    )
    try:
        rr.add_state(state_from_standard_arrays(data1))
        rr.add_state(state_from_standard_arrays(data2))
        with pytest.raises(NotImplementedError, match="one resonant electronic state"):
            rr.run_temperature(
                temperature_method="cauchy",
                cauchy_points=8,
                cauchy_radius=0.25,
            )
    finally:
        rr.close()


def test_public_fourier_accepts_multiple_input_states(tmp_path):
    data1, data2 = make_test_data()
    rr = make_rr(
        str(tmp_path / "test_multi_fourier.md"),
        incident_frequency=2.5,
        temperature=300,
        HT=True,
        n_iter=2,
    )
    try:
        rr.add_state(state_from_standard_arrays(data1))
        rr.add_state(state_from_standard_arrays(data2))
        result = rr.run_temperature(
            temperature_method="fourier",
            fourier_backend="auto",
            fourier_points=3,
            fourier_step_fs=2.0,
            fourier_eta_fs=1.0,
            fourier_grid="full",
            workers=1,
        )
    finally:
        rr.close()

    assert result["temperature_method"] == "fourier"
    assert result["fourier_backend"] == "dense"
    assert np.all(np.isfinite(result["activity"]))
    assert np.all(np.isfinite(result["intensity"]))

def test_cauchy_ht_accepts_sinh_time_grid(tmp_path):
    rr = make_rr(
        str(tmp_path / "test_sinh_mehler.md"),
        incident_frequency=25000.0,
        temperature=300,
        HT=True,
        n_iter=4,
        initial_state="0",
        final_state="1",
        integration_type="sinh",
        integration_density=2.0,
    )
    try:
        from aries.vibrational.harmonic import HarmonicTransform
        from aries.vibrational.state import PreparedVibronicState
        from aries.transition_properties import PreparedTransitionProperties

        transform = HarmonicTransform(
            [1000.0 / 219474.63], [1030.0 / 219474.63], [[1.0]], [0.16]
        )
        properties = PreparedTransitionProperties(
            np.array([1.0, 0.3, -0.2], dtype=complex),
            np.array([[0.02], [-0.01], [0.005]], dtype=complex),
            np.zeros(3, dtype=complex), np.zeros((3, 1), dtype=complex),
            np.zeros(6), np.zeros((6, 1)),
        )
        rr.add_state(PreparedVibronicState(transform, properties, 30000.0 / 219474.63))
        traced = prepare_temperature_trace_data(
            rr,
            rr.all_input_data[0],
        )
        assert len(traced["prefactor"]) > rr.n_iter

        result = rr.run_temperature(
            temperature_method="cauchy",
            cauchy_points=8,
            cauchy_radius=0.25,
        )
    finally:
        rr.close()

    assert np.all(np.isfinite(result["activity"]))
    assert np.all(np.isfinite(result["intensity"]))
