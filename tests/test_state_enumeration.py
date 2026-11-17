from itertools import permutations

import numpy as np
import pytest

from aries.constants import kelvin_to_au
from aries.resonance_raman import ResonanceRaman
from aries.temperature.state_enumeration import (
    enumerated_state_weight,
    get_temperature_initial_states,
    partition_function,
)


def brute_force_class_weight(occupation_class, boltzmann):
    """Independent small-system reference over distinct occupation vectors."""
    assignments = set(permutations(occupation_class + (0,) * (len(boltzmann) - len(occupation_class))))
    return sum(
        np.prod(np.asarray(boltzmann) ** np.asarray(assignment))
        for assignment in assignments
    )


@pytest.mark.parametrize(
    ("occupation_class", "weights", "expected"),
    [
        ((), (0.2, 0.4), 1.0),
        ((1,), (0.2, 0.4), 0.6),
        ((2,), (0.2, 0.4), 0.20),
        ((1, 1), (0.2, 0.4), 0.08),
        ((2, 1), (0.2, 0.4), 0.048),
    ],
)
def test_enumerated_state_weight(occupation_class, weights, expected):
    assert enumerated_state_weight(occupation_class, weights) == pytest.approx(expected)


def test_repeated_occupation_class_matches_distinct_assignment_reference():
    weights = np.array([0.15, 0.35, 0.6, 0.8])
    for occupation_class in ((2, 1, 1), (2, 2, 1), (3,), (1, 1, 1, 1)):
        actual = enumerated_state_weight(occupation_class, weights)
        expected = brute_force_class_weight(occupation_class, tuple(weights))
        assert actual == pytest.approx(expected, rel=1e-14)


def test_randomized_occupation_classes_match_brute_force():
    rng = np.random.default_rng(412)
    classes = ((1,), (2,), (1, 1), (2, 1), (3, 1), (2, 2, 1))
    for n_modes in range(2, 6):
        weights = rng.uniform(0.01, 0.9, size=n_modes)
        for occupation_class in classes:
            expected = (
                brute_force_class_weight(occupation_class, tuple(weights))
                if len(occupation_class) <= n_modes
                else 0.0
            )
            assert enumerated_state_weight(occupation_class, weights) == pytest.approx(
                expected, rel=2e-14, abs=1e-16
            )


def test_class_larger_than_mode_count_has_zero_weight():
    assert enumerated_state_weight((2, 1, 1), [0.2, 0.4]) == 0.0


def test_order_three_selected_and_full_harmonic_partitions():
    boltzmann = np.array([0.2, 0.4])
    omega = -np.log(boltzmann)
    selected_classes = get_temperature_initial_states(3, None, 1.0, omega)
    selected = sum(
        enumerated_state_weight(state, boltzmann) for state in selected_classes
    )
    full = partition_function(omega, 1.0)
    assert selected == pytest.approx(2.0)
    assert full == pytest.approx(2.0833333333333335)
    assert selected / full == pytest.approx(0.96)


def test_harmonic_partition_is_stable_at_zero_and_low_temperature():
    omega = np.array([1.0e-4, 0.5, 2.0])
    assert partition_function(omega, 0.0) == 1.0
    assert partition_function(omega, 1.0e-12) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="positive"):
        partition_function([1.0, 0.0], 1.0)
    with pytest.raises(ValueError, match="non-negative"):
        partition_function([1.0], -1.0)


def test_temperature_loop_uses_selected_state_partition_once(tmp_path, monkeypatch):
    rr = ResonanceRaman(
        do_optical_rotation=False,
        n_iter=4,
        gamma=200,
        initial_state="0",
        final_state="0",
        temperature=1.0 / kelvin_to_au,
        temperature_order=3,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=False,
        incident_frequency=20000.0,
        print_tensors=False,
        out_filename=str(tmp_path / "thermal.md"),
    )
    boltzmann = np.array([0.2, 0.4])
    rr.all_input_data = [
        {
            "omega_initial": -np.log(boltzmann),
            "boltzmann_weights": boltzmann,
        }
    ]

    def unit_intensity_transition(initial_state, final_state, max_modes):
        from aries.transition_results import transition_dtype

        record = np.zeros(1, dtype=transition_dtype(max_modes))
        record["intensity"] = 3.0
        record["weight"] = enumerated_state_weight(initial_state, boltzmann)
        record["n_modes"] = len(initial_state)
        return record

    monkeypatch.setattr(rr, "get_transitions", unit_intensity_transition)
    try:
        result = rr.temperature_loop(rr.get_max_transition_modes())
        assert rr.selected_state_partition_function == pytest.approx(2.0)
        assert rr.full_harmonic_partition_function == pytest.approx(2.0833333333333335)
        assert np.sum(result["intensity"] * result["weight"]) == pytest.approx(3.0)
    finally:
        rr.close()


def test_real_order_three_fcht_enumeration_weights_each_transition_once(tmp_path):
    from aries.input_preparation import prepare_standard_state

    temperature = 300.0 * kelvin_to_au
    boltzmann = np.array([0.2, 0.4])
    omega = -np.log(boltzmann) * temperature
    prepared = prepare_standard_state(
        {
            "Duschinsky_matrix": np.array([[1.05, 0.08], [0.02, 0.95]]),
            "Duschinsky_vector": np.array([0.1, -0.08]),
            "zero_point_diff": np.array(0.08),
            "harmonic_energies_initial_state": omega,
            "harmonic_energies_target_state": omega * np.array([1.02, 0.98]),
            "transition_dipole": np.array([1.0, 0.2, 0.1]),
            "transition_dipole_harmonic_derivative": np.array(
                [[0.1 + 0.03j, 0.04], [0.02j, 0.06], [0.03, -0.02j]]
            ),
            "transition_magnetic_dipole": np.zeros(3, dtype=complex),
            "transition_magnetic_dipole_derivative": np.zeros((3, 2), dtype=complex),
            "transition_quadrupole": np.zeros(6),
            "transition_quadrupole_derivative": np.zeros((6, 2)),
        }
    )
    rr = ResonanceRaman(
        do_optical_rotation=False,
        n_iter=8,
        integration_type="exponential",
        gamma=200.0,
        initial_state="0",
        final_state="1",
        temperature=300.0,
        temperature_order=3,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=True,
        incident_frequency=20000.0,
        print_tensors=False,
        raman_backend="direct",
        out_filename=str(tmp_path / "real_order_three.md"),
    )
    try:
        rr.add_state(prepared)
        records = rr.run()["resonance_Raman_transitions"]
        classes = get_temperature_initial_states(3, None, rr.temperature, omega)
        selected = sum(
            enumerated_state_weight(state, boltzmann) for state in classes
        )
        assert selected == pytest.approx(2.0, rel=1e-13)
        assert rr.selected_state_partition_function == pytest.approx(selected)
        assert rr.full_harmonic_partition_function == pytest.approx(2.0833333333333335)
        assert rr.retained_population_fraction == pytest.approx(0.96)
        assert records.size > 0
        for record in records:
            count = int(record["n_modes"])
            modes = record["mode_indices"][:count]
            initial = record["initial_quanta"][:count]
            raw_weight = np.prod(boltzmann[modes] ** initial)
            assert float(record["weight"]) == pytest.approx(
                raw_weight / selected, rel=2e-11, abs=1e-15
            )
            assert np.isfinite(float(record["intensity"]))
            assert float(record["weight"]) * selected == pytest.approx(raw_weight)
    finally:
        rr.close()
