import numpy as np
import pytest

from aries.constants import kelvin_to_au
from aries.resonance_raman import ResonanceRaman
from aries.temperature.state_enumeration import (
    generate_temperature_transition_states,
    get_temperature_initial_states,
    maximum_state_population,
)
from aries.transition_results import transition_dtype


def make_temperature_rr(
    tmp_path,
    *,
    initial_state="0",
    final_state="1",
    temperature_order=None,
    temperature_min_percentage=None,
):
    rr = ResonanceRaman(
        do_optical_rotation=False,
        n_iter=16,
        integration_type="exponential",
        gamma=200,
        initial_state=initial_state,
        final_state=final_state,
        temperature=1.0 / kelvin_to_au,
        temperature_order=temperature_order,
        temperature_min_percentage=temperature_min_percentage,
        vibrational_progression=None,
        HT=False,
        incident_frequency=1.0,
        print_tensors=False,
        out_filename=str(tmp_path / "temperature_threshold.md"),
    )
    rr.all_input_data = [{"omega_initial": np.array([1.0, 2.0, 4.0])}]
    return rr


def test_maximum_population_uses_lowest_energy_assignment(tmp_path):
    rr = make_temperature_rr(tmp_path, temperature_min_percentage=10.0)
    try:
        frequencies = rr.all_input_data[0]["omega_initial"]
        assert maximum_state_population((1,), frequencies, rr.temperature) == pytest.approx(np.exp(-1.0))
        assert maximum_state_population((2,), frequencies, rr.temperature) == pytest.approx(np.exp(-2.0))
        assert maximum_state_population((1, 1), frequencies, rr.temperature) == pytest.approx(
            np.exp(-3.0)
        )
    finally:
        rr.close()


def test_threshold_without_order_stops_when_next_order_falls_below_limit(tmp_path):
    rr = make_temperature_rr(tmp_path, temperature_min_percentage=10.0)
    try:
        assert get_temperature_initial_states(
            rr.temperature_order, rr.temperature_min_percentage,
            rr.temperature, rr.all_input_data[0]["omega_initial"]
        ) == [(), (1,), (2,)]
    finally:
        rr.close()


def test_threshold_respects_temperature_order_cap(tmp_path):
    rr = make_temperature_rr(
        tmp_path,
        temperature_order=1,
        temperature_min_percentage=10.0,
    )
    try:
        assert get_temperature_initial_states(
            rr.temperature_order, rr.temperature_min_percentage,
            rr.temperature, rr.all_input_data[0]["omega_initial"]
        ) == [(), (1,)]
    finally:
        rr.close()


def test_temperature_min_percentage_must_be_between_zero_and_hundred(tmp_path):
    with pytest.raises(ValueError, match="temperature_min_percentage"):
        make_temperature_rr(tmp_path, temperature_min_percentage=0.0)


def test_temperature_without_state_enumeration_keeps_explicit_transition(
    tmp_path, monkeypatch
):
    rr = make_temperature_rr(tmp_path)
    transitions = np.zeros(1, dtype=transition_dtype(1))
    transitions["intensity"] = 1.0
    calls = []

    def fake_get_transitions(initial_state, final_state, max_modes):
        calls.append((initial_state, final_state, max_modes))
        return transitions

    monkeypatch.setattr(rr, "get_transitions", fake_get_transitions)

    try:
        result = rr.run()["resonance_Raman_transitions"]
        assert calls == [((0,), (1,), 1)]
        assert len(result) == 1
    finally:
        rr.close()


@pytest.mark.parametrize(
    ("initial_state", "transition", "expected"),
    [
        ((), (1,), [((0,), (1,))]),
        ((1,), (1,), [((1, 0), (1, 1)), ((1,), (2,))]),
        ((1,), (2,), [((1, 0), (1, 2)), ((1,), (3,))]),
        ((), (1, 1), [((0, 0), (1, 1))]),
        (
            (1,),
            (1, 1),
            [((1, 0, 0), (1, 1, 1)), ((1, 0), (2, 1))],
        ),
        ((), (-1,), []),
        (
            (2, 1),
            (-1,),
            [((2, 1), (2, 0)), ((2, 1), (1, 1))],
        ),
        ((2, 1), (), [((2, 1), (2, 1))]),
    ],
)
def test_generate_temperature_transition_states(
    initial_state, transition, expected
):
    assert generate_temperature_transition_states(initial_state, transition) == expected


def test_zero_delta_components_are_ignored():
    assert generate_temperature_transition_states((1,), (0, 1)) == (
        generate_temperature_transition_states((1,), (1,))
    )


@pytest.mark.parametrize(
    ("template_initial", "template_final", "expected_calls"),
    [
        (
            "0",
            "2",
            [
                ((0,), (2,), 2),
                ((1, 0), (1, 2), 2),
                ((1,), (3,), 2),
            ],
        ),
        (
            "1",
            "0",
            [
                ((1,), (0,), 1),
            ],
        ),
        (
            "0",
            "0",
            [
                ((), (), 1),
                ((1,), (1,), 1),
            ],
        ),
        (
            "0-0",
            "1-1",
            [
                ((0, 0), (1, 1), 3),
                ((1, 0, 0), (1, 1, 1), 3),
                ((1, 0), (2, 1), 3),
            ],
        ),
    ],
)
def test_temperature_loop_uses_requested_transition_pattern(
    tmp_path,
    monkeypatch,
    template_initial,
    template_final,
    expected_calls,
):
    rr = make_temperature_rr(
        tmp_path,
        initial_state=template_initial,
        final_state=template_final,
        temperature_order=1,
    )
    rr.all_input_data[0]["boltzmann_weights"] = np.exp(
        -rr.all_input_data[0]["omega_initial"] / rr.temperature
    )
    calls = []

    def fake_get_transitions(initial_state, final_state, max_modes):
        calls.append((initial_state, final_state, max_modes))
        transitions = np.zeros(1, dtype=transition_dtype(max_modes))
        transitions["intensity"] = 1.0
        transitions["weight"] = 1.0
        return transitions

    monkeypatch.setattr(rr, "get_transitions", fake_get_transitions)

    try:
        max_modes = rr.get_max_transition_modes()
        rr.temperature_loop(max_modes)
        assert calls == expected_calls
    finally:
        rr.close()


def test_temperature_loop_returns_empty_array_when_antistokes_is_unpopulated(
    tmp_path,
):
    rr = make_temperature_rr(
        tmp_path,
        initial_state="1",
        final_state="0",
        temperature_order=0,
    )
    rr.all_input_data[0]["boltzmann_weights"] = np.exp(
        -rr.all_input_data[0]["omega_initial"] / rr.temperature
    )

    try:
        result = rr.temperature_loop(rr.get_max_transition_modes())
        assert result.shape == (0,)
        assert result.dtype == transition_dtype(0)
    finally:
        rr.close()
