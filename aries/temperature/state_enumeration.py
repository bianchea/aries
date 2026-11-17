"""Boltzmann-state enumeration for selected finite-temperature transitions."""

from itertools import permutations

import numpy as np


def _initial_states_grouped_by_order(order):
    states = [[] for _ in range(order + 1)]
    states[0] = [()]
    for total in range(1, order + 1):
        current = []
        for quanta in range(1, total + 1):
            current.extend(
                tuple(sorted((quanta,) + state, reverse=True))
                for state in states[total - quanta]
            )
        states[total] = sorted(set(current), reverse=True)
    return states


def generate_temperature_transition_states(initial_state, transition):
    """Apply signed changes to distinct occupied or initially empty modes.

    Occupations are represented as sorted multisets, so equivalent assignments
    of identical vibrational modes are evaluated only once.
    """
    initial_state = tuple(initial_state)
    transition = tuple(delta for delta in transition if delta != 0)
    if not transition:
        return [(initial_state, initial_state)]

    occupations = initial_state + (0,) * len(transition)
    state_pairs = set()
    for slots in permutations(range(len(occupations)), len(transition)):
        final_state = list(occupations)
        for slot, delta in zip(slots, transition):
            final_state[slot] += delta
        if any(quanta < 0 for quanta in final_state):
            continue
        occupation_pairs = sorted(
            ((i, f) for i, f in zip(occupations, final_state) if i or f),
            reverse=True,
        )
        state_pairs.add(
            (
                tuple(i for i, _ in occupation_pairs),
                tuple(f for _, f in occupation_pairs),
            )
        )
    return sorted(state_pairs, reverse=True)


def maximum_state_population(initial_state, frequencies_au, temperature_au):
    """Return the largest population attainable by assigning a class to modes.

    Occupations are paired with the lowest frequencies first, which maximizes
    the Boltzmann population.  The screening policy retains the whole class if
    at least one assignment meets the requested population threshold.
    """
    if temperature_au is None:
        raise ValueError(
            "Please define a temperature when using temperature_order or "
            "temperature_min_percentage"
        )
    temperature_au = float(temperature_au)
    if temperature_au < 0.0 or not np.isfinite(temperature_au):
        raise ValueError("temperature_au must be finite and non-negative")
    frequencies = np.asarray(frequencies_au, dtype=float)
    if frequencies.ndim != 1 or not np.all(np.isfinite(frequencies)) or np.any(frequencies <= 0.0):
        raise ValueError("harmonic frequencies must be a finite positive vector")
    frequencies = np.sort(frequencies)
    if len(initial_state) > len(frequencies):
        return 0.0
    if not initial_state:
        return 1.0
    if temperature_au == 0.0:
        return 0.0
    energy = sum(
        quanta * frequencies[index]
        for index, quanta in enumerate(sorted(initial_state, reverse=True))
    )
    return float(np.exp(-energy / temperature_au))


def get_temperature_initial_states(
    temperature_order, minimum_percentage, temperature_au, frequencies_au
):
    """Enumerate thermally eligible occupation classes in increasing order."""
    if temperature_order is None and minimum_percentage is None:
        raise ValueError(
            "Please define either temperature_order or temperature_min_percentage"
        )
    if temperature_au is None:
        raise ValueError(
            "Please define a temperature when using temperature_order or "
            "temperature_min_percentage"
        )

    def eligible(states):
        if minimum_percentage is None:
            return list(states)
        threshold = minimum_percentage / 100.0
        return [
            state
            for state in states
            if maximum_state_population(state, frequencies_au, temperature_au)
            >= threshold
        ]

    if temperature_order is not None:
        result = []
        for states in _initial_states_grouped_by_order(temperature_order):
            retained = eligible(states)
            if minimum_percentage is not None and not retained:
                break
            result.extend(retained)
        return result

    result = [()]
    order = 1
    while True:
        retained = eligible(_initial_states_grouped_by_order(order)[order])
        if not retained:
            return result
        result.extend(retained)
        order += 1


def partition_function(omega, temperature):
    """Harmonic partition function with the zero-point factor removed."""
    omega = np.asarray(omega, dtype=float)
    if omega.ndim != 1 or not np.all(np.isfinite(omega)) or np.any(omega <= 0.0):
        raise ValueError("harmonic frequencies must be a finite positive vector")
    temperature = float(temperature)
    if not np.isfinite(temperature) or temperature < 0.0:
        raise ValueError("temperature must be finite and non-negative")
    if temperature == 0.0:
        return 1.0
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        beta_omega = omega / temperature
        log_partition = -np.sum(np.log(-np.expm1(-beta_omega)))
    if not np.isfinite(log_partition):
        raise ValueError("harmonic partition function is not finite")
    if log_partition > np.log(np.finfo(float).max):
        raise OverflowError("harmonic partition function exceeds floating-point range")
    return float(np.exp(log_partition))


def enumerated_state_weight(initial_state, boltzmann_weights):
    """Sum the weights of distinct mode assignments for one occupation class."""
    raw_state = tuple(initial_state)
    initial_state = tuple(int(value) for value in raw_state)
    if any(value != integer for value, integer in zip(raw_state, initial_state)):
        raise ValueError("occupation classes must contain integers")
    weights = np.asarray(boltzmann_weights, dtype=float)
    if weights.ndim != 1 or not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("Boltzmann weights must be a finite non-negative vector")
    if not initial_state:
        return 1.0
    if any(value <= 0 for value in initial_state):
        raise ValueError("occupation classes must contain positive integers")

    occupations, required = np.unique(initial_state, return_counts=True)
    if int(np.sum(required)) > weights.size:
        return 0.0
    required = tuple(int(value) for value in required)
    zero = (0,) * len(required)
    partial = {zero: 1.0}

    # Each physical mode is used at most once: leave it unoccupied or assign
    # exactly one of the distinct positive occupation values.  Count vectors
    # make repeated occupations (for example (2, 1, 1)) unambiguous.
    for mode_weight in weights:
        updated = partial.copy()
        for counts, subtotal in partial.items():
            for index, occupation in enumerate(occupations):
                if counts[index] == required[index]:
                    continue
                next_counts = list(counts)
                next_counts[index] += 1
                next_counts = tuple(next_counts)
                updated[next_counts] = updated.get(next_counts, 0.0) + (
                    subtotal * mode_weight**int(occupation)
                )
        partial = updated
    return float(partial.get(required, 0.0))
