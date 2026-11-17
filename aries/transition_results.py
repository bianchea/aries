"""Structured output records for resolved vibrational transitions."""

import numpy as np

from .constants import cm_1_to_au


def transition_dtype(max_modes):
    return np.dtype(
        [
            ("frequency", np.float64),
            ("incident_frequency", np.float64),
            ("incident_wavelength", np.float64),
            ("intensity", np.float64),
            ("weight", np.float64),
            ("n_modes", np.int32),
            ("mode_indices", np.int32, (max_modes,)),
            ("initial_quanta", np.int32, (max_modes,)),
            ("final_quanta", np.int32, (max_modes,)),
        ],
        align=True,
    )


def frequency_and_weight(
    input_data, trans_indices, initial_state, final_state, temperature
):
    frequency = 0.0
    weight = 1.0
    for index, mode in enumerate(trans_indices):
        frequency += input_data["omega_initial"][mode] * (
            final_state[index] - initial_state[index]
        )
        if temperature is not None:
            weight *= input_data["boltzmann_weights"][mode] ** initial_state[index]
    return frequency, weight


def populate_transition_record(
    transitions,
    trans_indices,
    initial_state,
    final_state,
    frequency,
    intensity,
    weight,
    incident_frequency,
    record_index=None,
):
    index = trans_indices if record_index is None else record_index
    record = transitions[index]
    record["frequency"] = frequency / cm_1_to_au
    record["incident_frequency"] = incident_frequency
    record["incident_wavelength"] = 1.0e7 / incident_frequency
    record["intensity"] = intensity
    record["weight"] = weight
    record["n_modes"] = len(trans_indices)
    if len(trans_indices) > 0:
        record["mode_indices"][: len(trans_indices)] = trans_indices
        record["initial_quanta"][: len(trans_indices)] = initial_state
        record["final_quanta"][: len(trans_indices)] = final_state


def format_transition_assignment(record):
    """Format the mode occupations stored in one resolved transition record."""
    count = int(record["n_modes"])
    assignments = zip(
        record["mode_indices"][:count],
        record["initial_quanta"][:count],
        record["final_quanta"][:count],
    )
    return ",".join(
        f"mode {int(mode) + 1}: {int(start)}->{int(stop)}"
        for mode, start, stop in assignments
    ) or "elastic"


def nonzero_transition_mask(transitions):
    """Keep finite computed signals without a scale-dependent threshold."""
    intensity = transitions["intensity"]
    return np.isfinite(intensity) & (intensity != 0.0)


def with_damping_coordinate(transitions, gamma_cm, scan_index):
    """Attach Γ to scan records without changing the single-Γ record format."""
    dtype = [(name, transitions.dtype.fields[name][0]) for name in transitions.dtype.names]
    result = np.empty(
        transitions.shape,
        dtype=dtype + [("gamma_cm", np.float64), ("scan_index", np.int64)],
    )
    for name in transitions.dtype.names:
        result[name] = transitions[name]
    result["gamma_cm"] = gamma_cm
    result["scan_index"] = scan_index
    return result
