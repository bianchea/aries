from itertools import product

import numpy as np

from ..fields import FieldKind, FieldComponent
from ..causal_convolution_trace import CausalQuadratureNodeSnapshot


def _trapz_weights(grid):
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("convolution grids must contain at least two points")
    widths = np.diff(grid)
    weights = np.empty_like(grid)
    weights[0] = widths[0] / 2
    weights[-1] = widths[-1] / 2
    if grid.size > 2:
        weights[1:-1] = (widths[:-1] + widths[1:]) / 2
    return weights


def contract_interaction_polarizations(response, bindings, fields, output_indices=()):
    """Contract response Cartesian axes with interaction polarizations."""

    value = np.asarray(response, dtype=complex)
    labels = list(output_indices)
    for binding, index_label in bindings:
        if index_label is not None and index_label in labels:
            axis = labels.index(index_label)
            polarization = np.asarray(fields[binding.field_id].polarization, dtype=complex)
            if binding.component == FieldComponent.NEGATIVE:
                polarization = polarization.conj()
            value = np.tensordot(value, polarization, axes=(axis, 0))
            labels.pop(axis)
    return value, tuple(labels)


def dress_impulsive(response, bindings, fields, output_indices=()):
    """Multiply a bare response by delta-pulse coefficients/polarizations."""

    value, labels = contract_interaction_polarizations(
        response, bindings, fields, output_indices
    )
    for binding, _index_label in bindings:
        field = fields[binding.field_id]
        if field.kind != FieldKind.IMPULSIVE:
            raise ValueError("impulsive dressing requires impulsive fields")
        value = value * field.evaluate(0.0, binding.component)
    return value, tuple(labels)


def direct_causal_convolution(response_evaluator, time_grids, observation_grid, bindings, fields, *, trace=None, pathway_id="pathway", pathway_prefactor=1.0 + 0.0j, interaction_prefactor=1.0 + 0.0j, additional_static_prefactors=1.0 + 0.0j):
    """Reference nested quadrature for an arbitrary response order.

    ``response_evaluator`` accepts a mapping of interval labels to delays.
    Bindings are ordered from earliest to latest interaction and contain
    ``(time_label, InteractionFieldBinding)`` pairs.
    """

    labels = tuple(time_grids)
    grids = []
    weights = []
    for label in labels:
        specification = time_grids[label]
        if isinstance(specification, tuple):
            if len(specification) != 2:
                raise ValueError("weighted convolution grid must be (nodes, weights)")
            grid = np.asarray(specification[0], dtype=float)
            weight = np.asarray(specification[1], dtype=float)
            if grid.ndim != 1 or weight.shape != grid.shape:
                raise ValueError("convolution nodes and weights must be matching 1D arrays")
        else:
            grid = np.asarray(specification, dtype=float)
            weight = _trapz_weights(grid)
        grids.append(grid); weights.append(weight)
    grids = tuple(grids); weights = tuple(weights)
    observations = np.asarray(observation_grid, dtype=float)
    # Molecular responses depend only on delay coordinates. Cache them once;
    # observation scans then dress the same tensor with shifted fields. This
    # is essential for production spectra and preserves the reference route.
    index_tuples = tuple(product(*(range(len(grid)) for grid in grids)))
    cached = []
    for indices in index_tuples:
        delays = {label: grids[axis][index] for axis, (label, index) in enumerate(zip(labels, indices))}
        response = np.asarray(response_evaluator(delays), dtype=complex)
        weight = np.prod([weights[axis][index] for axis, index in enumerate(indices)])
        cached.append((delays,response,weight))
    output = None
    for obs_index, observation in np.ndenumerate(observations):
        accumulated = None
        for delays,response,weight in cached:
            coefficient = 1.0 + 0.0j
            cumulative = 0.0
            absolute_times = {}
            for label in reversed(labels):
                cumulative += delays[label]
                absolute_times[label] = observation - cumulative
            field_values = []
            for time_label, binding in bindings:
                field_value = fields[binding.field_id].evaluate(
                    absolute_times[time_label], binding.component
                )
                field_values.append(field_value)
                coefficient *= field_value
            contribution = coefficient * weight * response
            if trace is not None:
                from hashlib import sha256
                molecular_value = complex(np.asarray(response).reshape(-1)[0])
                _stored, gaussian_hash = trace.molecular_record(delays)
                static = complex(pathway_prefactor) * complex(interaction_prefactor) * complex(additional_static_prefactors)
                final_factor = complex(weight) * coefficient * static
                ordered_delays = tuple(float(delays[label]) for label in labels)
                padded = ordered_delays + (float("nan"),) * (3-len(ordered_delays))
                absolute_ordered = tuple(float(absolute_times[label]) for label in labels)
                absolute_padded = absolute_ordered + (float("nan"),) * (3-len(absolute_ordered))
                raw_weights = tuple(float(weights[axis][index]) for axis,index in enumerate(indices))
                identity = (str(pathway_id), int(obs_index[0] if obs_index else 0), indices, ordered_delays, trace.schema_version)
                node_id = sha256(repr(identity).encode()).hexdigest()
                trace.record_node(CausalQuadratureNodeSnapshot(
                    str(pathway_id), int(obs_index[0] if obs_index else 0), float(observation), node_id, len(trace.nodes),
                    "positive_intervals", *absolute_padded[:3], *padded[:3], raw_weights, float(weight), 1.0,
                    tuple(binding.field_id for _label,binding in bindings), tuple(binding.component.value for _label,binding in bindings),
                    tuple(field_values), coefficient, combined_damping=1.0+0j, pathway_prefactor=pathway_prefactor,
                    interaction_prefactor=interaction_prefactor, additional_static_prefactors=additional_static_prefactors,
                    gaussian_trace_hash=gaussian_hash, molecular_scalar_unweighted=molecular_value,
                    molecular_scalar_hash=sha256(np.asarray(response).tobytes()).hexdigest(), final_node_factor=final_factor,
                    weighted_node_contribution=final_factor*molecular_value, numerical_dtype=str(np.asarray(response).dtype),
                    metadata={"damping_included_in_molecular": True, "jacobian_is_unity_for_interval_coordinates": True,
                              "envelope_and_carrier_included_in_field_value": True, "production_internal_contribution": contribution}))
            accumulated = contribution if accumulated is None else accumulated + contribution
        if output is None:
            output = np.zeros(observations.shape + np.asarray(accumulated).shape, dtype=complex)
        output[obs_index] = accumulated
    return output


def fft_causal_convolution(response, field, dt, return_diagnostics=False):
    """Uniform-grid 1D causal convolution with zero padding."""

    response = np.asarray(response, dtype=complex)
    field = np.asarray(field, dtype=complex)
    size = response.size + field.size - 1
    fft_size = 1 << (size - 1).bit_length()
    result = np.fft.ifft(np.fft.fft(response, fft_size) * np.fft.fft(field, fft_size))
    output = float(dt) * result[:size]
    if not return_diagnostics:
        return output
    tail = result[size:]
    diagnostics = {
        "input_size": int(max(response.size, field.size)),
        "linear_convolution_size": int(size),
        "fft_size": int(fft_size),
        "zero_padding": int(fft_size - size),
        "wrapped_tail_max": 0.0 if tail.size == 0 else float(np.max(np.abs(tail))),
    }
    return output, diagnostics
