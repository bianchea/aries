"""Cauchy coefficient extraction from the independent-mode kernel."""

import numpy as np

from ..intensities import IntensityGetter
from ..raman_invariants import (
    raman_activity_from_totals,
    raman_invariant_totals_from_fourth_moment,
)
from ..rroa_correlation import (
    endpoint_property_sets,
    invariant_channels_from_property_moments,
)
from .incident_scan import contract_time_pairs, pair_phases, validate_branch_phases
from .independent_mode import (
    LocalMomentRequest,
    _data_with_dipole_derivative,
    alpha_coefficients,
    combine_endpoint_states,
    base_blocks_from_moments,
    combine_endpoint_subset_states,
    endpoint_mode_states,
    finish_endpoint_states,
    ht_blocks_from_moments,
    ht_moment_requests,
    pair_invariant_weights,
    prepare_endpoint_cartesian_factors,
    resolved_tensorized_ht_batch_size,
    run_process_tasks,
)


def _coefficient_radii(boltzmann, coefficient_radius=None):
    boltzmann = np.asarray(boltzmann, dtype=float)
    if np.any(boltzmann < 0.0) or np.any(boltzmann >= 1.0):
        raise ValueError("boltzmann_weights must be in the interval [0, 1)")
    if coefficient_radius is not None:
        radius = np.asarray(coefficient_radius, dtype=float)
        if radius.ndim == 0:
            radius = np.full_like(boltzmann, float(radius), dtype=float)
        if radius.shape != boltzmann.shape:
            raise ValueError("coefficient_radius must be scalar or one value per mode")
    else:
        radius = np.sqrt(boltzmann)
        radius = np.where(boltzmann == 0.0, 0.5, radius)
        radius = np.where((boltzmann < 0.04) & (radius < 0.2), 0.2, radius)
    if np.any(radius <= boltzmann) or np.any(radius >= 1.0):
        raise ValueError("coefficient radii must satisfy Boltzmann_weight < radius < 1")
    return radius


def _full_partition(boltzmann):
    boltzmann = np.asarray(boltzmann, dtype=float)
    if np.any(boltzmann < 0.0) or np.any(boltzmann >= 1.0):
        raise ValueError("boltzmann_weights must be in the interval [0, 1)")
    return float(np.prod(1.0 / (1.0 - boltzmann)))


def _time_pair_tiles(n_time, batch_size):
    batch_size = max(1, int(batch_size))
    slices = tuple(
        slice(start, min(int(n_time), start + batch_size))
        for start in range(0, int(n_time), batch_size)
    )
    return tuple(
        (left_slice, right_slice)
        for left_slice in slices
        for right_slice in slices
    )


def _chunk_time_pair_tiles(tiles, cpu_workers):
    if int(cpu_workers) <= 1 or len(tiles) <= 1:
        return (tuple(tiles),)
    n_chunks = min(len(tiles), int(cpu_workers) * 4)
    chunk_size = (len(tiles) + n_chunks - 1) // n_chunks
    return tuple(
        tuple(tiles[start : start + chunk_size])
        for start in range(0, len(tiles), chunk_size)
    )


def _active_mode_products(spectator_blocks, active_blocks):
    """Build all active-mode products with spectator prefix/suffix reuse."""

    spectator_blocks = tuple(spectator_blocks)
    active_blocks = tuple(active_blocks)
    if len(spectator_blocks) != len(active_blocks) or not spectator_blocks:
        raise ValueError("spectator and active blocks must have the same nonzero length")

    prefix = [np.ones_like(spectator_blocks[0])]
    for block in spectator_blocks:
        prefix.append(prefix[-1] * block)

    active_products = [None] * len(active_blocks)
    suffix = np.ones_like(spectator_blocks[0])
    for mode_index in range(len(active_blocks) - 1, -1, -1):
        active_products[mode_index] = (
            prefix[mode_index] * active_blocks[mode_index] * suffix
        )
        suffix *= spectator_blocks[mode_index]
    return active_products


def _contour_points(coefficient_points, coefficient_radius):
    angles = np.exp(
        2j * np.pi * np.arange(coefficient_points) / coefficient_points
    )
    return angles[:, np.newaxis] * np.asarray(
        coefficient_radius,
        dtype=float,
    )[np.newaxis, :]


def _evaluate_cauchy_moments(
    kernel,
    prepared,
    requests,
    coefficient_points,
    coefficient_radius,
    left_slice,
    right_slice,
):
    requests = kernel._normalize_requests(requests)
    points = _contour_points(coefficient_points, coefficient_radius)
    point_requests = tuple(
        dict.fromkeys(LocalMomentRequest(0, request.factors) for request in requests)
    )
    point_blocks = kernel.evaluate_moments_at_points(
        prepared,
        point_requests,
        points,
        left_slice=left_slice,
        right_slice=right_slice,
    )
    extracted = []
    for mode_index in range(int(prepared["n_modes"])):
        mode_result = {}
        for request in requests:
            samples = point_blocks[mode_index][
                LocalMomentRequest(0, request.factors)
            ]
            weights = points[:, mode_index] ** (-request.delta)
            accumulated = np.zeros(samples.shape[1:], dtype=complex)
            for value in weights[:, np.newaxis, np.newaxis] * samples:
                accumulated += value
            mode_result[request] = accumulated / coefficient_points
        extracted.append(mode_result)
    return extracted


def _cauchy_base_blocks(
    kernel,
    prepared,
    n_modes,
    left_slice,
    right_slice,
    coefficient_points,
    coefficient_radius,
    transition_delta=1,
):
    moments = _evaluate_cauchy_moments(
        kernel,
        prepared,
        (LocalMomentRequest(0), LocalMomentRequest(transition_delta)),
        coefficient_points,
        coefficient_radius,
        left_slice,
        right_slice,
    )
    return base_blocks_from_moments(moments, n_modes, transition_delta)


def _cauchy_ht_blocks(
    kernel,
    prepared,
    n_modes,
    left_slice,
    right_slice,
    coefficient_points,
    coefficient_radius,
    transition_delta=1,
):
    moments = _evaluate_cauchy_moments(
        kernel,
        prepared,
        ht_moment_requests(transition_delta),
        coefficient_points,
        coefficient_radius,
        left_slice,
        right_slice,
    )
    return ht_blocks_from_moments(
        prepared,
        moments,
        n_modes,
        left_slice,
        right_slice,
        transition_delta,
    )


def _cauchy_time_pair_chunk_worker(state, tiles):
    return state["evaluator"](
        state["kernel"],
        state["data"],
        state["prepared"],
        state["n_time"],
        state["n_modes"],
        state["setup"],
        state["batch_size"],
        state["coefficient_points"],
        state["coefficient_radius"],
        time_pair_tiles=tiles,
    )


def _evaluate_time_pair_chunks(
    kernel,
    evaluator,
    data,
    prepared,
    n_time,
    n_modes,
    setup,
    batch_size,
    coefficient_points,
    coefficient_radius,
    cpu_workers,
    optical_activity,
):
    tiles = _time_pair_tiles(n_time, batch_size)
    chunks = _chunk_time_pair_tiles(tiles, cpu_workers)
    if len(chunks) == 1:
        return evaluator(
            kernel,
            data,
            prepared,
            n_time,
            n_modes,
            setup,
            batch_size,
            coefficient_points,
            coefficient_radius,
            time_pair_tiles=chunks[0],
        ), len(chunks)

    state = {
        "kernel": kernel,
        "evaluator": evaluator,
        "data": data,
        "prepared": prepared,
        "n_time": int(n_time),
        "n_modes": int(n_modes),
        "setup": setup,
        "batch_size": int(batch_size),
        "coefficient_points": int(coefficient_points),
        "coefficient_radius": coefficient_radius,
    }
    results = run_process_tasks(
        _cauchy_time_pair_chunk_worker,
        state,
        chunks,
        cpu_workers,
    )
    if optical_activity:
        totals = {
            key: np.sum([result[key] for result in results], axis=0)
            for key in results[0]
        }
        return totals, len(chunks)
    return np.sum(results, axis=0), len(chunks)


def _tensorized_property_moment(local_moments, factors, active_mode, transition_delta=1):
    mode_factors, value_factors = factors

    def entries(mode):
        delta = transition_delta if mode == active_mode else 0
        result = []
        for record, block in local_moments[mode][delta].items():
            mask = sum(int(selected) << endpoint for endpoint, selected in enumerate(record))
            factor = mode_factors[mode][mask]
            result.append((mask, factor[(...,) + (None,) * block.ndim] * block))
        return result

    return combine_endpoint_subset_states(
        [entries(mode) for mode in range(len(local_moments))],
        value_factors,
    )


def _tensorized_ht_prefix_suffix_moments(
    local_moments,
    dip,
    ddip,
    transition_delta=1,
):
    n_modes = len(local_moments)
    mode_factors, value_factors = prepare_endpoint_cartesian_factors(
        ((dip, ddip),) * 4
    )
    sample_shape = next(iter(local_moments[0][0].values())).shape
    identity_states = [None] * 16
    identity_states[0] = np.ones(
        (3, 3, 3, 3) + sample_shape,
        dtype=complex,
    )
    spectator_states = endpoint_mode_states(local_moments, mode_factors, 0)

    suffix = [None for _ in range(n_modes + 1)]
    suffix[n_modes] = identity_states
    for mode_index in range(n_modes - 1, -1, -1):
        suffix[mode_index] = combine_endpoint_states(
            spectator_states[mode_index], enumerate(suffix[mode_index + 1])
        )

    active_moments = []
    prefix = identity_states
    for active_mode in range(n_modes):
        active_state = endpoint_mode_states(
            [local_moments[active_mode]],
            [mode_factors[active_mode]],
            transition_delta,
        )[0]
        left_active = combine_endpoint_states(
            prefix, enumerate(active_state)
        )
        full_state = combine_endpoint_states(
            left_active, enumerate(suffix[active_mode + 1])
        )
        active_moments.append(finish_endpoint_states(full_state, value_factors))
        prefix = combine_endpoint_states(
            prefix, enumerate(spectator_states[active_mode])
        )
    return active_moments


def _raw_activity_from_totals(totals, setup):
    if not totals:
        return np.empty(0, dtype=float)
    keys = ("alpha2", "b_s_alph", "b_a_alph")
    stacked = {
        key: np.stack([np.asarray(total.get(key, 0.0)) for total in totals], axis=-1)
        for key in keys
    }
    return np.real(raman_activity_from_totals(stacked, setup=setup))


def _empty_fundamental_totals(n_modes, n_incident=None):
    def zero():
        if n_incident is None:
            return 0.0j
        return np.zeros(int(n_incident), dtype=complex)

    return [
        {"alpha2": zero(), "b_s_alph": zero(), "b_a_alph": zero()}
        for _ in range(n_modes)
    ]


def _evaluate_active_bands_fc(
    kernel,
    data,
    prepared,
    n_time,
    n_modes,
    setup,
    batch_size,
    coefficient_points,
    coefficient_radius,
    time_pair_tiles=None,
):
    transition_delta = prepared["transition_delta"]
    alpha_coeff = alpha_coefficients(
        _data_with_dipole_derivative(data, include_ht=False), n_time
    )
    phases = prepared.get("incident_branch_phases")
    totals = _empty_fundamental_totals(
        n_modes,
        None if phases is None else np.asarray(phases).shape[0],
    )
    if time_pair_tiles is None:
        time_pair_tiles = _time_pair_tiles(n_time, batch_size)
    for left_slice, right_slice in time_pair_tiles:
        incident_pair_phases = pair_phases(phases, left_slice, right_slice)
        spectator, active = _cauchy_base_blocks(
            kernel,
            prepared,
            n_modes,
            left_slice,
            right_slice,
            coefficient_points,
            coefficient_radius,
            transition_delta,
        )
        moments = _active_mode_products(spectator, active)
        weights = pair_invariant_weights(alpha_coeff, left_slice, right_slice)
        for active_mode in range(n_modes - 1, -1, -1):
            moment = moments[active_mode]
            for key, weight in weights.items():
                totals[active_mode][key] += contract_time_pairs(
                    weight * moment,
                    incident_pair_phases,
                )
    return _raw_activity_from_totals(totals, setup)


def _evaluate_active_bands_ht(
    kernel,
    data,
    prepared,
    n_time,
    n_modes,
    setup,
    batch_size,
    coefficient_points,
    coefficient_radius,
    time_pair_tiles=None,
):
    transition_delta = prepared["transition_delta"]
    dip = np.asarray(data["dip"], dtype=complex)
    ddip = np.asarray(data["ddip"], dtype=complex)
    phases = prepared.get("incident_branch_phases")
    totals = _empty_fundamental_totals(
        n_modes,
        None if phases is None else np.asarray(phases).shape[0],
    )
    if time_pair_tiles is None:
        time_pair_tiles = _time_pair_tiles(n_time, batch_size)
    for left_slice, right_slice in time_pair_tiles:
        incident_pair_phases = pair_phases(phases, left_slice, right_slice)
        pair_prefactor = (
            prepared["prefactor"][left_slice, np.newaxis]
            * prepared["prefactor"][right_slice][np.newaxis, :].conj()
        )
        local_moments = _cauchy_ht_blocks(
            kernel,
            prepared,
            n_modes,
            left_slice,
            right_slice,
            coefficient_points,
            coefficient_radius,
            transition_delta,
        )
        active_moments = _tensorized_ht_prefix_suffix_moments(
            local_moments,
            dip,
            ddip,
            transition_delta,
        )
        for active_mode, moment in enumerate(active_moments):
            contracted = contract_time_pairs(
                moment * pair_prefactor,
                incident_pair_phases,
            )
            if incident_pair_phases is not None:
                contracted = np.moveaxis(contracted, 0, -1)
            invariants = raman_invariant_totals_from_fourth_moment(contracted)
            for key, value in invariants.items():
                totals[active_mode][key] += value
    return _raw_activity_from_totals(totals, setup)


def _evaluate_active_bands_rroa_fc(
    kernel,
    data,
    prepared,
    n_time,
    n_modes,
    setup,
    batch_size,
    coefficient_points,
    coefficient_radius,
    time_pair_tiles=None,
):
    """Evaluate FC RROA without constructing derivative endpoint records."""

    endpoint_sets = prepared["rroa_endpoint_sets"]
    factor_sets = prepared["rroa_cartesian_factors"]
    phases = prepared.get("incident_branch_phases")
    n_incident = None if phases is None else phases.shape[0]
    totals = {
        key: np.zeros(
            (n_modes,) if n_incident is None else (n_incident, n_modes),
            complex,
        )
        for key in IntensityGetter.INV_KEYS
    }
    if time_pair_tiles is None:
        time_pair_tiles = _time_pair_tiles(n_time, batch_size)
    for left_slice, right_slice in time_pair_tiles:
        pair_prefactor = (
            prepared["prefactor"][left_slice, None]
            * prepared["prefactor"][right_slice][None, :].conj()
        )
        incident_phases = pair_phases(phases, left_slice, right_slice)
        spectator, active = _cauchy_base_blocks(
            kernel,
            prepared,
            n_modes,
            left_slice,
            right_slice,
            coefficient_points,
            coefficient_radius,
            transition_delta=prepared["transition_delta"],
        )
        moments = _active_mode_products(spectator, active)
        for active_mode in range(n_modes - 1, -1, -1):
            scalar_moment = moments[active_mode]
            contracted = contract_time_pairs(
                scalar_moment * pair_prefactor,
                incident_phases,
            )
            property_moments = {
                name: factor_sets[name][1][0][
                    (...,) + (np.newaxis,) * np.ndim(contracted)
                ]
                * contracted
                for name in endpoint_sets
            }
            channels = invariant_channels_from_property_moments(property_moments)
            for key, value in channels.items():
                if n_incident is None:
                    totals[key][active_mode] += value
                else:
                    totals[key][:, active_mode] += value
    return totals


def _evaluate_active_bands_rroa(
    kernel,
    data,
    prepared,
    n_time,
    n_modes,
    setup,
    batch_size,
    coefficient_points,
    coefficient_radius,
    time_pair_tiles=None,
):
    transition_delta = prepared["transition_delta"]
    endpoint_sets = prepared["rroa_endpoint_sets"]
    factor_sets = prepared["rroa_cartesian_factors"]
    phases = prepared.get("incident_branch_phases")
    n_incident = None if phases is None else phases.shape[0]
    totals = {
        key: np.zeros(
            (n_modes,) if n_incident is None else (n_incident, n_modes),
            complex,
        )
        for key in IntensityGetter.INV_KEYS
    }
    if time_pair_tiles is None:
        time_pair_tiles = _time_pair_tiles(n_time, batch_size)
    for left_slice, right_slice in time_pair_tiles:
        pair_prefactor = (
            prepared["prefactor"][left_slice, None]
            * prepared["prefactor"][right_slice][None, :].conj()
        )
        incident_phases = pair_phases(phases, left_slice, right_slice)
        local_moments = _cauchy_ht_blocks(
            kernel,
            prepared,
            n_modes,
            left_slice,
            right_slice,
            coefficient_points,
            coefficient_radius,
            transition_delta,
        )
        for active_mode in range(n_modes):
            property_moments = {}
            for name in endpoint_sets:
                moment = _tensorized_property_moment(
                    local_moments,
                    factor_sets[name],
                    active_mode,
                    transition_delta,
                )
                moment = contract_time_pairs(moment * pair_prefactor, incident_phases)
                if incident_phases is not None:
                    moment = np.moveaxis(moment, 0, -1)
                property_moments[name] = moment
            channels = invariant_channels_from_property_moments(property_moments)
            for key, value in channels.items():
                if n_incident is None:
                    totals[key][active_mode] += value
                else:
                    totals[key][:, active_mode] += value
    return totals


def evaluate_active_bands(
    kernel,
    data,
    *,
    coefficient_points=32,
    coefficient_radius=None,
    setup="SCP(180)",
    normalize=True,
    include_ht=False,
    incident_branch_phases=None,
    optical_activity=False,
    transition_delta=1,
    cpu_workers=1,
):
    """Evaluate selected independent-mode bands by contour extraction."""

    requested_delta = transition_delta
    transition_delta = int(requested_delta)
    coefficient_points = int(coefficient_points)
    if coefficient_points < 3:
        raise ValueError("coefficient_points must be at least 3")
    if transition_delta < 1 or transition_delta != requested_delta:
        raise ValueError("transition_delta must be a positive integer")
    if transition_delta >= coefficient_points:
        raise ValueError(
            "transition_delta must be smaller than coefficient_points "
            "to avoid Cauchy coefficient aliasing"
        )

    data = _data_with_dipole_derivative(data, include_ht=include_ht)
    prepared = kernel.prepare(data)
    prepared["transition_delta"] = transition_delta
    n_time = prepared["n_time"]
    n_modes = prepared["n_modes"]
    if incident_branch_phases is not None:
        incident_branch_phases = validate_branch_phases(incident_branch_phases, n_time)
        prepared["incident_branch_phases"] = incident_branch_phases
    boltzmann = prepared["boltzmann"]
    coefficient_radius = _coefficient_radii(boltzmann, coefficient_radius)
    batch_size = kernel.resolved_time_pair_batch_size(
        n_time,
        n_modes,
        point_count=coefficient_points,
    )
    if include_ht:
        # Ordinary FCHT retains spectator and suffix states for every mode,
        # four current 16-mask buffers, and one elementwise product temporary.
        # RROA combines one endpoint property at a time, so it keeps entries
        # for all modes plus the two DP buffers and product temporary.
        batch_size = resolved_tensorized_ht_batch_size(
            kernel,
            n_time,
            n_modes,
            batch_size,
            point_count=coefficient_points,
            tensor_point_count=1,
            live_mask_states=16 * n_modes + 33
            if optical_activity
            else 32 * n_modes + 81,
            # A/RROA endpoint sets have 3x3x3x6 Cartesian components.
            cartesian_components=162 if optical_activity else 81,
            retained_cartesian_tensors=1 if optical_activity else n_modes + 1,
            worker_count=cpu_workers,
        )

    if optical_activity:
        prepared["rroa_endpoint_sets"] = endpoint_property_sets(
            data, n_modes, bool(include_ht)
        )
        prepared["rroa_cartesian_factors"] = {
            name: prepare_endpoint_cartesian_factors(endpoints)
            for name, endpoints in prepared["rroa_endpoint_sets"].items()
        }
        rroa_evaluator = (
            _evaluate_active_bands_rroa
            if include_ht
            else _evaluate_active_bands_rroa_fc
        )
        channel_totals, parallel_chunks = _evaluate_time_pair_chunks(
            kernel,
            rroa_evaluator,
            data,
            prepared,
            n_time,
            n_modes,
            setup,
            batch_size,
            coefficient_points,
            coefficient_radius,
            cpu_workers,
            optical_activity=True,
        )
        raw_activity = _raw_activity_from_totals(
            [
                {
                    key: channel_totals[key][..., mode]
                    for key in ("alpha2", "b_s_alph", "b_a_alph")
                }
                for mode in range(n_modes)
            ],
            setup,
        )
    else:
        evaluator = _evaluate_active_bands_ht if include_ht else _evaluate_active_bands_fc
        raw_activity, parallel_chunks = _evaluate_time_pair_chunks(
            kernel,
            evaluator,
            data,
            prepared,
            n_time,
            n_modes,
            setup,
            batch_size,
            coefficient_points,
            coefficient_radius,
            cpu_workers,
            optical_activity=False,
        )

    partition = _full_partition(boltzmann)
    activity = raw_activity / partition if normalize else raw_activity.copy()
    result = {
        "activity": activity,
        "raw_activity": raw_activity,
        "partition_function": partition,
        "trace_mode": "initial",
        "temperature_method": "cauchy",
        "coefficient_points": coefficient_points,
        "coefficient_radius": coefficient_radius,
        "time_pair_batch_size": int(batch_size),
        "cpu_workers": int(cpu_workers),
        "parallel_axis": "time-pair-chunk" if parallel_chunks > 1 else "serial",
        "parallel_chunks": int(parallel_chunks),
        "worker_backend": "process" if parallel_chunks > 1 else "serial",
        "incident_frequency_points": 1
        if incident_branch_phases is None
        else int(incident_branch_phases.shape[0]),
        "incident_frequency_scan_optimized": bool(
            incident_branch_phases is not None
            and incident_branch_phases.shape[0] > 1
        ),
        "transition_delta": transition_delta,
    }
    if optical_activity:
        result["rroa_channels"] = channel_totals
        result["optical_activity"] = True
    return result


__all__ = ["evaluate_active_bands"]
