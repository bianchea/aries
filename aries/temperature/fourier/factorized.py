"""Factorized Fourier correlation from independent-mode tau markers."""

import numpy as np

from ...rroa_correlation import (
    endpoint_property_sets,
    invariant_channels_from_property_moments,
)
from ..incident_scan import (
    build_branch_phases,
    contract_time_pairs,
    pair_phases,
)
from ..independent_mode import (
    IndependentModeKernel,
    _cartesian_endpoint_factor,
    _data_with_dipole_derivative,
    alpha_coefficients,
    base_blocks_at_points,
    combine_endpoint_subset_states,
    ht_blocks_at_points,
    pair_invariant_weights,
    prepare_endpoint_cartesian_factors,
    resolved_tensorized_ht_batch_size,
    run_process_tasks,
)
from .core import (
    TauCorrelationBundle,
    final_tau_markers,
    partition_function_from_boltzmann,
    validate_tau_grid_and_shifts,
)
from ...raman_invariants import (
    raman_activity_from_totals,
    raman_invariant_totals_from_fourth_moment,
)


def _factorized_tau_point_chunk_worker(state, bounds):
    start, stop = bounds
    return start, state["evaluator"](
        state["kernel"],
        state["data"],
        state["prepared"],
        state["n_time"],
        state["n_modes"],
        state["setup"],
        state["batch_size"],
        state["markers"][start:stop],
    )


def _tau_point_chunk_bounds(n_points, cpu_workers):
    if int(cpu_workers) <= 1:
        return [(0, int(n_points))]
    min_points_per_chunk = 4
    n_chunks = min(
        int(n_points),
        int(cpu_workers) * 4,
        max(
            int(cpu_workers),
            (int(n_points) + min_points_per_chunk - 1) // min_points_per_chunk,
        ),
    )
    chunk_size = (int(n_points) + n_chunks - 1) // n_chunks
    return [
        (start, min(start + chunk_size, int(n_points)))
        for start in range(0, int(n_points), chunk_size)
    ]


def _product_mode_blocks(blocks):
    blocks = tuple(blocks)
    if not blocks:
        raise ValueError("at least one mode block is required")
    product = np.ones_like(blocks[0])
    for block in blocks:
        product *= block
    return product


def _evaluate_tau_point_chunks(
    kernel,
    cpu_workers,
    evaluator,
    data,
    prepared,
    n_time,
    n_modes,
    setup,
    batch_size,
    markers,
    chunk_bounds,
):
    if len(chunk_bounds) == 1:
        return evaluator(
            kernel,
            data,
            prepared,
            n_time,
            n_modes,
            setup,
            batch_size,
            markers,
        )

    state = {
        "kernel": kernel,
        "evaluator": evaluator,
        "data": data,
        "prepared": prepared,
        "n_time": int(n_time),
        "n_modes": int(n_modes),
        "setup": setup,
        "batch_size": int(batch_size),
        "markers": markers,
    }
    results = run_process_tasks(
        _factorized_tau_point_chunk_worker,
        state,
        chunk_bounds,
        cpu_workers,
    )
    ordered = [result for _, result in sorted(results, key=lambda item: item[0])]
    if isinstance(ordered[0], dict):
        keys = tuple(ordered[0])
        if any(tuple(result) != keys for result in ordered[1:]):
            raise ValueError("tau-point chunks returned inconsistent channels")
        return {
            key: np.concatenate([result[key] for result in ordered], axis=-1)
            for key in keys
        }
    return np.concatenate(ordered, axis=-1)


def _evaluate_tau_fc(kernel, data, prepared, n_time, n_modes, setup, batch_size, markers):
    alpha_coeff = alpha_coefficients(
        _data_with_dipole_derivative(data, include_ht=False), n_time
    )
    n_points = np.atleast_2d(markers).shape[0]
    branch_phases = prepared.get("incident_branch_phases")
    n_incident = 1 if branch_phases is None else branch_phases.shape[0]
    result_shape = (n_points,) if n_incident == 1 else (n_incident, n_points)
    total = {
        "alpha2": np.zeros(result_shape, dtype=complex),
        "b_s_alph": np.zeros(result_shape, dtype=complex),
        "b_a_alph": np.zeros(result_shape, dtype=complex),
    }

    for left_slice in kernel.time_pair_slices(n_time, batch_size):
        for right_slice in kernel.time_pair_slices(n_time, batch_size):
            blocks = base_blocks_at_points(
                kernel,
                prepared,
                n_modes,
                left_slice,
                right_slice,
                markers,
                transition_delta=0,
            )[0]
            mode_product = _product_mode_blocks(blocks)
            weights = pair_invariant_weights(
                alpha_coeff, left_slice, right_slice
            )
            incident_phases = pair_phases(
                branch_phases,
                left_slice,
                right_slice,
            )
            for key, weight in weights.items():
                total[key] += contract_time_pairs(
                    weight * mode_product,
                    incident_phases,
                )

    return raman_activity_from_totals(total, setup=setup)


def _tensorized_tau_ht_moment(
    local_moments,
    dip,
    ddip,
    pair_prefactor,
    *,
    cartesian_factors=None,
):
    """Assemble all 81 Cartesian FCHT components in one subset DP."""

    n_modes = len(local_moments)
    if n_modes == 0:
        raise ValueError("factorized FCHT requires at least one mode")
    if cartesian_factors is None:
        cartesian_factors = prepare_endpoint_cartesian_factors(
            ((dip, ddip),) * 4
        )
    mode_factors, dip_factors = cartesian_factors

    def mode_entries(mode_index):
        entries = []
        for record, block in local_moments[mode_index][0].items():
            mask = sum(int(selected) << endpoint for endpoint, selected in enumerate(record))
            factor = mode_factors[mode_index][mask]
            factor_view = factor[(...,) + (np.newaxis,) * block.ndim]
            entries.append((mask, factor_view * block))
        return entries

    kernel = combine_endpoint_subset_states(
        [mode_entries(mode_index) for mode_index in range(n_modes)],
        dip_factors,
    )

    if pair_prefactor.ndim == 2:
        return np.sum(kernel * pair_prefactor, axis=(-2, -1))
    return np.einsum(
        "abcdplr,flr->abcdfp",
        kernel,
        pair_prefactor,
        optimize=True,
    )


def _evaluate_tau_rroa(
    kernel,
    data,
    prepared,
    n_time,
    n_modes,
    setup,
    batch_size,
    markers,
):
    """Evaluate all RROA invariant correlations with shared local moments."""

    include_ht = bool(prepared["rroa_include_ht"])
    endpoint_sets = prepared["rroa_endpoint_sets"]
    factor_sets = prepared["rroa_cartesian_factors"]
    n_points = np.atleast_2d(markers).shape[0]
    branch_phases = prepared.get("incident_branch_phases")
    n_incident = 1 if branch_phases is None else branch_phases.shape[0]
    result_shape = (n_points,) if n_incident == 1 else (n_incident, n_points)
    totals = None
    for left_slice in kernel.time_pair_slices(n_time, batch_size):
        for right_slice in kernel.time_pair_slices(n_time, batch_size):
            pair_prefactor = (
                prepared["prefactor"][left_slice, np.newaxis]
                * prepared["prefactor"][right_slice][np.newaxis, :].conj()
            )
            incident_phases = pair_phases(branch_phases, left_slice, right_slice)
            if include_ht:
                ht_pair_prefactor = pair_prefactor
                if incident_phases is not None:
                    ht_pair_prefactor = incident_phases * pair_prefactor
                local_moments = ht_blocks_at_points(
                    kernel,
                    prepared,
                    n_modes,
                    left_slice,
                    right_slice,
                    markers,
                    transition_delta=0,
                )
                property_moments = {
                    name: _tensorized_tau_ht_moment(
                        local_moments,
                        endpoint_sets[name][0][0],
                        endpoint_sets[name][0][1],
                        ht_pair_prefactor,
                        cartesian_factors=factor_sets[name],
                    )
                    for name in endpoint_sets
                }
            else:
                blocks = base_blocks_at_points(
                    kernel,
                    prepared,
                    n_modes,
                    left_slice,
                    right_slice,
                    markers,
                    transition_delta=0,
                )[0]
                mode_product = _product_mode_blocks(blocks)
                contracted = contract_time_pairs(
                    pair_prefactor * mode_product,
                    incident_phases,
                )
                property_moments = {
                    name: _cartesian_endpoint_factor(
                        (
                            endpoints[0][0],
                            endpoints[1][0],
                            endpoints[2][0].conj(),
                            endpoints[3][0].conj(),
                        )
                    )[(...,) + (np.newaxis,) * np.ndim(contracted)]
                    * contracted
                    for name, endpoints in endpoint_sets.items()
                }
            channels = invariant_channels_from_property_moments(property_moments)
            if totals is None:
                totals = {key: np.zeros(result_shape, complex) for key in channels}
            for key, value in channels.items():
                totals[key] += value
    return totals


def _evaluate_tau_ht(kernel, data, prepared, n_time, n_modes, setup, batch_size, markers):
    dip = np.asarray(data["dip"], dtype=complex)
    ddip = np.asarray(data["ddip"], dtype=complex)
    n_points = np.atleast_2d(markers).shape[0]
    branch_phases = prepared.get("incident_branch_phases")
    n_incident = 1 if branch_phases is None else branch_phases.shape[0]
    result_shape = (n_points,) if n_incident == 1 else (n_incident, n_points)
    total = {
        "alpha2": np.zeros(result_shape, dtype=complex),
        "b_s_alph": np.zeros(result_shape, dtype=complex),
        "b_a_alph": np.zeros(result_shape, dtype=complex),
    }

    for left_slice in kernel.time_pair_slices(n_time, batch_size):
        for right_slice in kernel.time_pair_slices(n_time, batch_size):
            pair_prefactor = (
                prepared["prefactor"][left_slice, np.newaxis]
                * prepared["prefactor"][right_slice][np.newaxis, :].conj()
            )
            incident_phases = pair_phases(
                branch_phases,
                left_slice,
                right_slice,
            )
            if incident_phases is not None:
                pair_prefactor = incident_phases * pair_prefactor
            local_moments = ht_blocks_at_points(
                kernel,
                prepared,
                n_modes,
                left_slice,
                right_slice,
                markers,
                transition_delta=0,
            )
            moment = _tensorized_tau_ht_moment(
                local_moments,
                dip,
                ddip,
                pair_prefactor,
                cartesian_factors=prepared["tau_ht_cartesian_factors"],
            )
            invariants = raman_invariant_totals_from_fourth_moment(moment)
            for key, value in invariants.items():
                total[key] += value

    return raman_activity_from_totals(total, setup=setup)


def _has_nonzero_ht_derivatives(data, optical_activity):
    keys = ["ddip"]
    if optical_activity:
        keys.extend(("dmdip", "dquad"))
    return any(
        key in data
        and np.any(np.asarray(data[key], dtype=complex) != 0.0)
        for key in keys
    )


def factorized_correlation(
    data,
    *,
    tau_grid,
    eta,
    setup="SCP(180)",
    include_ht=False,
    optical_activity=False,
    incident_frequency_shifts=None,
    electronic_damping_shifts=None,
    time_pair_batch_size=None,
    max_time_pair_batch_bytes=128 * 1024 * 1024,
    cpu_workers=1,
):
    """Evaluate the independent-mode correlation on the supplied markers."""

    if isinstance(data, dict) and "states" in data:
        raise ValueError("factorized Fourier expects prepared traced-mode data")
    prefactor = np.asarray(data.get("prefactor"))
    if prefactor.ndim != 1 or prefactor.size == 0:
        raise ValueError("factorized Fourier requires a one-dimensional prefactor")
    tau_grid, incident_frequency_shifts = validate_tau_grid_and_shifts(
        tau_grid, eta, incident_frequency_shifts
    )
    cpu_workers = int(cpu_workers)
    if cpu_workers < 1:
        raise ValueError("factorized Fourier cpu_workers must be at least one")

    kernel = IndependentModeKernel(
        prefactor.size,
        time_pair_batch_size=time_pair_batch_size,
        max_time_pair_batch_bytes=max_time_pair_batch_bytes,
    )
    data = (
        _data_with_dipole_derivative(data, include_ht=True)
        if include_ht
        else _data_with_dipole_derivative(data, include_ht=False)
    )
    effective_ht = bool(
        include_ht and _has_nonzero_ht_derivatives(data, optical_activity)
    )
    prepared = kernel.prepare(data)
    prepared["incident_branch_phases"] = (
        None
        if incident_frequency_shifts.size == 1 and electronic_damping_shifts is None
        else build_branch_phases(
            incident_frequency_shifts, data["times"], electronic_damping_shifts
        )
    )
    n_time = prepared["n_time"]
    n_modes = prepared["n_modes"]
    omega = np.asarray(data["omega_initial"], dtype=float)
    if omega.shape != (n_modes,):
        raise ValueError("omega_initial must have one entry per mode")
    partition = partition_function_from_boltzmann(prepared["boltzmann"])
    markers = final_tau_markers(omega, tau_grid, eta)
    chunk_bounds = _tau_point_chunk_bounds(tau_grid.size, cpu_workers)
    max_chunk_points = max(stop - start for start, stop in chunk_bounds)
    batch_size = kernel.resolved_time_pair_batch_size(
        n_time,
        n_modes,
        point_count=max_chunk_points,
    )

    if optical_activity:
        prepared["rroa_include_ht"] = effective_ht
        prepared["rroa_endpoint_sets"] = endpoint_property_sets(
            data, n_modes, effective_ht
        )
        prepared["rroa_cartesian_factors"] = {
            name: prepare_endpoint_cartesian_factors(endpoints)
            for name, endpoints in prepared["rroa_endpoint_sets"].items()
        }
    if effective_ht:
        if not optical_activity:
            prepared["tau_ht_cartesian_factors"] = prepare_endpoint_cartesian_factors(
                ((data["dip"], data["ddip"]),) * 4
            )
        # The mode-entry arrays plus the current and next 16-mask DP states
        # and one multiplication temporary are live during each contraction.
        batch_size = resolved_tensorized_ht_batch_size(
            kernel,
            n_time,
            n_modes,
            batch_size,
            point_count=max_chunk_points,
            tensor_point_count=max_chunk_points,
            live_mask_states=16 * n_modes + 33,
            # RROA A tensors are 3x3x3x6; retain its five property moments.
            cartesian_components=162 if optical_activity else 81,
            retained_cartesian_tensors=5 if optical_activity else 1,
            worker_count=cpu_workers,
        )

    if optical_activity:
        channel_tau = _evaluate_tau_point_chunks(
            kernel,
            cpu_workers,
            _evaluate_tau_rroa,
            data,
            prepared,
            n_time,
            n_modes,
            setup,
            batch_size,
            markers,
            chunk_bounds,
        )
        raw_tau = raman_activity_from_totals(
            {
                key: channel_tau[key]
                for key in ("alpha2", "b_s_alph", "b_a_alph")
            },
            setup=setup,
        )
        components = dict(channel_tau)
    else:
        evaluator = _evaluate_tau_ht if effective_ht else _evaluate_tau_fc
        raw_tau = _evaluate_tau_point_chunks(
            kernel,
            cpu_workers,
            evaluator,
            data,
            prepared,
            n_time,
            n_modes,
            setup,
            batch_size,
            markers,
            chunk_bounds,
        )
        components = {}

    return TauCorrelationBundle(
        raw_correlation=raw_tau,
        partition_function=partition,
        components=components,
    )


__all__ = [
    "factorized_correlation",
]
