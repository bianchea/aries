"""Robust dense Gaussian Fourier correlation."""

import contextlib
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - optional runtime dependency.
    threadpool_limits = None

from ..core import (
    TauCorrelationBundle,
    validate_tau_grid_and_shifts,
)
from ....raman_invariants import raman_activity_from_totals
from ...incident_scan import build_branch_phases, pair_phase_vector
from .contracted_initial_pair import (
    build_unified_dense_branches,
    contract_initial_pair,
    contract_initial_pair_batch,
    prepare_dense_branch_normalization,
    prepare_dense_pair_constants,
)
from .fcht_projected import evaluate_dense_pair_observable
from .reduced_dense_pair import (
    assemble_reduced_dense_tau_system,
    build_final_marker_batch,
    prepare_reduced_pair_observable,
)
from .principal_eigen_solver import solve_dense_gaussian_batch
from .thermal_markers import build_thermal_marker_batch, thermal_partition_function
from .thermal_gaussian import (
    build_initial_marker_state,
    build_initial_marker_numerator,
    build_initial_marker_state_batch,
)
from ....rroa_correlation import RROA_CHANNELS


_WORKER_STATE = None
_FINAL_MARKER_CACHE_BUDGET = 64 * 1024**2
_INITIAL_THERMAL_BATCH_SIZE = 8


def _normalize_dense_tau_data(data):
    if isinstance(data, dict) and "states" in data:
        states = list(data["states"])
        omega = np.asarray(data["omega_initial"], dtype=float).reshape(-1)
    elif isinstance(data, (list, tuple)):
        states = list(data)
        omega = np.asarray(states[0]["omega_initial"], dtype=float).reshape(-1)
    else:
        states = [data]
        omega = np.asarray(data["omega_initial"], dtype=float).reshape(-1)
    if not states:
        raise ValueError("dense Fourier requires at least one electronic state")
    for state in states:
        state_omega = np.asarray(state["omega_initial"], dtype=float).reshape(-1)
        if state_omega.shape != omega.shape or not np.allclose(
            state_omega,
            omega,
            rtol=1.0e-12,
            atol=1.0e-14,
        ):
            raise ValueError("dense Fourier requires all states to share omega_initial")
    return omega, states


def _validate_dense_options(cpu_workers, pair_weight_cutoff):
    workers = int(cpu_workers)
    if workers < 1:
        raise ValueError("dense Fourier cpu_workers must be at least 1")
    cutoff = float(pair_weight_cutoff)
    if not np.isfinite(cutoff) or cutoff < 0.0:
        raise ValueError("pair_weight_cutoff must be finite and non-negative")
    return workers


def _evaluate_contracted_dense_system(
    pair,
    observable,
    thermal,
    tau_index,
    n_modes,
    final_marker=None,
):
    A, b, ell = assemble_reduced_dense_tau_system(
        pair,
        thermal,
        tau_index,
        n_modes,
        final_marker=final_marker,
    )
    # For positive initial/target frequencies, invertible real Duschinsky
    # transforms, and validated thermal markers strictly inside the unit disk
    # (positive eta; for finite beta, eta < beta), the Gaussian precision is
    # complex symmetric and accretive.  Recomputing the full Hermitian-part
    # eigenspectrum at every (branch pair, tau) is redundant and expensive.
    # minimum_hermitian_accretivity_eigenvalue() remains available for tests
    # and targeted numerical diagnosis, especially near a caustic.  This
    # analytic domain assumption does not remove the LAPACK info/finiteness
    # checks or the distinct thermal-normalization branch checks.
    result = solve_dense_gaussian_batch(
        A,
        b,
        np.asarray([ell], dtype=np.complex128),
        derivative_directions=observable.derivative_directions,
    )
    activity = evaluate_dense_pair_observable(
        observable,
        result.log_scalar[0],
        result.mean[0],
        result.projected_covariance[0]
        if result.projected_covariance is not None
        else None,
    )
    return activity


def _pair_chunk_bounds(n_pairs, cpu_workers):
    # One chunk per worker avoids rebuilding state-pair marker tables across
    # several small tasks assigned to the same process.
    n_chunks = min(int(n_pairs), max(1, int(cpu_workers)))
    if n_chunks == 0:
        return []
    chunk_size = (int(n_pairs) + n_chunks - 1) // n_chunks
    return [
        (start, min(start + chunk_size, int(n_pairs)))
        for start in range(0, int(n_pairs), chunk_size)
    ]


def _accumulate_branch_pair(state, position, tau_start, final_markers, outputs):
    """Evaluate one electronic-time pair over a contiguous Raman-time block."""

    left_index, right_index = state["pair_indices"][position]
    left = state["branches"][left_index]
    right = state["branches"][right_index]
    pair_constants = prepare_dense_pair_constants(
        left,
        right,
        state["include_ht"],
        optical_activity=state["optical_activity"],
    )
    phases = state["branch_phases"]
    incident_phases = phases[:, left_index] * phases[:, right_index].conj()
    zero_thermal_marker = not np.any(state["thermal"].boltzmann)
    local_C, local_components = outputs
    stop = tau_start + (
        final_markers[0].shape[0]
        if final_markers is not None
        else state["tau_values"].size - tau_start
    )
    pair_weight = state["pair_weights"][position] * incident_phases
    if state["channel_weight_cutoff"] > 0.0:
        pair_weight = np.where(
            np.abs(pair_weight) >= state["channel_weight_cutoff"], pair_weight, 0.0
        )

    def accumulate_sample(pair, observable, tau_index, marker_offset):
        final_marker = (
            None
            if final_markers is None
            else tuple(values[marker_offset] for values in final_markers)
        )
        activity = _evaluate_contracted_dense_system(
            pair,
            observable,
            state["thermal"],
            tau_index,
            state["n_modes"],
            final_marker=final_marker,
        )
        if state["optical_activity"]:
            for key, value in activity.items():
                local_components[key][:, tau_index] += pair_weight * value
        else:
            local_C[:, tau_index] += pair_weight * activity

    if zero_thermal_marker:
        initial_state = build_initial_marker_state(
            state["beta"],
            state["omega"],
            state["thermal"].z_final[0],
            left.time,
            right.time,
        )
        pair = contract_initial_pair(
            initial_state,
            left,
            right,
            state["include_ht"],
            optical_activity=state["optical_activity"],
            pair_constants=pair_constants,
        )
        observable = prepare_reduced_pair_observable(
            pair,
            state["include_ht"],
            setup=state["setup"],
            optical_activity=state["optical_activity"],
        )
        for marker_offset, tau_index in enumerate(range(tau_start, stop)):
            accumulate_sample(pair, observable, tau_index, marker_offset)
        return

    if state["include_ht"] and not state["optical_activity"]:
        numerator = build_initial_marker_numerator(
            state["omega"],
            state["thermal"].boltzmann,
            left.time,
            right.time,
        )
        for batch_start in range(tau_start, stop, _INITIAL_THERMAL_BATCH_SIZE):
            batch_stop = min(batch_start + _INITIAL_THERMAL_BATCH_SIZE, stop)
            thermal_states = build_initial_marker_state_batch(
                state["omega"],
                numerator,
                state["thermal"].z_final[batch_start:batch_stop],
            )
            pairs = contract_initial_pair_batch(
                thermal_states,
                left,
                right,
                state["include_ht"],
                optical_activity=False,
                pair_constants=pair_constants,
            )
            for tau_index, pair in zip(range(batch_start, batch_stop), pairs):
                observable = prepare_reduced_pair_observable(
                    pair,
                    state["include_ht"],
                    setup=state["setup"],
                    optical_activity=False,
                )
                accumulate_sample(
                    pair, observable, tau_index, tau_index - tau_start
                )
        return

    for marker_offset, tau_index in enumerate(range(tau_start, stop)):
        initial_state = build_initial_marker_state(
            state["beta"],
            state["omega"],
            state["thermal"].z_final[tau_index],
            left.time,
            right.time,
        )
        pair = contract_initial_pair(
            initial_state,
            left,
            right,
            state["include_ht"],
            optical_activity=state["optical_activity"],
            pair_constants=pair_constants,
        )
        observable = prepare_reduced_pair_observable(
            pair,
            state["include_ht"],
            setup=state["setup"],
            optical_activity=state["optical_activity"],
        )
        accumulate_sample(pair, observable, tau_index, marker_offset)


def _evaluate_pair_chunk(state, bounds):
    start, stop = bounds
    incident_shifts = state["incident_frequency_shifts"]
    local_C = np.zeros(
        (incident_shifts.size, state["tau_values"].size),
        dtype=np.complex128,
    )
    local_components = (
        {key: np.zeros_like(local_C) for key in RROA_CHANNELS}
        if state["optical_activity"]
        else None
    )
    outputs = (local_C, local_components)
    positions_by_state_pair = {}
    for position in range(start, stop):
        left_index, right_index = state["pair_indices"][position]
        left_state = state["branches"][left_index].electronic_state
        right_state = state["branches"][right_index].electronic_state
        positions_by_state_pair.setdefault((left_state, right_state), []).append(
            position
        )

    n_tau = state["tau_values"].size
    dimension = 2 * state["n_modes"]
    bytes_per_marker = 16 * (dimension * dimension + dimension + 1)
    worker_budget = state["final_marker_cache_budget"]
    full_cache_fits = bytes_per_marker * n_tau <= worker_budget
    tile_size = min(n_tau, max(1, worker_budget // bytes_per_marker))
    zero_thermal_marker = not np.any(state["thermal"].boltzmann)

    for positions in positions_by_state_pair.values():
        first_left_index, first_right_index = state["pair_indices"][positions[0]]
        state_left = state["branches"][first_left_index]
        state_right = state["branches"][first_right_index]
        if full_cache_fits:
            marker_batch = build_final_marker_batch(
                state_left, state_right, state["thermal"], 0, n_tau
            )
            for position in positions:
                _accumulate_branch_pair(state, position, 0, marker_batch, outputs)
        elif zero_thermal_marker or bytes_per_marker > worker_budget:
            # Keep the exact zero-temperature contraction reuse and bound
            # memory to one marker when even a one-tau cache is too large.
            for position in positions:
                _accumulate_branch_pair(state, position, 0, None, outputs)
        else:
            # Stream a bounded tau tile.  Pair constants are recalculated per
            # tile only in this large-memory fallback; no pair-by-tau arrays
            # or global marker cache are retained.
            for tile_start in range(0, n_tau, tile_size):
                tile_stop = min(tile_start + tile_size, n_tau)
                marker_batch = build_final_marker_batch(
                    state_left,
                    state_right,
                    state["thermal"],
                    tile_start,
                    tile_stop,
                )
                for position in positions:
                    _accumulate_branch_pair(
                        state, position, tile_start, marker_batch, outputs
                    )
    return local_C, local_components


def _worker_init(state):
    global _WORKER_STATE
    _WORKER_STATE = state


def _pair_chunk_worker(bounds):
    if _WORKER_STATE is None:
        raise RuntimeError("dense Fourier worker state was not initialized")
    context = (
        contextlib.nullcontext()
        if threadpool_limits is None
        else threadpool_limits(limits=1, user_api="blas")
    )
    with context:
        return _evaluate_pair_chunk(_WORKER_STATE, bounds)


def dense_correlation(
    data,
    *,
    tau_grid,
    beta,
    eta,
    setup="SCP(180)",
    include_ht=False,
    optical_activity=False,
    incident_frequency_shifts=None,
    electronic_damping_shifts=None,
    cpu_workers=1,
    pair_weight_cutoff=0.0,
):
    """Evaluate the dense Gaussian correlation on the supplied tau grid."""

    tau_values, incident_shifts = validate_tau_grid_and_shifts(
        tau_grid, eta, incident_frequency_shifts
    )
    if electronic_damping_shifts is not None:
        # Validate before preparing Gaussian branches or starting workers.
        pair_phase_vector(incident_shifts, 0.0, 0.0, electronic_damping_shifts)
    cpu_workers = _validate_dense_options(cpu_workers, pair_weight_cutoff)
    omega, states = _normalize_dense_tau_data(data)
    thermal = build_thermal_marker_batch(omega, beta, eta, tau_values)
    branches = build_unified_dense_branches(states)
    pair_indices = list(product(range(len(branches)), repeat=2))
    pair_weights = np.asarray(
        [
            branches[left].rr_weight * branches[right].rr_weight.conjugate()
            for left, right in pair_indices
        ],
        dtype=np.complex128,
    )

    cutoff = float(pair_weight_cutoff)
    if cutoff > 0.0:
        keep = np.abs(pair_weights) >= cutoff
        pair_indices = [
            pair for pair, selected in zip(pair_indices, keep) if selected
        ]
        pair_weights = pair_weights[keep]
    active_branches = {index for pair in pair_indices for index in pair}
    branches = list(branches)
    for index in active_branches:
        branches[index] = prepare_dense_branch_normalization(branches[index])

    state = {
        "branches": branches,
        "thermal": thermal,
        "beta": float(beta),
        "omega": omega,
        "include_ht": bool(include_ht),
        "setup": setup,
        "tau_values": tau_values,
        "n_modes": omega.size,
        "pair_indices": pair_indices,
        "pair_weights": pair_weights,
        "channel_weight_cutoff": cutoff if electronic_damping_shifts is not None else 0.0,
        "incident_frequency_shifts": incident_shifts,
        "branch_phases": build_branch_phases(
            incident_shifts, [branch.time for branch in branches], electronic_damping_shifts
        ),
        "optical_activity": bool(optical_activity),
        "final_marker_cache_budget": max(
            1,
            _FINAL_MARKER_CACHE_BUDGET // cpu_workers,
        ),
    }
    chunks = _pair_chunk_bounds(len(pair_indices), cpu_workers)
    parallel = cpu_workers > 1 and len(chunks) > 1
    C_tau = np.zeros(
        (incident_shifts.size, tau_values.size),
        dtype=np.complex128,
    )
    components_tau = (
        {key: np.zeros_like(C_tau) for key in RROA_CHANNELS}
        if optical_activity
        else {}
    )

    if parallel:
        with ProcessPoolExecutor(
            max_workers=cpu_workers,
            initializer=_worker_init,
            initargs=(state,),
        ) as executor:
            for local_C, local_components in executor.map(
                _pair_chunk_worker, chunks
            ):
                C_tau += local_C
                if local_components is not None:
                    for key in RROA_CHANNELS:
                        components_tau[key] += local_components[key]
    else:
        for chunk in chunks:
            local_C, local_components = _evaluate_pair_chunk(state, chunk)
            C_tau += local_C
            if local_components is not None:
                for key in RROA_CHANNELS:
                    components_tau[key] += local_components[key]

    if optical_activity:
        C_tau = raman_activity_from_totals(
            {
                key: components_tau[key]
                for key in ("alpha2", "b_s_alph", "b_a_alph")
            },
            setup=setup,
        )

    return TauCorrelationBundle(
        raw_correlation=C_tau[0] if incident_shifts.size == 1 else C_tau,
        partition_function=thermal_partition_function(omega, beta),
        components={
            key: values[0] if incident_shifts.size == 1 else values
            for key, values in components_tau.items()
        },
    )


__all__ = ["dense_correlation"]
