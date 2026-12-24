"""Memory-bounded molecular sampling and process-pool ownership."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, replace
from multiprocessing import get_context
import os
import time

import numpy as np

from ..auto_phase_safe_gaussian import normalize_backend
from ..errors import ResponseExecutionError
from ..response.compiled import PathwayKernelOracle
from ..shared_pathway_batch import molecular_kernel_reuse_key


@dataclass(frozen=True, eq=False)
class TensorSource:
    """A compiled kernel with a fixed result shape and a picklable output selector."""
    kernel: object
    labels: tuple
    shape: tuple
    select: object

    def evaluate(self, rows):
        times = [dict(zip(self.labels, row, strict=True)) for row in rows]
        return self.select(self.kernel.evaluate_batch(times))


def _kernel(source):
    return source.kernel if isinstance(source, TensorSource) else source.experiment.molecular_kernel


def _clone_worker_experiment(exp):
    """Share prepared scientific data and isolate each worker's kernel caches."""
    new_exp = copy(exp)
    new_exp.molecular_kernel = exp.molecular_kernel.new_worker_kernel()
    bare = getattr(exp, "_bare_overlap_experiment", None)
    if bare is not None:
        new_exp._bare_overlap_experiment = _clone_worker_experiment(bare)
    return new_exp


def new_worker_pathway(pathway):
    """Clone one compiled pathway with an isolated Gaussian runtime context."""
    if isinstance(pathway, TensorSource):
        return replace(pathway, kernel=pathway.kernel.new_worker_kernel())
    return replace(pathway, experiment=_clone_worker_experiment(pathway.experiment))


_MOLECULAR_ROW_WORKER_PATHWAYS = None
_MOLECULAR_ROW_THREAD_LIMIT = None
_MOLECULAR_ROW_WORKER_INIT_SECONDS = 0.0
_MOLECULAR_ROW_WORKER_BLAS_THREADS = ()


def _molecular_row_worker_init(pathways):
    """Install isolated compiled pathways once in a spawned worker."""
    global _MOLECULAR_ROW_WORKER_PATHWAYS
    global _MOLECULAR_ROW_THREAD_LIMIT
    global _MOLECULAR_ROW_WORKER_INIT_SECONDS
    global _MOLECULAR_ROW_WORKER_BLAS_THREADS
    init_started = time.perf_counter()
    try:
        from threadpoolctl import threadpool_limits
    except ImportError as exc:  # pragma: no cover - declared dependency
        raise RuntimeError("process molecular workers require threadpoolctl") from exc
    _MOLECULAR_ROW_THREAD_LIMIT = threadpool_limits(
        limits=1, user_api="blas")
    from threadpoolctl import threadpool_info
    _MOLECULAR_ROW_WORKER_BLAS_THREADS = tuple(
        int(item["num_threads"]) for item in threadpool_info()
        if item.get("user_api") == "blas")
    worker_pathways = []
    for pathway in pathways:
        worker_pathway = new_worker_pathway(pathway)
        _kernel(worker_pathway).runtime_context.gaussian_backend_trace.clear()
        worker_pathways.append(worker_pathway)
    _MOLECULAR_ROW_WORKER_PATHWAYS = tuple(worker_pathways)
    _MOLECULAR_ROW_WORKER_INIT_SECONDS = time.perf_counter() - init_started


@contextmanager
def _molecular_row_diagnostics(context, diagnostics):
    """Keep requested debug history; release new row-only telemetry otherwise.

    These records are never read by molecular propagation or phase tracking.
    Dispatch records are still consumed by the existing execution statistics.
    """
    records = getattr(context, 'block_chain_diagnostics', None)
    start = len(records) if records is not None else 0
    try:yield
    finally:
        if diagnostics != 'debug' and records is not None:
            del records[start:]


def _evaluate_chunk(pathway, start, stop, observation, block, backend, diagnostics):
    """Apply identical backend, validation and cache rules in parent and workers."""
    context = _kernel(pathway).runtime_context
    previous_backend = context.gaussian_backend
    context.gaussian_backend = backend
    trace = context.gaussian_backend_trace
    trace_start = len(trace)
    mode_count = int(getattr(context, "n_modes", 0))
    task_started = time.perf_counter()
    try:
        with _molecular_row_diagnostics(context,diagnostics):
            values = np.asarray(_molecular_history(
                pathway, observation, block, None, backend=backend), complex)
        if values.shape != (stop - start, *_molecular_value_shape(pathway)) or not np.isfinite(values).all():
            raise ResponseExecutionError(
                "molecular evaluator returned an invalid or nonfinite "
                f"molecular row block [{start}:{stop}]")
    except Exception as exc:
        if mode_count >= 64:
            _clear_interval_factor_caches(context)
        raise ResponseExecutionError(
            f"molecular evaluation failed for rows [{start}:{stop}]: {np.asarray(block).tolist()!r}") from exc
    finally:
        context.gaussian_backend = previous_backend
    elapsed = time.perf_counter() - task_started
    records = tuple(trace[trace_start:])
    if diagnostics != "debug":
        del trace[trace_start:]
    released = (_clear_interval_factor_caches(context)
                if mode_count >= 64 else 0)
    return values, elapsed, records, released


def _molecular_row_chunk_worker(task):
    """Evaluate one indexed molecular chunk using worker-local runtime state."""
    if _MOLECULAR_ROW_WORKER_PATHWAYS is None:
        raise RuntimeError("molecular row worker state was not initialized")
    group_index, start, stop, observation, block, backend, diagnostics = task
    pathway = _MOLECULAR_ROW_WORKER_PATHWAYS[group_index]
    values, elapsed, records, released = _evaluate_chunk(
        pathway, start, stop, observation, block, backend, diagnostics)
    return (group_index, start, stop, values, elapsed, os.getpid(), records,
            released, _MOLECULAR_ROW_WORKER_INIT_SECONDS,
            _MOLECULAR_ROW_WORKER_BLAS_THREADS)


class _MolecularRowProcessPool:
    """One spawn pool with pathway/runtime state initialized once per worker."""

    def __init__(self, pathways, workers):
        self.pathways = tuple(pathways)
        self._path_indices = {id(pathway): i
                              for i, pathway in enumerate(self.pathways)}
        self.requested_workers = int(workers)
        self.executor = None
        self.started_at = None
        self.startup_seconds = 0.0

    def ensure_started(self, workers):
        if self.executor is None:
            started = time.perf_counter()
            self.executor = ProcessPoolExecutor(
                # Spawn grows lazily as tasks arrive; the first small batch must
                # not permanently cap subsequent batches at its task count.
                max_workers=self.requested_workers, mp_context=get_context("spawn"),
                initializer=_molecular_row_worker_init,
                initargs=(self.pathways,))
            self.started_at = time.perf_counter()
            self.startup_seconds = self.started_at - started
        return self.executor

    def group_index(self, pathway):
        try:
            return self._path_indices[id(pathway)]
        except KeyError as exc:
            raise ResponseExecutionError(
                "molecular reuse representative is absent from process state") from exc

    def shutdown(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None


@contextmanager
def molecular_workers(paths, workers, pool=None):
    """Borrow an outer pool or own one lazy pool for the current execution."""
    if pool is not None or workers <= 1:
        yield pool
        return
    paths = tuple({id(path): path for path in paths}.values())
    if not paths:
        yield None
        return
    owned = _MolecularRowProcessPool(paths, workers)
    try:
        yield owned
    finally:
        owned.shutdown()


def _molecular_value_shape(pathway):
    if isinstance(pathway, TensorSource):
        return pathway.shape
    exp = pathway.experiment
    if hasattr(exp, 'response_settings'):
        return (len(exp.response_settings),)
    return (3,)*len(exp.output_indices) if hasattr(exp, "correlation_indices") else ()


def _molecular_history(pathway, observation, intervals, cache=None, *, backend=None):
    """Reuse field-free histories within one complete acquisition evaluation."""
    if isinstance(pathway, TensorSource):
        return pathway.evaluate(intervals)
    key = (id(pathway.experiment.molecular_kernel), float(observation),
           intervals.shape, intervals.tobytes(), backend)
    if cache is not None and key in cache:
        return cache[key]
    if hasattr(pathway.experiment, "correlation_indices") or hasattr(pathway.experiment, "response_settings"):
        exp = pathway.experiment
        labels = tuple(x.time_label for x in exp.molecular_kernel.compiled_kernel.source_path.intervals)
        values = exp.molecular_kernel.evaluate_batch([dict(zip(labels,row)) for row in intervals])[exp.molecular_response.output_id]
        if hasattr(exp, 'response_settings'):
            values = np.stack([setting.apply(values) for setting in exp.response_settings], axis=-1)
    else:
        values = PathwayKernelOracle(
            pathway.experiment, observation).evaluate_batch(intervals)[:, 0]
    if cache is not None:
        cache[key] = values
    return values


class _CachedMolecularIdentity(tuple):
    """Hash an immutable molecular identity once, retaining exact tuple equality.

    Physical row keys share this static identity. Rehashing its complete nested
    graph at every row lookup otherwise serializes an appreciable part of the
    computation. A hash collision still compares every original identity value.
    """
    def __new__(cls, value):
        result=super().__new__(cls,value)
        result._cached_hash=hash(tuple(value))
        return result

    def __hash__(self):
        return self._cached_hash

    def __reduce__(self):
        # Python hash seeds can differ in another process or interpreter.
        return type(self),(tuple(self),)


def _molecular_history_cache_key(pathway, observation, intervals, backend):
    rows = np.asarray(intervals, float)
    if isinstance(pathway, TensorSource):
        return ("tensor", pathway, rows.shape, rows.tobytes(), backend)
    try:
        molecular_identity = molecular_kernel_reuse_key(pathway)
    except AttributeError:
        # Lightweight evaluator doubles used by low-level scheduling tests do
        # not carry the compiled Gaussian structure needed for exact grouping.
        molecular_identity = ("uncompiled-object", id(pathway.experiment.molecular_kernel))
    key = (molecular_identity, float(observation), rows.shape, rows.tobytes(), backend)
    return key + ("raw_polynomial_tensor",) if hasattr(pathway.experiment, "correlation_indices") else key


def _support_chunk_size(row_count, workers, requested=None, *, mode_count=None, backend="auto"):
    """Bounded scheduling granularity for independent support-response rows."""
    if requested is not None:
        size = int(requested)
        if size < 1:
            raise ValueError("molecular chunk size must be positive")
        return size
    if int(workers) <= 1:
        if mode_count is not None and int(mode_count) >= 64:
            return max(1, min(16, int(row_count)))
        return max(1, min(256, int(row_count)))
    # Two queued batches per worker amortize transport while retaining load
    # balancing. Small-mode dense kernels benefit from the same 256-row batches
    # as serial execution; large-mode working sets retain their small cap.
    target = (max(1, int(row_count)) + 2 * int(workers) - 1) // (2 * int(workers))
    lower = 8 if mode_count is not None and int(mode_count) >= 64 else 1
    if mode_count is not None and int(mode_count) <= 6 and backend in {"auto", "dense"}:
        lower = 64  # Preserve dense batching and amortize process transport.
    upper = 16 if mode_count is not None and int(mode_count) >= 64 else 256
    return max(1, min(int(row_count), upper, max(lower, target)))


def _clear_interval_factor_caches(context):
    """Release row-specific factors between large-molecule worker chunks."""
    released = 0
    for name in ("propagation_factor_cache", "boundary_factor_cache"):
        cache = getattr(context, name, None)
        if cache is not None:
            released += len(cache)
            cache.clear()
    # Keep assembly buffers but not a growing library of time-specific pivots.
    # The latter can otherwise reach tens of GB per large-molecule worker.
    for workspace in getattr(context, 'block_chain_cache', {}).values():
        pivots = getattr(workspace, 'pivot_cache', None)
        if pivots is not None:
            released += len(pivots.entries)
            pivots.clear()
    return released


def _evaluate_unique_molecular_rows(pathway, rows, observation, *, cache,
                                    backend, workers, diagnostics="summary",
                                    chunk_size=None, process_pool=None):
    """Evaluate unique molecular rows serially or in spawned process chunks.

    Worker processes receive an isolated pathway once in their initializer;
    each task carries only a group/index range and its small interval block.
    Results are written by canonical row offsets, never completion order.
    """
    rows = np.asarray(rows, float)
    if rows.ndim != 2:
        raise ValueError("molecular interval rows must be a two-dimensional array")
    count = len(rows)
    from math import prod
    values = np.empty((count, *_molecular_value_shape(pathway)), complex)
    if count == 0:
        return values, {"workers": 0, "chunk_size": 16, "number_of_chunks": 0,
                        "wall_seconds": 0.0, "total_worker_seconds": 0.0,
                        "parallel_efficiency_estimate": 0.0,
                        "load_imbalance": 0.0, "evaluated_rows": 0,
                        "cached_rows": 0, "short_time_identity_records": 0,
                        "exact_zero_records": 0,
                        "backend_routing": {},
                        "worker_runtime_context_count": 0,
                        "worker_runtime_contexts_isolated": True,
                        "factor_cache_entries_released": 0,
                        "worker_backend": "serial", "process_start_method": None,
                        "pool_startup_seconds": 0.0}

    parent_context = _kernel(pathway).runtime_context
    mode_count = int(getattr(parent_context, "n_modes", 0))
    from ..auto_phase_safe_gaussian import batch_backend
    selected_backend = batch_backend(normalize_backend(backend), count, parent_context,
                                     getattr(_kernel(pathway), 'compiled_kernel', None))
    # Wide tensors can make even one row costly. Expose enough tasks to
    # occupy the pool without forcing the scalar-response minimum batch.
    wide = prod(_molecular_value_shape(pathway)) > 1
    default_chunk = chunk_size is None
    chunk_size = _support_chunk_size(count, workers, chunk_size,
                                    mode_count=mode_count, backend=selected_backend)
    if default_chunk and wide and workers > 1:
        chunk_size = min(chunk_size, max(1, count // (2 * workers)))
    chunks = [(start, min(start + chunk_size, count))
              for start in range(0, count, chunk_size)]
    useful_workers = count if wide else max(1, count // 4)
    effective_workers = min(max(1, int(workers)), len(chunks), useful_workers)
    jobs = []
    cached_rows = 0
    for start, stop in chunks:
        block = rows[start:stop]
        key = None if cache is None else _molecular_history_cache_key(pathway, observation, block, backend)
        if cache is not None and key in cache:
            values[start:stop] = cache[key]
            cached_rows += stop - start
        else:
            jobs.append((start, stop, key))

    route_counts = {"short_time_identity_records": 0, "exact_zero_records": 0}
    backend_routing = {}
    worker_seconds = {}
    worker_processes = set()
    job_keys = {(start, stop): key for start, stop, key in jobs}
    wall_seconds = 0.0
    worker_context_count = 0
    worker_contexts_isolated = True
    worker_backend = "serial"
    process_start_method = None
    pool_startup_seconds = 0.0
    worker_init_seconds = []
    worker_blas_threads = set()
    first_result_seconds = None
    process_wall_started = None
    factor_cache_entries_released = 0
    if jobs:
        from ..temporal.convergence import reserve_molecular
        reserve_molecular(sum(stop-start for start,stop,_ in jobs))
        wall_started = time.perf_counter()
        if effective_workers == 1:
            for start, stop, key in jobs:
                block_values, elapsed, records, released = _evaluate_chunk(
                    pathway, start, stop, observation, rows[start:stop], selected_backend, diagnostics)
                factor_cache_entries_released += released
                worker_seconds["serial"] = worker_seconds.get("serial", 0.0) + elapsed
                worker_context_count = 1
                values[start:stop] = block_values
                if cache is not None:
                    cache[key] = np.asarray(block_values, complex).copy()
                for record in records:
                    route_counts["short_time_identity_records"] += (
                        record.get("route") == "SHORT_TIME_IDENTITY_APPROXIMATION")
                    route_counts["exact_zero_records"] += (
                        record.get("route") == "EXACT_ZERO_IDENTITY")
                    route = str(record.get("selected_backend", "unknown"))
                    backend_routing[route] = backend_routing.get(route, 0) + 1
        else:
            with molecular_workers((pathway,), effective_workers, process_pool) as process_pool:
                pool_was_started = process_pool.executor is not None
                executor = process_pool.ensure_started(effective_workers)
                pool_startup_seconds = (0.0 if pool_was_started
                                         else process_pool.startup_seconds)
                worker_backend = "process"
                process_start_method = "spawn"
                group_index = process_pool.group_index(pathway)
                process_wall_started = time.perf_counter()
                iterator = iter(jobs)
                pending = {}

                def submit_next():
                    try:
                        start, stop, _key = next(iterator)
                    except StopIteration:
                        return False
                    task = (group_index, start, stop, observation,
                            np.ascontiguousarray(rows[start:stop]), selected_backend, diagnostics)
                    pending[executor.submit(_molecular_row_chunk_worker, task)] = (start, stop)
                    return True

                for _ in range(min(len(jobs), 2 * effective_workers)):
                    submit_next()
                while pending:
                    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in completed:
                        start_hint, stop_hint = pending.pop(future)
                        try:
                            (_group, start, stop, block_values, elapsed,
                             process_id, records, released, init_seconds,
                             blas_threads) = future.result()
                        except Exception as exc:
                            raise ResponseExecutionError(
                                f"spawned molecular task failed for reuse group "
                                f"{group_index}, molecular rows "
                                f"[{start_hint}:{stop_hint}]") from exc
                        factor_cache_entries_released += released
                        values[start:stop] = block_values
                        key = job_keys[(start, stop)]
                        if cache is not None:
                            cache[key] = block_values.copy()
                        worker_seconds[process_id] = worker_seconds.get(process_id, 0.0) + elapsed
                        worker_processes.add(process_id)
                        worker_init_seconds.append(init_seconds)
                        worker_blas_threads.update(blas_threads)
                        if first_result_seconds is None:
                            first_result_seconds = time.perf_counter() - process_wall_started
                            first_completed_task_seconds = elapsed
                        for record in records:
                            route_counts["short_time_identity_records"] += (
                                record.get("route") == "SHORT_TIME_IDENTITY_APPROXIMATION")
                            route_counts["exact_zero_records"] += (
                                record.get("route") == "EXACT_ZERO_IDENTITY")
                            route = str(record.get("selected_backend", "unknown"))
                            backend_routing[route] = backend_routing.get(route, 0) + 1
                        submit_next()
            if not pool_was_started:
                pool_startup_seconds = max(
                    pool_startup_seconds, process_pool.startup_seconds)
            if first_result_seconds is not None and not pool_was_started:
                # First completed task includes worker launch, unpickling, and
                # initialization; subtracting its compute is a conservative
                # one-time startup estimate for diagnostics.
                pool_startup_seconds = max(
                    pool_startup_seconds,
                    first_result_seconds - first_completed_task_seconds)
            worker_context_count = len(worker_processes)
            worker_contexts_isolated = len(worker_processes) == worker_context_count
        wall_seconds = time.perf_counter() - wall_started

    worker_total = float(sum(worker_seconds.values()))
    mean_worker = worker_total / max(len(worker_seconds), 1)
    load_imbalance = (max(worker_seconds.values()) / mean_worker - 1.0
                      if mean_worker else 0.0)
    return values, {
        "workers": effective_workers,
        "requested_workers": int(workers),
        "chunk_size": chunk_size,
        "number_of_chunks": len(chunks),
        "scheduled_chunks": len(jobs),
        "wall_seconds": wall_seconds,
        "total_worker_seconds": worker_total,
        "parallel_efficiency_estimate": (
            worker_total / (effective_workers * wall_seconds)
            if effective_workers and wall_seconds else 0.0),
        "load_imbalance": float(load_imbalance),
        "worker_seconds": worker_seconds,
        "evaluated_rows": count - cached_rows,
        "cached_rows": cached_rows,
        "worker_runtime_context_count": worker_context_count,
        "worker_runtime_contexts_isolated": worker_contexts_isolated,
        "worker_process_ids": sorted(worker_processes),
        "worker_init_seconds": worker_init_seconds,
        "worker_blas_thread_counts": sorted(worker_blas_threads),
        "pool_startup_seconds_estimate": pool_startup_seconds,
        "factor_cache_entries_released": factor_cache_entries_released,
        "worker_backend": worker_backend,
        "process_start_method": process_start_method,
        "pool_startup_seconds": pool_startup_seconds,
        "backend_routing": backend_routing,
        **route_counts,
    }


def _temporal_execution_block_size(workers):
    """Schedule two 256-row tiles per worker, one for serial execution."""
    return 256 if workers <= 1 else 512 * int(workers)


def sample_worker_block(group, rows, backend):
    """Keep Gaussian workspaces bounded even when optical tiles are larger."""
    pathway = _MOLECULAR_ROW_WORKER_PATHWAYS[group]
    modes = _kernel(pathway).runtime_context.n_modes
    size = _support_chunk_size(len(rows), 1, mode_count=modes, backend=backend)
    values = np.empty(len(rows), complex)
    elapsed = 0.
    for start in range(0, len(rows), size):
        stop = min(start + size, len(rows))
        values[start:stop], dt, _, _ = _evaluate_chunk(
            pathway, start, stop, 0., rows[start:stop], backend, 'summary')
        elapsed += dt
    return values, elapsed
