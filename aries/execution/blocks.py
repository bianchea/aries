"""Frozen temporal traversal for response tensors and projected amplitudes."""
from dataclasses import dataclass, replace
from functools import lru_cache
from pickle import PicklingError, dumps, loads
from time import perf_counter

import numpy as np

from .. import temporal
from . import molecular


@dataclass
class MolecularBlock:
    """Defer uncached scalar samples to the worker owning their quadrature rows."""
    group: int
    backend: str
    rates: tuple
    store: object  # Parent-only callbacks, never sent through the process queue.
    record_time: object


@lru_cache(maxsize=1)
def _worker_plan(frozen):
    """Reuse the current immutable integration rule across worker tiles."""
    return loads(frozen)


def _contract(task):
    frozen, block, samples, shape, source = task
    plan = _worker_plan(frozen)
    rows = block.molecular_intervals
    raw = None
    elapsed = 0.
    if source is not None:
        group, backend, rates = source
        raw, elapsed = molecular.sample_worker_block(group, rows, backend)
        samples = raw * np.exp(-rows @ np.asarray(rates))
    started = perf_counter()
    partial = np.zeros(shape, complex)
    temporal.accumulate(plan, block, samples, partial)
    return partial, raw, elapsed, perf_counter() - started


def _tiles(block, size, samples, frozen, shape):
    source = None
    if isinstance(samples, MolecularBlock):
        source = (samples.group, samples.backend, samples.rates)
    for start in range(0, len(block.weights), size):
        sl = slice(start, start + size)
        tile = replace(block, coordinates=block.coordinates[sl], events=block.events[sl],
                       molecular_intervals=block.molecular_intervals[sl], weights=block.weights[sl])
        yield frozen, tile, None if source else samples[sl], shape, source


def integrate_blocks(plan, evaluate, output, *, block_size=256, blocks=None, pool=None):
    """Reduce complex partials in source order, before nonlinear detection."""
    if blocks is None:
        blocks = temporal.iter_blocks(plan, block_size=block_size)
    elapsed = 0.
    count = 0
    workers = 1 if pool is None else pool.requested_workers
    frozen = None
    if workers > 1:
        try:
            frozen = dumps(plan, protocol=5)
        except (TypeError, AttributeError, PicklingError):
            # User-defined local scalar functions can only run in the parent.
            workers = 1
    for block in blocks:
        rows = block.molecular_intervals
        count += len(rows)
        unique, inverse = np.unique(rows, axis=0, return_inverse=True)
        parallel = workers > 1 and len(rows) >= 2 and output.size > 1
        args = (block, unique, inverse.reshape(-1))
        samples = evaluate(*args, parallel=True) if parallel else evaluate(*args)
        started = perf_counter()
        if parallel:
            size = max(1, (len(rows) + 2 * workers - 1) // (2 * workers))
            executor = pool.ensure_started(workers)
            tasks = _tiles(block, size, samples, frozen, output.shape)
            offset = 0
            molecular_time = optical_time = 0.
            for partial, raw, seconds, optical in executor.map(_contract, tasks):
                molecular_time += seconds
                optical_time += optical
                output += partial
                if raw is not None:
                    samples.store(offset, raw)
                    offset += len(raw)
            if isinstance(samples, MolecularBlock):
                # The two stages overlap. Attribute wall time in proportion to
                # worker times rather than counting concurrent seconds twice.
                duration = perf_counter() - started
                share = molecular_time / max(molecular_time + optical_time, 1.e-30)
                samples.record_time(duration * share)
                elapsed += duration * (1 - share)
                continue
        else:
            temporal.accumulate(plan, block, samples, output)
        elapsed += perf_counter() - started
    return count, elapsed
