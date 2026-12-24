"""Production finite-pulse execution for arbitrary vertex count.

Temporal geometry and declared quadrature are prepared by ``aries.temporal``.
This module evaluates frozen histories, shares vector results, handles
restartable checkpoints and records result provenance.  Spectroscopy remains entirely in the response program,
output maps and detectors supplied by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Protocol, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .auto_phase_safe_gaussian import (
    AUTO,
    G0,
    G4,
    POLICY_VERSION,
    normalize_backend,
    normalize_selected_backend,
)
from .provenance import stable_digest
from .core import (DataStage, Domain, LabeledTensorSet, ProvenanceGraph,
                   ProvenanceNode, QuantityKind, QuantitySpec, ScalarType)
from .gaussian.contracts import GaussianDiagnostics, KernelBatch
from .results import ResponseDataset


class FinitePulseExecutionError(RuntimeError):
    pass


class InvalidConditionalInterval(FinitePulseExecutionError):
    pass


class GaussianClosureFailure(FinitePulseExecutionError):
    pass


class CheckpointCorruption(FinitePulseExecutionError):
    pass


class ProvenanceMismatch(FinitePulseExecutionError):
    pass


@dataclass(frozen=True)
class NestedGaussPolicy:
    orders: tuple[int, ...]
    coordinate_system: str = "absolute_chronological"
    support_policy: str = "exact_interaction_support"

    def __post_init__(self):
        object.__setattr__(self, "orders", _orders(self.orders))
        if self.coordinate_system != "absolute_chronological":
            raise ValueError(
                "production finite-pulse execution requires absolute_chronological coordinates"
            )

    @property
    def history_count(self):
        return int(np.prod(self.orders))

    @property
    def identity(self):
        return stable_digest(
            {
                "kind": "nested_gauss",
                "orders": self.orders,
                "coordinate_system": self.coordinate_system,
                "support_policy": self.support_policy,
            }
        )


def _orders(value):
    result = tuple(int(x) for x in value)
    if not result or any(x < 1 for x in result):
        raise ValueError("anisotropic orders must contain positive integers")
    return result


@dataclass(frozen=True)
class FinitePulseExperiment:
    observation_time: float
    interaction_lower: float
    interaction_upper: float
    experiment_metadata: Mapping[str, Any]
    molecular_metadata: Mapping[str, Any]
    pulse_metadata: Mapping[str, Any]
    response_program_identity: str
    detector_identity: str
    interaction_supports: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self):
        lo = float(self.interaction_lower)
        hi = min(float(self.interaction_upper), float(self.observation_time))
        if not np.isfinite([lo, hi, self.observation_time]).all() or not lo < hi:
            raise InvalidConditionalInterval(
                "interaction support must be finite, ordered, and end no later than observation"
            )
        object.__setattr__(self, "interaction_lower", lo)
        object.__setattr__(self, "interaction_upper", hi)
        supports = self.interaction_supports
        if supports is None:
            supports = ((lo, hi),) * 3
        supports = tuple(
            (float(a), min(float(b), float(self.observation_time))) for a, b in supports
        )
        if not supports or any(not a < b for a, b in supports):
            raise InvalidConditionalInterval(
                "one finite interaction support interval per vertex is required"
            )
        object.__setattr__(self, "interaction_supports", supports)

    @property
    def manifest(self):
        data = {
            "experiment": self.experiment_metadata,
            "molecular": self.molecular_metadata,
            "pulses": self.pulse_metadata,
            "response_program": self.response_program_identity,
            "detector": self.detector_identity,
            "observation_time": self.observation_time,
            "interaction_support": [self.interaction_lower, self.interaction_upper],
            "interaction_supports": self.interaction_supports,
        }
        return {
            **data,
            "experiment_hash": stable_digest(data),
            "molecular_hash": stable_digest(self.molecular_metadata),
            "pulse_hash": stable_digest(self.pulse_metadata),
            "response_program_hash": stable_digest(self.response_program_identity),
            "detector_hash": stable_digest(self.detector_identity),
        }


@dataclass(frozen=True)
class HistoryLedger:
    ids: np.ndarray
    indices: np.ndarray
    event_times: np.ndarray
    intervals: np.ndarray
    weights: np.ndarray
    rule: tuple[int, ...]
    identity: str


def generate_nested_gauss_history(
    experiment: FinitePulseExperiment, policy: NestedGaussPolicy, *, _resolved_plan=None
) -> HistoryLedger:
    """Generate exact conditional ``t1 < ... < td <= observation`` nodes."""
    dimension = len(policy.orders)
    if len(experiment.interaction_supports) != dimension:
        raise InvalidConditionalInterval(
            "quadrature order count must equal interaction support count")
    # Declared conditional rules use the same preparation model as other
    # temporal domains; this adapter retains the public ledger identity.
    from .temporal.inference import resolve_ordered_event_rule
    from .temporal.nodes import generate_nodes
    try:
        resolved = _resolved_plan
        if resolved is None:
            resolved = resolve_ordered_event_rule(experiment.interaction_supports,
                                                 policy.orders, experiment.observation_time)
        elif (tuple(c.bounds for c in resolved.problem.coordinates[:-1]) != experiment.interaction_supports
              or tuple(r.order for r in resolved.rules[:-1]) != policy.orders
              or resolved.problem.coordinates[-1].values != (experiment.observation_time,)):
            raise ValueError('frozen temporal rule does not match the declared event domain')
        coordinates, intervals, weights = generate_nodes(resolved)
        events = coordinates[:, :-1]
    except ValueError as exc:
        raise InvalidConditionalInterval(str(exc)) from exc
    indices = np.indices(policy.orders).reshape(dimension, -1).T.astype(np.int32)
    signature = {
        "experiment": experiment.manifest["experiment_hash"],
        "policy": policy.identity,
    }
    identity = stable_digest(signature)
    ids = np.asarray(
        [f"{identity[:16]}-{i:09d}" for i in range(len(events))], dtype="U26"
    )
    for array in (ids, indices, events, intervals, weights):
        array.setflags(write=False)
    return HistoryLedger(
        ids, indices, events, intervals, weights, policy.orders, identity
    )


@dataclass
class RoutingTelemetry:
    histories: int = 0
    closures: int = 0
    g4: int = 0
    g0_structural: int = 0
    all_g4_histories: int = 0
    mixed_histories: int = 0
    all_g0_histories: int = 0
    other_g0: int = 0

    def add_history(self, records: Sequence[Mapping[str, Any]]):
        self.histories += 1
        self.closures += len(records)
        g4 = g0 = 0
        for record in records:
            selected = normalize_selected_backend(
                record.get("selected_backend", G0))
            reason = str(record.get("structural_reason") or record.get("fallback_reason") or "").upper()
            if selected == G4:
                self.g4 += 1
                g4 += 1
            elif reason:
                self.g0_structural += 1
                g0 += 1
            else:
                self.other_g0 += 1
                g0 += 1
        if g4 and g0:
            self.mixed_histories += 1
        elif g4:
            self.all_g4_histories += 1
        else:
            self.all_g0_histories += 1

    def as_dict(self):
        return dict(self.__dict__)


@dataclass(frozen=True)
class VectorHistoryBatch:
    values: np.ndarray
    routing: tuple[tuple[Mapping[str, Any], ...], ...] = ()


class VectorHistoryEvaluator(Protocol):
    def evaluate_batch(
        self, event_times: np.ndarray, *, gaussian_backend: str
    ) -> Any: ...


class ParallelVectorHistoryEvaluator:
    """Outer-history parallel adapter with one independent oracle per worker.

    ``evaluator_factory(worker_index)`` must return isolated generated-kernel
    contexts. This avoids sharing mutable Gaussian caches while allowing each
    worker to run with one BLAS thread.
    """

    def __init__(self, evaluator_factory, workers, blas_threads=1):
        self.workers = int(workers)
        self.blas_threads = int(blas_threads)
        if self.workers < 1 or self.blas_threads < 1:
            raise ValueError("worker counts must be positive")
        self.evaluators = tuple(evaluator_factory(i) for i in range(self.workers))

    def generate_history_ledger(self, experiment, policy):
        """Delegate deterministic custom-ledger generation to one worker."""
        factory = getattr(self.evaluators[0], "generate_history_ledger", None)
        return (factory(experiment, policy) if factory is not None
                else generate_nested_gauss_history(experiment, policy))

    def evaluate_batch(self, event_times, *, gaussian_backend):
        events = np.asarray(event_times, float)
        chunks = [
            x for x in np.array_split(np.arange(len(events)), self.workers) if len(x)
        ]

        def call(pair):
            worker, ids = pair
            return ids, self.evaluators[worker].evaluate_batch(
                events[ids], gaussian_backend=gaussian_backend
            )

        with ThreadPoolExecutor(max_workers=min(self.workers, len(chunks))) as pool:
            replies = list(pool.map(call, enumerate(chunks)))
        # deterministic assembly independent of completion order
        routing = [None] * len(events)
        has_routing = False
        first = np.asarray(
            (
                replies[0][1].values
                if isinstance(replies[0][1], VectorHistoryBatch)
                else replies[0][1]
            )
        )
        if first.ndim == 1:
            first = first[:, None]
        assembled = np.empty((len(events), first.shape[1]), dtype=first.dtype)
        for ids, raw in replies:
            batch = (
                raw
                if isinstance(raw, VectorHistoryBatch)
                else VectorHistoryBatch(np.asarray(raw), ())
            )
            array = np.asarray(batch.values)
            if array.ndim == 1:
                array = array[:, None]
            assembled[ids] = array
            if batch.routing:
                has_routing = True
                for local, index in enumerate(ids):
                    routing[index] = batch.routing[local]
        if has_routing and any(item is None for item in routing):
            raise FinitePulseExecutionError(
                "parallel evaluators must either all provide routing telemetry or all omit it"
            )
        return VectorHistoryBatch(assembled, tuple(routing) if has_routing else ())


class SharedVectorHistoryCache:
    """Exact semantic history cache; values are vector molecular responses."""

    def __init__(self, namespace: str):
        self.namespace = namespace
        self._values = {}
        self.hits = 0

    def key(self, event):
        return stable_digest(
            {"namespace": self.namespace, "event": np.asarray(event, float)}
        )

    def get(self, event):
        key = self.key(event)
        if key in self._values:
            self.hits += 1
            return self._values[key]

    def put(self, event, value):
        self._values[self.key(event)] = np.asarray(value, complex).copy()

    def __len__(self):
        return len(self._values)


@dataclass(frozen=True)
class FinitePulseResult:
    raw_response_components: np.ndarray
    output_map_results: Mapping[str, complex]
    detector_results: Mapping[str, Any]
    timing: Mapping[str, Any]
    cache_statistics: Mapping[str, Any]
    routing_statistics: Mapping[str, Any]
    provenance_manifest: Mapping[str, Any]
    pipeline_result: object | None = None
    response_datasets: Mapping[str, ResponseDataset] = field(default_factory=dict)
    observable_datasets: Mapping[str, object] = field(default_factory=dict)


def _checkpoint_load(path, identity):
    if not path.exists():
        return {}, {}
    try:
        data = np.load(path, allow_pickle=False)
        if str(data["identity"].item()) != identity:
            raise ProvenanceMismatch("checkpoint identity mismatch")
        ids = data["ids"].astype(str)
        values = data["values"]
        return {key: values[i] for i, key in enumerate(ids)}, json.loads(
            str(data["metadata"].item())
        )
    except ProvenanceMismatch:
        raise
    except Exception as exc:
        raise CheckpointCorruption(str(exc)) from exc


def _checkpoint_save(path, identity, values, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(sorted(values))
    array = np.asarray([values[x] for x in ids], complex)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            identity=identity,
            ids=ids,
            values=array,
            metadata=json.dumps(metadata, sort_keys=True),
        )
    temporary.replace(path)


def merge_checkpoints(inputs, output):
    """Merge deterministic outer-history shards, rejecting provenance drift."""
    inputs = tuple(map(Path, inputs))
    identity = None
    merged = {}
    metadata = {}
    for item in inputs:
        if not item.exists():
            raise CheckpointCorruption(f"missing checkpoint shard {item}")
        try:
            data = np.load(item, allow_pickle=False)
            current = str(data["identity"].item())
            if identity is None:
                identity = current
            elif current != identity:
                raise ProvenanceMismatch("checkpoint shards have different identities")
            ids = data["ids"].astype(str)
            values = np.asarray(data["values"])
            for index, key in enumerate(ids):
                if key in merged and not np.array_equal(merged[key], values[index]):
                    raise CheckpointCorruption(f"conflicting value for history {key}")
                merged[key] = values[index]
            metadata = json.loads(str(data["metadata"].item()))
        except (ProvenanceMismatch, CheckpointCorruption):
            raise
        except Exception as exc:
            raise CheckpointCorruption(str(exc)) from exc
    if identity is None:
        raise CheckpointCorruption("no checkpoint shards supplied")
    _checkpoint_save(
        Path(output), identity, merged, {**metadata, "merged_shards": len(inputs)}
    )
    return Path(output)


def _evaluate_ledger(
    experiment,
    ledger,
    evaluator,
    history_response_maps,
    detectors,
    measurements,
    response_specs,
    gaussian_backend,
    cache,
    checkpoint_path,
    batch_size,
):
    checkpoint_values, _ = (
        _checkpoint_load(checkpoint_path, ledger.identity)
        if checkpoint_path
        else ({}, {})
    )
    values = [None] * len(ledger.ids)
    missing = []
    telemetry = RoutingTelemetry()
    actual = 0
    for i, (hid, event) in enumerate(zip(ledger.ids, ledger.event_times)):
        cached = checkpoint_values.get(str(hid))
        if cached is None:
            cached = cache.get(event)
        if cached is None:
            missing.append(i)
        else:
            values[i] = cached
    for start in range(0, len(missing), batch_size):
        loc = missing[start : start + batch_size]
        events = ledger.event_times[loc]
        raw = evaluator.evaluate_batch(events, gaussian_backend=gaussian_backend)
        batch = (
            raw
            if isinstance(raw, VectorHistoryBatch)
            else VectorHistoryBatch(np.asarray(raw), ())
        )
        array = np.asarray(batch.values, complex)
        if array.ndim == 1:
            array = array[:, None]
        if array.shape[0] != len(loc) or not np.all(np.isfinite(array)):
            raise GaussianClosureFailure(
                "vector history evaluator returned invalid/nonfinite values"
            )
        for q, index in enumerate(loc):
            values[index] = array[q]
            cache.put(ledger.event_times[index], array[q])
            actual += 1
            if batch.routing:
                telemetry.add_history(batch.routing[q])
        if checkpoint_path:
            checkpoint_values.update({str(ledger.ids[i]): values[i] for i in loc})
            _checkpoint_save(
                checkpoint_path,
                ledger.identity,
                checkpoint_values,
                {"completed": len(checkpoint_values), "rule": ledger.rule},
            )
    vectors = np.asarray(values, complex)
    kernel_spec = QuantitySpec(
        "kernel:histories", QuantityKind.MOLECULAR_RESPONSE,
        DataStage.KERNEL, Domain.HISTORY, ("history",), ("component",),
        "au", ScalarType.COMPLEX)
    kernel_graph = ProvenanceGraph((ProvenanceNode(
        "MolecularKernel", DataStage.KERNEL, (), (kernel_spec.quantity_id,),
        {"implementation": type(evaluator).__name__,
         "backend": gaussian_backend}),))
    kernel_batch = KernelBatch(
        LabeledTensorSet(
            {"history": np.arange(len(vectors))},
            {kernel_spec.quantity_id: vectors},
            {kernel_spec.quantity_id: kernel_spec}),
        tuple(str(item) for item in ledger.ids),
        tuple(f"component_{index}" for index in range(vectors.shape[1])),
        (), GaussianDiagnostics(), kernel_graph)
    vectors = kernel_batch.tensors.variables[kernel_spec.quantity_id]
    weights = np.asarray(ledger.weights)
    component_weighted = weights.ndim == 2
    if component_weighted:
        if weights.shape != vectors.shape:
            raise FinitePulseExecutionError(
                "component-resolved quadrature weights must match vector histories")
        weighted_vectors = vectors * weights
        raw_total = np.sum(weighted_vectors, axis=0)
    else:
        weighted_vectors = vectors
        raw_total = np.sum(vectors * weights[:, None], axis=0)
    # Only typed measurements can declare a retained pathway axis.
    pathway_maps = {name for name, spec in response_specs.items()
                    if "pathway" in spec.axes}
    mapped = {}
    for name, mapper in history_response_maps.items():
        result = np.asarray(mapper(ledger.event_times, weighted_vectors))
        if result.ndim == 1:
            result = result[:, None]
        if result.shape[0] != len(vectors) or not np.all(np.isfinite(result)):
            raise FinitePulseExecutionError(
                f"output map {name} returned invalid values"
            )
        total = (np.sum(result, axis=0) if component_weighted else
                 np.sum(result * weights[:, None], axis=0))
        mapped[name] = (total if name in pathway_maps else
                        complex(total[0]) if total.size == 1 else total)
    assembled = {
        name: (np.sum(value, axis=-1) if name in pathway_maps
               else value)
        for name, value in mapped.items()
    }
    detected = {
        name: callback(assembled, raw_total) for name, callback in detectors.items()
    }
    response_datasets = {}
    observable_datasets = {}
    for name, acquisition_call in measurements.items():
        spec = response_specs[name]
        acquisition, fields, optics, group = acquisition_call
        graph = kernel_batch.provenance
        graph = graph.append(
            ProvenanceNode("HistoryResponseMap", DataStage.RESPONSE,
                           (kernel_spec.quantity_id,), (spec.quantity_id,),
                           {"ordering": "before_quadrature"},
                           fused_at="response_assembly"))
        graph = graph.append(ProvenanceNode("CausalIntegration", DataStage.RESPONSE,
                           (spec.quantity_id,), (spec.quantity_id,),
                           {"rule": ledger.rule}))
        response = ResponseDataset(LabeledTensorSet(
            ({"pathway": np.arange(np.asarray(mapped[name]).shape[-1])}
             if "pathway" in spec.axes else {}),
            {spec.quantity_id: np.asarray(mapped[name])},
            {spec.quantity_id: spec},
            {"coherent_pathway_group": group.history_ids }), graph)
        from .execution.coherent import assemble_response
        response = assemble_response(response, optics.input_id, group)
        observable = acquisition.evaluate(response, fields, optics)
        response_datasets[name] = response
        observable_datasets[name] = observable
        output_id = next(iter(observable.variables))
        value = np.asarray(observable.variables[output_id])
        detected[name] = value.item() if value.size == 1 else value
    return (ledger, raw_total, assembled, detected, telemetry, actual,
            response_datasets, observable_datasets)


def execute_finite_pulse_response(
    experiment: FinitePulseExperiment,
    response_program: VectorHistoryEvaluator,
    *,
    temporal_policy: NestedGaussPolicy,
    history_response_maps: Mapping[str, Callable] = None,
    detectors: Mapping[str, Callable] = None,
    measurements: Mapping[str, object] = None,
    response_specs: Mapping[str, object] = None,
    gaussian_backend: str = AUTO,
    workers: int = 1,
    blas_threads: int = 1,
    checkpoint: Path | str | None = None,
    cache: SharedVectorHistoryCache | None = None,
    batch_size: int = 256,
) -> FinitePulseResult:
    """Evaluate one frozen declared history ledger without refinement.

    Canonical preparation supplies a cached ledger. For the low-level
    experiment/policy convenience API, prepare the declared geometry once
    before entering molecular evaluation. There is no tolerance controller.
    """
    backend = normalize_backend(gaussian_backend)
    history_response_maps = dict(history_response_maps or {})
    detectors = dict(detectors or {})
    measurements = dict(measurements or {})
    response_specs = dict(response_specs or {})
    if set(measurements) != set(response_specs):
        raise ValueError("each native measurement requires one response QuantitySpec")
    started = time.perf_counter()
    ledger_factory = getattr(response_program, "generate_history_ledger", None)
    ledger = (ledger_factory(experiment, temporal_policy) if ledger_factory is not None
              else generate_nested_gauss_history(experiment, temporal_policy))
    if int(workers) > 1 and not isinstance(
        response_program, ParallelVectorHistoryEvaluator
    ):
        if hasattr(response_program, "clone_for_worker"):
            response_program = ParallelVectorHistoryEvaluator(
                response_program.clone_for_worker, workers, blas_threads
            )
        elif not getattr(response_program, "outer_parallelism_managed", False):
            raise ValueError(
                "workers>1 requires clone_for_worker(), an explicit "
                "ParallelVectorHistoryEvaluator, or an evaluator that "
                "declares outer_parallelism_managed"
            )
    manifest = {
        **experiment.manifest,
        "temporal_backend": "conditional_anisotropic_nested_gauss",
        "quadrature_orders": temporal_policy.orders,
        "gaussian_backend": backend,
        "gaussian_policy_version": POLICY_VERSION,
        "workers": int(workers),
        "blas_threads_per_worker": int(blas_threads),
    }
    namespace = stable_digest(
        {
            "experiment": experiment.manifest,
            "program": experiment.response_program_identity,
        }
    )
    cache = cache or SharedVectorHistoryCache(namespace)
    cp = None
    if checkpoint:
        suffix = "x".join(map(str, temporal_policy.orders))
        cp = Path(checkpoint).with_name(Path(checkpoint).stem + f"_{suffix}.npz")
    (ledger, raw, mapped, detected, telemetry, actual,
     response_datasets, observable_datasets) = _evaluate_ledger(
        experiment, ledger, response_program, history_response_maps, detectors,
        measurements, response_specs, backend, cache, cp, batch_size)
    wall = time.perf_counter() - started
    manifest["result_hash"] = stable_digest(
        {"manifest": manifest, "raw": raw, "mapped": mapped, "detected": detected}
    )
    return FinitePulseResult(
        raw,
        mapped,
        detected,
        {
            "wall_seconds": wall,
            "workers": workers,
            "blas_threads_per_worker": blas_threads,
            "histories_per_second": ledger.ids.size / max(wall, 1e-300),
        },
        {
            "unique_histories": len(cache),
            "molecular_evaluations": actual,
            "cache_hits": cache.hits,
        },
        telemetry.as_dict(),
        manifest,
        None,
        response_datasets,
        observable_datasets,
    )


# The finite-pulse public entry is intentionally spectroscopy-neutral.  The
# alias keeps normal user code concise without exporting validation helpers.
execute_response = execute_finite_pulse_response


__all__ = [
    name
    for name in globals()
    if name
    in {
        "NestedGaussPolicy",
        "FinitePulseExperiment",
        "HistoryLedger",
        "VectorHistoryBatch",
        "SharedVectorHistoryCache",
        "RoutingTelemetry",
        "ParallelVectorHistoryEvaluator",
        "FinitePulseResult",
        "generate_nested_gauss_history",
        "execute_finite_pulse_response",
        "execute_response",
        "merge_checkpoints",
        "InvalidConditionalInterval",
        "GaussianClosureFailure",
        "CheckpointCorruption",
        "ProvenanceMismatch",
    }
]
