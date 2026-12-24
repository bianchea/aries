"""Lower typed response plans into the Gaussian/Mehler execution machinery."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping
import re
import time

import numpy as np
from ..errors import ResponseExecutionError
from ..temporal.convergence import preparation_phase
from ..results.datasets import quantity_spec as _quantity

from ..auto_phase_safe_gaussian import normalize_backend
from ..finite_pulse import (
    FinitePulseExperiment,
    HistoryLedger,
    ParallelVectorHistoryEvaluator,
    VectorHistoryBatch,
    execute_finite_pulse_response,
    generate_nested_gauss_history,
)
from ..response.compiled import event_times_to_intervals
from ..response.contracts import stable_digest
from ..shared_pathway_batch import pathway_molecular_reuse_groups
from ..execution import molecular as sampling
from ..core import (DataStage, Domain, LabeledTensorSet, ProvenanceGraph,
                    ProvenanceNode, QuantityKind, QuantitySpec, ScalarType)
from ..results import ChannelResult, ExecutionResult, ResponseDataset
from ..results.execution_result import DatasetView
from ..gaussian.contracts import GaussianDiagnostics, KernelBatch
from .direct_gaussian import direct_compile_response_pathway
from .planning import (ResponseWeighting, DirectTimePolicy, MultiAxisScanPolicy,
                          ExecutionPlan)
from .temporal_binding import bind_response_intervals
from .response_measurement import PreparedAcquisition




def _matches_declared_interaction_order(symbolic_pathway, order):
    """Whether a path belongs to the prepared coordinate-grid chronology."""
    if not order:
        return True
    actual = tuple(role for action in symbolic_pathway.actions
                   for role, _component in (action.field_factors or
                       ((action.field_role, action.field_component),)))
    return actual == tuple(order)


def _executed_pathways(symbolic_pathways, execution_domain, order):
    """Freeze the exact channel membership used by preparation and execution."""
    paths = tuple(symbolic_pathways)
    if execution_domain != "response_coordinate_grid":
        return paths
    return tuple(path for path in paths
                 if _matches_declared_interaction_order(path, order))


@dataclass(frozen=True)
class LoweredChannel:
    name: str
    path_indices: tuple[int, ...]
    signal_kind: str
    reference_field_role: str | None
    pathways: tuple = ()
    detector: str = "P"
    measurement: PreparedAcquisition | None = None


@dataclass(frozen=True)
class LoweredResponseProgram:
    execution_plan: ExecutionPlan
    finite_pulse_experiment: FinitePulseExperiment | None
    evaluator: ResponseHistoryEvaluator
    channels: tuple[LoweredChannel, ...]
    output_maps: Mapping[str, Callable]
    measurements: Mapping[str, PreparedAcquisition]
    response_specs: Mapping[str, QuantitySpec]
    temporal_bindings: tuple = ()


@dataclass(frozen=True)
class DirectResponseResult:
    """Generic result for direct-time and projected one-sided domains."""

    raw_response_components: np.ndarray
    output_map_results: object
    detector_results: object
    postprocessed_dataset: DatasetView | None
    timing: object
    provenance_manifest: object
    execution_domain: str
    pipeline_result: object | None = None


def _records_by_history(records, intervals):
    """Associate cheap Gaussian routing records with their physical history."""
    result = [[] for _ in range(len(intervals))]
    by_key = {}
    for index, row in enumerate(np.asarray(intervals, float)):
        by_key.setdefault(tuple(float(x) for x in row), []).append(index)
    sequential = len(records) == len(intervals)
    for position, record in enumerate(records):
        item = dict(record)
        times = item.get("times", {})
        key = tuple(float(x) for x in times.values()) if times else ()
        targets = by_key.get(key, ())
        index = targets[0] if len(targets) == 1 else (
            position if sequential and position < len(result) else None)
        if index is not None:
            result[index].append(item)
    return result


class ResponseHistoryEvaluator:
    """One vector oracle for every compiled pathway of every requested channel."""

    def __init__(self, pathways, supports, observation, *, workers=1,
                 retain_debug_telemetry=False, molecular_cache=None,
                 response_weighting=ResponseWeighting.BARE):
        self.response_weighting = ResponseWeighting(response_weighting)
        self.pathways = tuple(pathways)
        self.supports = tuple(supports)
        self.observation = float(observation)
        self.workers = max(1, int(workers))
        self.retain_debug_telemetry = bool(retain_debug_telemetry)
        self.molecular_cache = molecular_cache
        self._frozen_ledgers = {}
        self.temporal_rules = ()
        self.groups = pathway_molecular_reuse_groups(self.pathways)
        self._path_index = {path.pathway_id: index
                            for index, path in enumerate(self.pathways)}

    def new_worker_evaluator(self):
        """Create an isolated worker evaluator with fresh Gaussian runtime contexts."""
        worker_pathways = tuple(sampling.new_worker_pathway(p) for p in self.pathways)
        worker = ResponseHistoryEvaluator(
            worker_pathways,
            self.supports,
            self.observation,
            workers=1,
            retain_debug_telemetry=self.retain_debug_telemetry,
            response_weighting=self.response_weighting,
        )
        worker._frozen_ledgers = dict(self._frozen_ledgers)
        worker.temporal_rules = self.temporal_rules
        return worker

    def generate_history_ledger(self, experiment, policy):
        """Read the prepared union; changed rules require re-preparation."""
        key = (experiment.manifest['experiment_hash'], policy.identity)
        try:
            return self._frozen_ledgers[key]
        except KeyError:
            raise ResponseExecutionError(
                'history ledger is not prepared for this temporal rule; call prepare()') from None

    def _build_history_ledger(self, experiment, policy):
        """Union prepared domains with exact per-component quadrature weights."""
        event_rows = []
        event_lookup = {}
        weights = []
        for column, support in enumerate(self.supports):
            local_experiment = FinitePulseExperiment(
                self.observation,
                min(item[0] for item in support),
                max(item[1] for item in support),
                experiment.experiment_metadata,
                experiment.molecular_metadata,
                experiment.pulse_metadata,
                experiment.response_program_identity,
                experiment.detector_identity,
                support,
            )
            resolved = (self.temporal_rules[column] if self.temporal_rules and
                        tuple(r.order for r in self.temporal_rules[column].rules[:-1]) == policy.orders
                        else None)
            local = generate_nested_gauss_history(local_experiment, policy,
                                                 _resolved_plan=resolved)
            for event, weight in zip(local.event_times, local.weights):
                key = tuple(float(value) for value in event)
                index = event_lookup.get(key)
                if index is None:
                    index = len(event_rows)
                    event_lookup[key] = index
                    event_rows.append(np.asarray(event, float))
                    weights.append(np.zeros(len(self.pathways), float))
                weights[index][column] += float(weight)
        events = np.asarray(event_rows, float)
        component_weights = np.asarray(weights, float)
        intervals = event_times_to_intervals(events, self.observation)
        identity = stable_digest({
            "experiment": experiment.manifest["experiment_hash"],
            "policy": policy.identity,
            "pathway_supports": self.supports,
            "component_weight_shape": component_weights.shape,
        })
        ids = np.asarray(
            [f"{identity[:16]}-{index:09d}" for index in range(len(events))],
            dtype="U26",
        )
        indices = np.full(events.shape, -1, np.int32)
        for array in (ids, indices, events, intervals, component_weights):
            array.setflags(write=False)
        return HistoryLedger(
            ids, indices, events, intervals, component_weights,
            policy.orders, identity)

    def freeze_history_ledger(self, experiment, policy):
        """Freeze declared coordinate rules and their immutable union before execution."""
        from ..temporal.inference import resolve_ordered_event_rule
        self.temporal_rules = tuple(resolve_ordered_event_rule(
            support, policy.orders, self.observation) for support in self.supports)
        ledger = self._build_history_ledger(experiment, policy)
        self._frozen_ledgers[(experiment.manifest['experiment_hash'], policy.identity)] = ledger

    def _evaluate_group(self, group, intervals, backend):
        context = group[0].experiment.molecular_kernel.runtime_context
        context.gaussian_backend = normalize_backend(backend)
        trace = context.gaussian_backend_trace
        start = len(trace)
        values = sampling._molecular_history(
            group[0], self.observation, intervals, self.molecular_cache,
            backend=backend)
        records = tuple(dict(item) for item in trace[start:])
        if not self.retain_debug_telemetry:
            del trace[start:]
        return group, values, records

    def evaluate_batch(self, event_times, *, gaussian_backend):
        events = np.asarray(event_times, float)
        vertex_count = len(self.supports[0]) if self.supports else 0
        if events.ndim != 2 or events.shape[1] != vertex_count:
            raise ValueError(
                "finite-pulse histories require shape "
                f"(N,{vertex_count})")
        intervals = event_times_to_intervals(events, self.observation)
        items = tuple((group, intervals, gaussian_backend) for group in self.groups)
        # Groups can share one mutable generated-kernel runtime context.  Keep
        # group evaluation serial within a worker; production parallelism is
        # over physical histories with one isolated context per worker.
        evaluated = tuple(self._evaluate_group(*item) for item in items)

        molecular = {}
        routing = [[] for _ in range(len(events))]
        for group, values, records in evaluated:
            for path in group:
                molecular[path.pathway_id] = values
            assigned = _records_by_history(records, intervals)
            for index, history_records in enumerate(assigned):
                routing[index].extend(history_records)

        result = np.empty((len(events), len(self.pathways)), complex)
        from ..response.compiled import pathway_field_products
        for column, path in enumerate(self.pathways):
            values = molecular[path.pathway_id] * interval_damping(
                path, intervals)
            if self.response_weighting is ResponseWeighting.APPLIED_FIELDS:
                values = values * pathway_field_products(
                    path.experiment, events, observation=self.observation)
            active = np.ones(len(events), bool)
            for axis, (lower, upper) in enumerate(self.supports[column]):
                active &= (events[:, axis] >= lower) & (events[:, axis] <= upper)
            result[:, column] = values * active
        return VectorHistoryBatch(result, tuple(tuple(items) for items in routing))




def _kernel_batch(values, *, sample_axis, history_ids, implementation,
                  component_layout=(), tensor_layout=()):
    array = np.asarray(values, complex)
    spec = _quantity(
        "kernel:values", QuantityKind.MOLECULAR_RESPONSE, DataStage.KERNEL,
        axes=(sample_axis,), tensor_indices=tuple(tensor_layout), values=array)
    graph = ProvenanceGraph((ProvenanceNode(
        "MolecularKernel", DataStage.KERNEL, (), (spec.quantity_id,),
        {"implementation": implementation}),))
    return KernelBatch(
        LabeledTensorSet(
            {sample_axis: np.arange(array.shape[0])},
            {spec.quantity_id: array}, {spec.quantity_id: spec}),
        tuple(history_ids), tuple(component_layout), tuple(tensor_layout),
        GaussianDiagnostics(), graph)


def _compilation_manifest(plan):
    return {
        "semantic_plan": plan.semantic_plan.identity,
        "lowered_plan": plan.lowered_plan.identity,
        "execution_domain": plan.execution_domain,
        "stage_identities": {
            "kernel": plan.semantic_plan.kernel.identity,
            "assembly": plan.semantic_plan.assembly.identity,
            "transforms": plan.semantic_plan.transforms.identity,
            "measurement": plan.semantic_plan.measurement.identity,
            "presentation": plan.semantic_plan.presentation.identity,
        },
    }


def _acquire_response(response, binding: PreparedAcquisition) -> ChannelResult:
    """Assemble the prepared coherent group, then apply its observable once."""
    from ..execution.coherent import assemble_response
    from .response_measurement import resolved_output_context

    input_id = response.tensors.metadata.get('measurement_input', binding.optics.input_id)
    response = assemble_response(response, input_id, binding.group)
    optics = resolved_output_context(binding.optics, response)
    observable = binding.acquisition.evaluate(response, binding.fields, optics)
    return ChannelResult(response, observable)


def _native_execution_result(plan, channels, diagnostics, performance):
    graph = ProvenanceGraph()
    for result in channels.values():
        source = result.presentation or result.observable or result.response
        if source is not None:
            for node in source.provenance.nodes:
                graph = graph.append(node)
    return ExecutionResult(channels, diagnostics, graph,
                           _compilation_manifest(plan), performance)


def interval_damping(pathway, intervals):
    rates = getattr(pathway.experiment, "interval_dephasing", ())
    return np.exp(-np.asarray(intervals) @ np.asarray(rates)) if rates else 1.0


def _execute_grid(plan, evaluate, molecular_cache, process_pool):
    """Register every channel representative before a shared pool starts."""
    paths = (group[0] for channel in plan.lowered_executable.channels
             for group in pathway_molecular_reuse_groups(channel.pathways))
    with sampling.molecular_workers(paths, plan.numerical_policy.workers, process_pool) as pool:
        return evaluate(plan, molecular_cache, pool)


def _execute_response_coordinate_grid(plan, molecular_cache=None,
                                           process_pool=None):
    from ..temporal.convergence import needs_assessment
    """Execute selected interval grids; molecular work may use shared workers."""
    if (plan.temporal_plan is not None and
            plan.temporal_plan.observation_conditioned):
        return _execute_observation_conditioned_grid(
            plan, molecular_cache=molecular_cache, process_pool=process_pool)
    from ..response.compiled import pathway_field_products
    from .response_transforms import transform_response
    started = time.perf_counter()
    bound = plan.bound_program
    order = tuple(bound.experiment.interaction_order)
    output_maps, detector_results, channel_results = {}, {}, {}
    dataset_variables, dataset_coordinates, dataset_dimensions = {}, {}, {}
    pathway_metadata, raw_columns = {}, []
    evaluations = 0
    molecular_wall = transform_wall = 0.0
    parameter_evaluations={};convergence_records=[]
    molecular_cache = {} if molecular_cache is None else molecular_cache
    reusable_paths = tuple(path for channel in plan.lowered_executable.channels
                           for path in channel.pathways)
    representatives = {id(path): group[0]
                       for group in pathway_molecular_reuse_groups(reusable_paths)
                       for path in group}
    for channel, lowered in zip(bound.channels, plan.lowered_executable.channels):
        selected = frozenset(lowered.measurement.group.history_ids)
        pairs = tuple((symbolic, compiled) for symbolic, compiled in
                      zip(channel.symbolic.pathways, lowered.pathways)
                      if symbolic.pathway_id in selected)
        if not pairs:
            raise ResponseExecutionError(f"no pathway matches the declared order for {lowered.name}")
        definition = bound.definition.channel(lowered.name)
        prepared_binding = next((item for item in plan.lowered_executable.temporal_bindings
                                 if item[0] == lowered.name), None)
        if prepared_binding is None:
            raise ResponseExecutionError('coordinate-grid execution requires a frozen temporal plan from preparation')
        _, intervals, temporal = prepared_binding
        if plan.integral_plan is not None and (plan.integral_plan.parameter_cases
                or plan.integral_plan.integral.scalar_kernel is None
                or not plan.resolved_temporal_plan.node_blocks
                or needs_assessment(plan.integral_plan)):
            common=plan.integral_plan
            samples,stats=evaluate_temporal_integral(common,tuple(path for _,path in pairs),
                backend=plan.numerical_policy.gaussian_backend,workers=plan.numerical_policy.workers,
                cache=molecular_cache,process_pool=process_pool)
            convergence_records.append(stats['numerical_convergence'])
            axes=common.integral.output_axes or tuple((c.label,c.values)
                for c in common.integral.problem.coordinates if c.role in {'retained','transformed'})
            coordinates={label:np.asarray(v) for label,v in axes};dimensions=tuple(coordinates)
            value=samples.reshape(tuple(len(v) for _,v in axes))*np.exp(1j*np.angle(definition.response_phase))
            target=_quantity(f'{lowered.name}_spectrum',QuantityKind.POLARIZATION,
                            DataStage.RESPONSE,axes=dimensions,values=value)
            target=replace(target,domain=Domain.FREQUENCY)
            graph=ProvenanceGraph((ProvenanceNode('TemporalIntegralContraction',DataStage.RESPONSE,
                (), (target.quantity_id,),{'plan':common.identity,'operations':common.operations}),))
            source=replace(target,quantity_id=f'response:{lowered.name}')
            response=ResponseDataset(LabeledTensorSet(coordinates,{target.quantity_id:value,source.quantity_id:value},
                {target.quantity_id:target,source.quantity_id:source},{'measurement_input':target.quantity_id,
                 'coherent_pathway_group':tuple(symbolic.pathway_id for symbolic,_ in pairs)}),graph)
            result=_acquire_response(response,lowered.measurement)
            channel_results[lowered.name]=result
            observable=result.observable;output_id=lowered.measurement.optics.output_spec.quantity_id
            detector_results[lowered.name]=observable.variables[output_id]
            output_maps[lowered.name]=value
            dataset_coordinates.update(coordinates);dataset_variables.update(result.response.variables)
            dataset_dimensions.update({name:item.axes for name,item in result.response.quantities.items()})
            dataset_variables[f'{lowered.name}_polarization']=value
            dataset_dimensions[f'{lowered.name}_polarization']=dimensions
            raw_columns.append(samples.ravel())
            evaluations+=stats['evaluated_rows'];molecular_wall+=stats['molecular_seconds']
            transform_wall+=stats['fourier_seconds']
            for case,record in stats['parameters'].items():
                parameter_evaluations[case]=parameter_evaluations.get(case,0)+record['evaluated_rows']
            continue
        from ..temporal.nodes import generate_nodes
        coordinates_array, rows, quadrature_weights = generate_nodes(temporal)
        automatic_rule = (isinstance(plan.numerical_policy.temporal, MultiAxisScanPolicy)
                          and plan.numerical_policy.temporal.order_mode == 'auto')
        from ..temporal.phase import AffineImpulseContraction
        if isinstance(plan.field_contraction,AffineImpulseContraction):
            # Nonrectangular quadrature is already frozen. Its rows have no
            # artificial tensor-product molecular axes to reconstruct here.
            coordinates={'quadrature_node':np.arange(len(rows))}
            dimensions=tuple(coordinates);shape=(len(rows),)
            tensor_weights=np.asarray(quadrature_weights)
        elif automatic_rule:
            coordinate_columns = {coordinate.label: index for index, coordinate in
                                  enumerate(temporal.problem.coordinates)}
            coordinates = {}
            for item in intervals:
                if item.operation == 'fixed':
                    continue
                column = coordinate_columns.get(item.coordinate)
                if column is None:
                    raise ResponseExecutionError(
                        f"resolved temporal plan has no coordinate {item.coordinate!r}")
                coordinates[item.coordinate] = np.unique(coordinates_array[:, column])
            dimensions = tuple(coordinates)
            shape = tuple(len(coordinates[name]) for name in dimensions)
            if int(np.prod(shape, dtype=np.int64)) != len(rows):
                raise ResponseExecutionError(
                    'resolved rectangular temporal nodes do not match the response axes')
            tensor_weights = np.asarray(quadrature_weights).reshape(shape)
        else:
            coordinates = {item.coordinate: np.asarray(item.values)
                           for item in intervals if item.operation != 'fixed'}
            dimensions = tuple(coordinates)
            shape = tuple(len(coordinates[name]) for name in dimensions)
            tensor_weights = None
        groups = pathway_molecular_reuse_groups(tuple(path for _, path in pairs))
        molecular = {}
        for group in groups:
            # Reuse is exact at both levels: group pathways by compiled
            # molecular identity, then deduplicate coincident coordinate rows
            # before the shared serial/process molecular evaluator sees them.
            unique, inverse = np.unique(rows, axis=0, return_inverse=True)
            molecular_started = time.perf_counter()
            values_unique, molecular_stats = sampling._evaluate_unique_molecular_rows(
                representatives[id(group[0])], unique,
                bound.experiment.observation_time, cache=molecular_cache,
                backend=plan.numerical_policy.gaussian_backend,
                workers=plan.numerical_policy.workers,
                diagnostics=plan.numerical_policy.diagnostics,
                process_pool=process_pool)
            molecular_wall += time.perf_counter() - molecular_started
            values = values_unique[inverse]
            evaluations += molecular_stats["evaluated_rows"]
            for path in group:
                molecular[id(path)] = values
        columns, pathway_variables = [], {}
        for index, (symbolic, path) in enumerate(pairs, 1):
            values = molecular[id(path)] * interval_damping(path, rows)
            if plan.response_weighting is ResponseWeighting.APPLIED_FIELDS:
                origin = float(bound.experiment.parameters.get('interaction_time', 0.0))
                events = origin + np.column_stack((
                    np.zeros(len(rows)), np.cumsum(rows[:, :-1], axis=1)))
                observations = origin + rows.sum(axis=1)
                values = values * pathway_field_products(
                    path.experiment, events, observation=observations)
            columns.append(values)
            name = f"{lowered.name}_pathway_{index:03d}"
            dataset_variables[name] = values.reshape(shape)
            pathway_variables[name] = values.reshape(shape)
            dataset_dimensions[name] = dimensions
            pathway_metadata[name] = {
                'symbolic_pathway_id': symbolic.pathway_id,
                'branches': tuple(action.branch for action in symbolic.actions),
                'state_pair_history': symbolic.state_pair_history}
        raw_columns.extend(columns)
        raw = np.column_stack(columns)
        batch = _kernel_batch(raw, sample_axis='grid_point',
                              history_ids=tuple(path.pathway_id for _, path in pairs),
                              implementation='PathwayKernelOracle',
                              component_layout=tuple(path.pathway_id for _, path in pairs))
        precursor = raw.sum(axis=1).reshape(shape)
        response_id = f"response:{lowered.name}"
        spec = _quantity(response_id, QuantityKind.RESPONSE_FUNCTION,
                         DataStage.RESPONSE, axes=dimensions, values=precursor)
        graph = batch.provenance.append(ProvenanceNode(
            'CoordinateResponseAssembly', DataStage.RESPONSE,
            ('kernel:values',), (response_id,), {'intervals': intervals}))
        response = ResponseDataset(LabeledTensorSet(
            coordinates, {response_id: precursor, **pathway_variables},
            {response_id: spec, **{name: _quantity(
                name, QuantityKind.RESPONSE_FUNCTION, DataStage.RESPONSE,
                axes=dimensions, values=values) for name, values in pathway_variables.items()}},
            {'pathways': pathway_metadata,
             'coherent_pathway_group': tuple(
                 symbolic.pathway_id for symbolic, _path in pairs),
             'fixed_intervals': {item.interval_id: item.values[0] for item in intervals
                                 if item.operation == 'fixed'}}), graph)
        transform_started = time.perf_counter()
        response = transform_response(response, definition, intervals,
                                      plan.numerical_policy.temporal,
                                      quadrature_weights=tensor_weights,
                                      field_contraction=plan.field_contraction,
                                      molecular_rows=rows,
                                      integral_plan=plan.integral_plan,
                                      output_kind=lowered.measurement.optics.transformed_response_kind,
                                      output_units=('au_polarizability'
                                          if lowered.measurement.optics.transformed_response_kind
                                          is QuantityKind.POLARIZABILITY else None))
        transform_wall += time.perf_counter() - transform_started
        result = _acquire_response(response, lowered.measurement)
        response, observable = result.response, result.observable
        output_id = lowered.measurement.optics.output_spec.quantity_id
        detector_results[lowered.name] = observable.variables[output_id]
        output_maps[lowered.name] = precursor
        channel_results[lowered.name] = result
        dataset_coordinates.update(response.coordinates)
        dataset_variables.update(response.variables)
        dataset_dimensions.update({name: item.axes for name, item in response.quantities.items()})
        # Preserve the public polarization display alias without changing the
        # declared molecular quantity or the evaluator.
        alias = f"{lowered.name}_polarization"
        dataset_variables[alias] = precursor
        dataset_dimensions[alias] = dimensions
    from .response_transforms import postprocess_channels
    dataset_coordinates, dataset_variables, dataset_dimensions = postprocess_channels(
        bound.definition, channel_results, dataset_coordinates,
        dataset_variables, dataset_dimensions, plan.numerical_policy.temporal)
    timing = {'wall_seconds': time.perf_counter() - started,
              'molecular_evaluations': evaluations,
              'molecular_wall_seconds': molecular_wall,
              'transform_wall_seconds': transform_wall,
              'parameter_molecular_evaluations':parameter_evaluations,'numerical_convergence':convergence_records}
    channel_results = {name: ChannelResult(
        result.response if plan.semantic_plan.retention.keep_response else None,
        result.observable if plan.semantic_plan.retention.keep_observable else None)
        for name, result in channel_results.items()}
    pipeline = _native_execution_result(plan, channel_results, {}, timing)
    dataset = DatasetView(dataset_coordinates, dataset_variables,
                           {'variable_dimensions': dataset_dimensions,
                            'pathways': pathway_metadata, 'native_runtime': True})
    # Channels may have different coordinate grids. Raw columns are retained
    # separately when they cannot be concatenated.
    raw = (np.column_stack(raw_columns) if len({len(x) for x in raw_columns}) <= 1
           else tuple(raw_columns))
    provenance = {'execution_domain': plan.execution_domain,
                  'execution_plan_hash': plan.plan_hash,
                  'molecular_evaluations': evaluations}
    return DirectResponseResult(raw, output_maps, detector_results, dataset,
                                timing, provenance, plan.execution_domain, pipeline)


def _execute_observation_conditioned_grid(plan, *, molecular_cache=None,
                                          process_pool=None):
    """Integrate frozen relative-duration nodes at retained source samples.

    Molecular values are evaluated once per unique duration tuple. The frozen
    affine map then reconstructs absolute event times for each retained source
    sample; fields and the declared source transform are inexpensive downstream
    contractions.
    """
    from ..response.compiled import pathway_field_products
    from ..temporal.nodes import generate_nodes
    from .response_transforms import postprocess_channels
    started = time.perf_counter()
    bound = plan.bound_program
    temporal = plan.temporal_plan
    resolved = plan.resolved_temporal_plan
    coordinates, rows, weights = generate_nodes(resolved)
    block = resolved.node_blocks[0]
    if block.event_times is None:
        raise ResponseExecutionError('prepared affine duration rule has no frozen event times')
    q = np.asarray(coordinates)
    event_times = np.asarray(block.event_times[:, :-1])
    observation = np.asarray(q[:, -1], float)
    observations = np.asarray(temporal.observation_times, float)
    if len(rows) != len(observations) * (len(rows) // len(observations)):
        raise ResponseExecutionError('retained source samples do not form a complete tensor rule')
    if q.shape[1] != rows.shape[1] + 1:
        raise ResponseExecutionError('affine duration rule must have one retained source coordinate')
    if not np.array_equal(np.unique(observation), observations):
        raise ResponseExecutionError('frozen source coordinate differs from its declared samples')

    output_maps, detected, channel_results = {}, {}, {}
    dataset_coordinates, dataset_variables, dataset_dimensions = {}, {}, {}
    evaluations = 0
    molecular_wall = field_wall = transform_wall = 0.0
    groups_diagnostics = []
    reusable_paths = tuple(path for channel in plan.lowered_executable.channels
                           for path in channel.pathways)
    representatives = {id(path): group[0]
        for group in pathway_molecular_reuse_groups(reusable_paths)
        for path in group}
    cache = {} if molecular_cache is None else molecular_cache
    from ..core import DataStage, LabeledTensorSet, ProvenanceGraph, ProvenanceNode, QuantityKind
    from ..results import ResponseDataset
    for channel, lowered in zip(bound.channels, plan.lowered_executable.channels):
        pairs = tuple((symbolic, compiled) for symbolic, compiled in
                      zip(channel.symbolic.pathways, lowered.pathways))
        groups = pathway_molecular_reuse_groups(tuple(path for _, path in pairs))
        molecular_by_path = {}
        for group in groups:
            unique, inverse = np.unique(rows, axis=0, return_inverse=True)
            molecular_started = time.perf_counter()
            unique_values, stats = sampling._evaluate_unique_molecular_rows(
                representatives[id(group[0])], unique, 0.0, cache=cache,
                backend=plan.numerical_policy.gaussian_backend,
                workers=plan.numerical_policy.workers,
                diagnostics=plan.numerical_policy.diagnostics,
                process_pool=process_pool)
            molecular_wall += time.perf_counter() - molecular_started
            evaluations += stats['evaluated_rows']
            values = unique_values[inverse]
            for path in group:
                molecular_by_path[id(path)] = values
            groups_diagnostics.append({'pathway_count': len(group),
                                       'unique_duration_rows': len(unique),
                                       **stats})

        started_fields = time.perf_counter()
        time_histories = []
        for symbolic, path in pairs:
            values = molecular_by_path[id(path)] * interval_damping(path, rows)
            values = values * pathway_field_products(
                path.experiment, event_times, observation=observation)
            weighted = (values * weights).reshape(-1, len(observations))
            # Nodes are generated with the retained source coordinate as the
            # last tensor axis, so this reduction integrates only durations.
            time_values = np.sum(weighted, axis=0)
            time_histories.append(time_values)
        field_wall += time.perf_counter() - started_fields
        history_values = np.asarray(time_histories, complex)
        precursor = np.sum(history_values, axis=0)
        response_id = f'response:{lowered.name}'
        response_spec = _quantity(response_id, QuantityKind.POLARIZATION,
            DataStage.RESPONSE, axes=('observation',), values=precursor)
        variables = {response_id: precursor}
        specs = {response_id: response_spec}
        pathway_metadata = {}
        for index, ((symbolic, path), values) in enumerate(zip(pairs, history_values), 1):
            name = f'{lowered.name}_pathway_{index:03d}'
            variables[name] = values
            specs[name] = _quantity(name, QuantityKind.POLARIZATION,
                DataStage.RESPONSE, axes=('observation',), values=values)
            pathway_metadata[name] = {
                'symbolic_pathway_id': symbolic.pathway_id,
                'branches': tuple(action.branch for action in symbolic.actions),
                'state_pair_history': symbolic.state_pair_history}
        response = ResponseDataset(LabeledTensorSet(
            {'observation': observations}, variables, specs,
            {'measurement_input': response_id, 'pathways': pathway_metadata,
             'coherent_pathway_group': tuple(
                 symbolic.pathway_id for symbolic, _path in pairs)}),
            ProvenanceGraph((ProvenanceNode(
                'AffineDurationIntegration', DataStage.RESPONSE, (),
                (response_id,), {'duration_node_count': len(rows),
                                 'unique_molecular_rows': len(np.unique(rows, axis=0)),
                                 'retained_source_samples': len(observations)}),)))
        if temporal.frequencies:
            from ..response.transforms import OneSidedFourierTransform
            transform_started = time.perf_counter()
            spectral_id = f'{response_id}:fourier'
            spectral_spec = replace(response_spec, quantity_id=spectral_id,
                axes=(temporal.frequency_coordinate,), domain=Domain.FREQUENCY)
            response = OneSidedFourierTransform(
                response_id, spectral_spec, 'observation',
                temporal.frequency_coordinate, tuple(temporal.frequencies),
                sign=temporal.transform_sign, prefactor=1+0j).apply(response)
            response = ResponseDataset(LabeledTensorSet(
                response.coordinates, response.variables, response.quantities,
                {**response.tensors.metadata, 'measurement_input': spectral_id,
                 'pathways': pathway_metadata}), response.provenance)
            transform_wall += time.perf_counter() - transform_started
            output_maps[lowered.name] = response.variables[spectral_id]
        else:
            output_maps[lowered.name] = precursor
        result = _acquire_response(response, lowered.measurement)
        response, observable = result.response, result.observable
        output_id = lowered.measurement.optics.output_spec.quantity_id
        detected[lowered.name] = observable.variables[output_id]
        channel_results[lowered.name] = result
        dataset_coordinates.update(response.coordinates)
        dataset_variables.update(response.variables)
        dataset_dimensions.update({name: item.axes for name, item in response.quantities.items()})
    if bound.definition.postprocessing:
        dataset_coordinates, dataset_variables, dataset_dimensions = postprocess_channels(
            bound.definition, channel_results, dataset_coordinates,
            dataset_variables, dataset_dimensions, plan.numerical_policy.temporal)
    timing = {'wall_seconds': time.perf_counter()-started,
              'molecular_evaluations': evaluations,
              'molecular_wall_seconds': molecular_wall,
              'field_contraction_wall_seconds': field_wall,
              'transform_wall_seconds': transform_wall,
              'relative_duration_rows': len(rows),
              'unique_molecular_duration_rows': len(np.unique(rows, axis=0)),
              'observation_scan_points': len(observations),
              'molecular_reuse_groups': groups_diagnostics}
    native_channels = {name: ChannelResult(
        item.response if plan.semantic_plan.retention.keep_response else None,
        item.observable if plan.semantic_plan.retention.keep_observable else None)
        for name, item in channel_results.items()}
    pipeline = _native_execution_result(plan, native_channels, {}, timing)
    dataset = DatasetView(dataset_coordinates, dataset_variables,
        {'variable_dimensions': dataset_dimensions, 'native_runtime': True,
         'observation_conditioned_relative_integration': True})
    raw = np.stack([channel_results[name].response.variables[
        f'response:{name}'] for name in channel_results])
    return DirectResponseResult(raw, output_maps, detected, dataset, timing,
        {'execution_plan_hash': plan.plan_hash,
         'molecular_evaluations': evaluations}, plan.execution_domain, pipeline)


@preparation_phase('molecular_lowering')
def lower_execution_plan(plan: ExecutionPlan, *, pathway_cache=None) -> LoweredResponseProgram:
    """Lower a bound plan into compiled Gaussian vector histories."""
    if plan.lowered_executable is not None:
        return plan.lowered_executable

    bound_program = plan.bound_program

    if not any(channel.symbolic.pathways for channel in bound_program.channels):
        raise ResponseExecutionError("execution plan contains no pathways")

    paths = []
    supports = []
    lowered_channels = []
    for bound_channel in bound_program.channels:
        channel_def = bound_program.definition.channels[bound_channel.symbolic.name]
        channel_paths = []
        begin = len(paths)
        for symbolic_path in bound_channel.symbolic.pathways:
            key = (plan.semantic_plan.kernel.identity, symbolic_path.pathway_id,
                   stable_digest({role: dict(field.values)
                                  for role, field in bound_channel.fields_by_slot.items()}),
                   stable_digest(dict(bound_program.experiment.geometry)))
            compiled_path = None if pathway_cache is None else pathway_cache.get(key)
            if compiled_path is None:
                compiled_path = direct_compile_response_pathway(
                    bound_program, bound_channel, symbolic_path)
                if pathway_cache is not None:
                    pathway_cache[key] = compiled_path
            compiled_path.experiment.interval_dephasing = tuple(
                plan.dynamics.decay_rate(ket, bra) if plan.dynamics is not None else 0.0
                for ket, bra in symbolic_path.state_pair_history[1:])
            channel_paths.append(compiled_path)
            paths.append(compiled_path)
            vertex_supports = []
            for action in symbolic_path.actions:
                factors = action.field_factors or ((action.field_role, action.field_component),)
                factor_supports = tuple(
                    bound_channel.fields_by_slot[factor[0]].support
                    for factor in factors
                )
                vertex_supports.append((
                    max(item[0] for item in factor_supports),
                    min(item[1] for item in factor_supports),
                ))
            supports.append(tuple(vertex_supports))
        indices = tuple(range(begin, len(paths)))
        lowered_channels.append(LoweredChannel(
            bound_channel.symbolic.name,
            indices, bound_channel.symbolic.signal_kind,
            bound_channel.symbolic.reference_field_role,
            tuple(channel_paths), channel_def.detector))

    evaluator = ResponseHistoryEvaluator(
        paths, supports, bound_program.experiment.observation_time,
        workers=plan.numerical_policy.workers,
        retain_debug_telemetry=plan.numerical_policy.diagnostics == "debug",
        response_weighting=plan.response_weighting)
    output_maps = {}
    measurements = {}
    response_specs = {}
    temporal_bindings = []
    for channel, bound_channel in zip(lowered_channels, bound_program.channels):
        measurement_axes = ()
        observation_conditioned = (plan.temporal_plan is not None and
                                   plan.temporal_plan.observation_conditioned)
        if plan.execution_domain == 'support_response':
            temporal = plan.temporal_plan
            measurement_axes = ((temporal.frequency_coordinate,) if temporal.frequencies
                                else ('observation',) if len(temporal.observation_times) > 1 else ())
        if plan.execution_domain == 'response_coordinate_grid' and observation_conditioned:
            temporal = plan.temporal_plan
            measurement_axes = ((temporal.frequency_coordinate,) if temporal.frequencies
                                else ('observation',))
        if plan.execution_domain == "response_coordinate_grid":
            interval_plans = bind_response_intervals(
                bound_channel.symbolic.pathways[0], bound_program.experiment,
                plan.numerical_policy.temporal,
                bound_program.definition.channel(channel.name).axis_operations,
                plan.dynamics)
            from ..temporal.inference import resolve_bound_grid
            temporal_rule = (plan.resolved_temporal_plan
                if plan.resolved_temporal_plan is not None
                else resolve_bound_grid(interval_plans, direct_frequencies=getattr(
                    plan.numerical_policy.temporal, 'frequencies', ())))
            temporal_bindings.append((channel.name, interval_plans, temporal_rule))
            measurement_axes = (((plan.temporal_plan.frequency_coordinate,)
                                 if plan.temporal_plan.frequencies else ('observation',))
                if observation_conditioned else
                tuple(item.coordinate for item in interval_plans
                      if item.operation != "fixed"))
        indices = np.asarray(channel.path_indices, int)
        pathway_resolved = plan.execution_domain == "finite_pulse_multitime"
        order = (tuple(bound_program.experiment.interaction_order)
                 if plan.execution_domain == "response_coordinate_grid" else ())
        pathway_members = _executed_pathways(
            bound_channel.symbolic.pathways, plan.execution_domain, order)
        if not pathway_members:
            raise ResponseExecutionError(
                f"no pathway matches the prepared chronology for {channel.name}")
        output_maps[channel.name] = (
            (lambda _times, values, q=indices: values[:, q])
            if pathway_resolved else
            (lambda _times, values, q=indices: np.sum(values[:, q], axis=1)))
        from .response_measurement import response_acquisition
        response_specs[channel.name], measurements[channel.name] = response_acquisition(
            plan, channel, measurement_axes, bound_channel=bound_channel,
            pathway_resolved=pathway_resolved,
            pathway_members=pathway_members)
        if (channel.reference_field_role and
                plan.response_weighting is ResponseWeighting.APPLIED_FIELDS and
                plan.execution_domain == 'response_coordinate_grid' and
                not observation_conditioned):
            from ..fields import FieldComponent
            from ..temporal.nodes import generate_nodes
            coordinates, rows, _weights = generate_nodes(temporal_rule)
            if (isinstance(plan.numerical_policy.temporal, MultiAxisScanPolicy) and
                    plan.numerical_policy.temporal.order_mode == 'auto'):
                columns = {c.label:j for j,c in enumerate(temporal_rule.problem.coordinates)}
                shape = tuple(len(np.unique(coordinates[:,columns[item.coordinate]]))
                              for item in interval_plans if item.operation != 'fixed')
            else:
                shape = tuple(len(item.values) for item in interval_plans
                              if item.operation != 'fixed')
            acquisition, fields, optics, group = measurements[channel.name]
            origin = float(bound_program.experiment.parameters.get('interaction_time', 0.0))
            reference = fields[0].evaluate((origin+rows.sum(axis=1)).reshape(shape),
                                          FieldComponent.POSITIVE)
            measurements[channel.name] = measurements[channel.name]._replace(
                optics=replace(optics, local_oscillator=reference))

    lowered_channels = [
        replace(channel, measurement=measurements[channel.name])
        for channel in lowered_channels
    ]
    experiment = None
    if plan.execution_domain == "finite_pulse_multitime":
        support = supports[0]
        experiment = FinitePulseExperiment(
            bound_program.experiment.observation_time,
            min(item[0] for item in support), max(item[1] for item in support),
            {"name": bound_program.experiment.name,
             "semantic_hash": bound_program.experiment.semantic_hash,
             "spectroscopy": bound_program.symbolic_ir.spectroscopy_name,
             "spectroscopy_source_hash": bound_program.definition.source_hash,
             "spectroscopy_semantic_hash":
                 bound_program.definition.semantic_declaration_hash,
             "symbolic_ir_hash": bound_program.symbolic_ir.ir_hash,
             "bound_program_hash": bound_program.bound_hash,
             "execution_plan_hash": plan.plan_hash,
             "execution_domain": plan.execution_domain,
             "channels": {
                 item.symbolic.name: {
                     "derived_field_signature":
                         item.symbolic.derived_frequency_signature,
                     "inferred_reference_slot":
                         item.symbolic.reference_field_role,
                     "compiled_symbolic_pathways": len(item.symbolic.pathways),
                 }
                 for item in bound_program.channels
             }},
            {"molecule_hash": bound_program.molecule_hash},
            {key: dict(value.values)
             for key, value in bound_program.experiment.fields.items()},
            plan.plan_hash,
            stable_digest({channel.name: channel.signal_kind
                           for channel in lowered_channels}),
            support)
    if experiment is not None:
        evaluator.freeze_history_ledger(experiment, plan.numerical_policy.temporal)
        temporal_bindings.extend((path.pathway_id, None, rule)
                                 for path, rule in zip(paths, evaluator.temporal_rules))
    return LoweredResponseProgram(
        plan, experiment, evaluator, tuple(lowered_channels), output_maps,
        measurements, response_specs, tuple(temporal_bindings))


def execute_execution_plan(plan: ExecutionPlan, *, molecular_cache=None, process_pool=None, **executor_options):
    """Execute one typed plan by its compiler-inferred generic domain."""
    if plan.execution_domain == 'support_response':
        if executor_options:
            raise TypeError('support quadrature options belong to numerics.temporal')
        return _execute_grid(plan, _execute_support_response, molecular_cache, process_pool)
    if plan.execution_domain == "response_coordinate_grid":
        if executor_options:
            raise TypeError("coordinate grids do not accept finite-pulse options")
        return _execute_grid(plan, _execute_response_coordinate_grid, molecular_cache, process_pool)
    if plan.execution_domain != "finite_pulse_multitime":
        raise ResponseExecutionError(
            f"unsupported execution domain {plan.execution_domain!r}")
    lowered = plan.lowered_executable
    if lowered is None:
        raise ResponseExecutionError("execution requires a prepared response plan")
    numerics = plan.numerical_policy
    options = dict(executor_options)
    options.setdefault("workers", numerics.workers)
    options.setdefault("checkpoint", numerics.checkpoint)
    options.setdefault("gaussian_backend", numerics.gaussian_backend)
    evaluator = lowered.evaluator
    if molecular_cache is not None and numerics.workers == 1:
        cached_evaluator = ResponseHistoryEvaluator(
            evaluator.pathways, evaluator.supports, evaluator.observation,
            retain_debug_telemetry=evaluator.retain_debug_telemetry,
            molecular_cache=molecular_cache, response_weighting=plan.response_weighting)
        # Adding a caller-owned molecular cache must not discard scientific
        # choices frozen by prepare(). The evaluator's ledgers and coordinate
        # rules are immutable prepared state, not runtime scheduling state.
        cached_evaluator._frozen_ledgers = dict(evaluator._frozen_ledgers)
        cached_evaluator.temporal_rules = evaluator.temporal_rules
        evaluator = cached_evaluator
    if numerics.workers > 1:
        # Each worker gets an isolated Gaussian runtime context;
        # sharing mutable determinant/covariance caches across threads is not
        # numerically safe.
        evaluator = ParallelVectorHistoryEvaluator(
            lambda index: (lowered.evaluator if index == 0 else
                           lowered.evaluator.new_worker_evaluator()),
            numerics.workers,
            int(options.get("blas_threads", 1)),
        )
    numerical_result = execute_finite_pulse_response(
        lowered.finite_pulse_experiment, evaluator,
        temporal_policy=numerics.temporal,
        history_response_maps=lowered.output_maps,
        measurements=lowered.measurements,
        response_specs=lowered.response_specs,
        **options)
    channels = {
        name: ChannelResult(
            response if plan.semantic_plan.retention.keep_response else None,
            (numerical_result.observable_datasets[name]
             if plan.semantic_plan.retention.keep_observable else None))
        for name, response in numerical_result.response_datasets.items()
    }
    pipeline = _native_execution_result(
        plan, channels, {
            "cache": numerical_result.cache_statistics,
            "routing": numerical_result.routing_statistics,
        }, numerical_result.timing)
    return replace(numerical_result, pipeline_result=pipeline)


def _execute_support_response(plan, molecular_cache=None, process_pool=None):
    """Finite source integration with fixed/scanned/transformed observation.

    Molecular samples depend only on the temporal quadrature. Frequencies
    occur solely in a memory-bounded final contraction.
    """
    from ..temporal.geometry import origin_reuse_info, UnsupportedTemporalPlan
    from ..response.compiled import pathway_field_products
    started = time.perf_counter()
    temporal = plan.temporal_plan
    policy = plan.numerical_policy.temporal
    cache = {} if molecular_cache is None else molecular_cache
    output_maps, detected, channels = {}, {}, {}
    molecular_evaluations = 0
    approximation_records = exact_zero_records = 0
    relative_candidates = feasible_nodes = field_evaluations = 0
    transformed = temporal.transformed_observation
    field_wall = 0.
    origin_integrals = segments_visited = segments_reused = 0
    local_orders = {}
    molecular_parallel_wall = total_worker_molecular = 0.0
    molecular_parallel_chunks = 0
    molecular_parallel_capacity = 0.0
    molecular_parallel_workers = 1
    molecular_parallel_chunk_size = 0
    molecular_parallel_imbalance = 0.0
    molecular_parallel_groups = []
    molecular_backend_routing = {}
    molecular_process_startup = 0.0
    molecular_process_init_seconds = []
    molecular_process_ids = set()
    molecular_process_blas_threads = set()
    molecular_worker_seconds_by_process = {}
    coordinates = ({temporal.frequency_coordinate: np.asarray(temporal.frequencies)}
                   if temporal.frequencies else {'observation': np.asarray(temporal.observation_times)}
                   if len(temporal.observation_times) > 1 else {})
    axes = tuple(coordinates)
    import hashlib
    coordinate_hash = hashlib.sha256()
    for channel in plan.lowered_executable.channels:
        values = np.zeros(len(temporal.frequencies) or len(temporal.observation_times), complex)
        groups = pathway_molecular_reuse_groups(channel.pathways)
        for group in groups:
            context = group[0].experiment.molecular_kernel.runtime_context
            if transformed is not None:
                if context.propagation_factor_provider is not None or context.propagation_gaussian_data:
                    raise UnsupportedTemporalPlan('transformed response requires clock-independent harmonic propagation; runtime overrides are not declared stationary')
                frozen = plan.resolved_temporal_plan.node_blocks[0]
                segments = frozen.segments
                rows, weights, origins, candidates = (frozen.molecular_rows, frozen.weights,
                                                      frozen.origin_bounds, frozen.candidate_count)
                histories = [(None, rows, origins, weights)]
                relative_candidates += candidates
                feasible_nodes += len(rows)
            else:
                histories = []
                for frozen in plan.resolved_temporal_plan.node_blocks:
                    histories.append((frozen.event_times, frozen.molecular_rows,
                                      np.full(len(frozen.molecular_rows), frozen.retained_value), frozen.weights))
            for time_index, (events, rows, observations, weights) in enumerate(histories):
                if not len(rows):
                    continue
                unique, inverse = np.unique(rows, axis=0, return_inverse=True)
                coordinate_hash.update(unique.tobytes())
                context = group[0].experiment.molecular_kernel.runtime_context
                context.gaussian_backend = normalize_backend(plan.numerical_policy.gaussian_backend)
                molecular_unique, parallel_stats = sampling._evaluate_unique_molecular_rows(
                    group[0], unique, 0.0, cache=cache,
                    backend=plan.numerical_policy.gaussian_backend,
                    workers=plan.numerical_policy.workers,
                    diagnostics=plan.numerical_policy.diagnostics,
                    process_pool=process_pool)
                molecular = molecular_unique[inverse]
                molecular_evaluations += parallel_stats["evaluated_rows"]
                approximation_records += parallel_stats["short_time_identity_records"]
                exact_zero_records += parallel_stats["exact_zero_records"]
                for backend_name, routed in parallel_stats["backend_routing"].items():
                    molecular_backend_routing[backend_name] = (
                        molecular_backend_routing.get(backend_name, 0) + routed)
                molecular_parallel_wall += parallel_stats["wall_seconds"]
                total_worker_molecular += parallel_stats["total_worker_seconds"]
                molecular_parallel_chunks += parallel_stats["scheduled_chunks"]
                molecular_parallel_chunk_size = max(
                    molecular_parallel_chunk_size, parallel_stats["chunk_size"])
                molecular_parallel_capacity += (
                    parallel_stats["workers"] * parallel_stats["wall_seconds"])
                molecular_parallel_workers = max(
                    molecular_parallel_workers, parallel_stats["workers"])
                molecular_parallel_imbalance = max(
                    molecular_parallel_imbalance, parallel_stats["load_imbalance"])
                molecular_parallel_groups.append({
                    "pathway_count": len(group), "unique_rows": len(unique),
                    **parallel_stats})
                molecular_process_startup = max(
                    molecular_process_startup,
                    parallel_stats.get("pool_startup_seconds_estimate", 0.0))
                molecular_process_init_seconds.extend(
                    parallel_stats.get("worker_init_seconds", ()))
                molecular_process_ids.update(
                    parallel_stats.get("worker_process_ids", ()))
                molecular_process_blas_threads.update(
                    parallel_stats.get("worker_blas_thread_counts", ()))
                for worker_id, seconds in parallel_stats.get("worker_seconds", {}).items():
                    molecular_worker_seconds_by_process[str(worker_id)] = (
                        molecular_worker_seconds_by_process.get(str(worker_id), 0.0)
                        + float(seconds))
                if events is None:
                    # Absolute origin is introduced only after molecular
                    # evaluation, solely for fields and Fourier weights.
                    frequencies = np.asarray(temporal.frequencies)
                    field_started = time.perf_counter()
                    # Impulsive constraints can pin the last duration without
                    # generating an integration segment. Keep their natural path.
                    pieces = segments or [(0, len(rows), None, None)]
                    for left, right, segment, order in pieces:
                        if left == right:
                            continue
                        segments_visited += 1
                        if order is not None:
                            local_orders[order] = local_orders.get(order, 0)+1
                        coordinate = rows.shape[1]-1
                        # An interval contributes to the offsets of events
                        # after its edge. Derive observation slope cumulatively.
                        slopes = np.r_[0., np.cumsum(np.arange(rows.shape[1]) == coordinate)]
                        field_slopes = []
                        if plan.response_weighting is ResponseWeighting.APPLIED_FIELDS:
                            for path in group:
                                field_slopes.extend(slopes[j] for j, monomial in
                                    enumerate(path.experiment.field_monomials) if monomial)
                                if path.experiment.readout_field_factors:
                                    field_slopes.append(slopes[-1])
                        reuse = (origin_reuse_info(segment, field_slopes=field_slopes,
                            observation_slope=slopes[-1]) if segment is not None else None)
                        if reuse is not None:
                            segments_reused += 1
                            slope, anchor = reuse
                            anchor_row = rows[left:left+1].copy()
                            anchor_row[0,coordinate] = anchor
                            bounds = np.array([[c+d*anchor for c,d in
                                (segment.origin_lower, segment.origin_upper)]])
                            event_rows, obs, origin_weights = plan.resolved_temporal_plan.origin_rule.expand(
                                anchor_row, bounds)
                            origin_integrals += 1
                            field_evaluations += len(obs) if bounds[0,0] < bounds[0,1] else 0
                            block = rows[left:right]
                            # Fields and active origin bounds are invariant on
                            # this interval. Only the affine observation phase
                            # changes, so reusing their contraction is exact.
                            for path in group:
                                amplitude = molecular[left:right]*interval_damping(path, block)*weights[left:right]
                                product = (pathway_field_products(path.experiment, event_rows, observation=obs)
                                    if plan.response_weighting is ResponseWeighting.APPLIED_FIELDS else np.ones(len(obs)))
                                for start in range(0, len(frequencies), 32):
                                    part = frequencies[start:start+32]
                                    base_weight = np.exp(1j*temporal.transform_sign*part[:,None]*obs) @ (product*origin_weights)
                                    phase = np.exp(1j*temporal.transform_sign*part[:,None]*slope*(block[:,coordinate]-anchor))
                                    values[start:start+len(part)] += base_weight*(phase @ amplitude)
                            continue
                        for q in range(left, right, 256):
                            stop = min(q+256, right)
                            block = rows[q:stop]
                            event_rows, obs, origin_weights = plan.resolved_temporal_plan.origin_rule.expand(
                                block, observations[q:stop])
                            origin_count = len(obs)//len(block)
                            origin_integrals += len(block)
                            if np.any(observations[q:stop,0] < observations[q:stop,1]):
                                field_evaluations += len(obs)
                            field_product = np.zeros(len(obs), complex)
                            for path in group:
                                amplitude = molecular[q:stop] * interval_damping(path, block)
                                product = (pathway_field_products(path.experiment, event_rows, observation=obs)
                                    if plan.response_weighting is ResponseWeighting.APPLIED_FIELDS else np.ones(len(obs)))
                                field_product += np.repeat(amplitude * weights[q:stop], origin_count) * product * origin_weights
                            for start in range(0, len(frequencies), 32):
                                part = frequencies[start:start+32]
                                phase = np.exp(1j*temporal.transform_sign*part[:,None]*obs)
                                values[start:start+len(part)] += phase @ field_product
                    field_wall += time.perf_counter()-field_started
                    continue
                weighted = np.zeros(len(rows), complex)
                for path in group:
                    component = molecular * interval_damping(path, rows)
                    if plan.response_weighting is ResponseWeighting.APPLIED_FIELDS:
                        component *= pathway_field_products(path.experiment, events, observation=observations)
                    weighted += component * weights
                values[time_index] += weighted.sum()
        if not axes:
            values = values[0]
        response_id = f'response:{channel.name}'
        spec = _quantity(response_id, QuantityKind.POLARIZATION if plan.response_weighting is ResponseWeighting.APPLIED_FIELDS
                         else QuantityKind.RESPONSE_FUNCTION, DataStage.RESPONSE, axes=axes, values=values)
        if temporal.frequencies:
            spec = replace(spec, domain=Domain.FREQUENCY)
        graph = ProvenanceGraph((ProvenanceNode('SupportGaussLegendre', DataStage.RESPONSE, (),
            (response_id,), {'orders': temporal.orders, 'observation_window': temporal.observation_window,
                            'transformed_observation': transformed is not None,
                            'relative_interval_orders': transformed.interval_orders if transformed else (),
                            'temporal_order_mode': getattr(plan.numerical_policy.temporal, 'order_mode', 'fixed'),
                            'temporal_resolution': plan.temporal_resolution_diagnostics}),))
        response = ResponseDataset(LabeledTensorSet(
            coordinates, {response_id: values}, {response_id: spec},
            {'coherent_pathway_group': tuple(
                path.pathway_id for path in channel.pathways)}), graph)
        result = _acquire_response(response, channel.measurement)
        output_maps[channel.name] = values
        output_id = channel.measurement.optics.output_spec.quantity_id
        detected[channel.name] = result.observable.variables[output_id]
        channels[channel.name] = result
    import resource
    performance = {'wall_seconds': time.perf_counter()-started,
        'peak_rss': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'molecular_evaluations': molecular_evaluations,
        'candidate_relative_nodes': relative_candidates,
        'feasible_relative_nodes': feasible_nodes,
        'field_origin_nodes': field_evaluations,
        'output_frequencies': len(temporal.frequencies),
        'observation_scan_points': len(temporal.observation_times),
        'short_time_identity_approximation_records': approximation_records,
        'exact_zero_identity_records': exact_zero_records,
        'molecular_coordinates_sha256': coordinate_hash.hexdigest()}
    performance.update(origin_integrals=origin_integrals, segments_visited=segments_visited,
        segments_using_origin_reuse=segments_reused,
        segments_using_normal_origin=segments_visited-segments_reused,
        local_integration_orders=local_orders,
        field_origin_contraction_wall_seconds=field_wall)
    performance.update({
        "molecular_parallel_workers": molecular_parallel_workers,
        "molecular_parallel_workers_requested": plan.numerical_policy.workers,
        "molecular_parallel_chunk_size": molecular_parallel_chunk_size,
        "molecular_parallel_number_of_chunks": molecular_parallel_chunks,
        "molecular_parallel_wall_seconds": molecular_parallel_wall,
        "total_worker_molecular_seconds": total_worker_molecular,
        "parallel_efficiency_estimate": (
            total_worker_molecular / molecular_parallel_capacity
            if molecular_parallel_capacity else 0.0),
        "molecular_parallel_load_imbalance": molecular_parallel_imbalance,
        "molecular_parallel_groups": molecular_parallel_groups,
        "molecular_backend_routing": molecular_backend_routing,
        "molecular_parallel_worker_backend": (
            "process" if molecular_process_ids else "serial"),
        "molecular_parallel_process_start_method": (
            "spawn" if molecular_process_ids else None),
        "molecular_parallel_process_ids": sorted(molecular_process_ids),
        "molecular_parallel_pool_startup_seconds": molecular_process_startup,
        "molecular_parallel_worker_init_seconds": molecular_process_init_seconds,
        "molecular_parallel_blas_thread_counts": sorted(molecular_process_blas_threads),
        "molecular_parallel_worker_seconds_by_process": molecular_worker_seconds_by_process,
        "molecular_parallel_min_worker_seconds": min(
            molecular_worker_seconds_by_process.values(), default=0.0),
        "molecular_parallel_max_worker_seconds": max(
            molecular_worker_seconds_by_process.values(), default=0.0),
        "molecular_parallel_ipc_seconds": None,
    })
    if plan.temporal_resolution_diagnostics is not None:
        performance['temporal_order_mode'] = 'automatic'
        performance['temporal_resolution'] = plan.temporal_resolution_diagnostics
    pipeline = _native_execution_result(plan, channels, {'temporal': performance}, performance)
    return DirectResponseResult(np.asarray(list(output_maps.values())), output_maps, detected,
        DatasetView(coordinates, {f'{k}_polarization': v for k,v in output_maps.items()}),
        performance, {'execution_plan_hash': plan.plan_hash}, plan.execution_domain, pipeline)


__all__ = (
    "ResponseExecutionError", "execute_execution_plan",
)


def evaluate_temporal_integral(plan, paths, **kwargs):
    """Assess through the existing frozen evaluator, before measurement."""
    from ..temporal import assess
    if kwargs.get('cache') is None:kwargs['cache']={}
    paths=tuple(paths)
    with sampling.molecular_workers(paths, kwargs.get("workers", 1), kwargs.get("process_pool")) as pool:
        kwargs["process_pool"] = pool
        output, executed, evidence, work = assess(
            plan, lambda frozen: _evaluate_temporal_integral_once(frozen, paths, **kwargs))
    stats=dict(next(w for w in reversed(work) if not w.get('frozen_result_cache_hits')))
    for key in ('evaluated_rows','cached_rows','molecular_seconds','fourier_seconds',
                'tensor_seconds','orientation_seconds','source_rows'):
        stats[key]=sum(w.get(key,0) for w in work)
    stats['numerical_convergence']=evidence.as_dict()
    stats['executed_temporal_plan_identity']=executed.identity
    return output,stats


def _evaluate_temporal_integral_once(plan, paths, *, backend='auto', workers=1,
                               cache=None, process_pool=None, projector=None, tensor_shape=(),
                               tensor_order=None, source_blocks=None):
    """Supply physical tensors to the one frozen temporal block contraction.

    Scalar readouts and free Cartesian insertions share the same source
    traversal, molecular deduplication, damping and Fourier accumulation.
    An optional bounded iterator of blocks from this same frozen plan permits
    externally coordinated disjoint work. It does not select or refine rules.
    """
    from ..temporal.partition import current_source_session
    session=current_source_session()
    if session is not None:
        if source_blocks is not None:
            raise ValueError('cannot partition an already filtered source traversal')
        limit=sampling._temporal_execution_block_size(workers)
        return session.evaluate(plan,paths,lambda blocks:
            _evaluate_temporal_integral_once(plan,paths,backend=backend,workers=workers,
                cache=cache,process_pool=process_pool,projector=projector,
                tensor_shape=tensor_shape,tensor_order=tensor_order,source_blocks=blocks),limit)
    from math import prod
    from ..execution.blocks import MolecularBlock, integrate_blocks
    from ..convolution.direct import contract_interaction_polarizations
    axes=plan.integral.output_axes or tuple((c.label,c.values) for c in plan.integral.problem.coordinates
                                          if c.role in {'retained','transformed'})
    block_size=sampling._temporal_execution_block_size(workers)
    output=np.zeros((prod(len(v) for _,v in axes),*tensor_shape),complex)
    cache={} if cache is None else cache
    stats=dict(evaluated_rows=0,cached_rows=0,molecular_seconds=0.,fourier_seconds=0.,tensor_seconds=0.,
               orientation_seconds=0.,source_rows=0,worker_backends=set(),parameters={})
    # Physical row keys survive different frozen block boundaries. The existing
    # molecular key preserves quantum/tensor identity across distinct histories.
    row_names={id(path):sampling._CachedMolecularIdentity(sampling._molecular_history_cache_key(path,0.,np.empty((0,plan.integral.problem.event_map.duration_slopes.shape[0])),backend))
               for path in paths}
    def evaluate_block(block, unique, inverse, parallel=False):
        rows = block.molecular_intervals
        if type(cache) is dict and len(cache) > max(4096, block_size * len(paths)):
            cache.clear()
        samples=np.zeros((len(rows),*tensor_shape),complex)
        for path in paths:
            keys=[('temporal_physical_row',row_names[id(path)],tuple(row)) for row in unique]
            missing=[j for j,key in enumerate(keys) if key not in cache]
            if (parallel and len(paths) == 1 and not tensor_shape and tensor_order is None
                    and len(missing) == len(rows) and not sampling._molecular_value_shape(path)):
                from ..auto_phase_safe_gaussian import batch_backend
                from ..temporal.convergence import reserve_molecular
                reserve_molecular(len(rows))
                kernel = sampling._kernel(path)
                selected = batch_backend(normalize_backend(backend), len(rows),
                                         kernel.runtime_context, getattr(kernel, 'compiled_kernel', None))
                def record_time(seconds):
                    stats['molecular_seconds'] += seconds

                def store(start, values):
                    for j, value in enumerate(values, start):
                        cache[keys[inverse[j]]] = value.copy()
                    stats['evaluated_rows'] += len(values)
                    stats['worker_backends'].add('process')
                    if block.parameter_case is not None:
                        entry = stats['parameters'].setdefault(block.parameter_case, dict(evaluated_rows=0, cached_rows=0))
                        entry['evaluated_rows'] += len(values)
                return MolecularBlock(process_pool.group_index(path), selected,
                                      tuple(path.experiment.interval_dephasing), store, record_time)
            fresh,record=sampling._evaluate_unique_molecular_rows(path,unique[missing],0.,cache=None,backend=backend,
                                                            workers=workers,process_pool=process_pool)
            for j,value in zip(missing,fresh,strict=True):cache[keys[j]]=value.copy()
            molecular=np.stack([cache[key] for key in keys])
            record['cached_rows']+=len(keys)-len(missing)
            stats['evaluated_rows']+=record['evaluated_rows'];stats['cached_rows']+=record['cached_rows']
            if block.parameter_case is not None:
                entry=stats['parameters'].setdefault(block.parameter_case,{'evaluated_rows':0,'cached_rows':0})
                entry['evaluated_rows']+=record['evaluated_rows'];entry['cached_rows']+=record['cached_rows']
            stats['molecular_seconds']+=record['wall_seconds'];stats['worker_backends'].add(record['worker_backend'])
            tensors=molecular[inverse]
            if tensor_order is not None:
                order,_=_event_tensor_slots(path)
                permutation=(0,)+tuple(1+order.index(key) for key in tensor_order)
                tensors=np.transpose(tensors,permutation)
            elif tensor_shape and not hasattr(path.experiment,'response_settings'):
                if path.experiment.fields:
                    started=time.perf_counter();projected=[]
                    for tensor in tensors:
                        if projector is not None:
                            before=time.perf_counter();tensor=projector.average_tensor(tensor)
                            stats['orientation_seconds']+=time.perf_counter()-before
                        tensor,_=contract_interaction_polarizations(tensor,path.experiment.optical_field_bindings,
                                                                  path.experiment.fields,path.experiment.output_indices)
                        projected.append(np.moveaxis(np.asarray(tensor),0,-1))
                    tensors=np.asarray(projected);stats['tensor_seconds']+=time.perf_counter()-started
                else:tensors=np.moveaxis(tensors,1,-1)
            damping=np.exp(-rows@np.asarray(path.experiment.interval_dephasing))
            samples+=tensors*damping.reshape((-1,)+(1,)*len(tensor_shape))
        return samples

    stats["source_rows"], stats["fourier_seconds"] = integrate_blocks(
        plan, evaluate_block, output, block_size=block_size, blocks=source_blocks, pool=process_pool)
    return output,stats


def _event_tensor_slots(path):
    """Identify existing Cartesian slots by physical occurrence and quantum leg."""
    labels=path.experiment.output_indices
    slots={label:('observation',j) for j,label in enumerate(path.experiment.correlation_indices)}
    counts={};vectors={}
    from ..fields import FieldComponent
    for binding,label in path.experiment.optical_field_bindings:
        key=(binding.field_id,binding.component.value)
        number=counts.get(key,0);counts[key]=number+1
        slot=('field',*key,number);slots[label]=slot
        vector=np.asarray(path.experiment.fields[binding.field_id].polarization,complex)
        vectors[slot]=vector.conj() if binding.component==FieldComponent.NEGATIVE else vector
    return tuple(slots[label] for label in labels),vectors


def execute_event_grid(prepared, *, molecular_cache=None, process_pool=None):
    """Share molecular workers across all chronological observation groups."""
    with sampling.molecular_workers(prepared.prepared, prepared.calculation.numerics["workers"], process_pool) as pool:
        return _execute_event_grid_impl(prepared, molecular_cache=molecular_cache, process_pool=pool)


def _execute_event_grid_impl(prepared, *, molecular_cache=None, process_pool=None):
    """Sample prepared polynomial-insertion tensors in bounded temporal blocks.

    This uses the same compiled molecular evaluator as driven responses. Only
    the temporal contraction differs: retained event delays have unit weights.
    """
    from math import prod
    from ..results.calculation import CalculationDataset, CalculationResult
    from ..acquisition import resolve_acquisition
    started = time.perf_counter()
    calculation = prepared.calculation
    names, temporal, observations, shape, quadratures = prepared.event_plan
    if len(calculation.groups)>1:
        from dataclasses import replace
        datasets=[];records=[]
        for signature,members in calculation.groups:
            ids={calculation.symbolic_pathways[i].pathway_id for i in members}
            selected=[j for j,p in enumerate(prepared.prepared) if p.pathway_id in ids]
            plans=tuple(quadratures[j] for j in selected) if calculation.experiment.fields else quadratures
            child=replace(prepared,calculation=replace(calculation,groups=((signature,members),)),
                prepared=tuple(prepared.prepared[j] for j in selected),
                event_plan=(names,temporal,observations,shape,plans))
            result=execute_event_grid(child,molecular_cache=molecular_cache,process_pool=process_pool)
            datasets.extend(result.datasets);records.append(result.provenance)
        return CalculationResult(tuple(datasets),dict(calculation.provenance,channels=records,
            molecular_evaluations=sum(r['gaussian_evaluations'] for r in records),
            gaussian_evaluations=sum(r['gaussian_evaluations'] for r in records)))
    frequency_output = any(c.role == 'transformed' for c in temporal.problem.coordinates)
    dual=prepared.event_frequency_dual
    transform_signs = tuple(c.transform_sign for c in temporal.problem.coordinates if c.role=='transformed')
    from ..acquisition.signals import SignalTransform
    quadratic=isinstance(calculation.signal_expression,SignalTransform) and calculation.signal_expression.operation=='abs2'
    # Retain the field axes until compatible histories have interfered. Their
    # labels follow physical occurrences, never chronological vertex numbers.
    order,vectors=_event_tensor_slots(prepared.prepared[0]) if prepared.prepared else ((),{})
    tensor_order=tuple(sorted(order)) if prepared.prepared else tuple(('observation',j) for j in range(len(observations)))
    tensor_shape = (3,)*len(tensor_order)
    values = np.zeros((prod(shape), *tensor_shape), complex)
    cache = {} if molecular_cache is None else molecular_cache
    evaluations = hits = 0
    molecular_seconds = fourier_seconds = orientation_seconds = tensor_seconds = 0.
    worker_backends = set()
    from ..convolution.direct import contract_interaction_polarizations
    pool = process_pool
    if calculation.experiment.fields:
        execution_plans=tuple((plan,(path,)) for plan,path in zip(quadratures,prepared.prepared))
    else:
        if quadratures[0].resolved != temporal:
            raise ValueError('prepared source rules and integral geometry are inconsistent')
        execution_plans=((quadratures[0],prepared.prepared),)
    # Integrate the coherent complex Cartesian sum before any optical or
    # nonlinear measurement. Each history retains its own frozen geometry.
    from ..execution.histories import assess_histories
    initial = tuple(plan for plan, _ in execution_plans)

    def evaluate_history(index, source):
        return _evaluate_temporal_integral_once(
            source, execution_plans[index][1], backend=calculation.numerics["backend"],
            workers=calculation.numerics["workers"], cache=cache, process_pool=pool,
            tensor_shape=tensor_shape, tensor_order=tensor_order)

    executed, work = (), ()
    if execution_plans:
        values, executed, convergence, work = assess_histories(
            initial, evaluate_history, reuse=False)
        evaluations=sum(w['evaluated_rows'] for w in work);hits=sum(w['cached_rows'] for w in work)
        molecular_seconds=sum(w['molecular_seconds'] for w in work)
        fourier_seconds=sum(w['fourier_seconds'] for w in work)
        orientation_seconds=sum(w['orientation_seconds'] for w in work)
        tensor_seconds=sum(w['tensor_seconds'] for w in work)
        quadrature_rows=sum(w['source_rows'] for w in work)
        worker_backends.update(b for w in work for b in w['worker_backends'])
    else:quadrature_rows=0;convergence=None
    values = resolve_acquisition('C').evaluate(values.reshape((*shape,*tensor_shape)), (), None)
    isotropic=calculation.experiment.orientation_distribution=='isotropic'
    quadratic_average=quadratic and isotropic
    started_projection=time.perf_counter()
    if isotropic and not quadratic:
        from ..so3_isotropic import SO3Projector,_candidate_count
        heads=_candidate_count(len(tensor_order))
        values=SO3Projector(len(tensor_order),max_candidates=max(1,heads)).average_tensor(
            values)

    def measure(index, setting):
        values = cartesian
        projections = dict(calculation.observation_polarizations)
        vectors = original_vectors
        if setting is not None:
            from ..fields import FieldComponent
            optical = setting.experiment(calculation.experiment)
            projections = optical.detector.geometry['observation_polarizations']
            vectors = {}
            for key in original_vectors:
                vector = optical.fields[key[1]].polarization.vector
                vectors[key] = vector.conj() if key[2] == FieldComponent.NEGATIVE.value else vector

        retained_observations=[name for name in observations if name not in projections]
        if quadratic_average:
            from ..so3_isotropic import SO3Projector,_candidate_count
            from itertools import product
            rank=len(tensor_order)
            heads=_candidate_count(2*rank)
            projector=SO3Projector(2*rank,max_candidates=max(1,heads))
            measured=np.empty((*shape,*((3,)*len(retained_observations))),float)
            for output_index in np.ndindex(shape):
                tensor=values[output_index]
                outer=np.multiply.outer(tensor,tensor.conj())
                for cart in product(range(3),repeat=len(retained_observations)):
                    components=dict(zip(retained_observations,cart,strict=True))
                    lab=tuple(vectors[key] if key[0]=='field' else
                        np.conjugate(projections[observations[key[1]]]) if observations[key[1]] in projections else
                        np.eye(3)[components[observations[key[1]]]] for key in tensor_order)
                    measured[output_index+cart]=np.real(projector.average(outer,(*lab,*(v.conj() for v in lab))))
            values=measured
        else:
            labels=list(tensor_order)
            for index in range(len(labels)-1,-1,-1):
                key=labels[index]
                if key[0]=='field' or observations[key[1]] in projections:
                    vector=vectors[key] if key[0]=='field' else np.conjugate(projections[observations[key[1]]])
                    values=np.tensordot(values,vector,axes=(len(shape)+index,0))
                    labels.pop(index)
        quantity = QuantityKind.MOLECULAR_CORRELATION.value
        measures=sum(c.role in {'transformed','integrated'} for c in temporal.problem.coordinates)
        value_units=f'au_dipole^{len(observations)}'+(f'*au_time^{measures}' if measures else '')
        if calculation.signal_expression is not None:
            from ..acquisition.signals import transform_signal, SignalTransform
            leg_frequencies = (None,)*len(observations)
            if frequency_output:
                visible=[c for c in temporal.problem.coordinates if c.role in {'retained','transformed'}]
                signed=[np.asarray(c.values).reshape((1,)*j+(len(c.values),)+(1,)*(len(shape)-j-1))*c.transform_sign
                        for j,c in enumerate(visible) if c.role=='transformed']
                free_rank=len(retained_observations)
                leg_frequencies=tuple(None if row is None else
                    np.broadcast_to(sum(coef*w for coef,w in zip(row,signed,strict=True)),shape).reshape((*shape,*((1,)*free_rank)))
                    for row in dual)
                from ..acquisition.signals import quantum_result, Operator
                count = quantum_result(calculation.signal_expression).operators.count(Operator.E)
                if count:
                    quantity = 'emitted_field_correlation'
                    value_units += f'*au_angular_frequency^{count}'
            if quadratic_average:
                from ..acquisition.signals import transform_expectation,quantum_result
                factor=transform_expectation(np.ones_like(values,complex),quantum_result(calculation.signal_expression),leg_frequencies)
                values=values*np.abs(factor)**2
            else:
                reference=None
                if prepared.signal_reference is not None:
                    from .requests import FrequencyCoordinate,ObservationTime
                    output_axis=next(a for a in calculation.axes if isinstance(a.coordinate,FrequencyCoordinate)
                        and (isinstance(a.coordinate.source,ObservationTime) or
                             getattr(getattr(a.coordinate.source,'left',None),'event',None)==observations[-1]))
                    visible=[c for c in temporal.problem.coordinates if c.role in {'retained','transformed'}]
                    index=next(j for j,c in enumerate(visible) if c.label==output_axis.label)
                    reference=np.asarray(prepared.signal_reference).reshape(tuple(
                        len(prepared.signal_reference) if j==index else 1 for j in range(values.ndim)))
                values = transform_signal(values, calculation.signal_expression,
                                          leg_frequencies=leg_frequencies,reference=reference)
            if isinstance(calculation.signal_expression, SignalTransform):
                quantity, value_units = calculation.signal_expression.output_metadata(
                    quantity, value_units)
        coordinates = {c.label: np.asarray(c.values) for c in temporal.problem.coordinates if c.role in {'retained','transformed'}}
        axes = tuple(coordinates) + tuple(n+'.cartesian' for n in retained_observations)
        coordinates.update({n+'.cartesian':np.arange(3) for n in retained_observations})
        units = {c.label:'au_time' for c in temporal.problem.coordinates if c.role in {'retained','transformed'}}
        from ..calculation_ini import _UNITS
        axes_by_label={axis.label:axis for axis in calculation.axes}
        for c in temporal.problem.coordinates:
            if c.role not in {'retained','transformed'}:continue
            axis=axes_by_label[c.label]
            source=axis.coordinate.source if c.role=='transformed' else axis.coordinate
            from .requests import ObservationTime
            if isinstance(source,ObservationTime):
                key='coordinates.detector' if c.role=='transformed' else 'coordinates.detector_time'
            else:
                right=getattr(source.right,'event',getattr(source.right,'field',None))
                left=getattr(source.left,'event',getattr(source.left,'field',None))
                key=f'coordinates.{right} -> {left}'
            unit=calculation.provenance['units'].get(key,{}).get('input',axis.units)
            kind='energy' if c.role=='transformed' else 'time'
            scales=_UNITS[kind][1]
            if unit not in scales:unit=axis.units
            coordinates[c.label]=np.asarray(c.values)/scales[unit]
            units[c.label]=unit
        units.update({n+'.cartesian':'Cartesian XYZ' for n in retained_observations})
        signature = calculation.groups[0][0] if calculation.groups else ()
        dataset = CalculationDataset(quantity, value_units, signature, axes, coordinates, units, values)
        return CalculationResult((dataset,), {})
    from ..polarization_scan import combine
    original_vectors, cartesian = vectors, values
    measured = (combine(calculation.polarizations, measure) if calculation.polarizations
                else measure(0, None))
    tensor_seconds+=time.perf_counter()-started_projection
    return CalculationResult(measured.datasets, dict(calculation.provenance,
        temporal_identity=temporal.identity, observation_order=observations,
        event_source_orders=tuple(r.order for r in temporal.rules),
        event_source_bounds=tuple(c.bounds for c in temporal.problem.coordinates),
        observation_frequency_dual=(tuple(dual) if frequency_output else ()),
        observation_fourier_coordinates=tuple(c.label for c in temporal.problem.coordinates if c.role=='transformed'),
        event_coordinate_roles={c.label:c.role for c in temporal.problem.coordinates},
        observation_fourier_signs=(transform_signs if frequency_output else ()),
        event_source_nodes=tuple(tuple(r.nodes) for r in temporal.rules) if frequency_output else (),
        event_source_weights=tuple(tuple(r.weights) for r in temporal.rules) if frequency_output else (),
        event_source_rules_by_path=tuple(tuple((c.label,c.bounds,tuple(r.nodes),tuple(r.weights))
            for c,r in zip(plan.resolved.problem.coordinates,plan.resolved.rules)) for plan in executed)
            if calculation.experiment.fields else (),
        executed_temporal_plan_identities=tuple(plan.identity for plan in executed),
        reused_history_integrals=sum(w.get('reused_history_integrals', 0) for w in work),
        quadrature_plan_identity=stable_digest(tuple(plan.identity for plan in quadratures)),
        quadrature_order_sets=tuple(sorted({tuple(r.order for r in plan.resolved.rules)
            for plan in executed},key=repr)),
        quadrature_rows=quadrature_rows,numerical_convergence=None if convergence is None else convergence.as_dict(),
        temporal_operations=tuple(plan.operations for plan,_ in execution_plans),
        estimated_source_rows=sum(plan.estimated_rows for plan in quadratures),
        fixed_coordinates={c.label:c.values[0] for c in temporal.problem.coordinates if c.role == 'fixed'},
        gaussian_evaluations=evaluations, molecular_evaluations=evaluations, molecular_cache_hits=hits,
        compiled_molecular_graphs=len(prepared.prepared), cartesian_tensor_order=tensor_order,
        orientation_operation=('quadratic SO(3)' if quadratic_average else 'coherent SO(3)' if isotropic else 'none'),
        molecular_seconds=molecular_seconds, frequency_contraction_seconds=fourier_seconds,
        orientation_seconds=orientation_seconds, molecular_worker_backends=tuple(sorted(worker_backends)),
        tensor_contraction_seconds=tensor_seconds,
        event_source_rows=quadrature_rows,
        empty_correlation=not prepared.prepared,
        wall_seconds=time.perf_counter()-started, correlation_convention='chronological left insertions; terminal trace'))


def assess_polarization(plans, cache, process_pool):
    """Refine the phased sum of response histories on a common output grid."""
    from ..execution.histories import assess_histories

    parameter_evaluations = {}

    def evaluate_history(index, source):
        plan = plans[index]
        (channel,) = plan.lowered_executable.channels
        try:
            part, stats = _evaluate_temporal_integral_once(
                source, channel.pathways, backend=plan.numerical_policy.gaussian_backend,
                workers=plan.numerical_policy.workers, cache=cache, process_pool=process_pool,
                tensor_shape=sampling._molecular_value_shape(channel.pathways[0]))
        finally:
            for path in channel.pathways:
                sampling._clear_interval_factor_caches(path.experiment.molecular_kernel.runtime_context)
        for case, record in stats.get("parameters", {}).items():
            parameter_evaluations[case] = parameter_evaluations.get(case, 0) + record["evaluated_rows"]
        phase = plan.bound_program.definition.channel(channel.name).response_phase
        return part * np.exp(1j * np.angle(phase)), stats

    result = assess_histories((p.integral_plan for p in plans), evaluate_history,
                              reuse=True)
    return (*result, parameter_evaluations)
