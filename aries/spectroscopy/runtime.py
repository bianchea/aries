"""Single execution boundary for prepared spectroscopy calculations."""

from __future__ import annotations

from dataclasses import replace
from collections.abc import Mapping
from itertools import product

import numpy as np

from ..core import DataStage, ProvenanceGraph, ProvenanceNode
from .execution import execute_execution_plan
from .pathway_compiler import CompiledAmplitude, CompiledResponse
from .projected_amplitude_executor import execute_projected_amplitude
from .prepare import ResponseExecutionPlan
from ..core import LabeledTensorSet
from ..results import ChannelResult, ExecutionResult
from .schema import SpectroscopyError


def execute(prepared, *, molecular_cache=None, process_pool=None):
    """Execute one frozen calculation, optionally sharing exact kernels.

    ``molecular_cache`` is a caller-owned cache for a sequence of separately
    prepared response histories. Keys include the exact compiled molecular
    reuse identity, backend, observation, and interval rows; field weighting
    and output transforms remain history-specific.
    """
    if isinstance(prepared.program, CompiledResponse):
        result = execute_response(prepared.execution_plan,
                                  molecular_cache=molecular_cache, process_pool=process_pool)
    elif isinstance(prepared.program, CompiledAmplitude):
        result = execute_amplitude(prepared)
    else:
        raise SpectroscopyError(
            f"unsupported compiled calculation {type(prepared.program).__name__}")
    return _with_molecular_provenance(result, prepared.model.scientific_provenance)


def _with_molecular_provenance(result, metadata):
    """Attach preparation metadata once; never inspect molecular dimensions.

    Numerical arrays, Gaussian execution and coherent assembly are unchanged.
    Empty metadata leaves the result unchanged.
    """
    if not metadata:
        return result
    if isinstance(result, ExecutionResult):
        return replace(result, compilation=dict(result.compilation, **metadata))
    if isinstance(result, Mapping):
        updated = dict(result, **metadata)
        if 'pipeline_result' in updated:
            updated['pipeline_result'] = _with_molecular_provenance(updated['pipeline_result'], metadata)
        return updated
    if hasattr(result, 'pipeline_result') and hasattr(result, 'provenance_manifest'):
        return replace(result, provenance_manifest=dict(result.provenance_manifest, **metadata),
            pipeline_result=_with_molecular_provenance(result.pipeline_result, metadata))
    return result


def execute_response(plan, *, molecular_cache=None, process_pool=None):
    """Execute the exact response plan resolved during preparation."""
    if plan is None:
        raise SpectroscopyError("prepared response has no execution plan")
    if isinstance(plan, ResponseExecutionPlan):
        if (len(plan.entries) == 1 and
                (plan.entries[0].patch is None or
                 getattr(plan.entries[0].patch, "is_empty", False)) and
                not plan.entries[0].coordinates and
                plan.entries[0].coefficient == 1):
            return execute_execution_plan(plan.entries[0].plan,
                                           molecular_cache=molecular_cache, process_pool=process_pool)
        return _execute_response_acquisitions(
            plan, molecular_cache=molecular_cache, process_pool=process_pool)
    return execute_execution_plan(plan, molecular_cache=molecular_cache, process_pool=process_pool)


def _combined_provenance(graphs, *, operation, parameters, outputs):
    graph = ProvenanceGraph()
    for parent in graphs:
        for node in parent.nodes:
            graph = graph.append(node)
    parents = tuple(parent.identity for parent in graphs)
    return graph.append(ProvenanceNode(
        operation, DataStage.MEASUREMENT, parents, tuple(outputs), parameters))


def _sum_datasets(datasets, coefficients, acquisition_details, coordinates):
    first = datasets[0]
    variables = {}
    for name in first.variables:
        variables[name] = sum(
            coefficient * dataset.variables[name]
            for coefficient, dataset in zip(coefficients, datasets))
    provenance = _combined_provenance(
        [dataset.provenance for dataset in datasets],
        operation=("CompleteAcquisitionCombination" if len(datasets) > 1
                   else "CompleteAcquisitionRealization"),
        parameters={"coefficients": tuple(coefficients),
                    "acquisitions": tuple(acquisition_details),
                    "scan_coordinates": dict(coordinates)},
        outputs=first.quantities)
    return type(first)(
        LabeledTensorSet(first.coordinates, variables, first.quantities,
                         first.tensors.metadata), provenance)


def _scan_dataset(datasets, dimensions, grid_shape, coordinates):
    first = datasets[0]
    output_coordinates = dict(first.coordinates)
    output_coordinates.update(coordinates)
    variables, quantities = {}, {}
    for name, spec in first.quantities.items():
        values = [dataset.variables[name] for dataset in datasets]
        shape = np.asarray(values[0]).shape
        variables[name] = np.stack(values).reshape((*grid_shape, *shape))
        quantities[name] = replace(spec, axes=tuple(dimensions) + tuple(spec.axes))
    provenance = _combined_provenance(
        [dataset.provenance for dataset in datasets],
        operation="ScanAssembly",
        parameters={"dimensions": tuple(dimensions),
                    "coordinates": {name: np.asarray(value).tolist()
                                    for name, value in coordinates.items()}},
        outputs=quantities)
    return type(first)(
        LabeledTensorSet(output_coordinates, variables, quantities,
                         first.tensors.metadata), provenance)


def _execute_response_acquisitions(plan, *, molecular_cache=None, process_pool=None):
    entries = plan.entries
    if not entries:
        raise SpectroscopyError("response execution plan has no acquisitions")
    molecular_cache = {} if molecular_cache is None else molecular_cache
    executed = [(entry, execute_execution_plan(
        entry.plan, molecular_cache=molecular_cache, process_pool=process_pool)) for entry in entries]
    dimensions = tuple(dict.fromkeys(
        name for entry, _result in executed for name in (entry.coordinates or {})))
    coordinate_values = {
        name: tuple(sorted({entry.coordinates[name] for entry, _ in executed
                            if name in (entry.coordinates or {})}))
        for name in dimensions}
    grid_shape = tuple(len(coordinate_values[name]) for name in dimensions)
    points = tuple(product(*(coordinate_values[name] for name in dimensions)))
    groups = []
    for point in points or ((),):
        coordinate = dict(zip(dimensions, point))
        selected = [(entry, result) for entry, result in executed
                    if all((entry.coordinates or {}).get(name) == value
                           for name, value in coordinate.items())]
        if not selected:
            raise SpectroscopyError("prepared response scan has a missing grid point")
        groups.append((coordinate, selected))

    completed = []
    for coordinate, selected in groups:
        base_pipeline = selected[0][1].pipeline_result
        if not isinstance(base_pipeline, ExecutionResult):
            raise SpectroscopyError("response executor returned no typed pipeline result")
        channels = {}
        acquisition_details = tuple({
            "plan_hash": entry.plan.plan_hash,
            "coefficient": entry.coefficient,
            "patch": None if entry.patch is None else entry.patch.as_dict(),
            "scan_coordinates": dict(entry.coordinates or {}),
        } for entry, _result in selected)
        parent_graphs = [result.pipeline_result.provenance
                         for _entry, result in selected]
        pipeline_provenance = _combined_provenance(
            parent_graphs,
            operation=("CompleteAcquisitionCombination"
                       if len(selected) > 1 else "CompleteAcquisitionRealization"),
            parameters={"acquisitions": acquisition_details,
                        "scan_coordinates": coordinate},
            outputs=base_pipeline.channels)
        for name in base_pipeline.channels:
            channel_results = [result.pipeline_result.channels[name]
                               for _entry, result in selected]
            datasets = [item.observable for item in channel_results]
            if any(dataset is None for dataset in datasets):
                raise SpectroscopyError(
                    "acquisition combinations require a complete observable result")
            observable = _sum_datasets(
                datasets,
                [entry.coefficient for entry, _result in selected],
                acquisition_details, coordinate)
            # This execution route is specifically for complete acquisitions
            # or scan points; one term's molecular response is not the response
            # of their combined observable.
            channels[name] = ChannelResult(None, observable)
        completed.append(replace(
            base_pipeline, channels=channels, provenance=pipeline_provenance))

    first_outer = executed[0][1]
    if dimensions and len(completed) > 1:
        stacked_channels = {}
        coordinates = {name: np.asarray(values)
                       for name, values in coordinate_values.items()}
        for name in completed[0].channels:
            observables = [item.channels[name].observable for item in completed]
            observable = _scan_dataset(
                observables, dimensions, grid_shape, coordinates)
            stacked_channels[name] = ChannelResult(None, observable)
        scan_provenance = _combined_provenance(
            [item.provenance for item in completed],
            operation="ScanAssembly",
            parameters={"dimensions": dimensions,
                        "coordinates": {name: list(values)
                                        for name, values in coordinate_values.items()}},
            outputs=stacked_channels)
        pipeline = replace(completed[0], channels=stacked_channels,
                           provenance=scan_provenance)
    else:
        pipeline = completed[0]
    updates = {"pipeline_result": pipeline}
    if hasattr(first_outer, "observable_datasets"):
        updates["observable_datasets"] = {
            name: channel.observable for name, channel in pipeline.channels.items()}
    if hasattr(first_outer, "detector_results"):
        updates["detector_results"] = {
            name: next(iter(channel.observable.variables.values()))
            for name, channel in pipeline.channels.items()
            if channel.observable is not None}
    updates["provenance_manifest"] = {
        "operation": "CompleteAcquisitionPlan",
        "parents": [{
            "plan_hash": entry.plan.plan_hash,
            "result_identity": result.pipeline_result.provenance.identity,
            "coefficient": entry.coefficient,
            "patch": None if entry.patch is None else entry.patch.as_dict(),
            "scan_coordinates": dict(entry.coordinates or {}),
        } for entry, result in executed],
        "scan_coordinates": {
            name: list(values) for name, values in coordinate_values.items()},
        "result_identity": pipeline.provenance.identity,
    }
    return replace(first_outer, **updates)


def execute_amplitude(prepared):
    """Run a projected amplitude through its generic molecular plan."""
    return execute_projected_amplitude(prepared)


__all__ = ("execute", "execute_amplitude", "execute_response")
