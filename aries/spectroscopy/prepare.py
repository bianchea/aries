"""Resolve spectroscopy and bundle values into one executable plan.

This module is the orchestration boundary between public specifications and
the existing numerical machinery.  Text and manifests are parsed once,
semantic compilation is performed once, and the resulting immutable
``PreparedCalculation`` is the exact value consumed by execution and explain.

The command-line interface is intentionally only an adapter to this service.
"""
from __future__ import annotations

from dataclasses import dataclass, replace,field
from ..temporal.convergence import budgeted_preparation
from functools import cached_property
from itertools import product
from typing import Mapping

import numpy as np

from .acquisition_syntax import (
    AcquisitionSpec, Measurement, MeasurementPatch, WeightedMeasurementTerm,
)
from .calculation_bundle import CalculationBundle
from .pathway_compiler import CompiledAmplitude, CompiledResponse, compile_pathway
from .pathway_syntax import PathwaySpec
from .planning import (ExecutionPlan, MultiAxisScanPolicy, ResponseWeighting,
                       lower_numerics, plan_execution)
from .requests import (
    DifferenceCoordinate, FieldCenterRealization, FieldFrequency, FieldTime,
    FrequencyAxisPlan, FrequencyCoordinate, MolecularInterval, ObservationTime,
    RequestPlan, ResponseScanAxis,
)
from .._semantic_identity import semantic_digest
from .schema import SpectroscopyError
from ..temporal.geometry import (SupportGaussLegendrePolicy)
from .temporal_binding import (compile_temporal_plan, field_support)
from .acquisition_contracts import validate_acquisition


def zero_pathway_property(pathway, properties, zero_properties=None):
    """Identify one exact-zero resolved factor, without hiding invalid data.

    The optional name set is local to preparation: shared property tensors need
    inspecting only once, without persisting decisions about mutable arrays.
    """
    if zero_properties is None:
        zero_properties = {name for name, block in properties.items()
                           if block.is_identically_zero}
    uses = []
    if pathway.readout is not None:
        uses.append((pathway.readout, pathway.steps[-1].after, None))
    for index, step in enumerate(pathway.steps):
        if pathway.closure == 'amplitude':
            pair = (step.before.surface, step.after.surface)
        elif step.use.side == 'bra':
            pair = (step.after[1], step.before[1])
        else:
            pair = (step.before[0], step.after[0])
        uses.append((step.use, pair, index))
    reason = None
    for use, pair, index in uses:
        block = properties.get(use.property_name)
        if (block is None or block.data_is_missing or
                (block.source_surface, block.target_surface) != tuple(pair)):
            return None  # Let the existing physical validator diagnose it.
        if reason is None and use.property_name in zero_properties:
            reason = dict(kind='identically_zero_readout' if index is None else
                          'identically_zero_interaction', property_name=use.property_name,
                          vertex_index=index)
    return reason


def _mode_count(model):
    frequencies = getattr(model, "backend_arrays", {}).get("freqs_initial")
    if frequencies is not None:
        return int(np.asarray(frequencies).size)
    for surface in model.surfaces.values():
        frequencies = surface.arrays.get("frequencies")
        if frequencies is not None:
            return int(np.asarray(frequencies).size)
    return 1


def _boundary_tuple(value, count, label):
    if isinstance(value, (tuple, list, np.ndarray)):
        result = []
        for item in value:
            if isinstance(item, (float, np.floating)):
                if not float(item).is_integer():
                    raise SpectroscopyError(
                        f"boundary {label!r} occupation {item!r} must be an integer")
                result.append(int(item))
            elif isinstance(item, (int, np.integer)):
                result.append(int(item))
            else:
                try:
                    f = float(item)
                    if not f.is_integer():
                        raise SpectroscopyError(
                            f"boundary {label!r} occupation {item!r} must be an integer")
                    result.append(int(f))
                except (ValueError, TypeError):
                    raise SpectroscopyError(
                        f"boundary {label!r} occupation {item!r} must be an integer")
        result = tuple(result)
        if len(result) != count:
            raise SpectroscopyError(
                f"boundary {label!r} has {len(result)} occupations; expected {count}")
        if any(item < 0 for item in result):
            raise SpectroscopyError("vibrational occupations must be non-negative")
        return result
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value) or not float(value).is_integer() or value < 0:
            raise SpectroscopyError(
                f"boundary {label!r} occupation {value!r} must be a non-negative integer")
        value = str(int(value))
    elif isinstance(value, (int, np.integer)):
        if value < 0:
            raise SpectroscopyError(
                f"boundary {label!r} occupation {value!r} must be a non-negative integer")
        value = str(int(value))
    text = str(value)
    quanta = [0] * count
    if text.isdigit():
        quanta[0] = int(text)
        return tuple(quanta)
    for token in text.split(","):
        token = token.strip()
        if ":" not in token:
            raise SpectroscopyError(
                f"boundary {label!r} resolves to invalid occupation {value!r}")
        mode_text, occupation_text = token.split(":", 1)
        if not mode_text.isdigit() or not occupation_text.isdigit():
            raise SpectroscopyError(
                f"boundary {label!r} mode and quanta must be integers")
        mode, occupation = int(mode_text), int(occupation_text)
        if mode < 1 or mode > count:
            raise SpectroscopyError(
                f"mode index {mode} out of range (1..{count})")
        quanta[mode - 1] = occupation
    return tuple(quanta)


def _boundary_assignments(value, count, label):
    """Resolve one occupation vector or an explicit ordered vector list."""
    if (isinstance(value, (tuple, list, np.ndarray)) and len(value) > 0 and
            isinstance(value[0], (tuple, list, np.ndarray))):
        assignments = tuple(_boundary_tuple(item, count, label) for item in value)
        if not assignments:
            raise SpectroscopyError(
                f"boundary {label!r} requires at least one assignment")
        if len(set(assignments)) != len(assignments):
            raise SpectroscopyError(
                f"boundary {label!r} contains duplicate assignments")
        return assignments
    return _boundary_tuple(value, count, label)


def resolve_boundaries(spectroscopy, model, declared=None):
    """Resolve compact pure-state labels without touching pathway semantics."""
    if spectroscopy.closure != "amplitude":
        return None
    labels = (spectroscopy.steps[0].before.boundary,
              spectroscopy.steps[-1].after.boundary)
    count = _mode_count(model)
    declared, result = dict(declared or {}), {}
    for label in labels:
        if label is None:
            raise SpectroscopyError(
                "amplitude path requires initial/final boundary labels")
        literal = (str(label).isdigit() or all(
            token.strip().count(":") == 1 and
            all(part.isdigit() for part in token.strip().split(":"))
            for token in str(label).split(",")))
        if literal:
            value = label
        elif label in declared:
            value = declared[label]
        else:
            raise SpectroscopyError(
                f"unresolved symbolic vibrational boundary {label!r}; "
                "declare it under request.boundaries")
        result[label] = _boundary_assignments(value, count, label)
    return result


def _axis_values(axis, *, scales, label):
    if axis.values is None:
        if axis.disposition == "scan":
            raise SpectroscopyError(
                f"scanned coordinate {label!r} requires explicit values")
        return ()
    values = np.asarray(axis.values, dtype=float).reshape(-1)
    if not values.size or not np.all(np.isfinite(values)):
        raise SpectroscopyError(
            f"coordinate {label!r} requires finite numeric values")
    if axis.units not in scales:
        raise SpectroscopyError(
            f"coordinate {label!r} has unsupported units {axis.units!r}")
    return tuple(float(value * scales[axis.units]) for value in values)


def _axis_label(axis):
    return axis.label or repr(axis.coordinate.as_dict())


def _field_role_order(spectroscopy):
    return tuple(field.name for step in spectroscopy.steps
                 for field in step.use.fields)


def _field_vertex_positions(spectroscopy):
    positions = {}
    for index, step in enumerate(spectroscopy.steps):
        for role in {field.name for field in step.use.fields}:
            positions.setdefault(role, []).append(index)
    return positions


def _timing_field_reference(name, spectroscopy, experiment, coordinate):
    """Resolve a request field name without inverting bindings lossy."""
    bindings = experiment.bindings
    if spectroscopy is None:
        if name in bindings:
            role = name
        elif name in experiment.fields:
            candidates = [role for role, physical in bindings.items()
                          if physical == name]
            if len(candidates) > 1:
                raise SpectroscopyError(
                    f"ambiguous timing coordinate {coordinate!r}: physical field "
                    f"{name!r} is bound to symbolic roles {candidates}; name a "
                    "unique pathway role")
            role = candidates[0] if candidates else name
        else:
            raise SpectroscopyError(
                f"timing coordinate {coordinate!r} names unknown field or role "
                f"{name!r}")
        physical = bindings.get(role, role)
        if physical not in experiment.fields:
            raise SpectroscopyError(
                f"timing coordinate {coordinate!r} resolves to unknown physical "
                f"field {physical!r}")
        return role, physical, None

    positions = _field_vertex_positions(spectroscopy)
    if name in positions:
        candidates = [name]
    elif name in experiment.fields:
        candidates = [role for role in positions
                      if bindings.get(role, role) == name]
        if not candidates:
            # A physical field can be an experimental timing anchor without
            # being a molecular interaction role (e.g. a pump-probe reference).
            return None, name, None
    else:
        candidates = []
    if len(candidates) != 1:
        vertices = [f"{role}@v{index + 1}"
                    for role, indices in positions.items()
                    for index in indices]
        if len(candidates) > 1:
            reason = (f"physical field {name!r} maps to multiple pathway roles: "
                      f"{candidates}")
        else:
            reason = f"no pathway role resolves field or role {name!r}"
        raise SpectroscopyError(
            f"ambiguous or unresolved timing coordinate {coordinate!r}: {reason}; "
            f"pathway vertices are {vertices}")
    role = candidates[0]
    indices = positions[role]
    if len(indices) != 1:
        raise SpectroscopyError(
            f"ambiguous timing coordinate {coordinate!r}: symbolic role "
            f"{role!r} occurs at pathway vertices "
            f"{tuple(index + 1 for index in indices)}")
    physical = bindings.get(role, role)
    if physical not in experiment.fields:
        raise SpectroscopyError(
            f"timing coordinate {coordinate!r} maps role {role!r} to unknown "
            f"physical field {physical!r}")
    return role, physical, indices[0]


def _response_interval(source, spectroscopy, experiment):
    """Resolve an impulsive response axis without erasing its source coordinate."""
    if isinstance(source, MolecularInterval):
        if source.index < 1:
            raise SpectroscopyError("molecular intervals are one-based")
        return source.index
    if not isinstance(source, DifferenceCoordinate):
        raise SpectroscopyError(f"unsupported response coordinate {source.as_dict()!r}")
    order = _field_role_order(spectroscopy)
    if isinstance(source.left, FieldTime) and isinstance(source.right, FieldTime):
        coordinate = source.as_dict()
        _left_role, left, left_vertex = _timing_field_reference(
            source.left.field, spectroscopy, experiment, coordinate)
        _right_role, right, right_vertex = _timing_field_reference(
            source.right.field, spectroscopy, experiment, coordinate)
        if any(experiment.fields[name].envelope is not None or
               experiment.fields[name].profile != "impulsive"
               for name in (left, right)):
            return None
        if left_vertex is None or right_vertex is None:
            raise SpectroscopyError(
                "impulsive molecular response delays must identify pathway roles")
        if left_vertex != right_vertex + 1:
            raise SpectroscopyError("response delay must connect adjacent vertices")
        # In the ideal impulse limit, interaction times are pinned to centers.
        # Keep the public source coordinate on the plan for explicit provenance.
        return left_vertex
    if isinstance(source.left, ObservationTime) and isinstance(source.right, FieldTime):
        _role, _physical, vertex = _timing_field_reference(
            source.right.field, spectroscopy, experiment, source.as_dict())
        if not order or vertex != len(spectroscopy.steps) - 1:
            raise SpectroscopyError(
                "detection-time coordinate must start at the final vertex")
        return len(spectroscopy.steps)
    raise SpectroscopyError(f"unsupported response coordinate {source.as_dict()!r}")


def _frequency_sign(program, interval):
    assignments = getattr(program, "sign_assignments", ())
    if not assignments:
        raise SpectroscopyError("frequency transform has no resolved field signs")
    signs = tuple(assignments[0])
    cursor = cumulative = 0
    for index, step in enumerate(program.spec.steps, 1):
        count = len(step.use.fields)
        cumulative += sum(signs[cursor:cursor + count])
        cursor += count
        if index == interval:
            if cumulative == 0:
                raise SpectroscopyError(f"Fourier sign for t{interval} is ambiguous")
            return 1 if cumulative > 0 else -1
    raise SpectroscopyError(f"response has no propagation interval t{interval}")


def _field_center_realizations(axes, experiment, spectroscopy=None):
    """Solve field-center differences using the first declared center as gauge."""
    scales = {"au": 1.0, "atomic": 1.0,
              "fs": 41.341373336561364}
    constraints, scanned = [], []
    for axis in axes:
        coordinate = axis.coordinate
        if not (isinstance(coordinate, DifferenceCoordinate) and
                isinstance(coordinate.left, FieldTime) and
                isinstance(coordinate.right, FieldTime)):
            continue
        _left_role, left, _ = _timing_field_reference(
            coordinate.left.field, spectroscopy, experiment,
            coordinate.as_dict())
        _right_role, right, _ = _timing_field_reference(
            coordinate.right.field, spectroscopy, experiment,
            coordinate.as_dict())
        if all(experiment.fields[name].envelope is None and
               experiment.fields[name].profile == "impulsive"
               for name in (left, right)):
            continue
        if axis.disposition == "retain":
            a, b = experiment.fields[left].center, experiment.fields[right].center
            if a is None or b is None:
                raise SpectroscopyError("retained field delay needs declared centers")
            values = (a - b,)
        else:
            values = _axis_values(axis, scales=scales, label=_axis_label(axis))
            if axis.disposition == "fixed" and len(values) != 1:
                raise SpectroscopyError("fixed field delay needs one value")
        constraints.append((left, right, axis.disposition, values,
                            _axis_label(axis)))
        if axis.disposition == "scan":
            scanned.append((_axis_label(axis), values))
    if not constraints:
        return ()

    realizations = []
    for selected in product(*(values for _label, values in scanned)):
        selection = dict(zip((label for label, _values in scanned), selected))
        adjacency = {}
        for left, right, disposition, values, label in constraints:
            delta = selection[label] if disposition == "scan" else values[0]
            adjacency.setdefault(right, []).append((left, delta))
            adjacency.setdefault(left, []).append((right, -delta))
        centers = {name: field.center for name, field in experiment.fields.items()
                   if field.center is not None}
        visited = set()
        for name in experiment.fields:
            if name in visited or name not in adjacency:
                continue
            component, pending = set(), [name]
            while pending:
                current = pending.pop()
                if current in component:
                    continue
                component.add(current)
                pending.extend(target for target, _delta in adjacency[current])
            anchor = next((candidate for candidate in experiment.fields
                           if candidate in component and candidate in centers), None)
            if anchor is None:
                raise SpectroscopyError(
                    "field-time differences require a declared anchor center")
            solved, stack = {anchor: centers[anchor]}, [anchor]
            while stack:
                source = stack.pop()
                visited.add(source)
                for target, delta in adjacency[source]:
                    candidate = solved[source] + delta
                    if target in solved:
                        if not np.isclose(solved[target], candidate,
                                          rtol=1e-11, atol=1e-10):
                            raise SpectroscopyError(
                                "inconsistent field-time constraints form a cycle")
                    else:
                        solved[target] = candidate
                        stack.append(target)
            centers.update(solved)
        realizations.append(FieldCenterRealization(centers, selection))
    return tuple(realizations)


def plan_request(spectroscopy, bundle, program=None):
    """Lower each requested coordinate or reject it before execution."""
    if bundle.request.channels:
        raise SpectroscopyError("request.channels is not a supported selector")
    observation_time, projected_frequencies = 0.0, ()
    observation_times, observation_frequencies = (), ()
    observation_frequency_coordinate, observation_transform_sign = 'frequency', 1
    scans, frequency_axes, consumed = {}, [], []
    temporal_declaration = bundle.numerics.values.get('temporal', {})
    automatic_multi_axis = (
        isinstance(temporal_declaration, Mapping) and
        temporal_declaration.get('kind') == 'multi_axis_scan' and
        temporal_declaration.get('order_mode') == 'auto')
    automatic_interval_bounds = tuple(
        None if item is None else tuple(float(value) for value in item)
        for item in temporal_declaration.get('interval_bounds', ()))
    interaction_order = _field_role_order(spectroscopy)
    amplitude_coordinates = []
    if spectroscopy.closure == "amplitude":
        from .requests import AmplitudeCoordinatePlan
        frequency_scales = {"au": 1.0, "atomic": 1.0, "hartree": 1.0,
                            "cm-1": 1 / 219474.6313705,
                            "cm^-1": 1 / 219474.6313705,
                            "ev": 1 / 27.211386245988}
        for axis in bundle.request.axes:
            label = _axis_label(axis)
            coordinate = axis.coordinate
            sign=axis.sign or 1
            if isinstance(coordinate, FieldFrequency):
                candidates = [index for index, step in enumerate(spectroscopy.steps[:-1])
                    if any(coordinate.field in {field.name, bundle.experiment.bindings.get(field.name, field.name)}
                           for field in step.use.fields)]
                if len(candidates) != 1:
                    raise SpectroscopyError("field-frequency request must identify one propagated interval; use an explicit molecular interval")
                index = candidates[0]
                if axis.sign is None:
                    sign=next((field.sign or 1) for field in spectroscopy.steps[index].use.fields
                        if coordinate.field in {field.name,bundle.experiment.bindings.get(field.name,field.name)})
                values = _axis_values(axis, scales=frequency_scales, label=label)
                operation = "fourier"
                if not projected_frequencies:
                    projected_frequencies = values
                frequency_name = axis.label or f"omega_interval_{index}"
            elif isinstance(coordinate, FrequencyCoordinate) and isinstance(coordinate.source, MolecularInterval):
                index = coordinate.source.index - 1
                values = _axis_values(axis, scales=frequency_scales, label=label)
                operation, frequency_name = "fourier", axis.label or f"omega_interval_{index}"
            elif isinstance(coordinate,ObservationTime) or isinstance(coordinate,FrequencyCoordinate) and isinstance(coordinate.source,ObservationTime):
                consumed.append(label)
                continue
            elif (isinstance(coordinate,DifferenceCoordinate) or isinstance(coordinate,FrequencyCoordinate)
                    and isinstance(coordinate.source,DifferenceCoordinate)):
                consumed.append(label)
                continue
            elif isinstance(coordinate, MolecularInterval):
                index = coordinate.index - 1
                values = _axis_values(axis, scales={"au": 1.0, "atomic": 1.0, "fs": 41.341373336561364}, label=label)
                operation = (axis.disposition if axis.disposition in {"fixed", "integrate"}
                             else "sample")
                frequency_name = None
            else:
                raise SpectroscopyError(f"unsupported amplitude coordinate {label!r}")
            if not 0 <= index < len(spectroscopy.steps) - 1:
                raise SpectroscopyError("amplitude coordinate does not belong to the compiled graph")
            if any(item.interval == index for item in amplitude_coordinates):
                raise SpectroscopyError("amplitude interval is specified twice")
            amplitude_coordinates.append(AmplitudeCoordinatePlan(
                index, (axis.source_label or f"tau_{index}") if operation == "fourier"
                else (axis.label or f"tau_{index}"), operation, values, frequency_name, sign))
            consumed.append(label)
    else:
        scales = {"au": 1.0, "atomic": 1.0,
                  "fs": 41.341373336561364}
        for axis in bundle.request.axes:
            label, coordinate = _axis_label(axis), axis.coordinate
            if isinstance(coordinate, ObservationTime):
                values = _axis_values(axis, scales=scales, label=label)
                if axis.disposition == 'scan':
                    observation_times = values
                elif axis.disposition != 'fixed' or len(values) != 1:
                    raise SpectroscopyError("observation time needs one value")
                else:
                    observation_time = values[0]
            elif isinstance(coordinate, (MolecularInterval, DifferenceCoordinate)):
                interval = _response_interval(
                    coordinate, spectroscopy, bundle.experiment)
                if interval is None:
                    if not (isinstance(coordinate, DifferenceCoordinate) and
                            isinstance(coordinate.left, FieldTime) and
                            isinstance(coordinate.right, FieldTime)):
                        raise SpectroscopyError("unsupported finite-pulse response axis")
                    consumed.append(label)
                    continue
                values = _axis_values(axis, scales=scales, label=label)
                if axis.disposition == "fixed" and len(values) != 1:
                    raise SpectroscopyError(f"fixed axis {label!r} needs one value")
                if interval in scans:
                    raise SpectroscopyError(f"response interval t{interval} is specified twice")
                scans[interval] = ResponseScanAxis(
                    coordinate, interval, axis.label or f"t{interval}", values,
                    axis.disposition if axis.disposition in {"fixed", "integrate"} else "sample")
            elif isinstance(coordinate, FrequencyCoordinate):
                if isinstance(coordinate.source, ObservationTime):
                    observation_frequencies = _axis_values(axis, scales={
                        'au': 1., 'atomic': 1., 'hartree': 1., 'cm-1': 1/219474.6313705}, label=label)
                    observation_frequency_coordinate = axis.label or 'frequency'
                    observation_transform_sign = axis.sign or 1
                    consumed.append(label)
                    continue
                interval = _response_interval(
                    coordinate.source, spectroscopy, bundle.experiment)
                if interval is None:
                    raise SpectroscopyError(
                        "finite-pulse delay Fourier transforms need a sampled driven-response plan")
                frequency_scales = {"au": 1.0, "atomic": 1.0, "hartree": 1.0,
                                    "cm-1": 1/219474.6313705,
                                    "cm^-1": 1/219474.6313705,
                                    "ev": 1/27.211386245988}
                values = _axis_values(axis,
                    scales=frequency_scales if automatic_multi_axis else scales,
                    label=label)
                if automatic_multi_axis:
                    index = interval - 1
                    if index >= len(automatic_interval_bounds) or automatic_interval_bounds[index] is None:
                        raise SpectroscopyError(
                            f"automatic transformed coordinate q{index} has no finite interval_bounds")
                    if len(values) < 2:
                        raise SpectroscopyError(
                            f"automatic transformed coordinate {label!r} needs at least two physical frequency values")
                    if interval in scans:
                        raise SpectroscopyError(f"response interval t{interval} is specified twice")
                    coordinate_name = axis.source_label or f"interval_{index}"
                    scans[interval] = ResponseScanAxis(
                        coordinate.source, interval, coordinate_name,
                        automatic_interval_bounds[index], "fourier")
                    frequency_axes.append(FrequencyAxisPlan(
                        coordinate.source, interval,
                        axis.sign if axis.sign is not None else _frequency_sign(program, interval),
                        coordinate_name, axis.label or f"omega_interval_{index}", values))
                    consumed.append(label)
                    continue
                if len(values) < 2:
                    raise SpectroscopyError(
                        f"frequency axis {label!r} needs at least two source-time samples")
                source_axis = scans.get(interval)
                if source_axis is not None:
                    if source_axis.operation == "fixed" or source_axis.values != values:
                        raise SpectroscopyError("Fourier source must match the requested sampled interval")
                else:
                    source_axis = ResponseScanAxis(
                        coordinate.source, interval, axis.source_label or f"interval_{interval - 1}", values)
                    scans[interval] = source_axis
                frequency_axes.append(FrequencyAxisPlan(
                    coordinate.source, interval,
                    axis.sign if axis.sign is not None else _frequency_sign(program, interval),
                    source_axis.label, axis.label))
            else:
                raise SpectroscopyError(f"unsupported response request axis {label!r}")
            consumed.append(label)
    field_realizations = _field_center_realizations(
        bundle.request.axes, bundle.experiment, spectroscopy)
    return RequestPlan(
        observation_time=observation_time,
        projected_frequencies=projected_frequencies,
        amplitude_coordinates=tuple(amplitude_coordinates),
        response_scans=tuple(scans[index] for index in sorted(scans)),
        frequency_axes=tuple(frequency_axes),
        field_realizations=field_realizations,
        interaction_order=interaction_order,
        consumed_axes=tuple(consumed), observation_times=observation_times,
        observation_frequencies=observation_frequencies,
        observation_frequency_coordinate=observation_frequency_coordinate,
        observation_transform_sign=observation_transform_sign)


@dataclass(frozen=True)
class ResponseExecutionEntry:
    plan: ExecutionPlan
    coefficient: complex = 1.0
    patch: MeasurementPatch | None = None
    coordinates: Mapping[str, float] = None


@dataclass(frozen=True)
class ResponseExecutionPlan:
    entries: tuple[ResponseExecutionEntry, ...]

    @property
    def plan_hash(self):
        return semantic_digest([{
            "plan": item.plan.plan_hash,
            "coefficient": item.coefficient,
            "patch": None if item.patch is None else item.patch.as_dict(),
            "coordinates": dict(item.coordinates or {}),
        } for item in self.entries])


@dataclass(frozen=True)
class PreparedCalculation:
    """One resolved calculation shared by explanation and execution."""

    pathway: PathwaySpec
    acquisition: AcquisitionSpec
    bundle: CalculationBundle
    program: CompiledAmplitude | CompiledResponse
    amplitude_transform: Mapping[str, object] | None = None
    request_plan: RequestPlan = RequestPlan()
    execution_plan: ExecutionPlan | None = None
    _molecular_kernel: object | None = None
    _temporal_plan: object | None = None
    _field_temporal_plan: object | None = None
    _projected_optics: tuple = ()
    planning_work: dict | None = field(default=None,compare=False,repr=False,
        metadata={'scientific_identity':False})

    @property
    def inspection_temporal_plans(self):
        """Actual frozen plans, shared by execution provenance and inspection."""
        if self.execution_plan is not None:
            return tuple(entry.plan.integral_plan or entry.plan.resolved_temporal_plan
                         for entry in self.execution_plan.entries
                         if entry.plan.integral_plan is not None or entry.plan.resolved_temporal_plan is not None)
        context=self.amplitude_transform or {}
        plan=context.get('integral_plan',context.get('resolved_temporal_plan'))
        if plan is None:plan=self._field_temporal_plan
        return () if plan is None else (plan,)

    @property
    def temporal_plan(self):
        if self.execution_plan is not None:
            return self.execution_plan.entries[0].plan.temporal_plan
        return self._temporal_plan

    @property
    def resolved_temporal_plan(self):
        """The frozen molecular node rule; explicit closure is orthogonal."""
        if self.execution_plan is not None:
            entry = self.execution_plan.entries[0].plan
            if entry.resolved_temporal_plan is not None:
                return entry.resolved_temporal_plan
            bindings = entry.lowered_executable.temporal_bindings
            return bindings[0][2] if bindings else None
        if self.amplitude_transform is not None:
            return self.amplitude_transform['resolved_temporal_plan']
        return self._field_temporal_plan

    @property
    def event_graph(self):
        return self.temporal_plan.graph

    @property
    def acquisition_operations(self):
        return validate_acquisition(self.program.native_quantity_kind, self.acquisition.base)

    @property
    def spectroscopy(self):
        return self.pathway

    @property
    def model(self):
        return self.bundle.model

    @property
    def request(self):
        return self.bundle.request

    @property
    def boundaries(self):
        if isinstance(self.program, CompiledAmplitude):
            return self.program.amplitude_plan.boundaries
        return None

    @property
    def molecular_kernel(self):
        if not isinstance(self.program, CompiledAmplitude):
            raise SpectroscopyError(
                "Liouville responses use the bound response executor")
        if self._molecular_kernel is not None:
            return self._molecular_kernel
        raise SpectroscopyError("prepared amplitude has no molecular kernel")

    def explain(self):
        bundle, experiment, model = self.bundle, self.bundle.experiment, self.model
        spectroscopy = self.program.explain()
        measurement = self.acquisition.base
        spectroscopy["measurement"] = {
            **measurement.as_dict(),
            "operation_order": (
                "transform amplitude, then contract/square" if measurement.kind == "|A|2"
                else "return complex observable" if measurement.kind in {"A", "P"}
                else "measure intensity"),
        }
        if self.pathway.closure == "amplitude":
            spectroscopy["orientation_averaging_level"] = (
                "quadratic probability" if measurement.kind == "|A|2" else "amplitude")
        spectroscopy["semantic_hash"] = self.pathway.semantic_hash
        occupied = {}
        for vertex, step in enumerate(self.pathway.steps, 1):
            for slot, use in enumerate(step.use.fields):
                occupied.setdefault(use.name, []).append(
                    {"vertex": vertex, "tensor_slot": slot})
        if self.pathway.readout is not None:
            for slot, use in enumerate(self.pathway.readout.fields):
                occupied.setdefault(use.name, []).append(
                    {"readout": True, "tensor_slot": slot})
        result = {
            "PATHWAY": {
                "closure": self.pathway.closure,
                "mode": self.pathway.mode,
                "source": self.pathway.source,
                "semantic_hash": self.pathway.semantic_hash,
            },
            "ACQUISITION": self.acquisition.as_dict(),
            "SPECTROSCOPY": spectroscopy,
            "MODEL": {
                "surfaces": list(model.surfaces),
                "properties": list(model.properties),
                "coordinate_conventions": {
                    name: dict(surface.metadata)
                    for name, surface in model.surfaces.items()},
                "semantic_hash": model.semantic_hash,
                "source": str(bundle.source_path),
            },
            "DYNAMICS": {
                **bundle.dynamics.as_dict(),
                "semantic_hash": bundle.dynamics.semantic_hash,
                "source": str(bundle.source_path),
            },
            "EXPERIMENT": {
                "fields": {name: {
                    "carrier_au": item.carrier_frequency,
                    "center_au": item.center,
                    "envelope": repr(item.envelope),
                    "profile": item.profile,
                    "width_au": item.width,
                    "phase": item.phase,
                    "amplitude": [item.amplitude.real, item.amplitude.imag],
                    "polarization": getattr(item.polarization, "symbol", None),
                    "direction": (None if item.wavevector is None else
                                  np.asarray(item.wavevector).tolist()),
                    "coordinates": bundle.field_coordinates[name],
                    "occupied_slots": [
                        slot for field_role, slots in occupied.items()
                        if experiment.bindings.get(field_role, field_role) == name
                        for slot in slots],
                    "source": "NPZ experiment",
                } for name, item in experiment.fields.items()},
                "detector": {
                    "polarization": getattr(
                        experiment.detector.polarization, "symbol", None),
                    "direction": (None if experiment.detector.wavevector is None
                                  else np.asarray(
                                      experiment.detector.wavevector).tolist()),
                    "mode": experiment.detector.mode,
                    "reference": experiment.detector.local_oscillator,
                    "source": "NPZ experiment",
                },
                "sample_orientation": experiment.orientation_distribution,
                "source": str(bundle.source_path),
            },
            "REQUEST": {
                **bundle.request.as_dict(),
                "execution_plan": self.request_plan.as_dict(),
                "resolved_boundaries": (None if self.boundaries is None else
                    {name: list(value) for name, value in self.boundaries.items()}),
                "resolved_output_assignments": (
                    None if not isinstance(self.program, CompiledAmplitude)
                    else [list(value) for value in (
                        self.program.amplitude_plan.output_assignments or
                        (self.program.amplitude_plan.boundaries[
                            self.program.amplitude_plan.states[-1].boundary],))]),
            },
            "NUMERICS": {
                **bundle.numerics.as_dict(),
                "lowered_policy": (
                    None if self.execution_plan is None else {
                        "domain": _execution_domain(self.execution_plan),
                        "identity": _execution_identity(self.execution_plan),
                        "temporal_policy": type(
                            _representative_execution(self.execution_plan)
                            .numerical_policy.temporal
                        ).__name__,
                        "workers": _representative_execution(
                            self.execution_plan).numerical_policy.workers,
                        "temporal_quadrature": (
                            _representative_execution(self.execution_plan)
                            .temporal_resolution_diagnostics),
                    }),
            },
            "CACHE_BOUNDARIES": {
                "pathway": self.pathway.semantic_hash,
                "acquisition": self.acquisition.semantic_hash,
                "molecular_model": model.semantic_hash,
                "dynamics_transform": bundle.dynamics.semantic_hash,
                "request": bundle.request.semantic_hash,
                "numerics": bundle.numerics.semantic_hash,
                "bundle_realization": bundle.semantic_hash,
                "prepared_plan": self.plan_identity,
            },
        }
        for name, item in experiment.fields.items():
            state = item.polarization
            result["EXPERIMENT"]["fields"][name]["jones_vector"] = (
                None if state is None or state.vector is None else
                np.asarray(state.vector).tolist())
            result["EXPERIMENT"]["fields"][name]["polarization_kind"] = (
                None if state is None else
                "incoherent mixture" if state.incoherent else "Jones vector")
        if (isinstance(self.program, CompiledAmplitude) and
                len(self.program.amplitude_plan.output_assignments) > 1):
            compiled = self.molecular_kernel
            result["SPECTROSCOPY"]["multi_output"] = dict(
                getattr(compiled.molecular_kernel,
                        "multi_output_diagnostics", {}))
        if self.amplitude_transform is not None:
            from .automatic_transform import transform_explanation
            result["SPECTROSCOPY"]["projected_amplitude_transform"] = \
                transform_explanation(self.amplitude_transform)
        result["PLAN"] = {
            "request": self.request_plan.as_dict(),
            "response_executions": ([{
                "field_centers_au": {
                    name: field.values.get("center")
                    for name, field in entry.plan.bound_program.experiment.fields.items()},
                "measurement_coefficient": entry.coefficient,
                "measurement_patch": (None if entry.patch is None else
                                      entry.patch.as_dict()),
                "scan_coordinates_au": dict(entry.coordinates or {}),
                "plan_hash": entry.plan.plan_hash,
                "temporal_quadrature": entry.plan.temporal_resolution_diagnostics,
                "cartesian_contractions": [dict(channel=channel.name,
                    pathway=path.pathway_id,
                    **path.experiment.response_optical_contraction.as_dict())
                    for channel in entry.plan.lowered_executable.channels
                    for path in channel.pathways
                    if getattr(path.experiment, 'response_optical_contraction', None) is not None],
            } for entry in self.execution_plan.entries]
                if isinstance(self.execution_plan, ResponseExecutionPlan) else [])}
        return result

    @property
    def plan_identity(self):
        if self.execution_plan is not None:
            return self.execution_plan.plan_hash
        payload = {
            "pathway": self.pathway.semantic_hash,
            "acquisition": self.acquisition.semantic_hash,
            "model": self.model.semantic_hash,
            "dynamics": self.bundle.dynamics.semantic_hash,
            "experiment": _experiment_data(self.bundle.experiment),
            "request": self.bundle.request.as_dict(),
            "numerics": self.bundle.numerics.as_dict(),
            "resolved_boundaries": self.boundaries,
            "resolved_output_assignments": (
                None if not isinstance(self.program, CompiledAmplitude)
                else self.program.amplitude_plan.output_assignments),
            "request_plan": self.request_plan.as_dict(),
            # Frozen rules project the already identified declared grid. Keep
            # compatibility identity independent of that representation detail.
            "amplitude_transform": (None if self.amplitude_transform is None else
                {k: v for k, v in self.amplitude_transform.items()
                 if k not in {'resolved_temporal_plan','integral_plan'}}),
        }
        return semantic_digest(payload)

def _experiment_data(experiment):
    return experiment.semantic_hash


def _execution_domain(plan):
    if isinstance(plan, ResponseExecutionPlan):
        return tuple(entry.plan.execution_domain for entry in plan.entries)
    return plan.execution_domain


def _execution_identity(plan):
    if isinstance(plan, ResponseExecutionPlan):
        return plan.plan_hash
    return plan.plan_hash


def _representative_execution(plan):
    if isinstance(plan, ResponseExecutionPlan):
        if not plan.entries:
            raise SpectroscopyError("prepared response has no execution entries")
        return plan.entries[0].plan
    return plan


def _field_roles(pathway: PathwaySpec, acquisition: AcquisitionSpec):
    roles = {item.name for step in pathway.steps
             for item in step.use.fields}
    if pathway.readout is not None:
        roles.update(item.name for item in pathway.readout.fields)
    if acquisition.reference:
        roles.add(acquisition.reference)
    for term in acquisition.terms:
        roles.update(term.patch.field_polarizations)
        roles.update(term.patch.field_directions)
    return roles


@budgeted_preparation
def prepare(pathway, acquisition, bundle, *, _pathway_cache=None):
    """Resolve pathway AST, acquisition AST, and bundle into executable instructions."""
    if not isinstance(pathway, PathwaySpec):
        raise TypeError("prepare() requires a parsed PathwaySpec")
    if not isinstance(acquisition, AcquisitionSpec):
        raise TypeError("prepare() requires a parsed AcquisitionSpec")
    if not isinstance(bundle, CalculationBundle):
        raise TypeError("prepare() requires a loaded CalculationBundle")

    if pathway.closure == "response" and any(step.use.observation is not None for step in pathway.steps):
        raise SpectroscopyError(
            "this expert response adapter has no ordered-observation lowering; ordinary named observations use prepare_event_grid",classification='implementation_coverage_blocker',stage='physical_time_binding')

    # Historical explicit scattering-angle recipes request a radiative detector.
    # Resolve this input shorthand here, without inspecting molecular topology.
    if (acquisition.kind == "|A|2" and acquisition.base.physical_contract is None
            and any(term.patch.detector_angle is not None for term in acquisition.terms)):
        acquisition = replace(acquisition, base=replace(
            acquisition.base, physical_contract="radiative_e1_e1"))

    # Bind external pulse-center transforms before planning molecular intervals.
    # Ordinary INI preparation already supplies this same frozen contraction.
    physical_axes = bundle.request.axes
    if (pathway.closure == 'response' and
            bundle.experiment.field_fourier_contraction is None and
            bundle.experiment.response_weighting in {None, 'applied_fields'} and
            bundle.numerics.values.get('temporal', {}).get('kind') == 'multi_axis_scan' and
            bundle.numerics.values.get('temporal', {}).get('order_mode') == 'auto' and
            any(isinstance(a.coordinate, FrequencyCoordinate) and
                isinstance(a.coordinate.source, ObservationTime) for a in physical_axes) and
            all(isinstance(a.coordinate, DifferenceCoordinate) or
                (isinstance(a.coordinate, FrequencyCoordinate) and
                 isinstance(a.coordinate.source, (DifferenceCoordinate, ObservationTime)))
                for a in physical_axes)):
        from .temporal_binding import lower_field_coordinates
        from .calculation_bundle import NumericsSpec
        numerical = dict(bundle.numerics.values)
        temporal = numerical.get('temporal', {})
        tolerance = temporal.get('tolerance', 1e-8)
        bound_axes = []
        for axis in physical_axes:
            scales = ({'au':1.,'atomic':1.,'hartree':1.,'cm-1':1/219474.6313705,
                       'cm^-1':1/219474.6313705,'ev':1/27.211386245988}
                      if isinstance(axis.coordinate,FrequencyCoordinate) else
                      {'au':1.,'atomic':1.,'fs':41.341373336561364})
            values = _axis_values(axis,scales=scales,label=_axis_label(axis))
            bound_axes.append(replace(axis,units='au',
                values=values[0] if axis.disposition=='fixed' else values))
        bound = lower_field_coordinates(pathway, bundle.experiment,
            tuple(bound_axes), bundle.dynamics, bundle.model, tolerance=tolerance)
        if bound is None:
            raise SpectroscopyError('the requested history has an empty causal optical support')
        axes, bounds, contraction = bound[:3]
        numerical['temporal'] = dict(kind='multi_axis_scan', order_mode='auto',
                                    interval_bounds=bounds, tolerance=tolerance)
        bundle = replace(bundle, request=replace(bundle.request, axes=axes),
            experiment=replace(bundle.experiment, response_weighting='bare',
                field_fourier_contraction=contraction,temporal_integral=bound[3],
                fields={name:replace(field,center=0.) for name,field in bundle.experiment.fields.items()}),
            numerics=NumericsSpec(numerical))

    selected_request, numerical_keys = _validate_calculation(pathway, acquisition, bundle)

    resolved = resolve_boundaries(
        pathway, bundle.model, selected_request.boundaries)
    measurement = acquisition.base
    program = compile_pathway(
        pathway, bundle.model, request=selected_request, boundaries=resolved,
        channel=measurement.channel, signal_kind=measurement.kind,
        reference=measurement.reference)
    request_plan = plan_request(pathway, bundle, program)
    if (isinstance(program, CompiledAmplitude) and
            not program.amplitude_plan.intervals and not any(step.use.fields for step in pathway.steps) and numerical_keys - {'temporal','relative_tolerance','workers'}):
        raise SpectroscopyError(
            "a local projected-property amplitude has no numerical quadrature; "
            "remove unused numerics options")
    for term in acquisition.terms:
        patch = term.patch
        if patch is not None and patch.is_empty:
            patch = None
        if patch is not None:
            from .optical_contraction import apply_measurement_patch
            apply_measurement_patch(bundle.experiment, patch)
    execution_plan = None
    if isinstance(program, CompiledResponse):
        program, execution_plan = _prepare_response_execution(
            program, acquisition, bundle, request_plan, numerical_keys, pathway_cache=_pathway_cache,
            materialize=_pathway_cache is None)
    context = molecular_kernel = None
    if isinstance(program, CompiledAmplitude):
        from .automatic_transform import projected_amplitude_context
        molecular_kernel = program.compile_molecular_kernel(bundle.model)
        context = projected_amplitude_context(
            pathway, bundle.experiment, program, dynamics=bundle.dynamics,
            request_plan=request_plan, numerics=bundle.numerics,
            model=bundle.model, axes=bundle.request.axes)
    if execution_plan is not None:
        temporal = execution_plan.entries[0].plan.temporal_plan
    else:
        from .calculation_bundle import NumericsSpec
        temporal_policy = (lower_numerics(NumericsSpec({'temporal': bundle.numerics.values['temporal']})).temporal
                           if bundle.numerics.values.get('temporal',{}).get('kind') else None)
        # Canonical physical-event binding owns numerical preparation below.
        # The old support chart is only event metadata for this request.
        if context is not None and context.get('physical_event_binding'):
            temporal_policy=None
        temporal = compile_temporal_plan(pathway, bundle.experiment, request_plan,
                                         temporal_policy, acquisition.base)
    field_temporal = None
    if execution_plan is None:
        from ..temporal.inference import resolve_absolute_support_rule
        if context is not None and context.get('physical_event_binding'):
            pass
        elif temporal.supports and all(np.isfinite(s).all() for s in temporal.supports):
            field_temporal = resolve_absolute_support_rule(temporal.supports, temporal.orders,
                materialize=not isinstance(program,CompiledAmplitude))
        elif context is None:
            # A local closure has one empty molecular tuple and no integral.
            from ..temporal.model import AffineTemporalMap, TemporalProblem
            from ..temporal.resolution import resolve_temporal_plan
            field_temporal = resolve_temporal_plan(TemporalProblem((), AffineTemporalMap((0.,), ((),))),
                tolerance=bundle.numerics.values.get('relative_tolerance',1e-8))
    prepared = PreparedCalculation(
        pathway, acquisition, bundle, program, context,
        request_plan, execution_plan, _molecular_kernel=molecular_kernel,
        _temporal_plan=temporal, _field_temporal_plan=field_temporal)
    if context is not None:
        from .temporal_binding import bind_projected_integral, MolecularPhase
        from ..temporal.integral import UnboundedTemporalDomain
        phases = context["boundary_phase_coefficients"][0] if context.get("boundary_phases_bound") else ()
        try:
            integral_plan = bind_projected_integral(
                pathway, bundle.experiment, program, context, bundle.numerics,
                axes=bundle.request.axes, quantum_event_phases=phases,
                difficulty_provider=MolecularPhase.projected(
                    program.amplitude_plan, molecular_kernel.molecular_kernel.runtime_context, context))
        except UnboundedTemporalDomain as exc:
            undamped = [
                f"{item['interval_id']} ({'/'.join(item['interval'])})"
                for item in context.get('contexts', ())
                if item['operation'] == 'fourier' and item['gamma'] == 0
                and item['quadrature'] is None
            ]
            if not undamped:
                raise
            raise UnboundedTemporalDomain(
                f"Cannot determine a finite integration window. Undamped Fourier "
                f"intervals: {', '.join(undamped)}. Specify time_max and time_points "
                "with integration = fixed, or supply physically justified damping."
            ) from exc
        context = dict(context, integral_plan=integral_plan)
        if 'resolved_temporal_plan' not in context:
            context['resolved_temporal_plan'] = integral_plan.resolved
        prepared = replace(prepared, amplitude_transform=context)
    if isinstance(program, CompiledAmplitude):
        from .projected_measurement import prepare_projected_optics
        prepared = replace(prepared, _projected_optics=prepare_projected_optics(prepared))
    return prepared


def _validate_clock_backend(pathway,dynamics):
    from .temporal_binding import event_graph
    if dynamics.depends_on_absolute_time and (event_graph(pathway).propagation_edges or any(s.use.fields for s in pathway.steps)):
        raise SpectroscopyError('chronological propagation requires an absolute-time molecular propagator unavailable in the stationary Gaussian backend',classification='missing_physical_backend_capability',stage='molecular_preparation')


def _validate_calculation(pathway, acquisition, bundle):
    from ..core import QuantityKind
    if pathway.closure not in {'amplitude', 'response'}:
        raise SpectroscopyError(f"unsupported pathway closure: {pathway.closure!r}")
    _validate_clock_backend(pathway,bundle.dynamics)
    validate_acquisition(QuantityKind.PROJECTED_AMPLITUDE if pathway.closure == 'amplitude'
                         else QuantityKind.RESPONSE_FUNCTION, acquisition.base)

    if pathway.closure == "response":
        for term in acquisition.terms:
            patch = term.patch
            unsupported = []
            for label, value in (
                ("D", patch.detector_polarization),
                ("D.direction", patch.detector_direction),
                ("angle", patch.detector_angle),
                ("azimuth", patch.detector_reference_azimuth),
            ):
                if value is not None:
                    unsupported.append(label)
            if unsupported:
                raise SpectroscopyError(
                    "response acquisition detector geometry is not supported by the "
                    "current scalar response representation; remove "
                    + ", ".join(unsupported)
                    + " or use a projected-amplitude acquisition")

    if bundle.experiment.orientation_distribution is None:
        raise SpectroscopyError(
            "experiment.sample.orientation_distribution must be specified")
    selected_request = bundle.request
    if selected_request.channels:
        raise SpectroscopyError("request.channels is not a supported selector")
    numerical_keys = set(bundle.numerics.values)
    if pathway.closure == "response" and "projected_transform" in numerical_keys:
        raise SpectroscopyError(
            "numerics.projected_transform applies only to projected amplitudes; "
            "response calculations must not carry an unused transform policy")
    if pathway.closure == "amplitude":
        unused = numerical_keys - {"relative_tolerance", "projected_transform", 'temporal', 'workers'}
        workers = bundle.numerics.values.get('workers', 1)
        if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or workers < 1:
            raise SpectroscopyError('workers must be a positive integer')
        temporal_options=bundle.numerics.values.get('temporal',{})
        if temporal_options.get('kind') not in {None,'support_gauss_legendre'}:
            raise SpectroscopyError('amplitude field-time integration requires support_gauss_legendre')
        if not temporal_options.get('kind') and set(temporal_options)-{'source_order','quadrature','quadrature_fixed'}:
            raise SpectroscopyError('projected temporal options without a field-time policy consume source_order only')
        if unused:
            raise SpectroscopyError(
                "numerics option(s) are not consumed by projected-amplitude "
                "execution: " + ", ".join(sorted(unused)))
        transform_grid = bundle.numerics.values.get("projected_transform", {})
        if not isinstance(transform_grid, Mapping):
            raise SpectroscopyError(
                "numerics.projected_transform must be an object")
        unknown_transform = set(transform_grid) - {"tmax", "npoints", "t0"}
        if unknown_transform:
            raise SpectroscopyError(
                "unsupported projected-transform numerical option(s): "
                + ", ".join(sorted(unknown_transform)))
        if "t0" in transform_grid and not {"tmax", "npoints"} <= set(transform_grid):
            raise SpectroscopyError(
                "numerics.projected_transform.t0 is consumed only with an explicit "
                "tmax/npoints grid")
        if "relative_tolerance" in numerical_keys and transform_grid:
            raise SpectroscopyError(
                "relative_tolerance is not consumed by an explicit projected grid")
    required = _field_roles(pathway, acquisition)
    missing = required - set(bundle.experiment.bindings)
    if missing:
        raise SpectroscopyError(
            "experiment is missing field binding(s): " + ", ".join(sorted(missing)))
    def support(role):
        field=bundle.experiment.fields[bundle.experiment.bindings[role]]
        # Width/support validation is independent of a center subsequently
        # constrained by the external affine request. This local offset is
        # never used as an actual pulse-center binding.
        if pathway.closure=='amplitude' and field.center is None:field=replace(field,center=0.)
        return field_support(field.as_physical_field(role))
    for role in required:support(role)
    if pathway.closure == 'amplitude':
        supports = [support(f.name) for step in pathway.steps for f in step.use.fields]
        if any(a != b and np.isfinite((a,b)).all() for a,b in supports) and 'temporal' not in numerical_keys:
            from ..temporal.geometry import UnsupportedTemporalPlan
            raise UnsupportedTemporalPlan('finite driven amplitudes require support_gauss_legendre orders')
    if pathway.closure == "response":
        missing_centers = sorted(
            name for name in required
            if (bundle.experiment.fields[bundle.experiment.bindings[name]].center is None
                and (bundle.experiment.fields[
                    bundle.experiment.bindings[name]].envelope is not None or
                    bundle.experiment.fields[
                        bundle.experiment.bindings[name]].profile
                    != "impulsive"))
        )
        if missing_centers:
            raise SpectroscopyError(
                "driven response field pulse centers are unspecified: "
                + ", ".join(missing_centers))

    return selected_request, numerical_keys


def _resolve_response_weighting(experiment):
    """Use applied fields unless the experiment requests a bare response."""
    requested = experiment.parameters.get("response_weighting")
    return ResponseWeighting.APPLIED_FIELDS if requested is None else ResponseWeighting(requested)


def _realize_response_experiment(program, acquisition, bundle, experiment, patch):
    """Apply one complete optical configuration before physical binding."""
    realized_experiment = experiment
    if patch is not None:
        from .optical_contraction import apply_measurement_patch
        realized_experiment = apply_measurement_patch(
            realized_experiment, patch)
    if getattr(acquisition.base, 'kind', None) == 'Abs':
        # Absorbed power contracts the causal dipole with the incident
        # Jones vector. A freely chosen emission analyzer belongs to
        # polarization/emission measurements, not total absorption.
        if len(program.spec.steps) != 1 or len(program.spec.steps[0].use.fields) != 1:
            raise SpectroscopyError(
                "intrinsic linear absorption requires one declared incident field")
        for use in (program.spec.steps[0].use, program.spec.readout):
            block = bundle.model.properties[use.property_name]
            if block.property_kind != "electric_dipole":
                raise SpectroscopyError(
                    "intrinsic linear absorption requires electric_dipole "
                    f"interaction and readout properties; {use.property_name!r} "
                    f"is declared {block.property_kind!r}")
        role = program.spec.steps[0].use.fields[0].name
        field_name = realized_experiment.bindings.get(role, role)
        field = realized_experiment.fields.get(field_name)
        if field is None or field.polarization is None:
            raise SpectroscopyError(
                "intrinsic linear absorption requires a resolved incident Jones vector")
        detector = replace(realized_experiment.detector,
                           polarization=field.polarization)
        realized_experiment = replace(
            realized_experiment, detector=detector,
            response_weighting='bare')
    return realized_experiment


def _resolve_rectangular_temporal_rule(lowered, planned, request_plan, temporal_policy, source_integral=None,
                                     *, quadrature=None, strict_quadrature=False):
    """Resolve a common frozen rule for all distinct molecular reuse groups."""
    from ..temporal.inference import infer_temporal_problem
    from ..temporal.resolution import resolve_temporal_plan
    from .temporal_binding import MolecularPhase
    interval_plans = next(item[1] for item in lowered.temporal_bindings
                          if item[0] == lowered.channels[0].name)
    frequency_ranges = {item.interval - 1:
        (min(item.values), max(item.values))
        for item in request_plan.frequency_axes}
    problem = infer_temporal_problem(
        interval_plans, frequency_axes=frequency_ranges)
    optical = planned.field_contraction
    from ..temporal.phase import AffineImpulseContraction
    if isinstance(optical, AffineImpulseContraction):
        if quadrature is not None:
            raise ValueError('impulse-constrained durations do not have independent rectangular quadratures; use physical event-coordinate rules')
        from .temporal_binding import resolve_affine_impulse_rule
        paths=tuple(path for channel in lowered.channels for path in channel.pathways)
        if temporal_policy.source_order is None:
            from .temporal_estimator import estimate_fixed_impulse_plan
            estimated = estimate_fixed_impulse_plan(optical, paths, tolerance=temporal_policy.tolerance)
            if estimated is not None:
                return estimated
        resolved=resolve_affine_impulse_rule(paths,optical,tolerance=temporal_policy.tolerance,source_order=temporal_policy.source_order)
        return resolved, {'strategy':'affine_impulse','rules':tuple(r.order for r in resolved.rules),
                          'rows':int(np.prod([r.order for r in resolved.rules]))}
    if optical is not None and not getattr(optical, 'output_axes', ()):
        _carrier, *fourier_slopes = optical.affine_phases()
        transformed_coordinates = tuple(
            c for c in problem.coordinates if c.role == 'transformed')
        if len(transformed_coordinates) != len(fourier_slopes):
            raise SpectroscopyError('optical Fourier slopes must match every transformed coordinate')
        # The contraction's affine slopes already include its
        # channel sign; TemporalProblem applies coordinate signs.
        problem = replace(problem, transform_slopes=tuple(
            tuple(value / coordinate.transform_sign for value in slopes) + (0.,)
            for coordinate, slopes in zip(
                transformed_coordinates, fourier_slopes)))
    if quadrature is not None:
        from ..quadrature_input import bind_requests
        from ..temporal.model import TemporalIntegral
        from ..temporal.quadrature import apply_domains, resolve_requests
        # Scalar reduction supplies a numerical enclosure, not a new physical
        # endpoint. Rebind declared windows to the original duration measure.
        coordinates=list(problem.coordinates)
        if source_integral is not None:
            source=source_integral.problem
            for j,c in enumerate(coordinates):
                for k,old in enumerate(source.coordinates):
                    if (c.label==old.label and old.bounds and
                            np.array_equal(problem.event_map.duration_slopes[:,j],source.event_map.duration_slopes[:,k])):
                        coordinates[j]=replace(c,bounds=old.bounds)
                        break
        physical=replace(problem,coordinates=tuple(coordinates))
        requests=bind_requests(physical,quadrature)
        windowed=apply_domains(TemporalIntegral(physical),requests)
        rules,_=resolve_requests(windowed.problem,requests,strict=strict_quadrature)
        resolved=resolve_temporal_plan(windowed.problem,tolerance=temporal_policy.tolerance,
            materialize=False,fixed_rules=rules)
        return resolved, {'method':'declared_interval_quadrature',
            'coordinate_labels':tuple(c.label for c in resolved.problem.coordinates),
            'orders':tuple(r.order for r in resolved.rules)}
    paths = tuple(path for item in lowered.channels for path in item.pathways)
    if temporal_policy.source_order is None:
        from .temporal_estimator import estimate_rectangular_plan
        estimated = estimate_rectangular_plan(problem, optical, paths, tolerance=temporal_policy.tolerance)
        if estimated is not None:
            return estimated
    # Separate molecular histories can have different signed phase bands.
    if not paths:raise SpectroscopyError('automatic temporal resolution has no histories')
    group_plans = []
    from ..temporal.model import CoordinateRule
    explicit=None if temporal_policy.source_order is None else {j:CoordinateRule(temporal_policy.source_order)
        for j,c in enumerate(problem.coordinates) if c.role in {'integrated','transformed'}}
    for representative in paths:
        provider = MolecularPhase(representative)
        if optical is not None:
            from ..temporal.optical import ExperimentalWeightProvider
            spans=(tuple((min(values),max(values)) for _,values in optical.output_axes)
                if getattr(optical,'output_axes',()) else tuple(
                    (min(item.values),max(item.values)) for item in request_plan.frequency_axes))
            provider=ExperimentalWeightProvider(optical,spans,
                interval_decay=provider.interval_decay,
                base={j: provider.describe_coordinate(problem, j, ())
                      for j, c in enumerate(problem.coordinates)
                      if c.role in {'integrated', 'transformed'}})
        intervals={};decay={j:float(v) for j,v in enumerate(representative.experiment.interval_dephasing)}
        if source_integral is not None and optical is not None:
            from ..temporal.model import Interval,GaussianFactor,QuadraticFactor
            rates=representative.experiment.interval_dephasing
            raw=source_integral.problem
            for j,c in enumerate(problem.coordinates):
                if j>=len(rates) or j>=len(raw.coordinates) or not c.bounds:continue
                original=raw.coordinates[j].bounds
                gaussian=any(isinstance(f,GaussianFactor) and f.argument.slopes[0][j] or
                    isinstance(f,QuadraticFactor) and np.any(np.asarray(f.precision)[:,j])
                    for f in source_integral.factors)
                if original and np.isposinf(original[1]) and not gaussian:
                    intervals[j]=Interval(c.label,c.bounds,original_bounds=original,tail_omitted=c.bounds!=original)
                    decay[j]=float(rates[j])
        group_plans.append(resolve_temporal_plan(
            problem, provider,intervals=intervals,dephasing=decay,
            tolerance=temporal_policy.tolerance,materialize=False,fixed_rules=explicit))
    if len(group_plans) == 1:
        resolved = group_plans[0]
    else:
        # Use one common tensor rule that is safe for every exact
        # molecular identity, while retaining each group's carrier
        # and defect evidence in the scientific plan identity.
        from .._semantic_identity import semantic_digest
        from ..temporal.model import ResolvedTemporalPlan
        from ..temporal.nodes import freeze_nodes
        selected_rules = []
        for coordinate, item in enumerate(problem.coordinates):
            candidates = [candidate.rules[coordinate]
                          for candidate in group_plans]
            selected = max(candidates,
                key=lambda rule: -1 if rule.order is None else rule.order)
            carriers = tuple(rule.carrier for rule in candidates
                             if rule.order is not None)
            selected_rules.append(replace(selected, carriers=carriers))
        resolved = ResolvedTemporalPlan(
            problem, tuple(selected_rules), temporal_policy.tolerance,
            policy_identity=semantic_digest(
                [candidate.identity for candidate in group_plans]))
    resolution_diagnostics = {
        'method': 'automatic_rectangular',
        'group_count': len(group_plans),
        'group_plan_identities': [candidate.identity for candidate in group_plans],
        'selected_orders': [rule.order for rule in resolved.rules],
        'coordinate_labels': [coordinate.label for coordinate in problem.coordinates],
        'frequency_ranges': frequency_ranges,
    }
    return resolved, resolution_diagnostics


def _prepare_response_execution(program, acquisition, bundle, request_plan, numerical_keys, *, pathway_cache=None, materialize=True):
    # Canonical scalar integrals already have bounded traversal. Never retain
    # a separate Cartesian source mesh for every electronic history.
    if bundle.experiment.temporal_integral is not None or bundle.experiment.field_fourier_contraction is not None:
        materialize=False
    from .binding import bind_response
    if request_plan.frequency_axes:
        from .response_definition import AxisOperation
        definition = program.definition
        channels = dict(definition.channels)
        for channel_name, channel in channels.items():
            operations = tuple(channel.axis_operations) + tuple(
                AxisOperation(item.backend_axis, "fourier", item.sign,
                              item.frequency_coordinate, item.values)
                for item in request_plan.frequency_axes)
            channels[channel_name] = replace(channel, axis_operations=operations)
        definition = replace(definition, channels=channels)
        symbolic_ir = replace(program.symbolic_ir, definition=definition)
        program = replace(program, definition=definition,
                          symbolic_ir=symbolic_ir)

    terms = acquisition.terms
    realizations = (request_plan.field_realizations or
                    (FieldCenterRealization({}, {}),))
    entries = []
    pathway_cache = {} if pathway_cache is None else pathway_cache
    for realization in realizations:
        fields = dict(bundle.experiment.fields)
        for name, center in realization.centers.items():
            fields[name] = replace(fields[name], center=center)
        base_experiment = replace(bundle.experiment, fields=fields)
        for term in terms:
            coefficient = term.coefficient
            patch = term.patch
            if patch is not None and patch.is_empty:
                patch = None
            realized_experiment = _realize_response_experiment(
                program, acquisition, bundle, base_experiment, patch)
            experiment_definition = realized_experiment.as_definition(
                program, observation_time=request_plan.observation_time,
                response_scans=request_plan.response_scans,
                interaction_order=request_plan.interaction_order)
            bound = bind_response(
                program.symbolic_ir, definition=program.definition,
                molecule=bundle.model.as_calculation_input(),
                experiment=experiment_definition)
            numerical_policy = lower_numerics(bundle.numerics)
            from ..finite_pulse import NestedGaussPolicy
            from .temporal_binding import (vertex_supports)
            supports = vertex_supports(program.spec, realized_experiment)
            if isinstance(numerical_policy.temporal, NestedGaussPolicy) and any(a == b for a,b in supports):
                # Delta-supported interactions are integrated analytically.
                orders = numerical_policy.temporal.orders
                if len(orders) != len(supports):
                    raise SpectroscopyError('nested_gauss requires one order per driven interaction')
                numerical_policy = replace(numerical_policy,temporal=SupportGaussLegendrePolicy(
                    tuple(n for n,(a,b) in zip(orders,supports) if a != b)))
            temporal = compile_temporal_plan(program.spec, realized_experiment,
                request_plan, numerical_policy.temporal, acquisition.base,
                dynamics=bundle.dynamics, molecular_model=bundle.model)
            weighting = (ResponseWeighting.BARE
                         if getattr(acquisition.base, 'kind', None) == 'Abs' else
                         ResponseWeighting.APPLIED_FIELDS if temporal.observation_conditioned
                         else _resolve_response_weighting(experiment_definition))
            planned = plan_execution(bound, numerical_policy,
                                     dynamics=bundle.dynamics, response_weighting=weighting,
                                     temporal_plan=temporal)
            planned = replace(planned,
                field_contraction=bundle.experiment.field_fourier_contraction)
            if temporal.observation_conditioned:
                from ..temporal.inference import lower_observation_conditioned_problem
                from ..temporal.resolution import resolve_temporal_plan
                problem, explicit_nodes = lower_observation_conditioned_problem(
                    request_plan.response_scans, request_plan.observation_times,
                    request_plan.observation_frequencies,
                    request_plan.observation_transform_sign,
                    request_plan.observation_frequency_coordinate)
                resolved_temporal = resolve_temporal_plan(
                    problem, explicit_nodes=explicit_nodes)
                planned = replace(planned, resolved_temporal_plan=resolved_temporal)
            if planned.execution_domain not in {
                    "finite_pulse_multitime", "support_response",
                    "response_coordinate_grid"}:
                unused = numerical_keys & {
                    "gaussian_backend", "workers", "checkpoint", "diagnostics"}
                if unused:
                    raise SpectroscopyError(
                        "numerics option(s) are not consumed by the selected "
                        f"{planned.execution_domain} executor: "
                        + ", ".join(sorted(unused)))
            elif planned.execution_domain == "response_coordinate_grid":
                unused = numerical_keys & {"checkpoint"}
                if unused:
                    raise SpectroscopyError(
                        "numerics option(s) are not consumed by the selected "
                        f"{planned.execution_domain} executor: "
                        + ", ".join(sorted(unused)))
            from .execution import lower_execution_plan
            lowered = lower_execution_plan(planned, pathway_cache=pathway_cache)
            resolution_diagnostics = None
            if (isinstance(numerical_policy.temporal, MultiAxisScanPolicy)
                    and numerical_policy.temporal.order_mode == 'auto'):
                source_integral=bundle.experiment.temporal_integral
                quadrature=bundle.numerics.values.get('temporal',{}).get('quadrature')
                strict_quadrature=bundle.numerics.values.get('temporal',{}).get('quadrature_fixed',False)
                residual=(source_integral is not None and source_integral.factors
                          and planned.field_contraction is None)
                if residual:
                    from ..temporal import prepare as prepare_integral
                    from .temporal_binding import MolecularPhase
                    paths=tuple(path for channel in lowered.channels for path in channel.pathways)
                    from ..temporal.model import CoordinateRule
                    order=numerical_policy.temporal.source_order
                    explicit=None if order is None else {j:CoordinateRule(order) for j,c in enumerate(source_integral.problem.coordinates) if c.role in {'integrated','transformed'}}
                    requests=None
                    reduced=source_integral
                    if quadrature is not None:
                        from ..temporal.reduction import reduce_integral
                        from ..quadrature_input import bind_requests
                        reduced,_,_=reduce_integral(source_integral)
                        requests=bind_requests(reduced.problem,quadrature)
                    common=prepare_integral(reduced,MolecularPhase(paths[0]),
                        tolerance=numerical_policy.temporal.tolerance,fixed_rules=explicit,
                        quadrature=requests,strict_quadrature=strict_quadrature)
                    resolved=common.resolved
                    resolution_diagnostics={'method':'affine_factor_integral','operations':common.operations,
                        'orders':tuple(r.order for r in resolved.rules)}
                else:
                    resolved, resolution_diagnostics = _resolve_rectangular_temporal_rule(
                        lowered, planned, request_plan, numerical_policy.temporal, source_integral,
                        quadrature=quadrature,strict_quadrature=strict_quadrature)
                if materialize and not residual and not resolved.node_blocks:
                    from ..temporal.nodes import materialize_source_nodes
                    resolved=materialize_source_nodes(resolved,planned.field_contraction)
                planned = replace(planned, resolved_temporal_plan=resolved,
                    temporal_resolution_diagnostics=resolution_diagnostics)
                source_integral=bundle.experiment.temporal_integral
                if planned.field_contraction is not None or source_integral is not None:
                    from ..temporal.integral import TemporalIntegral,prepare as prepare_integral
                    optical=planned.field_contraction
                    outputs=(optical.output_axes if getattr(optical,'output_axes',()) else
                             tuple((a.label,tuple(a.values)) for a in bundle.request.axes
                                   if a.disposition=='transform'))
                    integral_coefficient=(source_integral.coefficient if optical is None and source_integral is not None else 1.)
                    contraction_resolved=resolved
                    if optical is None and not residual:
                        frequencies={a.interval-1:tuple(a.values) for a in request_plan.frequency_axes}
                        contraction_resolved=replace(resolved,problem=replace(resolved.problem,coordinates=tuple(
                            replace(c,values=frequencies[j]) if c.role=='transformed' else c
                            for j,c in enumerate(resolved.problem.coordinates))))
                    history=() if source_integral is None else source_integral.preparation_history
                    if source_integral is not None:
                        # Preserve the physical domain when a scalar contraction
                        # forwards finite numerical molecular enclosures. Labels
                        # alone are insufficient: prove the duration column agrees.
                        from ..temporal.model import TemporalPreparationStep
                        source=source_integral.problem;target=contraction_resolved.problem
                        physical=list(target.coordinates)
                        for j,c in enumerate(target.coordinates):
                            if c.role not in {'integrated','transformed'}:continue
                            for k,old in enumerate(source.coordinates):
                                if (c.label==old.label and old.bounds and
                                    np.array_equal(target.event_map.duration_slopes[:,j],source.event_map.duration_slopes[:,k])
                                    and not np.isfinite(old.bounds).all() and c.bounds!=old.bounds):
                                    physical[j]=replace(c,bounds=old.bounds)
                        if tuple(physical)!=target.coordinates:
                            history=history+(TemporalPreparationStep('scalar_weight_domain_localization',
                                replace(target,coordinates=tuple(physical)),target,exact=False),)
                    integral=TemporalIntegral(contraction_resolved.problem,coefficient=integral_coefficient,
                        scalar_kernel=optical,output_axes=outputs,preparation_history=history)
                    prepared_integral=common if residual else prepare_integral(integral,resolved=contraction_resolved)
                    planned=replace(planned,integral_plan=replace(prepared_integral,
                        original_integral=source_integral if source_integral is not None else prepared_integral.original_integral,
                        operations=(source_integral.reductions if source_integral is not None else ())+
                            (('scalar_factor_contraction',True),)+prepared_integral.operations),
                        response_weighting=planned.response_weighting)
                lowered = lower_execution_plan(planned, pathway_cache=pathway_cache)
            elif (isinstance(numerical_policy.temporal, SupportGaussLegendrePolicy)
                    and numerical_policy.temporal.order_mode == 'auto'):
                from ..temporal.inference import lower_support_problem
                from ..temporal.resolution import resolve_temporal_plan
                from .temporal_binding import prepare_support_difficulty
                support_problem = lower_support_problem(temporal)
                resolved = resolve_temporal_plan(support_problem,
                    prepare_support_difficulty(support_problem, lowered.channels))
                resolution_diagnostics = resolved.support_diagnostics
                temporal = resolved.support_plan
                planned = plan_execution(
                    bound, numerical_policy, dynamics=bundle.dynamics,
                    response_weighting=weighting, temporal_plan=temporal,
                    temporal_resolution_diagnostics=resolution_diagnostics.as_dict())
                planned = replace(planned, resolved_temporal_plan=resolved)
                # The pathway cache preserves the already compiled Gaussian
                # pathways; lowering again binds them to the resolved plan hash.
                lowered = lower_execution_plan(planned, pathway_cache=pathway_cache)
            elif temporal.transformed_observation is not None:
                from ..temporal.inference import lower_support_problem
                from ..temporal.model import CoordinateRule
                from ..temporal.resolution import resolve_temporal_plan
                geometry = temporal.transformed_observation
                rules = {j: CoordinateRule(order=order or 1,
                    amplitude_representation='explicit_user_rule',
                    segment_orders=geometry.segment_orders[j] if geometry.segment_orders else (),
                    segment_methods=geometry.segment_methods[j] if geometry.segment_methods else ())
                    for j, order in enumerate(geometry.interval_orders)}
                planned = replace(planned, resolved_temporal_plan=resolve_temporal_plan(
                    lower_support_problem(temporal), fixed_rules=rules))
            elif planned.execution_domain == 'support_response':
                from ..temporal.inference import resolve_absolute_support_rule
                planned = replace(planned, resolved_temporal_plan=resolve_absolute_support_rule(
                    temporal.supports, numerical_policy.temporal.orders, temporal.observation_times))
            planned = replace(planned, lowered_executable=lowered)
            entries.append(ResponseExecutionEntry(
                planned, coefficient, patch, realization.coordinates))
    execution_plan = ResponseExecutionPlan(tuple(entries))
    return program, execution_plan


__all__ = (
    "PreparedCalculation", "prepare", "resolve_boundaries",
)


def prepare_event_grid(calculation):
    """Prepare raw tensor sampling using the ordinary compiled response graph."""
    from dataclasses import replace
    from .binding import bind_response
    from .direct_gaussian import direct_compile_response_pathway
    from .temporal_binding import bind_event_geometry
    from .requests import FrequencyCoordinate
    zero_properties = {name for name, block in calculation.model.properties.items()
                       if block.is_identically_zero}
    active = [i for i, (_, path) in enumerate(calculation.pathways)
              if zero_pathway_property(path, calculation.model.properties, zero_properties) is None]
    # Only the numerical view is reduced. The original calculation keeps every
    # generated symbolic history for inspection and provenance.
    calculation = replace(calculation,
        pathways=tuple(calculation.pathways[i] for i in active),
        symbolic_pathways=tuple(calculation.symbolic_pathways[i] for i in active))
    for _,pathway in calculation.pathways:_validate_clock_backend(pathway,calculation.dynamics)
    frequency_output = any(isinstance(a.coordinate, FrequencyCoordinate) or a.disposition=='integrate' for a in calculation.axes)
    if frequency_output:
        from .temporal_binding import event_frequency_geometry
        names, problem = event_frequency_geometry(calculation)
        temporal = None
    else:
        from ..temporal.model import ResolvedTemporalPlan,CoordinateRule
        names,problem=bind_event_geometry(calculation)
        temporal=ResolvedTemporalPlan(problem,tuple(CoordinateRule() for _ in problem.coordinates),calculation.numerics['estimation_tolerance'])
    observations = tuple(n for n, _ in calculation.event_groups[0] if n in calculation.observations)
    if calculation.event_groups[0][-1][0] not in calculation.observations:
        raise SpectroscopyError('C currently requires an explicit terminal observation with a sampled time')
    shape = tuple(len(c.values) for c in problem.coordinates if c.role in {'retained','transformed'})
    # Chronological observations cannot be reordered by a requested negative delay.
    slopes = np.asarray(problem.event_map.slopes)
    indices = [names.index(n) for n in observations]
    for a,b in zip(indices, indices[1:]):
        delta = slopes[b]-slopes[a]
        minimum = sum(min(d*x for x in (c.bounds if c.role in {'transformed','integrated'} else c.values)) for d,c in zip(delta,problem.coordinates) if d!=0)
        if minimum < -1e-10 and not any(c.role in {'transformed','integrated'} and d!=0 for d,c in zip(delta,problem.coordinates)):
            raise SpectroscopyError('observation samples must respect the declared chronological ordering')
    paths = []
    for _name, spec in calculation.pathways:
        program = spec.compile(calculation.model, None)
        experiment = calculation.experiment.as_definition(program)
        experiment = replace(experiment, geometry=dict(experiment.geometry, raw_correlation=True))
        bound = bind_response(program.symbolic_ir, definition=program.definition,
            molecule=calculation.model.as_calculation_input(), experiment=experiment)
        for channel in bound.channels:
            for symbolic in channel.symbolic.pathways:
                compiled = direct_compile_response_pathway(bound, channel, symbolic)
                compiled.experiment.molecular_kernel.runtime_context.gaussian_backend = calculation.numerics['backend']
                compiled.experiment.interval_dephasing = tuple(
                    calculation.dynamics.decay_rate(*pair)
                    for pair in symbolic.state_pair_history[1:])
                paths.append(compiled)
    if frequency_output and not calculation.experiment.fields and not calculation.numerics.get('quadrature'):
        if not paths and problem.empty_domain:
            # Compiler-proven absence of histories is an exact zero, not a
            # failed numerical domain estimate. No molecular pilot is needed.
            from ..temporal.model import ResolvedTemporalPlan,CoordinateRule
            temporal=ResolvedTemporalPlan(problem,tuple(
                CoordinateRule(1,nodes=(0.,),weights=(0.,))
                if c.role in {'integrated','transformed'} else CoordinateRule()
                for c in problem.coordinates),calculation.numerics['estimation_tolerance'])
        elif calculation.numerics.get('source_order'):
            from ..temporal.resolution import resolve_temporal_plan
            from ..temporal.model import CoordinateRule
            temporal=resolve_temporal_plan(problem,tolerance=calculation.numerics['estimation_tolerance'],materialize=False,
                fixed_rules={j:CoordinateRule(order=calculation.numerics['source_order']) for j,c in enumerate(problem.coordinates)
                             if c.role in {'integrated','transformed'}})
        else:
            from .temporal_binding import resolve_event_frequencies
            temporal = resolve_event_frequencies(problem, paths, tolerance=calculation.numerics['estimation_tolerance'])
    # One immutable integral per physical history, not a mesh per requested
    # output point. Field envelopes are scalar factors in pulse-local time.
    integrals=[]
    if calculation.experiment.fields and paths:
        from .temporal_binding import bind_event_integral
        for path in paths:
            symbolic=next(h for h in calculation.symbolic_pathways
                          if h.pathway_id==path.pathway_id)
            integrals.append(bind_event_integral(calculation,names,problem,symbolic,path))
    if temporal is None:
        from ..temporal.model import ResolvedTemporalPlan,CoordinateRule
        by_label=(dict(zip((c.label for c in integrals[0].resolved.problem.coordinates),integrals[0].resolved.rules))
                  if integrals else {})
        rules=tuple(by_label[c.label] if c.label in by_label else
                    CoordinateRule(1,nodes=(0.,),weights=(0.,)) if c.role=='transformed' else CoordinateRule()
                    for c in problem.coordinates)
        temporal=ResolvedTemporalPlan(problem,rules,calculation.numerics['estimation_tolerance'])
    if not calculation.experiment.fields:
        from ..temporal.integral import TemporalIntegral,prepare as prepare_integral
        from .event_time_binding import bind_chronological_integral
        raw=(bind_chronological_integral(calculation.experiment,calculation.symbolic_pathways[0],
             terminal_events=1,problem=problem,field_centers={},estimation_tolerance=calculation.numerics['estimation_tolerance'])
             if calculation.symbolic_pathways else TemporalIntegral(problem,coefficient=0.))
        from .event_time_binding import bind_coordinate_lineshapes
        raw=bind_coordinate_lineshapes(raw,calculation.axes)
        if calculation.numerics.get('quadrature'):
            from ..quadrature_input import for_path,bind_requests
            from .temporal_binding import MolecularPhase
            history=calculation.symbolic_pathways[0] if calculation.symbolic_pathways else None
            policy=for_path(calculation,history)
            if any(for_path(calculation,h)!=policy for h in calculation.symbolic_pathways):
                raise ValueError('a shared field-free integral requires matching quadrature prescriptions across its histories')
            integrals=[prepare_integral(raw,MolecularPhase(paths[0]) if paths else None,
                tolerance=calculation.numerics['estimation_tolerance'],quadrature=bind_requests(problem,policy),
                strict_quadrature=calculation.numerics['integration']=='fixed')]
            temporal=integrals[0].resolved
        else:
            integrals=[prepare_integral(raw,tolerance=calculation.numerics['estimation_tolerance'],
                        resolved=temporal)]
    return tuple(paths), (names, temporal, observations, shape, tuple(integrals))
