"""Bind chronological physical events to the *existing* neutral temporal integral.

This module is a physical/spectroscopy adapter, not another temporal planner.
It makes no distinction between Hilbert and Liouville pathways: the quantum
compiler supplies the ordered molecular actions, optional scalar boundary
phases and factorizable dephasing.  The existing Gaussian molecular evaluator
continues to own the quantum kernel K(intervals).

Physical request normalization and quantum phases remain in spectroscopy;
all scalar reductions and numerical execution remain in aries.temporal.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Mapping, Sequence

import numpy as np

from ..temporal.model import (
    AffineTemporalMap, Coordinate, DeltaFactor, ExponentialFactor,
    TemporalIntegral, TemporalProblem,
)
from .temporal_binding import bind_temporal_integral, _vertex_factors


@dataclass(frozen=True)
class PhysicalTimeBinding:
    """Read-only source description of an already constructed affine integral.

    Maps use ``problem.coordinates`` at binding, before reductions. A CW
    reference is a carrier phase reference; its envelope-center map is None.
    Nothing in this record selects a rule or evaluates a temporal expression.
    """
    problem: TemporalProblem
    external_coordinates: tuple
    # name, profile, finite envelope-center map, carrier phase reference, omega
    fields: tuple
    # chronological event index, signed physical field occurrences
    occurrences: tuple
    observation_pins: tuple


def _delay_fourier_sign(axis, experiment, history):
    """Resolve the established physical source-delay sign before mathematics."""
    from .requests import FrequencyCoordinate
    if axis.sign is not None:return axis.sign
    delay=axis.coordinate.source if isinstance(axis.coordinate,FrequencyCoordinate) else axis.coordinate
    physical=experiment.bindings.get(delay.right.field,delay.right.field)
    components=[1 if str(getattr(component,'value',component))=='positive' else -1
                for vertex in _vertex_factors(history) for role,component in vertex
                if experiment.bindings.get(role,role)==physical]
    return 1 if sum(components)>=0 else -1


def bind_chronological_integral(
    experiment,
    history,
    *,
    field_centers: Mapping[str, AffineTemporalMap],
    external_coordinates: Sequence[Coordinate] = (),
    observation_times: Mapping[int, AffineTemporalMap] | None = None,
    quantum_event_phases: Sequence[float] = (),
    scalar_interval_rates: Sequence[float] = (),
    terminal_events: int = 0,
    interval_coordinates: Sequence[Coordinate] | None = None,
    problem: TemporalProblem | None = None,
    estimation_tolerance: float = 1e-8,
) -> TemporalIntegral:
    """Build the complete finite-field affine integral for one ordered path.

    ``history`` is the existing compiled amplitude or Liouville history.  Its
    driven and bare vertices have *one actual event time each*.  Additional
    terminal observations, if not explicit history actions, use
    ``terminal_events``.  No observation is turned into a fictitious field.

    ``field_centers`` and ``observation_times`` are *affine maps on external
    coordinates only*: one row per center/time, with one slope per external
    coordinate.  The binder adds the molecular intervals and translation
    coordinate automatically.  The public specification never exposes those
    intervals.  External coordinate roles (fixed/retained/integrated/
    transformed) come from the already-normalized physical request.

    ``quantum_event_phases`` supplies coefficients e_j for the scalar factor
    exp(+i sum_j e_j t_j), if this factor is *not already in K*.  The quantum
    compiler is responsible for this decision; no surface energies are read
    here.  ``scalar_interval_rates`` likewise supplies only proven scalar
    dephasing exp(-sum_j gamma_j tau_j), not general dissipative evolution.

    The result is a normal TemporalIntegral.  The established
    temporal.prepare/iter_blocks/accumulate path performs every reduction and
    contraction.  No molecular evaluation or numerical integration occurs.
    """
    external = tuple(external_coordinates)
    if any(c.role == 'global_origin' for c in external):
        raise ValueError('the common event-time origin is internal')
    if len({c.label for c in external}) != len(external):
        raise ValueError('external temporal coordinate labels must be unique')
    if terminal_events < 0 or int(terminal_events) != terminal_events:
        raise ValueError('terminal_events must be a nonnegative integer')
    if not (0.0 < estimation_tolerance < 1.0):
        raise ValueError('estimation_tolerance must be strictly between zero and one')

    vertices = _vertex_factors(history)
    number = len(vertices) + int(terminal_events)
    if number < 1:
        raise ValueError('a chronological integral needs at least one event')
    m = number - 1
    n_ext = len(external)
    dimension = m + 1 + n_ext

    intervals = (tuple(interval_coordinates) if interval_coordinates is not None else
                 tuple(Coordinate(f'interval_{j}', 'integrated', bounds=(0., np.inf)) for j in range(m)))
    if len(intervals) != m:
        raise ValueError('one derived molecular interval per adjacent event is required')
    # An *integrated* full-line origin, rather than a prematurely fixed gauge.
    # This allows exact observation/delta pinning through the existing reducer.
    has_fields = any(vertices)
    origin = (Coordinate('common_origin', 'integrated', bounds=(-np.inf, np.inf))
              if has_fields or observation_times or any(quantum_event_phases)
              else Coordinate('common_origin', 'global_origin'))
    coordinates = intervals + (origin,) + external

    from ..temporal.inference import chronological_event_map
    base=chronological_event_map(m)
    slopes=tuple(tuple(row)+(0.,)*n_ext for row in base.slopes)
    event_map=AffineTemporalMap(base.offsets,slopes)
    supplied_problem = problem is not None
    if supplied_problem:
        if len(problem.event_map.offsets) != number:
            raise ValueError("physical event geometry disagrees with the compiled history")
        event_map=problem.event_map;slopes=event_map.slopes
        dimension=len(problem.coordinates)
    else:
        problem = TemporalProblem(coordinates, event_map)

    def expand_external(value: AffineTemporalMap, label: str) -> AffineTemporalMap:
        if supplied_problem:
            if len(value.offsets)!=1 or len(value.slopes[0])!=dimension:
                raise ValueError(f'{label} must match the supplied affine geometry')
            return value
        if (len(value.offsets) != 1 or len(value.slopes) != 1
                or len(value.slopes[0]) != n_ext):
            raise ValueError(f'{label} must be one affine time over the external coordinates')
        return AffineTemporalMap(value.offsets,
                                 ((0.0,) * (m + 1) + tuple(value.slopes[0]),))

    centers = {name: expand_external(center, f'center {name}')
               for name, center in field_centers.items()}
    used_roles = {role for vertex in vertices for role, _component in vertex}
    for role in used_roles:
        physical = experiment.bindings.get(role, role)
        if physical not in centers:
            raise ValueError(f'missing physical field center for {physical!r}')

    # Reuse the existing physical-factor constructor.  It owns the Gaussian,
    # impulse, carrier, signed field coefficient and exact contact conventions.
    raw = bind_temporal_integral(experiment, history, problem, centers,
                                 estimation_tolerance=estimation_tolerance)
    factors = list(raw.factors)

    pins = dict(observation_times or {})
    for event, external_time in pins.items():
        if not isinstance(event, int) or not 0 <= event < number:
            raise ValueError('observation pin references an unknown event')
        target = expand_external(external_time, f'observation time {event}')
        offset = event_map.offsets[event] - target.offsets[0]
        slope = tuple(float(a - b) for a, b in zip(slopes[event],
                                                   target.slopes[0]))
        factors.append(DeltaFactor(AffineTemporalMap((offset,), (slope,))))

    if quantum_event_phases:
        if len(quantum_event_phases) != number:
            raise ValueError('one phase coefficient per chronological event is required')
        phase = tuple(float(value) for value in quantum_event_phases)
        if not np.isfinite(phase).all():
            raise ValueError('quantum boundary phase coefficients must be finite')
        if any(value != 0. for value in phase):
            # scalar_factor_values evaluates ExponentialFactor as exp(-rate*x).
            combined = tuple(float(sum(phase[i] * slopes[i][j]
                                       for i in range(number)))
                             for j in range(dimension))
            factors.append(ExponentialFactor(
                AffineTemporalMap((sum(a*b for a,b in zip(phase,event_map.offsets,strict=True)),), (combined,)), -1j, experimental_phase=False))

    if scalar_interval_rates:
        if len(scalar_interval_rates) != m:
            raise ValueError('one scalar dephasing rate per interval is required')
        for j, rate in enumerate(scalar_interval_rates):
            rate = float(rate)
            if not np.isfinite(rate) or rate < 0.:
                raise ValueError('scalar interval dephasing must be finite and nonnegative')
            if rate:
                argument = tuple(event_map.duration_slopes[j])
                factors.append(ExponentialFactor(
                    AffineTemporalMap((event_map.offsets[j+1]-event_map.offsets[j],), (argument,)), rate))

    outputs = tuple((c.output_label or c.label, c.values) for c in external
                    if c.role in {'retained', 'transformed'})
    source=PhysicalTimeBinding(problem, external,
        tuple((name,field.profile,None if field.profile=='monochromatic' else centers[name],
               float(field.center or 0.) if field.profile=='monochromatic' else None,field.carrier_frequency)
              for name,field in experiment.fields.items() if name in centers),
        tuple((j,tuple((experiment.bindings.get(role,role),
                       1 if str(getattr(component,'value',component))=='positive' else -1)
                      for role,component in items)) for j,items in enumerate(vertices)),
        tuple((event,expand_external(target,f'observation time {event}'))
              for event,target in pins.items()))
    from .. import setting
    setting.inspect_print('EXTERNAL TIME REDUCTION\n'
        f'  External physical coordinates: {[(c.label,c.role,c.bounds,c.values) for c in external]}\n'
        f'  Fixed/retained delays: {[(c.label,c.values) for c in external if c.role in {"fixed","retained"}]}\n'
        f'  External Fourier operations: {[(c.label,c.transform_sign,c.frequency_range) for c in external if c.role=="transformed"]}\n'
        f'  Internal molecular intervals: {event_map.duration_slopes}\n'
        f'  Affine event relationships: {event_map}\n'
        f'  Physical field centers/phase references: {source.fields}\n'
        '  Scalar optical factors bound lazily; no weight values evaluated')
    return replace(raw, factors=tuple(factors), output_axes=outputs,
                   source_provenance=raw.source_provenance+(source,))


def bind_coordinate_lineshapes(integral, axes):
    """Lower acquisition descriptors on the exact physical Fourier arguments.

    Gaussian/one-sided exponential windows use existing analytic factors.
    A two-sided Lorentzian keeps its absolute value for generic scalar rules.
    No molecular state, Fourier sign, or integration domain is changed here.
    """
    from dataclasses import replace
    from ..temporal.model import GaussianFactor, FourierWindowFactor
    transformed = [c for c in integral.problem.coordinates if c.role == 'transformed']
    arguments = {c.output_label or c.label: AffineTemporalMap(
        ((integral.fourier_offsets[k] if integral.fourier_offsets else 0.),),
        (integral.problem.transform_slopes[k],)) for k,c in enumerate(transformed)}
    factors = list(integral.factors)
    for axis in axes:
        if axis.lineshape is None:continue
        if axis.label not in arguments:
            raise ValueError(f'Fourier line shape {axis.label!r} has no bound source-time argument')
        kind,width=axis.lineshape;argument=arguments[axis.label]
        if kind == 'gaussian':
            factors.append(GaussianFactor(argument,np.sqrt(2*np.log(2))/width))
            continue
        low=high=argument.offsets[0]
        for c,a in zip(integral.problem.coordinates,argument.slopes[0],strict=True):
            if not a:continue
            bounds=c.bounds or ((min(c.values),max(c.values)) if c.values else (-np.inf,np.inf))
            low+=min(a*bounds[0],a*bounds[1]);high+=max(a*bounds[0],a*bounds[1])
        if low>=0:
            factors.append(ExponentialFactor(argument,width))
        elif high<=0:
            factors.append(ExponentialFactor(AffineTemporalMap(
                tuple(-x for x in argument.offsets),tuple(tuple(-x for x in row) for row in argument.slopes)),width))
        else:factors.append(FourierWindowFactor(argument,kind,width))
    return replace(integral,factors=tuple(factors))


def validate_time_differences(axes):
    """Check declared differences without requiring a fully specified clock.

    Every scanned/transformed axis is independent. Redundant relations must
    hold over its entire rectangular parameter domain. Fixed redundant values
    are accepted. Disconnected components are checked separately: the physical
    binder, not this input check, owns missing pulse references and internal
    interaction-time integrals.
    """
    from .requests import DifferenceCoordinate, FrequencyCoordinate, FieldTime, EventTime
    from ..temporal.affine import affine_difference_geometry
    relations=[];domains=[];names=[]
    for axis in axes:
        coordinate=axis.coordinate.source if isinstance(axis.coordinate,FrequencyCoordinate) else axis.coordinate
        if not isinstance(coordinate,DifferenceCoordinate):continue
        def name(endpoint):
            if isinstance(endpoint,FieldTime):return endpoint.field
            if isinstance(endpoint,EventTime):return endpoint.event
            raise ValueError('time differences require declared fields or observations')
        a,b=name(coordinate.right),name(coordinate.left)
        if a==b:raise ValueError('time differences require distinct references')
        if isinstance(axis.coordinate,FrequencyCoordinate) or axis.disposition=='integrate':
            domain=(-np.inf,np.inf)
        else:
            values=np.atleast_1d(axis.values);domain=(min(values),max(values))
        domains.append(domain);relations.append((a,b))
        names.extend(n for n in (a,b) if n not in names)
    n=len(relations)
    edges=[(a,b,0.,tuple(float(i==j) for i in range(n))) for j,(a,b) in enumerate(relations)]
    remaining=set(names)
    while remaining:
        anchor=next(name for name in names if name in remaining)
        component={anchor};pending=[anchor]
        while pending:
            current=pending.pop()
            for a,b in relations:
                neighbor=b if a==current else a if b==current else None
                if neighbor is not None and neighbor not in component:
                    component.add(neighbor);pending.append(neighbor)
        affine_difference_geometry(tuple(name for name in names if name in component),
            [edge for edge in edges if edge[0] in component],anchor,domains)
        remaining-=component


def bind_physical_time_controls(
    experiment,
    axes,
    *,
    fourier_domains: Mapping[str, tuple[float, float]] | None = None,
    observation_events: Mapping[str,int] | None = None,
):
    """Resolve experimental differences into field references and actual pins.

    The input consists of existing normalized AxisRequest objects (atomic
    units). FieldTime denotes a pulse center (or CW phase reference), EventTime
    denotes an actual named observation. ObservationTime pins the terminal
    observation at an explicitly supplied time; it is never an optical field.

    Returns (external_coordinates, physical_field_references, observation_pins). The maps are
    expressed solely in the external delay coordinates; pass both directly to
    ``bind_chronological_integral``. An unknown absolute center is not silently
    assumed coincident with the first pulse.

    A transformed delay requires a *physical source integration domain* in
    fourier_domains; requested output frequencies are not source-time bounds.
    """
    from ..temporal.affine import affine_difference_geometry
    from .requests import DifferenceCoordinate, FieldTime, EventTime, ObservationTime, FrequencyCoordinate

    domains = dict(fourier_domains or {})
    observations=dict(observation_events or {})
    terminal=max(observations,key=observations.get) if observations else None
    # A carrier with no external reference edge has no envelope center to
    # solve. Its declared phase reference is already part of the CW scalar
    # factor. Requiring it to join the pulse-center graph invents a delay.
    referenced=set()
    observed=set()
    for axis in axes:
        item=axis.coordinate.source if isinstance(axis.coordinate,FrequencyCoordinate) else axis.coordinate
        if isinstance(item,DifferenceCoordinate):
            referenced.update(experiment.bindings.get(x.field,x.field)
                              for x in (item.left,item.right) if isinstance(x,FieldTime))
            observed.update(x.event for x in (item.left,item.right) if isinstance(x,EventTime))
        elif isinstance(item,ObservationTime) and terminal is not None:observed.add(terminal)
    if any(isinstance(a.coordinate.source if isinstance(a.coordinate,FrequencyCoordinate) else a.coordinate,ObservationTime) for a in axes):
        if not experiment.fields:
            from ..errors import SpectroscopyError
            raise SpectroscopyError('an absolute observation coordinate needs a declared driving clock; field-free ordinary requests use relative named observation separations',classification='invalid_input',stage='physical_time_binding')
        referenced.add(next(iter(experiment.fields)))
    if observed-set(observations):raise ValueError('relative time references an unknown observation event')
    carriers={name:field for name,field in experiment.fields.items()
              if field.profile=='monochromatic' and name not in referenced}
    fields = tuple(name for name in experiment.fields if name not in carriers)
    names=fields+tuple(name for name in observations if name in observed)
    if not names:
        return (), {name:AffineTemporalMap((float(field.center or 0.),),((),))
                    for name,field in carriers.items()}, {}
    anchor = names[0]
    anchor_center = getattr(experiment.fields.get(anchor),'center',None)
    if anchor_center is None:
        anchor_center = 0.
    entries = []
    edges = []
    for axis in axes:
        item = axis.coordinate
        is_frequency = isinstance(item, FrequencyCoordinate)
        delay = item.source if is_frequency else item
        offset=0.
        if isinstance(delay,ObservationTime) and terminal is not None:
            a,b=anchor,terminal;offset=-float(anchor_center)
        elif isinstance(delay,DifferenceCoordinate):
            def endpoint(item):
                if isinstance(item,FieldTime):return experiment.bindings.get(item.field,item.field)
                if isinstance(item,EventTime):return item.event
                raise ValueError('physical time differences require fields or named observations')
            a,b=endpoint(delay.right),endpoint(delay.left)
        else:continue
        if a not in names or b not in names or a == b:
            raise ValueError('physical delay must relate two distinct declared time references')
        if axis.units not in ({'au','atomic','hartree'} if is_frequency else {'au','atomic'}):
            raise ValueError('physical pulse delays must be normalized to atomic units')
        name = axis.label or f'{a}_to_{b}'
        if any(c.label == name for c in entries):
            raise ValueError('duplicate physical pulse-delay coordinate')
        values = tuple(float(x) for x in np.atleast_1d(axis.values))
        if is_frequency:
            if name not in domains:
                raise ValueError(f'Fourier delay {name!r} needs a physical source-time domain')
            source_bounds = tuple(domains[name])
            coord = Coordinate(name, 'transformed', bounds=source_bounds,
                               values=values,
                               frequency_range=(min(values), max(values)),
                               transform_sign=axis.sign or 1)
        elif axis.disposition == 'fixed':
            coord = Coordinate(name, 'fixed', values=values)
        elif axis.disposition in {'scan', 'retain', 'sample'}:
            coord = Coordinate(name, 'retained', values=values)
        elif axis.disposition == 'integrate':
            if len(values) != 2:
                raise ValueError('integrated pulse delay needs two explicit bounds')
            coord = Coordinate(name, 'integrated', bounds=values)
        else:
            raise ValueError('pulse delay operation must be fixed, scan, integrate or Fourier')
        entries.append(coord)
        edges.append((a, b, offset, len(entries) - 1))

    # A truly declared absolute center supplies a fixed relative relation.
    n = len(entries)
    constraints = [(a, b, offset, tuple(float(i == axis) for i in range(n)))
                   for a, b, offset, axis in edges]
    for name in fields[1:]:
        center = getattr(experiment.fields[name],'center',None)
        if center is not None:
            constraints.append((anchor, name, float(center) - float(anchor_center),
                                (0.,) * n))

    ranges = tuple(c.bounds if c.bounds else (min(c.values), max(c.values))
                   for c in entries)
    solved = affine_difference_geometry(names, constraints, anchor, ranges)
    centers = {name: AffineTemporalMap((float(value[0] + anchor_center),),
                                      (tuple(value[1:]),))
               for name, value in solved.items() if name in fields}
    centers.update({name:AffineTemporalMap((float(field.center or 0.),),((0.,)*n,))
                    for name,field in carriers.items()})
    pins={observations[name]:AffineTemporalMap((float(solved[name][0]+anchor_center),),
                  (tuple(solved[name][1:]),)) for name in observations if name in observed}
    return tuple(entries), centers, pins


def bind_physical_pulse_centers(experiment,axes,*,fourier_domains=None):
    """Pulse-only view of the same physical time-control graph."""
    from .requests import DifferenceCoordinate,FieldTime,FrequencyCoordinate
    def pulse_axis(axis):
        c=axis.coordinate.source if isinstance(axis.coordinate,FrequencyCoordinate) else axis.coordinate
        return isinstance(c,DifferenceCoordinate) and isinstance(c.left,FieldTime) and isinstance(c.right,FieldTime)
    coordinates,centers,_=bind_physical_time_controls(experiment,tuple(a for a in axes if pulse_axis(a)),
        fourier_domains=fourier_domains)
    return coordinates,centers
