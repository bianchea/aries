"""Bind physical pathways, fields and requests to neutral temporal geometry.

This preparation boundary owns optical support, decay and coordinate meaning.
The temporal core consumes only the resulting geometry and numerical records.
"""
import numpy as np
from dataclasses import replace
from ..temporal.geometry import (Event, EventGraph, TemporalCoordinate,
    TemporalPlan, SupportGaussLegendrePolicy, TransformedObservationPlan,
    UnsupportedTemporalPlan)


def event_graph(pathway):
    events = [Event('initial', 'boundary')]
    vertices = []
    for index, step in enumerate(pathway.steps):
        use = step.use
        vertex = Event(f'operator_{index}', 'driven' if use.fields else 'bare',
                       use.property_name, tuple((f.name, f.sign) for f in use.fields))
        events.append(vertex)
        vertices.append(vertex.event_id)
    if pathway.closure == 'response':
        events.append(Event('observation', 'observation', pathway.readout.property_name,
                            tuple((f.name,f.sign) for f in pathway.readout.fields)))
        vertices.append('observation')
    events.append(Event('final', 'boundary'))
    return EventGraph(tuple(events), tuple(zip(vertices, vertices[1:])))


def field_support(field):
    """Physical support; a carrier has full support, never impulse support."""
    profile = str(field.values.get('kind', field.values.get('representation', 'impulsive'))).lower()
    if profile in {'stationary', 'cw', 'continuous_wave', 'monochromatic'}:
        return (-np.inf,np.inf)
    support = field.support
    if not np.isfinite(support).all():
        raise UnsupportedTemporalPlan('stationary/infinite-support fields are not supported yet')
    if support[0] > support[1]:
        raise UnsupportedTemporalPlan('field support endpoints must be ordered')
    if support[0] == support[1] and profile != 'impulsive':
        raise UnsupportedTemporalPlan('finite fields require a nonzero temporal support')
    return support


def vertex_supports(pathway, experiment):
    result = []
    for step in pathway.steps:
        if not step.use.fields:
            continue
        supports = [field_support((experiment.fields[experiment.bindings[f.name]] if experiment.fields[experiment.bindings[f.name]].center is not None else
                                  replace(experiment.fields[experiment.bindings[f.name]],center=0.)).as_physical_field(f.name))
                    for f in step.use.fields]
        result.append((max(s[0] for s in supports), min(s[1] for s in supports)))
    return tuple(result)


def automatic_observation_window(pathway, experiment, dynamics, molecular_model,
                                 *, tolerance=1e-8, supports=None):
    """Choose a finite source-time window from the final radiating coherence.

    This is an initial tail-controlled domain for a Fourier response, not a
    claim that the complete vibronic signal has a rigorous global error bound.
    The field support supplies the possible last-interaction interval; the
    declared exponential coherence rate supplies the post-interaction tail.
    A missing/zero rate is deliberately an error instead of an invented life-
    time. ``supports`` may be supplied by preparation to avoid recomputing the
    (cheap) physical field support geometry.
    """
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or not 0. < tolerance < 1.:
        raise UnsupportedTemporalPlan(
            'automatic observation-tail tolerance must lie strictly between zero and one')
    if pathway.closure != 'response' or pathway.readout is None:
        raise UnsupportedTemporalPlan(
            'automatic observation window requires a response with an optical readout')
    if not pathway.steps:
        raise UnsupportedTemporalPlan('automatic observation window requires at least one interaction')

    # The readout operator is resolved against the actual final density-matrix
    # state. A surface label alone does not establish whether it is radiating.
    ket, bra = pathway.steps[-1].after
    property_block = molecular_model.properties.get(pathway.readout.property_name)
    if property_block is None or property_block.data_is_missing:
        raise UnsupportedTemporalPlan(
            'automatic observation window cannot verify the declared readout transition property')
    if {property_block.source_surface, property_block.target_surface} != {ket, bra}:
        raise UnsupportedTemporalPlan(
            'readout property connectivity does not match the final density-matrix coherence')
    gamma = dynamics.decay_rate(ket, bra) if dynamics is not None else 0.0
    if not np.isfinite(gamma) or gamma <= 0.:
        pair = f'{ket}/{bra}'
        raise UnsupportedTemporalPlan(
            f'final radiating coherence {pair} has no positive declared dephasing '
            '(no declared positive decay); '
            'declare physical dephasing or use an explicit finite observation domain')

    supports = vertex_supports(pathway, experiment) if supports is None else tuple(supports)
    if len(supports) != len(pathway.steps) or not supports:
        raise UnsupportedTemporalPlan(
            'field support geometry does not cover every driven interaction')
    # The path is causal in its compiled event order. Its last interaction can
    # occur only after every preceding event's lower support endpoint.
    earliest = float(supports[0][0])
    for _lo, hi in supports:
        earliest = max(earliest, float(_lo))
        if earliest > float(hi):
            raise UnsupportedTemporalPlan(
                'field supports contain no causally ordered interaction history')
    lower = earliest
    last_upper = float(supports[-1][1])
    if not np.isfinite((lower, last_upper)).all() or last_upper < lower:
        raise UnsupportedTemporalPlan(
            'causal interaction supports have no finite observation interval')
    tail = float(np.log(1. / tolerance) / gamma)
    return (lower, last_upper + tail)


def stationary_projected_source(pathway):
    """One spectral source with an otherwise bare stationary Hilbert chain."""
    return (pathway.closure == 'amplitude' and bool(pathway.steps[1:]) and
            len(pathway.steps[0].use.fields) == 1 and
            all(not step.use.fields for step in pathway.steps[1:]))


def compile_temporal_plan(pathway, experiment, request, policy=None, measurement=None, *, dynamics=None,
                          molecular_model=None):
    graph = event_graph(pathway)
    supports = vertex_supports(pathway, experiment)
    driven = tuple(item for item in graph.events if item.kind == 'driven')
    orders = policy.orders if isinstance(policy, SupportGaussLegendrePolicy) else ()
    integrated = sum(a != b for a, b in supports)
    frequencies = request.observation_frequencies or getattr(policy, 'frequencies', ())
    transformed = pathway.closure == 'response' and bool(frequencies)
    if isinstance(policy, SupportGaussLegendrePolicy) and policy.order_mode == 'auto':
        if not transformed:
            raise UnsupportedTemporalPlan(
                'automatic temporal resolution currently requires a transformed response')
        # Order-one rules are geometry bootstrap values only. The preparation
        # resolver replaces every integrated order before execution.
        orders = (1,) * integrated
    if isinstance(policy, SupportGaussLegendrePolicy) and not transformed and len(orders) != integrated:
        raise UnsupportedTemporalPlan('one quadrature order per integrated interaction coordinate is required')
    iterator = iter(orders)
    coordinates = [TemporalCoordinate(event.event_id, 'interaction',
        'collapsed' if a == b else 'derived' if transformed else 'integrate',
        'point' if a == b else 'full_line' if np.isneginf(a) and np.isposinf(b) else 'finite', (a,b),
        next(iterator, None) if a != b and not transformed else None)
        for event, (a, b) in zip(driven, supports)]
    if pathway.closure == 'amplitude':
        if isinstance(policy, SupportGaussLegendrePolicy) and policy.relative_interval_orders:
            raise UnsupportedTemporalPlan('relative_interval_orders require a transformed response')
        for index, _edge in enumerate(graph.propagation_edges):
            if (isinstance(policy, SupportGaussLegendrePolicy) and
                    pathway.steps[index].use.fields and pathway.steps[index+1].use.fields):
                # A difference of integrated event times is not an independent
                # unresolved propagation coordinate.
                coordinates.append(TemporalCoordinate(f'interval_{index}',
                    'molecular_interval', 'collapsed', 'finite'))
                continue
            declared = next((x for x in request.amplitude_coordinates if x.interval == index), None)
            coordinates.append(TemporalCoordinate(f'interval_{index}', 'internal_propagation',
                {'fourier':'transform','sample':'scan','keep':'scan'}.get(declared.operation,declared.operation) if declared else 'integrate',
                'semi_infinite' if declared is None or declared.operation in {'fourier', 'integrate'} else 'finite',
                declared.values if declared else ()))
        return TemporalPlan(graph, tuple(coordinates), supports, orders)
    times = request.observation_times
    if measurement and measurement.representation == 'frequency' and not frequencies:
        raise UnsupportedTemporalPlan('frequency acquisition requires declared output frequencies')
    if measurement and measurement.representation == 'time' and frequencies:
        raise UnsupportedTemporalPlan('time acquisition conflicts with an observation-frequency request')
    if isinstance(policy, SupportGaussLegendrePolicy):
        if len(driven) != len(pathway.steps):
            raise UnsupportedTemporalPlan('finite response planning requires a time binding for every interaction')
        if request.response_scans:
            raise UnsupportedTemporalPlan('field-time quadrature derives molecular intervals; use field-center requests for pulse-delay scans')
        window = policy.observation_window
        if measurement and measurement.kind in {'E', '|E|2'} and not frequencies:
            raise UnsupportedTemporalPlan('emitted-field acquisition requires frequency observation coordinates')
        observation_plan = None
        if frequencies:
            if not window:
                if policy.order_mode != 'auto':
                    raise UnsupportedTemporalPlan('transformed observation requires a finite observation_window')
                if molecular_model is None:
                    raise UnsupportedTemporalPlan(
                        'automatic observation window requires the prepared molecular transition properties')
                window = automatic_observation_window(
                    pathway, experiment, dynamics, molecular_model,
                    tolerance=getattr(policy, 'tolerance', 1e-8), supports=supports)
            if times:
                raise UnsupportedTemporalPlan('transformed observation cannot also scan observation time')
            if dynamics is None or dynamics.depends_on_absolute_time:
                raise UnsupportedTemporalPlan('transformed response requires declared clock-independent molecular dynamics')
            pinned = supports[0][0] == supports[0][1]
            independent = []
            for a,b in supports[1:]:
                independent.append(not (a == b and pinned))
                pinned = pinned or a == b
            independent.append(True)  # final interval to observation
            interval_orders = policy.relative_interval_orders or orders
            if len(interval_orders) != sum(independent):
                raise UnsupportedTemporalPlan('one quadrature order per independent relative molecular interval is required')
            iterator = iter(interval_orders)
            interval_orders = tuple(next(iterator) if free else None for free in independent)
            observation_plan = TransformedObservationPlan((*supports, window), interval_orders,
                                                         policy.field_origin_order)
            coordinates.extend(TemporalCoordinate(name, 'molecular_interval',
                'integrate' if order is not None else 'derived', 'finite', order=order)
                for name,order in zip(observation_plan.interval_coordinates, interval_orders))
            coordinates.append(TemporalCoordinate('observation', 'observation', 'transform',
                                                  'finite', window))
        else:
            if policy.relative_interval_orders:
                raise UnsupportedTemporalPlan('relative_interval_orders require a transformed response')
            times = times or (request.observation_time,)
            coordinates.append(TemporalCoordinate('observation', 'observation',
                'scan' if len(times) > 1 else 'fixed', 'finite' if len(times) > 1 else 'point', times))
        return TemporalPlan(graph, tuple(coordinates), supports, () if frequencies else orders, tuple(times),
                            window, tuple(frequencies), request.observation_frequency_coordinate,
                            request.observation_transform_sign, observation_plan)
    # Explicit relative-duration integration is a distinct declared operator
    # from field-support integration. Its source coordinate is retained and
    # conditions absolute event times through an affine map prepared below.
    from ..spectroscopy.planning import MultiAxisScanPolicy
    if (isinstance(policy, MultiAxisScanPolicy) and request.response_scans and
            times and frequencies and
            all(scan.operation == 'integrate' for scan in request.response_scans) and
            len(request.response_scans) == len(driven)):
        if dynamics is None or dynamics.depends_on_absolute_time:
            raise UnsupportedTemporalPlan(
                'observation-conditioned duration integration requires stationary molecular dynamics')
        coordinates.extend(TemporalCoordinate(scan.label, 'molecular_interval',
            'integrate', 'finite', scan.values) for scan in request.response_scans)
        coordinates.append(TemporalCoordinate('observation', 'observation',
            'retained', 'finite', tuple(times)))
        return TemporalPlan(graph, tuple(coordinates), supports, (), tuple(times),
            (), tuple(frequencies), request.observation_frequency_coordinate,
            request.observation_transform_sign, None, True)
    if times or request.observation_frequencies or (measurement and measurement.representation == 'frequency'):
        raise UnsupportedTemporalPlan('observation scans/transforms require support_gauss_legendre temporal numerics')
    for scan in request.response_scans:
        coordinates.append(TemporalCoordinate(scan.label, 'molecular_interval',
            'transform' if any(axis.interval == scan.interval for axis in request.frequency_axes)
            else {'sample':'scan','keep':'scan'}.get(scan.operation,scan.operation),
            'point' if scan.operation == 'fixed' else 'finite', scan.values))
    coordinates.append(TemporalCoordinate('observation', 'observation',
        'scan' if times else 'fixed', 'finite' if times else 'point',
        tuple(times) or (request.observation_time,)))
    return TemporalPlan(graph, tuple(coordinates), supports, orders, tuple(times))


from ..temporal.nodes import IntervalExecutionPlan

def bind_response_intervals(pathway, experiment, policy, operations=(), dynamics=None):
    from .planning import DirectTimePolicy
    scans = {item.interval: item for item in experiment.scans}
    count = len(pathway.state_pair_history) - 1
    if set(scans) - set(range(count)):
        raise ValueError('requested coordinate does not belong to the compiled pathway')
    missing = tuple(index for index in range(count) if index not in scans)
    if missing and (not isinstance(policy, DirectTimePolicy) or len(missing) != 1):
        raise ValueError('every interval needs explicit fixed or sampled coordinates')
    if len(scans) != len(experiment.scans):
        raise ValueError('an interval coordinate is specified twice')
    operations = {item.coordinate: item for item in operations}
    coordinate_names = {scan.coordinate for scan in scans.values()} | ({'time'} if missing else set())
    if set(operations) - coordinate_names:
        raise ValueError('axis operation does not belong to the compiled coordinates')
    result = []
    for index, (ket, bra) in enumerate(pathway.state_pair_history[1:]):
        scan = scans.get(index)
        coordinate = scan.coordinate if scan else 'time'
        values = scan.values if scan else policy.times
        operation = getattr(scan, 'operation', 'sample') if scan else 'sample'
        transform = operations.get(coordinate)
        if transform is not None:
            if operation == 'fixed' and transform.operation != 'keep':
                raise ValueError('a fixed interval cannot be transformed')
            if operation != 'fixed':
                operation = transform.operation
        gamma = dynamics.decay_rate(ket, bra) if dynamics is not None else 0.0
        result.append(IntervalExecutionPlan(
            f'interval_{index}', coordinate, operation, tuple(values), ket, bra,
            getattr(transform, 'sign', None) or 1,
            getattr(transform, 'frequency_coordinate', None), gamma,
            getattr(transform, 'frequency_values', ())))
    return tuple(result)



def _field_key(experiment):
    monomials = getattr(experiment, 'field_monomials', None)
    if monomials is None:
        monomials = tuple(((binding.field_id, binding.component),)
                          for _label, binding, _index in experiment.interaction_bindings)
    used = sorted({field_id for factors in monomials for field_id, _ in factors}
                  | {field_id for field_id, _ in getattr(experiment, 'readout_field_factors', ())})
    fields = []
    for field_id in used:
        field = experiment.fields[field_id]
        kind = getattr(field.kind, 'value', field.kind)
        if str(kind) != 'gaussian':
            raise ValueError(
                'automatic temporal order estimation currently supports Gaussian finite fields; '
                f'field {field_id!r} has profile {kind!r}')
        fields.append((field_id, str(kind), complex(field.amplitude),
                       float(field.carrier_frequency), float(field.center or 0.),
                       float(field.width), float(field.phase)))
    return (tuple(tuple(factors) for factors in monomials),
            tuple(getattr(experiment, 'readout_field_factors', ())),
            complex(getattr(experiment, 'readout_coupling_prefactor', 1+0j)),
            tuple(complex(x) for x in getattr(experiment, 'vertex_coupling_prefactors', ())),
            tuple(fields))



def prepare_support_difficulty(problem, channels):
    """Freeze scalar field products and physical decay, without molecular probes."""
    from ..temporal.model import SupportIntegrand
    inputs = []
    for channel in channels:
        for path in channel.pathways:
            exp = path.experiment
            monomials = getattr(exp, 'field_monomials', None)
            if monomials is None:
                monomials = tuple(((binding.field_id, binding.component),)
                    for _label, binding, _index in exp.interaction_bindings)
            def factors(items):
                result = []
                for name, component in items:
                    f = exp.fields[name]
                    sign = 1. if str(getattr(component, 'value', component)) == 'positive' else -1.
                    result.append((float(f.width), float(f.center or 0.),
                        float(f.carrier_frequency), float(f.phase), complex(f.amplitude), sign))
                return tuple(result)
            inputs.append(SupportIntegrand(field_key=_field_key(exp),
                monomials=tuple(factors(items) for items in monomials),
                readout_factors=factors(getattr(exp, 'readout_field_factors', ())),
                readout_prefactor=complex(getattr(exp, 'readout_coupling_prefactor', 1+0j)),
                vertex_prefactors=tuple(getattr(exp, 'vertex_coupling_prefactors', ())),
                interval_dephasing=tuple(getattr(exp, 'interval_dephasing', ()))))
    return tuple(inputs)


def bind_event_geometry(calculation):
    """Bind event/center differences and operations to one affine problem.

    Occurrence times and field centers stay distinct: only observation times
    are pinned. Driven interaction times are integrated inside field supports.
    """
    from ..temporal.model import Coordinate, AffineTemporalMap, TemporalProblem
    from .requests import EventTime, FieldTime, DifferenceCoordinate,FrequencyCoordinate,ObservationTime
    names = tuple(dict.fromkeys(name for group in calculation.event_groups for name, _ in group))
    observed=tuple(n for n,_ in calculation.event_groups[0] if n in calculation.observations)
    if not observed:raise ValueError('a correlation channel requires a named observation')
    if any(tuple(n for n,_ in group if n in calculation.observations)!=observed
           or group[-1][0]!=observed[-1] for group in calculation.event_groups):
        raise ValueError('coexisting channels require the same ordered named observation legs and an explicit terminal observation')
    axes = tuple(calculation.axes)
    coordinates, edges = [], []
    for index, axis in enumerate(axes):
        frequency=isinstance(axis.coordinate,FrequencyCoordinate)
        c = axis.coordinate.source if frequency else axis.coordinate
        if isinstance(c,ObservationTime):
            reference=next((n for n,_ in reversed(calculation.event_groups[0]) if n in calculation.experiment.fields),None)
            if reference is None:raise ValueError('absolute readout Fourier coordinate needs a physical driving reference; use observation separations for field-free stationarity')
            c=DifferenceCoordinate(EventTime(observed[-1]),FieldTime(reference))
        if not isinstance(c, DifferenceCoordinate) or not all(isinstance(x, (EventTime, FieldTime)) for x in (c.left, c.right)):
            raise ValueError('correlation coordinates require relative event or pulse-center differences')
        def name(x):
            return x.event if isinstance(x, EventTime) else x.field
        values = tuple(np.atleast_1d(axis.values).astype(float))
        if frequency:
            bounds=calculation.numerics.get('delay_domains',{}).get(axis.label,(0.,np.inf))
            coordinates.append(Coordinate(axis.label,'transformed',bounds=bounds,values=values,
                frequency_range=(min(values),max(values)),transform_sign=axis.sign or 1))
        elif axis.disposition=='integrate':
            coordinates.append(Coordinate(axis.label,'integrated',bounds=(min(values),max(values))))
        elif axis.disposition in {'fixed','scan','retain','sample'}:
            coordinates.append(Coordinate(axis.label,'fixed' if axis.disposition=='fixed' else 'retained',values=values))
        else:raise ValueError('unknown relative temporal coordinate operation')
        edges.append((name(c.right), name(c.left), index))
    from ..temporal.affine import affine_difference_geometry
    domains=[c.bounds if c.bounds else (min(c.values),max(c.values)) for c in coordinates]
    equations=[(a,b,0.,np.eye(len(axes))[index]) for a,b,index in edges]
    linked={name for a,b,_ in edges for name in (a,b)}
    uncentered_carriers={name for name,field in calculation.experiment.fields.items()
                        if field.profile=='monochromatic' and name not in linked}
    solved_names=tuple(name for name in names if name not in uncentered_carriers)
    known_centers=[(name,getattr(field,'center',None)) for name,field in calculation.experiment.fields.items()
                   if name in solved_names and getattr(field,'center',None) is not None]
    if known_centers:
        anchor,value=known_centers[0]
        equations.extend((anchor,name,float(center-value),np.zeros(len(axes))) for name,center in known_centers[1:])
    solved=affine_difference_geometry(solved_names,equations,solved_names[0],domains)
    solved.update({name:np.r_[float(calculation.experiment.fields[name].center or 0.),np.zeros(len(axes))]
                   for name in uncentered_carriers})
    known={name:values[1:] for name,values in solved.items()}
    event_map = AffineTemporalMap(tuple(solved[n][0] for n in names), tuple(tuple(known[n]) for n in names))
    problem = TemporalProblem(tuple(coordinates), event_map)
    return names,problem


def event_frequency_geometry(calculation):
    """Bind only requested transforms; fixed/retained anchors stay physical.

    The event graph is affine independently of Fourier basis rank. Radiation
    frequency availability is validated separately, only for requested E legs.
    """
    from ..temporal.model import Coordinate, TemporalProblem
    if calculation.dynamics.depends_on_absolute_time:
        from ..errors import SpectroscopyError
        raise SpectroscopyError('nonstationary dynamics require an absolute-time propagator unavailable in the stationary Gaussian backend',classification='missing_physical_backend_capability',stage='physical_time_binding')
    if not calculation.experiment.fields and calculation.symbolic_pathways:
        initial=calculation.symbolic_pathways[0].state_pair_history[0][0]
        if np.any(np.asarray(calculation.model.surfaces[initial].arrays.get('displacement',()))!=0):
            raise ValueError('stationary observation transforms require an equilibrium initial vibrational vacuum')
    names,preflight=bind_event_geometry(calculation)
    transformed=[j for j,c in enumerate(preflight.coordinates) if c.role=='transformed' and not np.isfinite(c.bounds).all()]
    if not transformed:return names,preflight
    if calculation.numerics.get("quadrature"):
        return names,preflight
    # A numerical cutoff on an observation delay can couple otherwise
    # independent durations. Keep the physical domain until each history
    # has its own integration coordinates. Explicit rules retain their grid.
    defer = bool(calculation.experiment.fields and calculation.symbolic_pathways
                 and calculation.numerics['integration'] == 'auto')
    histories = []
    for history in calculation.symbolic_pathways:
        geometry,centers=_event_insertion_geometry(calculation,names,preflight,history)
        from .event_time_binding import bind_chronological_integral,bind_coordinate_lineshapes
        integral=bind_chronological_integral(calculation.experiment,history,terminal_events=1,
            problem=geometry,field_centers=centers,estimation_tolerance=calculation.numerics['estimation_tolerance'])
        integral=bind_coordinate_lineshapes(integral,calculation.axes)
        from ..temporal.integral import reduce_integral
        reduced,_,_=reduce_integral(integral)
        if reduced.coefficient==0:continue
        histories.append((history,reduced))
        if defer:
            from ..temporal.reduction import independent_durations, combined_decay_geometry
            defer = (bool(reduced.harmonics) and not np.any(combined_decay_geometry(reduced)[0])
                     and independent_durations(reduced)[1] is not None)
    if defer and histories:
        return names,preflight
    bounds=[]
    for history,reduced in histories:
        problem=reduced.problem
        from ..temporal.affine import localized_coordinate_bounds
        domains=[(0.,None) if c.role=='transformed' and not np.isfinite(c.bounds).all() else
                 (min(c.values),max(c.values)) if c.role in {'fixed','retained'} else c.bounds
                 for j,c in enumerate(problem.coordinates)]
        rates=[calculation.dynamics.decay_rate(a,b)
               for a,b in history.state_pair_history[1:]]
        try:
            if any(a.lineshape is not None for a in calculation.axes):
                from ..temporal.reduction import localize_affine_factors
                localized,_=localize_affine_factors(reduced,rates,calculation.numerics['estimation_tolerance'])
                bounds.append({c.label:c.bounds or (min(c.values),max(c.values))
                               for c in localized.problem.coordinates})
                continue
            enclosure=localized_coordinate_bounds(np.diff(problem.event_map.offsets),
                problem.event_map.duration_slopes,domains,rates,calculation.numerics['estimation_tolerance'])
        except ValueError as exc:
            pairs=', '.join(a+'/'+b for a,b in history.state_pair_history[1:] if a==b)
            raise ValueError(f'nondecaying {pairs or "temporal"} history: {exc}') from exc
        if enclosure is not None:bounds.append(dict(zip((c.label for c in problem.coordinates),enclosure)))
    coords=[]
    for j,(axis,c) in enumerate(zip(calculation.axes,preflight.coordinates)):
        if j in transformed:
            lo=min(b[axis.label][0] for b in bounds) if bounds else 0.
            hi=max(b[axis.label][1] for b in bounds) if bounds else 1.
            column=preflight.event_map.duration_slopes[:,j]
            nonzero=np.flatnonzero(column)
            # Preserve the established rectangular stationary tail policy when
            # an independent coordinate is exactly one chronological duration.
            if (not calculation.experiment.fields and not any(a.lineshape for a in calculation.axes)
                    and len(nonzero)==1 and column[nonzero[0]]==1):
                rates=[]
                for history in calculation.symbolic_pathways:
                    a,b=history.state_pair_history[int(nonzero[0])+1]
                    rates.append(calculation.dynamics.decay_rate(a,b))
                if rates and min(rates)>0:lo,hi=0.,np.log(1/calculation.numerics['estimation_tolerance'])/min(rates)
            if hi<=lo:hi=lo+1.
            coords.append(Coordinate(axis.label,'transformed',bounds=(lo,hi),values=tuple(axis.values),
                frequency_range=(min(axis.values),max(axis.values)),transform_sign=axis.sign or 1))
        else:coords.append(c)
    return names,TemporalProblem(tuple(coords),preflight.event_map,
                                 empty_domain=not calculation.symbolic_pathways)


def _event_insertion_geometry(calculation,names,outer,history):
    """Expand actual driven times without pinning them to pulse centers."""
    from ..temporal.model import Coordinate,TemporalProblem,AffineTemporalMap
    from ..temporal.affine import gaussian_source_radius,equal_affine_parameters
    n=len(outer.coordinates);actions=history.actions
    field_slots=[j for j,a in enumerate(actions) if a.field_factors]
    total=n+len(field_slots)+1;indices={event:n+j for j,event in enumerate(field_slots)}
    coords=list(outer.coordinates);slopes=[];offsets=[]
    tail,_=gaussian_source_radius(calculation.numerics['estimation_tolerance'],len(field_slots))
    centers={name:AffineTemporalMap((outer.event_map.offsets[i],),
        (tuple(np.r_[outer.event_map.slopes[i],np.zeros(len(field_slots)),1.]),))
        for i,name in enumerate(names)}
    for j,a in enumerate(actions):
        center=centers[a.field_role];row=np.array(center.slopes[0]);offset=center.offsets[0]
        if a.field_factors:
            row[indices[j]]=1.
            fields=[calculation.experiment.fields[calculation.experiment.bindings.get(name,name)] for name,_ in a.field_factors]
            # With several independently centered factors localization follows
            # from their full affine product in the neutral planner.
            simple=(len(fields)==1 and fields[0].profile=='gaussian')
            bounds=(-tail*fields[0].width,tail*fields[0].width) if simple and not calculation.numerics.get('quadrature') else (-np.inf,np.inf)
            coords.append(Coordinate(a.occurrence_id+'.local_time','integrated',bounds=bounds))
        slopes.append(tuple(row));offsets.append(offset)
    terminal=calculation.event_groups[0][-1][0]
    coords.append(Coordinate('common_origin','global_origin'))
    slopes.append(centers[terminal].slopes[0]);offsets.append(centers[terminal].offsets[0])
    for j,a in enumerate(actions):
        if not any(calculation.experiment.fields[calculation.experiment.bindings.get(name,name)].profile=='impulsive' for name,_ in a.field_factors):continue
        for k in range(len(slopes)):
            if (k==len(actions) or not actions[k].field_factors) and equal_affine_parameters(
                offsets[j],slopes[j][:n],offsets[k],slopes[k][:n],outer.coordinates):
                from ..errors import SpectroscopyError
                raise SpectroscopyError('coincident impulsive interactions/observations require a defined contact prescription',classification='mathematical_prescription_required',stage='physical_time_binding')
    return TemporalProblem(tuple(coords),AffineTemporalMap(tuple(offsets),tuple(slopes)),empty_domain=outer.empty_domain),centers


def _vertex_factors(history):
    if hasattr(history,'amplitude_plan'):
        if len(history.sign_assignments)!=1:
            raise ValueError('bind one resolved optical component assignment at a time')
        signs=iter(history.sign_assignments[0])
        return tuple(tuple((f.name,'positive' if next(signs)>0 else 'negative') for f in use.fields)
                     for use in history.amplitude_plan.properties)
    if hasattr(history,'actions'):
        return tuple(a.field_factors for a in history.actions)
    return tuple(tuple((f.name,'positive' if f.sign>0 else 'negative') for f in step.use.fields) for step in history.steps)


def bind_temporal_integral(experiment,history,problem,centers,*,estimation_tolerance):
    """Bind every optical slot at its vertex's single actual affine time.

    Both implicit-readout responses and explicit observation histories use this
    physical-to-mathematical boundary. No quadrature or strategy is selected.
    """
    from ..temporal.model import AffineTemporalMap,GaussianFactor,DeltaFactor,ExponentialFactor,TemporalIntegral
    from ..temporal.affine import gaussian_source_radius
    factors=[];tails=[];delta_centers=[];field_coefficient=1.+0j
    vertices=_vertex_factors(history)
    _,probability=gaussian_source_radius(estimation_tolerance,sum(map(len,vertices)))
    for j,items in enumerate(vertices):
        delta_count=0;delta_center=None
        for role,component in items:
            name=experiment.bindings.get(role,role);f=experiment.fields[name]
            center=centers[name];a=np.asarray(problem.event_map.slopes)[j]-center.slopes[0]
            argument=AffineTemporalMap((problem.event_map.offsets[j]-center.offsets[0],),(tuple(a),))
            sign=1 if str(getattr(component,'value',component))=='positive' else -1
            amplitude=f.amplitude if sign>0 else np.conjugate(f.amplitude)
            coefficient=complex(amplitude)*np.exp(1j*sign*f.phase)
            if f.profile=='gaussian':
                factors.append(GaussianFactor(argument,f.width,sign*f.carrier_frequency,coefficient))
                tails.append((str(j),probability))
            elif f.profile=='impulsive':
                delta_count+=1;delta_center=center;factors.append(DeltaFactor(argument,coefficient))
            elif f.profile=='monochromatic':
                # FieldSpec's phase reference is its declared center, not an
                # experimental moving envelope center. CW has no envelope.
                argument=AffineTemporalMap((problem.event_map.offsets[j]-float(f.center or 0.),),
                    (problem.event_map.slopes[j],))
                factors.append(ExponentialFactor(argument,1j*sign*f.carrier_frequency))
                field_coefficient*=coefficient
            else:raise ValueError('unsupported scalar optical profile')
        if delta_count>1:
            from ..errors import SpectroscopyError
            raise SpectroscopyError('multiple delta factors at one interaction vertex require a defined distribution-product coupling; distinct-vertex kick factors do not define delta squared',classification='mathematical_prescription_required',stage='physical_time_binding')
        delta_centers.append(delta_center)
    from ..temporal.affine import instantaneous_word_coefficient
    coefficient=instantaneous_word_coefficient(tuple(delta_centers),problem.coordinates)
    return TemporalIntegral(problem,tuple(factors),coefficient=complex(coefficient)*field_coefficient,tail_estimates=tuple(tails))



def _contact_parameter_cases(integral,centers,coordinates):
    """Resolve the existing kick convention on retained parameter strata.

    This only binds scalar coefficients. Molecular compilation and the neutral
    quadrature preparation remain in their existing callers.
    """
    from dataclasses import replace
    from itertools import product
    from ..temporal.affine import instantaneous_word_coefficient
    parameters=tuple(c for c in integral.problem.coordinates if c.role=='retained')
    if not parameters or sum(c is not None for c in centers)<2:return None
    baseline=instantaneous_word_coefficient(centers,coordinates)
    assignments=[]
    for indices in product(*(range(len(c.values)) for c in parameters)):
        values={c.label:c.values[j] for c,j in zip(parameters,indices,strict=True)}
        fixed=tuple(replace(c,role='fixed',values=(values[c.label],)) if c.label in values else c for c in coordinates)
        coefficient=instantaneous_word_coefficient(centers,fixed)
        assignments.append((indices,values,coefficient))
    if all(coefficient==baseline for _,_,coefficient in assignments):return None
    axes=integral.output_axes or tuple((c.label,c.values) for c in integral.problem.coordinates if c.role in {'retained','transformed'})
    cases=[]
    for indices,values,coefficient in assignments:
        problem=replace(integral.problem,coordinates=tuple(replace(c,role='fixed',values=(values[c.label],))
            if c.label in values else c for c in integral.problem.coordinates))
        child=replace(integral,problem=problem,coefficient=integral.coefficient*coefficient/baseline,
            output_axes=tuple(a for a in axes if a[0] not in values))
        cases.append((indices,child))
    return parameters,axes,cases

def bind_event_request(calculation,names,outer,history):
    """Bind the physical mathematical request before numerical rule selection."""
    # Retain the existing single-terminal source-delay Fourier convention when
    # a coordinate-specific rule requires the general event chart. Choosing a
    # numerical rule must not change the meaning of the requested frequencies.
    if calculation.provenance.get('single_terminal_frequency_convention'):
        from .event_time_binding import _delay_fourier_sign
        from .requests import FrequencyCoordinate,DifferenceCoordinate,FieldTime
        coordinates=list(outer.coordinates)
        for j,axis in enumerate(calculation.axes):
            if (isinstance(axis.coordinate,FrequencyCoordinate) and
                    isinstance(axis.coordinate.source,DifferenceCoordinate) and
                    isinstance(axis.coordinate.source.left,FieldTime) and
                    isinstance(axis.coordinate.source.right,FieldTime)):
                coordinates[j]=replace(coordinates[j],transform_sign=_delay_fourier_sign(axis,calculation.experiment,history))
        outer=replace(outer,coordinates=tuple(coordinates))
    problem,centers=_event_insertion_geometry(calculation,names,outer,history)
    from .event_time_binding import bind_chronological_integral,bind_coordinate_lineshapes
    integral=bind_chronological_integral(calculation.experiment,history,terminal_events=1,problem=problem,
        field_centers=centers,estimation_tolerance=calculation.numerics['estimation_tolerance'])
    integral=bind_coordinate_lineshapes(integral,calculation.axes)
    return integral,centers


def bind_event_integral(calculation,names,outer,history,path):
    """Supply physical difficulty to the neutral affine integration planner."""
    from ..temporal import prepare
    integral,centers=bind_event_request(calculation,names,outer,history)
    problem=integral.problem
    provider=MolecularPhase(path)
    from ..quadrature_input import for_path,bind_requests
    policy=for_path(calculation,history)
    requests=None if policy is None else bind_requests(problem,policy)
    strict=policy is not None and calculation.numerics['integration']=='fixed'
    from ..temporal.model import CoordinateRule
    order=calculation.numerics.get('source_order')
    rules=None if order is None else {j:CoordinateRule(order=order) for j,c in enumerate(problem.coordinates)
                                      if c.role in {'integrated','transformed'}}
    delta_centers=tuple(next((centers[calculation.experiment.bindings.get(name,name)] for name,_ in vertex
        if calculation.experiment.fields[calculation.experiment.bindings.get(name,name)].profile=='impulsive'),None)
        for vertex in _vertex_factors(history))
    contacts=_contact_parameter_cases(integral,delta_centers,problem.coordinates)
    if contacts is not None:
        from ..temporal.integral import retained_plan
        parameters,axes,cases=contacts
        return retained_plan(tuple((indices,prepare(child,provider,tolerance=calculation.numerics['estimation_tolerance'],fixed_rules=rules,quadrature=requests,strict_quadrature=strict))
            for indices,child in cases),parameters,axes)
    grid=((calculation.numerics['time_max'],calculation.numerics['time_points'])
          if calculation.numerics.get('time_points') else None)
    return prepare(integral,provider,tolerance=calculation.numerics['estimation_tolerance'],fixed_rules=rules,explicit_grid=grid,quadrature=requests,strict_quadrature=strict)


def resolve_event_frequencies(problem, paths, *, tolerance):
    """Share one field-free grid across all contributing histories."""
    from ..temporal.model import CoordinateDifficulty
    from ..temporal.resolution import resolve_temporal_plan
    from .temporal_estimator import estimate_rectangular_plan
    estimated = estimate_rectangular_plan(problem, None, paths, tolerance=tolerance)
    if estimated is not None:
        return estimated[0]
    providers = tuple(map(MolecularPhase, paths))
    bands, decay = {}, {}
    for j, c in enumerate(problem.coordinates):
        if not providers or c.role not in {'transformed', 'integrated'}:
            continue
        direction = problem.event_map.duration_slopes[:, j]
        descriptions = [provider.describe_direction(direction) for provider in providers]
        lower = min(d.carrier + d.residual_interval[0] for d in descriptions)
        upper = max(d.carrier + d.residual_interval[1] for d in descriptions)
        bands[j] = CoordinateDifficulty((lower, upper), 0., constant_weight=True,
                                         representation='combined displaced oscillator phase ranges')
        decay[j] = max(0., min(float(p.interval_decay @ direction) for p in providers))
    return resolve_temporal_plan(problem, bands, tolerance=tolerance, dephasing=decay, materialize=False)


def affine_field_centers(experiment, axes):
    """Compatibility view of the common physical pulse-center binding.

    Scalar contractions consume fixed offsets and independent source columns;
    retained parameters are frozen by their existing response preparation.
    """
    from .requests import FrequencyCoordinate, ObservationTime
    from .event_time_binding import bind_physical_pulse_centers
    detected=tuple(a for a in axes if isinstance(a.coordinate,FrequencyCoordinate)
                   and isinstance(a.coordinate.source,ObservationTime))
    if not detected:raise ValueError('a polarization-frequency request needs its observation transform')
    if len(detected)!=len({repr(a.coordinate) for a in detected}):
        raise ValueError('the same observation transform is declared more than once')
    sources=tuple(a for a in axes if a not in detected and
                  (isinstance(a.coordinate,FrequencyCoordinate) or a.disposition=='integrate'))
    if any(a not in sources and a not in detected and a.disposition!='fixed' for a in axes):
        raise ValueError('retained pulse-center coordinates must be realized before optical binding')
    coordinates,maps=bind_physical_pulse_centers(experiment,axes,
        fourier_domains={a.label:(0.,np.inf) for a in sources if isinstance(a.coordinate,FrequencyCoordinate)})
    indices={c.label:j for j,c in enumerate(coordinates)}
    centers={}
    for name,value in maps.items():
        row=value.slopes[0]
        offset=value.offsets[0]+sum(row[j]*c.values[0] for j,c in enumerate(coordinates) if c.role=='fixed')
        centers[name]=np.array([offset]+[row[indices[a.label]] for a in sources])
    return sources,detected,centers


def resolve_affine_impulse_rule(paths, optical, *, tolerance, source_order=None):
    """Resolve the experimental phase rule on the affine impulse domain."""
    from ..temporal.affine import prepare_affine_rule
    if source_order is not None:
        return prepare_affine_rule(optical, (), (), tolerance=tolerance,
                                   materialize=False, fixed_order=source_order)
    n = len(optical.molecular_bounds)
    directions = np.eye(n)
    descriptions = [[provider.describe_direction(d) for d in directions]
                    for provider in map(MolecularPhase, paths)]
    return prepare_affine_rule(optical,descriptions,
        tuple(p.experiment.interval_dephasing for p in paths),
        tolerance=tolerance,materialize=False)


def lower_field_coordinates(pathway, experiment, axes, dynamics, model, *, tolerance, reference_field=None, observation_window=None):
    """Bind one physical field channel; scalar reductions belong to temporal.

    The canonical operator sequence supplies vertices. Every vertex factor is
    bound by bind_temporal_integral, the same boundary used by observations.
    """
    from dataclasses import replace
    from .requests import AxisRequest,FrequencyCoordinate,MolecularInterval
    from ..temporal.model import Coordinate,TemporalProblem,AffineTemporalMap
    from ..temporal.inference import chronological_event_map
    from ..temporal.optical import contract_affine_factors
    sources,detected,centers=affine_field_centers(experiment,axes)
    n=len(pathway.steps);k=len(sources);size=n+1+k
    reference=experiment.bindings.get(reference_field,reference_field) if reference_field else next(reversed(experiment.fields))
    from .event_time_binding import _delay_fourier_sign
    signs=[_delay_fourier_sign(axis,experiment,pathway) for axis in sources]
    # One causal molecular duration per operator interval, one optical origin,
    # and independent experimental integration coordinates. Fixed center
    # offsets enter the factors, never artificial molecular delays.
    coordinates=[Coordinate(f'interval_{j}','integrated',bounds=(0.,np.inf)) for j in range(n)]
    detector=detected[0]
    coordinates[-1]=Coordinate(f'interval_{n-1}','transformed',bounds=(0.,np.inf),
        values=tuple(detector.values),frequency_range=(min(detector.values),max(detector.values)),
        transform_sign=detector.sign or 1,output_label=detector.label)
    coordinates.append(Coordinate('optical_origin','integrated',bounds=(-np.inf,np.inf)))
    for axis,sign in zip(sources,signs):
        freq=isinstance(axis.coordinate,FrequencyCoordinate)
        coordinates.append(Coordinate(axis.label,'transformed' if freq else 'integrated',
            bounds=(0.,np.inf) if freq else tuple(axis.values),values=tuple(axis.values) if freq else (),
            frequency_range=(min(axis.values),max(axis.values)) if freq else (),
            transform_sign=sign,output_label=axis.label))
    from .event_time_binding import bind_chronological_integral
    external_centers={name:AffineTemporalMap((float(c[0]),),(tuple(c[1:]),)) for name,c in centers.items()}
    raw=bind_chronological_integral(experiment,pathway,terminal_events=1,
        external_coordinates=coordinates[n+1:],interval_coordinates=coordinates[:n],
        field_centers=external_centers,estimation_tolerance=tolerance)
    # Fourier rows follow the transformed-coordinate order: detection first,
    # then the declared transformed experimental differences.
    phase=np.zeros(size);phase[:n+1]=1.;phase[n+1:]=-centers[reference][1:]
    transforms=[tuple(phase)];offsets=[-float(centers[reference][0])]
    for j,axis in enumerate(sources):
        if isinstance(axis.coordinate,FrequencyCoordinate):
            row=np.zeros(size);row[n+1+j]=1.;transforms.append(tuple(row));offsets.append(0.)
    raw=replace(raw,problem=replace(raw.problem,transform_slopes=tuple(transforms)))
    raw=replace(raw,output_axes=tuple((a.label,tuple(a.values)) for a in (*sources,*detected)
        if isinstance(a.coordinate,FrequencyCoordinate)),fourier_offsets=tuple(offsets))
    unwindowed=raw
    from .event_time_binding import bind_coordinate_lineshapes
    raw=bind_coordinate_lineshapes(raw,axes)
    fields=[experiment.fields[experiment.bindings.get(f.name,f.name)] for step in pathway.steps for f in step.use.fields]
    supports=tuple(field_support(replace(f,center=0.).as_physical_field(str(j))) for j,f in enumerate(fields))
    rates = tuple(dynamics.decay_rate(*step.after) for step in pathway.steps)
    if observation_window is None:
        window=automatic_observation_window(pathway,experiment,dynamics,model,tolerance=tolerance,
            supports=((0.,0.),)*n)
    else:
        window=tuple(map(float,observation_window))
        if len(window)!=2 or not np.all(np.isfinite(window)) or not 0<=window[0]<window[1]:
            raise ValueError('explicit observation interval must have finite increasing causal endpoints')
    if any(a.lineshape for a in axes) and all(f.profile=='impulsive' for f in fields):
        causal=contract_affine_factors(unwindowed,supports,rates,window[1],tolerance=tolerance)
        if causal is not None and not causal[0]:return None
    reduced=contract_affine_factors(raw,supports,rates,window[1],tolerance=tolerance)
    if reduced is None:
        from ..temporal.reduction import localize_affine_factors
        raw,operations=localize_affine_factors(raw,rates,tolerance)
        # Localization leaves exact delta pins as distributions until their
        # Jacobian is eliminated. For the request descriptor only, recover
        # constant pins from the same linear equalities; keep raw unchanged.
        from ..temporal.model import DeltaFactor
        delta=[f for f in raw.factors if isinstance(f,DeltaFactor)]
        A=np.asarray([f.argument.slopes[0] for f in delta])
        offsets=np.asarray([f.argument.offsets[0] for f in delta])
        bounds=[]
        for j,c in enumerate(raw.problem.coordinates[:n]):
            span=c.bounds
            if delta and not np.isfinite(span).all():
                target=np.eye(len(raw.problem.coordinates))[j]
                coefficients=np.linalg.lstsq(A.T,target,rcond=None)[0]
                if np.allclose(A.T@coefficients,target,rtol=0,atol=1e-12):
                    point=float(-coefficients@offsets);span=(point,point)
            bounds.append(span)
        bounds=tuple(bounds)
        reduced=(bounds,raw,operations)
    bounds,optical,operations=reduced
    if not bounds:return None
    raw=replace(raw,reductions=operations)
    from ..temporal.model import TemporalIntegral
    if isinstance(optical,TemporalIntegral):raw=replace(optical,reductions=operations);optical=None
    elif optical is None:raw=replace(raw,factors=(),coefficient=raw.coefficient*np.prod([f.coefficient for f in raw.factors]))
    if raw.coefficient==0:
        # Exact affine/delta emptiness has no numerical molecular domain.
        # Do not forward its untouched half-lines as finite request axes.
        return None
    internal=[]
    # A scalar kernel carries all external transforms. The validated analytic
    # two-variable primitive retains its established molecular transform slots.
    molecular_transform_slots=(not raw.factors and optical is None or
            optical is not None and not getattr(optical,'output_axes',()))
    source=next((a for a in sources if isinstance(a.coordinate,FrequencyCoordinate)),None)
    free=next((j for j,(lo,hi) in enumerate(bounds[:-1]) if hi>lo),None)
    for j,(lo,hi) in enumerate(bounds):
        if lo==hi:
            internal.append(AxisRequest(MolecularInterval(j+1),'fixed',lo,'au',f'interval_{j}'))
        elif molecular_transform_slots and (j==n-1 or j==free and source is not None):
            axis=detector if j==n-1 else source
            sign=(detector.sign or 1) if j==n-1 else signs[sources.index(source)]
            internal.append(replace(axis,coordinate=FrequencyCoordinate(MolecularInterval(j+1)),
                sign=sign,source_label=f'interval_{j}'))
        else:internal.append(AxisRequest(MolecularInterval(j+1),'integrate',(lo,hi),'au',f'interval_{j}'))
    return tuple(internal),tuple(None if lo==hi else (lo,hi) for lo,hi in bounds),optical,raw


def bind_projected_integral(pathway, experiment, compiled, context, numerics, *, axes=(), quantum_event_phases=(), difficulty_provider=None):
    """Bind Hilbert boundary/interval semantics to the shared scalar integral.

    Explicit duration rules retain their declared measure. Finite driven chains
    use actual event coordinates; unresolved stationary intervals use durations
    and, when needed, one physical pulse-origin coordinate.
    """
    from dataclasses import replace
    from .. import temporal
    from ..quadrature_input import bind_requests
    numerical_options=numerics.values.get('temporal',{})
    requested=numerical_options.get('quadrature')
    def prepare_requested(integral,*args,**kwargs):
        if requested is not None:
            kwargs['quadrature']=bind_requests(integral.problem,requested)
            kwargs['strict_quadrature']=numerical_options.get('quadrature_fixed',False)
        return temporal.prepare(integral,*args,**kwargs)
    from ..temporal.model import (Coordinate, CoordinateRule, AffineTemporalMap,
        ExponentialFactor)
    estimation_tolerance=float(numerics.values.get('temporal',{}).get('tail_tolerance',numerics.values.get('relative_tolerance',1e-8)))
    if context.get('physical_event_binding'):
        from .event_time_binding import bind_physical_time_controls, bind_chronological_integral
        from ..temporal.reduction import localize_affine_factors
        numerical=numerics.values
        from .requests import DifferenceCoordinate,FieldTime,FrequencyCoordinate,ObservationTime
        from .event_time_binding import _delay_fourier_sign
        axes=tuple(replace(axis,sign=_delay_fourier_sign(axis,experiment,compiled))
            if isinstance(axis.coordinate,FrequencyCoordinate) and isinstance(axis.coordinate.source,DifferenceCoordinate)
            and isinstance(axis.coordinate.source.right,FieldTime) else axis for axis in axes)
        domains=dict(numerical.get('temporal',{}).get('delay_domains',{}))
        window=tuple(numerical.get('temporal',{}).get('observation_window',()))
        for axis in axes:
            if isinstance(axis.coordinate,FrequencyCoordinate) and isinstance(axis.coordinate.source,ObservationTime):
                if not window:raise ValueError('observation Fourier transform requires its declared source-time domain')
                domains[axis.label]=window
        observed={step.use.observation.name:j for j,step in enumerate(pathway.steps)
                  if step.use.observation is not None}
        if (any(isinstance(a.coordinate,ObservationTime) or isinstance(a.coordinate,FrequencyCoordinate)
                and isinstance(a.coordinate.source,ObservationTime) for a in axes)
                and len(pathway.steps)-1 not in observed.values()):
            # Expert ObservationTime already denotes the existing terminal
            # operator, even when it has no ordinary named observation label.
            # This is a graph alias, never an extra insertion or driving field.
            observed['__terminal_operator']=len(pathway.steps)-1
        external,centers,pins=bind_physical_time_controls(experiment,axes,fourier_domains=domains,
            observation_events=observed)
        intervals=[Coordinate(f'interval_{j}','integrated',bounds=(0.,np.inf))
                   for j in range(len(pathway.steps)-1)]
        fixed={};grid=numerical.get('projected_transform',{})
        for operation in context['interval_operations']:
            j=operation.interval;kind=operation.operation
            if kind in {'fixed','sample','keep'}:
                intervals[j]=Coordinate(operation.coordinate,'fixed' if kind=='fixed' else 'retained',values=operation.values)
            else:
                if kind=='fourier' and not grid:
                    intervals[j]=Coordinate(operation.coordinate,'transformed',bounds=(0.,np.inf),
                        values=operation.values,frequency_range=(min(operation.values),max(operation.values)),
                        transform_sign=operation.sign,output_label=operation.frequency_coordinate)
                    continue
                from ..temporal.inference import resolve_interval_contexts
                interval_grid=({'times':operation.values,'t0':operation.values[0],
                    'tmax':operation.values[-1],'npoints':len(operation.values)}
                    if kind=='integrate' and len(operation.values)>=2 else grid)
                frozen=resolve_interval_contexts((dict(interval_id=f'interval_{j}',coordinate=operation.coordinate,
                    operation=kind,quadrature=interval_grid,values=(),interval=('opaque','opaque'),
                    sign=operation.sign,gamma=0.,frequency_coordinate=operation.frequency_coordinate,
                    effective_transform_frequencies=operation.values if kind=='fourier' else ()),),materialize=False)
                rule=frozen.rules[0]
                intervals[j]=Coordinate(operation.coordinate,'transformed' if kind=='fourier' else 'integrated',
                    bounds=(rule.nodes[0],rule.nodes[-1]),values=operation.values if kind=='fourier' else (),
                    frequency_range=(min(operation.values),max(operation.values)) if kind=='fourier' else (),
                    transform_sign=operation.sign,output_label=operation.frequency_coordinate)
                fixed[j]=rule
        raw=bind_chronological_integral(experiment,compiled,field_centers=centers,
            external_coordinates=external,interval_coordinates=intervals,observation_times=pins,
            quantum_event_phases=quantum_event_phases,
            scalar_interval_rates=context.get('scalar_interval_rates',()),estimation_tolerance=estimation_tolerance)
        from .event_time_binding import bind_coordinate_lineshapes
        raw=bind_coordinate_lineshapes(raw,axes)
        if context.get('stationary_coefficient') and not pins:
            raw=replace(raw,stationary_reference=len(pathway.steps)-1)
            # Exact harmonic reduction precedes localization of a redundant
            # full-line reference, just as for the stationary spectral route.
            raw,_,_=temporal.reduce_integral(raw,optimize=requested is None)
        if requested is None and not numerical.get('temporal',{}).get('full_gaussian_domain',False):
            # Existing expert support rules explicitly integrate the profile's
            # finite support. Preserve that declared measure during migration.
            constraints=list(raw.constraints)
            fields=[experiment.fields[experiment.bindings.get(f.name,f.name)]
                    for step in pathway.steps for f in step.use.fields]
            for index,field in enumerate(fields):
                from ..temporal.model import GaussianFactor
                factor=raw.factors[index]
                if isinstance(factor,GaussianFactor):
                    lo,hi=field_support(replace(field,center=0.).as_physical_field('support'))
                    constraints.append((factor.argument,lo,hi))
            raw=replace(raw,constraints=tuple(constraints),tail_estimates=())
        outputs=tuple((c.output_label or c.label,c.values) for c in raw.problem.coordinates
                      if c.role in {'retained','transformed'})
        raw=replace(raw,output_axes=outputs)
        # Gaussian localization bounds source times uniformly over retained
        # experimental coordinates; causal inequalities bound bare insertions
        # between driven vertices. No molecular damping is invented.
        # These scalar rates are already factors in raw, not additional
        # opaque molecular damping. Localization combines them once.
        if requested is None:
            raw,operations=localize_affine_factors(raw,(0.,)*len(intervals),estimation_tolerance,
                preserve_analytic_origin=bool(quantum_event_phases) and not pins)
        else:operations=()
        raw=replace(raw,reductions=raw.reductions+operations)
        orders=tuple(numerical.get('temporal',{}).get('orders',()))
        exact_impulses=(all(step.use.fields for step in pathway.steps) and all(f.profile=='impulsive' for f in experiment.fields.values()))
        order=max(orders,default=1 if exact_impulses else 0)
        if order:
            fixed.update({j:CoordinateRule(order) for j,c in enumerate(raw.problem.coordinates)
                          if c.role in {'integrated','transformed'} and j not in fixed})
        fixed=fixed or None
        # A retained scan can cross an exact simultaneous-kick stratum. The
        # established ordered-word coefficient then changes at that parameter
        # value. Freeze conditional *scalar* cases using the existing plan;
        # the quantum program and Gaussian evaluator are never rebuilt.
        delta_centers=tuple(next((centers[experiment.bindings.get(name,name)] for name,_ in vertex
            if experiment.fields[experiment.bindings.get(name,name)].profile=='impulsive'),None)
            for vertex in _vertex_factors(compiled))
        contacts=_contact_parameter_cases(raw,delta_centers,external)
        if contacts is not None:
            from ..temporal.integral import retained_plan
            parameters,output_axes,cases=contacts
            return retained_plan(tuple((indices,prepare_requested(child,difficulty_provider,fixed_rules=fixed,tolerance=estimation_tolerance,
                optimize=bool(quantum_event_phases))) for indices,child in cases),parameters,output_axes)
        return prepare_requested(raw,difficulty_provider,fixed_rules=fixed,tolerance=estimation_tolerance,optimize=bool(quantum_event_phases))
    resolved=context.get('resolved_temporal_plan')
    if resolved is None:
        # Pure mathematical interval request; the temporal planner selects all
        # source nodes after scalar phases and damping have been bound.
        from ..temporal.inference import chronological_event_map
        from ..temporal.model import TemporalProblem
        coordinates=[]
        for item in context['contexts']:
            role={'fourier':'transformed','integrate':'integrated','fixed':'fixed','sample':'retained','keep':'retained'}[item['operation']]
            frequencies=tuple(item['physical_frequencies'])
            coordinates.append(Coordinate(item['coordinate'],role,
                bounds=(0.,np.inf) if role in {'integrated','transformed'} else (),
                values=frequencies if role=='transformed' else tuple(item['values']),
                frequency_range=(min(frequencies),max(frequencies)) if role=='transformed' else (),
                transform_sign=item['sign'],output_label=item['frequency_coordinate']))
        coordinates.append(Coordinate('global_origin','global_origin'))
        source_problem=TemporalProblem(tuple(coordinates),chronological_event_map(len(coordinates)-1),stationary=True)
    else:source_problem=resolved.problem
    from .requests import FieldFrequency
    spectral_axes=tuple(a for a in axes if isinstance(a.coordinate,FieldFrequency))
    used={experiment.bindings.get(f.name,f.name) for step in pathway.steps for f in step.use.fields}
    if (used and len(spectral_axes)==len(axes)
            and all(item['operation']=='fourier' for item in context['contexts'])
            and all(experiment.fields[name].profile=='monochromatic' for name in used)):
        # A photon frequency is a field parameter, not an additional Fourier
        # measure on the same propagation duration. Bind the *actual* carrier
        # and pure-boundary picture phases, then ask temporal for the section
        # at the final event. The existing retained-parameter traversal shares
        # molecular nodes across frequency bins and all projection heads.
        from ..temporal.integral import retained_plan
        from ..temporal.reduction import reduce_integral
        from .event_time_binding import bind_chronological_integral
        from itertools import product
        parameters=[]
        for axis in spectral_axes:
            source=experiment.bindings.get(axis.coordinate.field,axis.coordinate.field)
            interval=next(j for j,step in enumerate(pathway.steps[:-1]) if any(
                experiment.bindings.get(f.name,f.name)==source for f in step.use.fields))
            item=context['contexts'][interval]
            parameters.append((source,axis.label or item['frequency_coordinate'],tuple(item['physical_frequencies'])))
        if not spectral_axes:
            # Fixed carriers are physical parameters, not independently
            # transformed internal intervals or duplicated carrier phases.
            parameters=[(name,name+'_frequency',(field.carrier_frequency,))
                        for name,field in experiment.fields.items() if field.profile=='monochromatic']
        coordinates=tuple(replace(c,role='integrated',values=(),frequency_range=(),output_label=None)
                          if c.role=='transformed' else c for c in source_problem.coordinates)
        problem=replace(source_problem,coordinates=coordinates,transform_slopes=())
        centers={name:AffineTemporalMap((float(field.center or 0.),),((0.,)*len(coordinates),))
                 for name,field in experiment.fields.items()}
        fixed={j:r for j,r in enumerate(resolved.rules) if r.order is not None} if resolved is not None else None
        order=numerics.values.get('temporal',{}).get('source_order')
        if order is not None:
            fixed={j:CoordinateRule(order) for j,c in enumerate(problem.coordinates) if c.role in {'integrated','transformed'}}
        cases=[]
        for indices in product(*(range(len(values)) for _,_,values in parameters)):
            fields=dict(experiment.fields)
            for i,(source,_,values) in zip(indices,parameters):
                fields[source]=replace(fields[source],carrier_frequency=values[i])
            bound=replace(experiment,fields=fields)
            harmonics=[];leaf=None
            for output, phases in enumerate(context['boundary_phase_coefficients']):
                raw=bind_chronological_integral(bound,compiled,problem=problem,field_centers=centers,
                    quantum_event_phases=phases,scalar_interval_rates=context['scalar_interval_rates'],
                    estimation_tolerance=estimation_tolerance)
                raw=replace(raw,stationary_reference=len(pathway.steps)-1)
                reduced,_,_=reduce_integral(raw,optimize=requested is None)
                index=(output,) if len(context['boundary_phase_coefficients'])>1 else ()
                harmonics.extend(replace(h,output_index=index) for h in reduced.harmonics)
                # At t_final=0 all final-state phases are exactly unity. Thus
                # the same scalar rule applies to every projection head.
                if leaf is None:leaf=prepare_requested(raw,difficulty_provider,fixed_rules=fixed,tolerance=estimation_tolerance)
            leaf=replace(leaf,integral=replace(leaf.integral,harmonics=tuple(harmonics)))
            cases.append((indices,leaf))
        return retained_plan(tuple(cases),tuple(Coordinate(label,'retained',values=values) for _,label,values in parameters),
                             tuple((label,values) for _,label,values in parameters))
    problem=replace(source_problem,coordinates=tuple(
        replace(c,values=tuple(context['contexts'][j]['physical_frequencies']))
        if c.role=='transformed' else c
        for j,c in enumerate(source_problem.coordinates)))
    if resolved is not None:resolved=replace(resolved,problem=problem)
    axes=tuple((c.output_label or c.label,
                tuple(item['physical_frequencies']) if c.role=='transformed' else c.values)
               for c,item in zip(problem.coordinates,context['contexts'])
               if c.role in {'retained','transformed'})
    order=context.get('output_coordinate_order',())
    axes=tuple(sorted(axes,key=lambda a:order.index(a[0]) if a[0] in order else len(order)))
    factors=[]
    for j,item in enumerate(context['contexts']):
        # K contains the active surface energy including zero point. Supply
        # its stationary reference as an explicit scalar phase, exactly once.
        rate=item['gamma']-1j*item['reference_energy_au'] if item['operation']=='fourier' else item['gamma']
        if rate:
            row=tuple(float(j==k) for k in range(len(problem.coordinates)))
            factors.append(ExponentialFactor(AffineTemporalMap((0.,),(row,)),rate,experimental_phase=False))
    source_rules=resolved.rules if resolved is not None else tuple(CoordinateRule() for _ in problem.coordinates)
    # Frequency-only requests have no pulse envelope. A driven request
    # supplies a support rule for integrating the common pulse origin.
    driven = numerics.values.get('temporal', {}).get('kind') == 'support_gauss_legendre'
    pulses = [(j, experiment.fields[experiment.bindings.get(f.name, f.name)])
              for j, step in enumerate(pathway.steps) for f in step.use.fields]
    finite = [(j, field) for j, field in pulses
              if driven and field.profile in {'gaussian', 'impulsive'}]
    if finite:
        # One source-origin integral, with fields attached to their actual
        # insertion times. Never multiply a separately integrated source.
        j,field=finite[0];origin=len(problem.coordinates)-1
        lo,hi=field_support(field.as_physical_field('source'))
        lower=upper=0.
        for c in problem.coordinates[:j]:
            a,b=c.bounds if c.bounds else (min(c.values),max(c.values))
            lower+=a;upper+=b
        coordinate=(Coordinate('source_origin','integrated',bounds=(lo-upper,hi-lower))
                    if lo-upper!=hi-lower else Coordinate('source_origin','fixed',values=(lo-upper,)))
        if field.profile=='impulsive':
            coordinate=Coordinate('source_origin','integrated',bounds=(-np.inf,np.inf))
        coordinates=problem.coordinates[:-1]+(coordinate,)
        slopes=list(problem.transform_slopes)
        source_transform=next((item for item in context['contexts'] if item['operation']=='fourier'),None)
        if stationary_projected_source(pathway) and source_transform is not None:
            # One physical spectral source is conjugate to the first declared
            # transform, preserving the established Raman/source convention.
            row=list(slopes[0]);row[origin]=1.;slopes[0]=tuple(row)
            # The reference phase is already on its propagation interval.
            # No compensating origin phase or shifted photon grid is needed.
        problem=replace(problem,coordinates=coordinates,transform_slopes=tuple(slopes))
        orders=iter(numerics.values.get('temporal',{}).get('orders',()))
        if coordinate.role=='integrated' and field.profile!='impulsive':
            try:order=int(next(orders))
            except StopIteration:
                raise ValueError('finite source-origin integration needs its declared temporal order') from None
            rules=source_rules[:-1]+(CoordinateRule(order),)
        else:rules=source_rules
        source_rules=rules
    from .event_time_binding import bind_chronological_integral
    dimension = len(problem.coordinates)
    centers = {name: AffineTemporalMap((float(field.center or 0.),), ((0.,)*dimension,))
               for name, field in experiment.fields.items()}
    signs = iter(compiled.sign_assignments[0]) if finite else None
    steps = []
    for step in pathway.steps:
        fields = []
        for occurrence in step.use.fields:
            if signs is not None:
                occurrence = replace(occurrence, sign=next(signs))
            field = experiment.fields[experiment.bindings.get(occurrence.name, occurrence.name)]
            if field.profile == 'monochromatic' or (finite and field.profile in {'gaussian', 'impulsive'}):
                fields.append(occurrence)
        steps.append(replace(step, use=replace(step.use, fields=tuple(fields))))
    integral = bind_chronological_integral(
        experiment, replace(pathway, steps=tuple(steps)), problem=problem,
        field_centers=centers, estimation_tolerance=estimation_tolerance)
    integral = replace(integral, factors=integral.factors+tuple(factors), output_axes=axes)
    if finite:
        # Explicit pulse windows have no automatic tail estimate.
        integral = replace(integral, tail_estimates=())
    else:
        explicit={j:r for j,r in enumerate(source_rules) if r.order is not None} if resolved is not None else None
        order=numerics.values.get('temporal',{}).get('source_order')
        if order is not None:explicit={j:CoordinateRule(order) for j,c in enumerate(problem.coordinates) if c.role in {'integrated','transformed'}}
        return prepare_requested(integral,difficulty_provider,
                                fixed_rules=explicit,
                                tolerance=estimation_tolerance)
    rules={j:r for j,r in enumerate(source_rules) if r.order is not None}
    # Pure boundary phases of fully driven multi-output amplitudes are applied
    # to opaque tensor samples, so retain their event variables. Exact fixed
    # and delta substitutions still run; no numerical strategy is introduced.
    return prepare_requested(integral,fixed_rules=rules,optimize=True,
                            tolerance=estimation_tolerance)


def bind_bandwidth_inputs(pathway):
    from ..gaussian.resolution_surrogate import GaussianBandwidthInputs
    kernel = pathway.experiment.molecular_kernel
    return GaussianBandwidthInputs(kernel.compiled_kernel.source_path,
        kernel.runtime_context.surfaces, kernel.runtime_context.n_modes)


class MolecularPhase:
    """Map molecular phase estimates and declared rates to physical intervals."""
    @classmethod
    def projected(cls, plan, runtime, context):
        from ..gaussian.resolution_surrogate import GaussianBandwidthInputs
        inputs = GaussianBandwidthInputs(plan, runtime.surfaces, runtime.n_modes)
        return cls(inputs=inputs, projection_width=context.get('projection_width', 0.))

    def __init__(self, path=None, *, inputs=None, projection_width=None):
        from ..gaussian.resolution_surrogate import IndependentFCHistory, SurrogateUnavailable
        self.path = path
        self.interval_decay = () if path is None else tuple(path.experiment.interval_dephasing)
        self.projection_width = projection_width
        if path is not None and getattr(path.experiment, 'molecular_kernel', None) is not None:
            inputs = bind_bandwidth_inputs(path)
        try:
            self.model = IndependentFCHistory(inputs) if inputs is not None else None
        except SurrogateUnavailable:
            self.model = None

    def estimate_durations(self, integral, tolerance):
        """Calibrate stationary product domains with the actual scalar phases."""
        from ..temporal.model import ExponentialFactor
        from ..temporal.reduction import localize_affine_factors
        from .temporal_estimator import estimate_rectangular_plan
        if (self.path is None or not integral.harmonics or self.model is None
                or len(integral.problem.coordinates) != len(self.interval_decay)
                or not all(isinstance(f, ExponentialFactor) for f in integral.factors)):
            return None
        localized, operations = localize_affine_factors(
            integral, self.interval_decay, tolerance / len(self.interval_decay))
        estimate = estimate_rectangular_plan(localized.problem, None, (self.path,),
            tolerance=tolerance, exponentials=localized.factors)
        if estimate is None:
            return None
        plan, diagnostic = estimate
        return localized, plan, operations + (('weighted_duration_estimate', diagnostic),)

    def describe_direction(self, direction):
        from ..temporal.model import CoordinateDifficulty
        if self.model is None or len(direction) != len(self.model.carrier):
            return CoordinateDifficulty((0., 0.), 0., constant_weight=True,
                representation='experimental phase only', estimator_status='unavailable')
        carrier, width = self.model.phase_band(direction)
        if self.projection_width is not None:
            # Keep a one-quantum floor for projections with weak FC activity.
            span = max(self.projection_width, self.model.omega.max(initial=0.))
            width = max(width, float(np.sum(abs(direction))) * span)
        return CoordinateDifficulty((-width, width), carrier, constant_weight=True,
            representation='displaced oscillator phase moments')

    def describe_coordinate(self, problem, coordinate, resolved_rules):
        return self.describe_direction(problem.event_map.duration_slopes[:, coordinate])
