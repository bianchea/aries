"""Lower already-parsed interval operations to affine temporal mathematics."""
import numpy as np
from .model import AffineTemporalMap, Coordinate, TemporalProblem


def chronological_event_map(interval_count):
    """Infer cumulative event times from a chronological interval chain.

    There is one event more than durations. The last column is a common origin;
    no response order, spectroscopy name or coordinate label is assumed.
    """
    if interval_count < 0:
        raise ValueError('a chronological temporal chain needs a nonnegative interval count')
    a = np.zeros((interval_count+1, interval_count+1))
    for event in range(interval_count+1):
        a[event, :event] = 1.
    a[:, -1] = 1.
    return AffineTemporalMap((0.,)*(interval_count+1), tuple(map(tuple, a)))


def infer_temporal_problem(intervals, *, frequency_axes=None, bounds=None,
                           stationary=True):
    """Infer roles from canonical bound interval operations, never from names.

    ``intervals`` is the output of parsed request/pathway binding. Fourier
    requests on explicit time grids carry source-time samples, so direct
    quadrature additionally requires physical output-frequency values here.
    This distinction avoids interpreting time samples as frequencies.
    """
    bounds = {} if bounds is None else bounds
    frequency_axes = {} if frequency_axes is None else frequency_axes
    coordinates = []
    roles = {'fixed': 'fixed', 'sample': 'retained', 'keep': 'retained',
             'integrate': 'integrated', 'fourier': 'transformed'}
    for j, interval in enumerate(intervals):
        role = roles[interval.operation]
        window = bounds.get(j, (min(interval.values), max(interval.values)))
        frequencies = frequency_axes.get(j, ())
        if role == 'transformed' and not len(frequencies):
            raise ValueError(f'transformed coordinate {interval.coordinate} needs a physical output-frequency range')
        coordinates.append(Coordinate(
            interval.coordinate, role,
            tuple(window) if role in {'integrated', 'transformed'} else (),
            tuple(interval.values) if role in {'fixed', 'retained'} else (),
            interval.sign,
            (float(min(frequencies)), float(max(frequencies))) if len(frequencies) else (),
            interval.frequency_coordinate))
    coordinates.append(Coordinate('global_origin', 'global_origin'))
    return TemporalProblem(tuple(coordinates), chronological_event_map(len(intervals)),
                           stationary=stationary)


def lower_observation_conditioned_problem(intervals, observation_times,
                                           frequencies, sign=1,
                                           observation_label='coordinate'):
    """Lower explicit duration rules and a retained event-time coordinate.

    For ``n`` ordered durations, event ``j`` occurs at the retained source
    coordinate minus the sum of durations from ``j`` onward. This affine map
    keeps stationary molecular inputs independent of the source coordinate;
    fields remain evaluated at the reconstructed absolute event times.
    """
    from .model import Coordinate
    intervals = tuple(intervals)
    times = tuple(float(v) for v in observation_times)
    frequencies = tuple(float(v) for v in frequencies)
    if not intervals or not times or not frequencies:
        raise ValueError('explicit duration integration needs duration, retained-source and output-frequency samples')
    if any(item.operation != 'integrate' for item in intervals):
        raise ValueError('observation-conditioned duration integration requires integrated interval coordinates')
    if sign not in (-1, 1):
        raise ValueError('Fourier sign must be +1 or -1')
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('retained source-time samples must be strictly increasing')
    if any(not np.isfinite(v) for v in (*times, *frequencies)):
        raise ValueError('temporal source and frequency samples must be finite')
    n = len(intervals)
    coordinates = tuple(Coordinate(item.coordinate if hasattr(item, 'coordinate') else item.label, 'integrated',
                        bounds=(float(item.values[0]), float(item.values[-1])))
                       for item in intervals) + (
        Coordinate(observation_label, 'retained', values=times),)
    slopes = np.zeros((n + 1, n + 1), float)
    for event in range(n):
        slopes[event, event:n] = -1.
        slopes[event, n] = 1.
    slopes[n, n] = 1.
    problem = TemporalProblem(coordinates,
        AffineTemporalMap((0.,) * (n + 1), tuple(map(tuple, slopes))),
        retained_transforms=((n, int(sign), min(frequencies), max(frequencies)),))
    explicit_nodes = {j: tuple(item.values) for j, item in enumerate(intervals)}
    return problem, explicit_nodes


def lower_support_problem(plan):
    """Lower clipped absolute-event supports to affine duration coordinates.

    The support traversal is a geometry view, not a second tolerance resolver.
    Conditional weights contract later driven-event durations before earlier
    durations. The observation-only duration receives a contribution-weighted
    segmented rule on the selected driven-event grid. Its temporary probe rule
    supplies the conditional-weight anchors without creating a dependency cycle.
    """
    transformed = plan.transformed_observation
    if transformed is None:
        raise ValueError('clipped support lowering requires stationary relative geometry')
    windows = transformed.event_windows
    count = len(transformed.interval_orders)
    if len(windows) != count+1:
        raise ValueError('event supports do not match the duration chain')
    frequency = np.asarray(plan.frequencies, float)
    if not len(frequency) or not np.isfinite(frequency).all():
        raise ValueError('transformed support coordinate has no finite frequency range')
    coordinates = []
    dependencies = []
    earliest = -np.inf
    empty = False
    for lo, hi in windows:
        earliest = max(earliest, lo)
        empty |= earliest > hi
    for j in range(count):
        # These enclosing bounds describe physical geometry. Exact clipped
        # segments and affine origin bounds remain in the support traversal.
        upper = windows[j+1][1]-windows[j][0]
        if windows[j][0] == windows[j][1] and windows[j+1][0] == windows[j+1][1] and upper >= 0:
            coordinates.append(Coordinate(f'interval_{j}', 'fixed', values=(upper,)))
            dependencies.append(())
            continue
        if upper <= 0:
            if not empty:
                raise ValueError(f'coordinate q{j} has no finite positive support interval')
            # An empty intersection still has a finite enclosing event domain.
            # Fixed execution preserves its explicit rule and generates no
            # molecular rows; this enclosure never becomes a sampled domain.
            upper = max(hi for lo, hi in windows)-min(lo for lo, hi in windows)
        coordinates.append(Coordinate(f'interval_{j}',
            'transformed' if j == count-1 else 'integrated', (0., upper),
            transform_sign=plan.transform_sign,
            frequency_range=(float(frequency.min()), float(frequency.max())) if j == count-1 else (),
            output_label=plan.frequency_coordinate))
        dependencies.append(tuple(range(j+1, count-1)) if j < count-1
                            else tuple(range(count-1)))
    coordinates.append(Coordinate(transformed.origin_coordinate, 'global_origin'))
    dependencies.append(())
    return TemporalProblem(tuple(coordinates), chronological_event_map(count),
                           tuple(dependencies), support_plan=plan, empty_domain=empty,
                           transform_slopes=((1.,)*(count+1),))


def resolve_bound_grid(intervals, *, direct_frequencies=()):
    """Freeze explicitly declared time samples through the generic resolver.

    An FFT declaration defines its physical frequency range from the declared
    uniform source-time grid. This is an explicit numerical rule, not automatic
    quadrature and not an inference from output-coordinate names. No backend
    difficulty metadata is required to honor user-supplied time samples.
    """
    from dataclasses import replace
    from .resolution import resolve_temporal_plan
    axes, explicit = {}, {}
    semantic_intervals = tuple(intervals)
    if len(direct_frequencies):
        sampled = tuple(j for j, item in enumerate(intervals) if item.operation != 'fixed')
        if len(sampled) != 1 or any(item.operation == 'fourier' for item in intervals):
            raise ValueError('direct frequency operation requires exactly one untransformed source coordinate')
        j = sampled[0]
        semantic_intervals = tuple(replace(item, operation='fourier', sign=1)
                                   if i == j else item for i, item in enumerate(intervals))
        axes[j] = tuple(direct_frequencies)
    for j, item in enumerate(semantic_intervals):
        if item.operation in {'integrate', 'fourier'}:
            explicit[j] = item.values
        if item.operation == 'fourier' and j not in axes:
            values = np.asarray(item.values, float)
            if len(values) < 2 or not np.allclose(np.diff(values), np.diff(values)[0],
                                                 rtol=1e-10, atol=1e-12):
                raise ValueError('declared FFT source nodes must form a uniform time grid')
            axes[j] = 2*np.pi*np.fft.fftfreq(len(values), np.diff(values)[0])
    problem = infer_temporal_problem(semantic_intervals, frequency_axes=axes)
    return resolve_temporal_plan(problem, explicit_nodes=explicit)


def resolve_ordered_event_rule(supports, orders, observation):
    """Freeze declared conditional event rules in the common coordinate loop.

    Earlier events are conditional on later events, so dependencies run from
    the fixed final event inward. Closure and field amplitudes are not temporal
    geometry. This adapter makes no convergence claim for molecular outputs.
    """
    from .model import CoordinateRule
    from .resolution import resolve_temporal_plan
    # The fixed final event clips every earlier support, exactly as the bound
    # event domain does. Store that physical domain in the frozen rule too.
    supports = tuple((float(lo), min(float(hi), float(observation)))
                     for lo, hi in supports)
    orders = tuple(orders)
    if len(supports) != len(orders) or not orders:
        raise ValueError('quadrature order count must equal event support count')
    coordinates = tuple(Coordinate(f'event_{j}', 'integrated', bounds)
                        for j, bounds in enumerate(supports)) + (
        Coordinate('final_event', 'fixed', values=(observation,)),)
    n = len(coordinates)
    problem = TemporalProblem(coordinates,
        AffineTemporalMap((0.,)*n, tuple(map(tuple, np.eye(n)))),
        dependencies=tuple((j+1,) for j in range(n-1))+((),),
        ordered_event_coordinates=tuple(range(n)))
    return resolve_temporal_plan(problem, fixed_rules={
        j: CoordinateRule(order=int(order), amplitude_representation='declared_conditional_rule')
        for j, order in enumerate(orders)})


def resolve_interval_contexts(contexts, *, materialize=True):
    """Freeze declared duration grids with independent physical output ranges.

    Contexts come from bound propagation/transform operations. Their physical
    frequency arrays are distinct from explicit quadrature time samples.
    Runtime-adaptive molecular-output convergence is unsupported; missing cheap
    coverage requires a declared grid.
    """
    from .nodes import IntervalExecutionPlan
    from .resolution import resolve_temporal_plan
    intervals, axes, explicit = [], {}, {}
    for j, item in enumerate(contexts):
        operation = item['operation']
        if operation in {'fourier', 'integrate'}:
            if item['quadrature'] is None:
                raise ValueError('automatic temporal resolution lacks validated amplitude coverage '
                                 f'for coordinate {item["coordinate"]}')
            grid = item['quadrature']
            values = tuple(grid['times']) if 'times' in grid else tuple(
                np.linspace(grid['t0'], grid['tmax'], grid['npoints']))
            explicit[j] = values
        else:
            values = tuple(item['values'])
        if operation == 'fourier':
            axes[j] = item.get('physical_frequencies',item.get('effective_transform_frequencies',()))
        intervals.append(IntervalExecutionPlan(item['interval_id'], item['coordinate'],
            operation, values, *item['interval'], sign=item.get('sign',1),
            frequency_coordinate=item['frequency_coordinate'], dephasing=item['gamma']))
    problem = infer_temporal_problem(tuple(intervals), frequency_axes=axes)
    return resolve_temporal_plan(problem, explicit_nodes=explicit, materialize=materialize)


def resolve_absolute_support_rule(supports, orders, observations=(), *, materialize=True):
    """Lower declared ordered absolute supports, including pinned events.

    A retained final event clips each slice. Adjacent affine differences give
    molecular durations, while absolute event coordinates retain field phases.
    This geometry uses the same resolver as rectangular and clipped domains.
    No automatic amplitude coverage is asserted for this operator.
    """
    from .model import CoordinateRule
    from .resolution import resolve_temporal_plan
    supports = tuple(tuple(float(v) for v in b) for b in supports)
    orders = tuple(orders)
    if len(orders) != sum(a != b for a, b in supports):
        raise ValueError('one declared order per integrated event is required')
    coordinates = tuple(Coordinate(f'event_{j}', 'fixed', values=(a,)) if a == b
                        else Coordinate(f'event_{j}', 'integrated', bounds=(a, b))
                        for j, (a, b) in enumerate(supports))
    observations = tuple(float(v) for v in observations)
    if observations:
        coordinates += (Coordinate('final_event', 'fixed' if len(observations) == 1 else 'retained',
                                   values=observations),)
    n = len(coordinates)
    dependencies = tuple(tuple([j-1] if j else []) +
                         ((n-1,) if observations and j < n-1 else ())
                         for j in range(n))
    # The final retained/fixed event is a conditioning input, not a duration
    # quotient. Earlier events depend on it; it has no dependencies itself.
    if observations:
        dependencies = dependencies[:-1]+((),)
    problem = TemporalProblem(coordinates,
        AffineTemporalMap((0.,)*n, tuple(map(tuple, np.eye(n)))),
        dependencies=dependencies, event_supports=supports)
    declared = iter(orders)
    return resolve_temporal_plan(problem, fixed_rules={j: CoordinateRule(
        order=int(next(declared)), amplitude_representation='declared_conditional_rule')
        for j, c in enumerate(coordinates) if c.role == 'integrated'}, materialize=materialize)
