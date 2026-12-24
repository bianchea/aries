"""Event topology and finite-domain temporal quadrature.

Field support and chronology determine nodes. Acquisition only chooses how
the existing observation coordinate is represented; it creates no edge.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from ..errors import SpectroscopyError
from .._semantic_identity import semantic_digest


class UnsupportedTemporalPlan(SpectroscopyError):
    pass


@dataclass(frozen=True)
class Event:
    event_id: str
    kind: str
    operator: str | None = None
    fields: tuple[tuple[str, int | None], ...] = ()


@dataclass(frozen=True)
class EventGraph:
    events: tuple[Event, ...]
    propagation_edges: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class TemporalCoordinate:
    coordinate: str
    role: str
    disposition: str
    domain: str
    values: tuple[float, ...] = ()
    order: int | None = None


@dataclass(frozen=True)
class SupportGaussLegendrePolicy:
    orders: tuple[int, ...] = ()
    observation_window: tuple[float, ...] = ()
    frequencies: tuple[float, ...] = ()
    relative_interval_orders: tuple[int, ...] = ()
    field_origin_order: int = 24
    order_mode: str = 'fixed'

    def __post_init__(self):
        if self.order_mode not in {'fixed', 'auto'}:
            raise ValueError("order_mode must be 'fixed' or 'auto'")
        if self.order_mode == 'auto' and (self.orders or self.relative_interval_orders):
            raise ValueError('automatic temporal resolution does not accept placeholder orders')
        for name in ('orders', 'relative_interval_orders'):
            values = getattr(self, name)
            if any(int(x) != x or x < 1 for x in values):
                raise ValueError(f'{name} must contain positive integers')
            object.__setattr__(self, name, tuple(int(x) for x in values))
        if self.orders and self.relative_interval_orders:
            raise ValueError('specify orders or relative_interval_orders, not both')
        if int(self.field_origin_order) != self.field_origin_order or self.field_origin_order < 1:
            raise ValueError('field_origin_order must be a positive integer')
        object.__setattr__(self, 'field_origin_order', int(self.field_origin_order))
        window = tuple(float(x) for x in self.observation_window)
        if window and (len(window) != 2 or not np.isfinite(window).all() or window[0] >= window[1]):
            raise ValueError('observation_window must contain two finite ordered endpoints')
        object.__setattr__(self, 'observation_window', window)
        frequencies = tuple(float(x) for x in self.frequencies)
        if not np.isfinite(frequencies).all():
            raise ValueError('output frequencies must be finite')
        object.__setattr__(self, 'frequencies', frequencies)

    @property
    def identity(self):
        values = dict(vars(self))
        # Preserve pre-auto semantic identities for the established fixed
        # policy; only explicit automatic requests carry this new selector.
        if values.get('order_mode') == 'fixed':
            values.pop('order_mode')
        return semantic_digest({'kind': 'support_gauss_legendre', **values})


@dataclass(frozen=True)
class TransformedObservationPlan:
    """Stationary molecular intervals; absolute origin is a field-only variable.

    Point-supported driven events pin the origin analytically. Additional
    impulses constrain relative intervals, without a delta-time quadrature.
    """
    event_windows: tuple[tuple[float, float], ...]
    interval_orders: tuple[int | None, ...]
    field_origin_order: int
    origin_coordinate: str = 'global_origin'
    # Internal numerical overrides, indexed by coordinate and smooth segment.
    # Omission retains the nominal order; no length-only tolerance assumption.
    segment_orders: tuple[tuple[int, ...], ...] = ()
    segment_methods: tuple[tuple[str, ...], ...] = ()
    resolution_identity: str = ''

    @property
    def interval_coordinates(self):
        return tuple(f'interval_{i}' for i in range(len(self.interval_orders)))


@dataclass(frozen=True)
class TemporalPlan:
    graph: EventGraph
    coordinates: tuple[TemporalCoordinate, ...]
    supports: tuple[tuple[float, float], ...]
    orders: tuple[int, ...] = ()
    observation_times: tuple[float, ...] = ()
    observation_window: tuple[float, ...] = ()
    frequencies: tuple[float, ...] = ()
    frequency_coordinate: str = 'frequency'
    transform_sign: int = 1
    transformed_observation: TransformedObservationPlan | None = None
    observation_conditioned: bool = False

    def scientific_value(self):
        """Encode mathematical infinite endpoints without allowing NaN data.

        The finite representation is identical to the established dataclass
        serialization. Only temporal domain endpoints need explicit infinities.
        """
        from dataclasses import asdict
        content=asdict(self)
        def endpoint(x):
            if np.isnan(x):raise ValueError('temporal domains cannot contain NaN')
            return x if np.isfinite(x) else '+infinity' if x>0 else '-infinity'
        content['supports']=tuple(tuple(endpoint(x) for x in b) for b in self.supports)
        for c in content['coordinates']:
            c['values']=tuple(endpoint(x) for x in c['values'])
        content['observation_window']=tuple(endpoint(x) for x in self.observation_window)
        transformed=content['transformed_observation']
        if transformed is not None:
            transformed['event_windows']=tuple(tuple(endpoint(x) for x in b) for b in transformed['event_windows'])
        return content


def ordered_event_nodes(supports, orders, observation):
    """Exact backward conditional rule for ordered finite event supports.

    Event j has lower bound max of earlier support lower bounds and upper
    bound min of its support upper bound and event j+1. Preserve the declared
    NumPy GL rule and arithmetic so migration is bitwise reproducible.
    """
    dimension = len(orders)
    if len(supports) != dimension:
        raise ValueError('quadrature order count must equal event support count')
    rules = tuple(np.polynomial.legendre.leggauss(order) for order in orders)
    shape = tuple(orders)
    nodes = tuple(item[0].reshape((1,)*axis+(orders[axis],)+(1,)*(dimension-axis-1))
                  for axis, item in enumerate(rules))
    weights_1d = tuple(item[1].reshape((1,)*axis+(orders[axis],)+(1,)*(dimension-axis-1))
                       for axis, item in enumerate(rules))
    times, scales = [None]*dimension, [None]*dimension
    for axis in range(dimension-1, -1, -1):
        lower = max(item[0] for item in supports[:axis+1])
        upper = (min(supports[axis][1], observation) if axis == dimension-1
                 else np.minimum(supports[axis][1], times[axis+1]))
        if np.any(upper <= lower):
            raise ValueError(f'event {axis} support has no conditional interval')
        times[axis] = np.broadcast_to(lower+(upper-lower)*(nodes[axis]+1)/2, shape)
        scales[axis] = np.broadcast_to((upper-lower)/2, shape)
    events = np.stack(times, -1).reshape(-1, dimension)
    weight = np.ones(shape)
    for w, scale in zip(weights_1d, scales):
        weight = weight*w*scale
    return events, weight.reshape(-1)


def chronological_nodes(supports, orders, observation=np.inf, *, breakpoints=()):
    """Return only feasible chronological histories, collapsing point supports.

    Conditional upper bounds include future support endpoints. Empty branches
    are skipped before evaluating a field or a molecular response.
    """
    finite_count = sum(a != b for a, b in supports)
    if len(orders) != finite_count:
        raise UnsupportedTemporalPlan('one quadrature order per integrated interaction coordinate is required')
    rules = iter(np.polynomial.legendre.leggauss(n) for n in orders)
    axes = [None if a == b else next(rules) for a, b in supports]
    rows, weights = [], []

    def visit(index, row, weight):
        if index == len(supports):
            rows.append(row)
            weights.append(weight)
            return
        a, b = supports[index]
        previous = row[-1] if row else -np.inf
        upper = min(b, observation, *(s[1] for s in supports[index + 1:]))
        if a == b:
            if previous <= a <= upper:
                visit(index + 1, row + [a], weight)
            return
        lower = max(a, previous)
        if lower >= upper:
            return
        x, w = axes[index]
        cuts = [lower, *sorted(set(p for p in breakpoints if lower < p < upper)), upper]
        for left, right in zip(cuts, cuts[1:]):
            scale = (right - left) / 2
            for node, factor in zip(left + scale * (x + 1), scale * w):
                visit(index + 1, row + [float(node)], weight * float(factor))

    visit(0, [], 1.)
    return np.asarray(rows, float).reshape(-1, len(supports)), np.asarray(weights)


@dataclass(frozen=True)
class RelativeSegment:
    """A numerical interval and its active affine origin bounds (constant, slope)."""
    lower: float
    upper: float
    origin_lower: tuple[float, float]
    origin_upper: tuple[float, float]


@dataclass(frozen=True)
class RelativeSegmentGeometry:
    """One generated smooth interval and its flattened coordinate identity."""
    coordinate: int
    ordinal: int
    outer_values: tuple[float, ...]
    outer_weight: float
    segment: RelativeSegment


def _relative_segments(a, b, offset, lo, hi):
    """Split only where a max/min support endpoint changes its active formula."""
    lower, upper = max(0., a-hi-offset), b-lo-offset
    if lower >= upper:
        return
    tolerance = 8*np.finfo(float).eps*max(1.,abs(a),abs(b),abs(lo),abs(hi),abs(offset))
    cuts = [lower]
    for point in sorted(set((a-lo-offset, b-hi-offset))):
        if point > cuts[-1]+tolerance and point < upper-tolerance:
            cuts.append(point)
    cuts.append(upper)
    for left, right in zip(cuts, cuts[1:]):
        midpoint = (left+right)/2
        lower_bound = (lo, 0.) if lo >= a-offset-midpoint else (a-offset, -1.)
        upper_bound = (hi, 0.) if hi <= b-offset-midpoint else (b-offset, -1.)
        yield RelativeSegment(float(left), float(right), lower_bound, upper_bound)


def relative_interval_order(plan, coordinate, segment_index):
    """Choose numerical tolerance independently of support geometry.

    Nominal coordinate orders are conservative defaults. Validated internal
    per-segment orders may override them; short length alone does not justify
    reducing an order for an arbitrary oscillatory molecular response.
    """
    orders = plan.segment_orders
    if coordinate < len(orders) and orders[coordinate]:
        if segment_index >= len(orders[coordinate]):
            raise ValueError('segment orders do not cover the generated integration intervals')
        return orders[coordinate][segment_index]
    return plan.interval_orders[coordinate]


def relative_integration_rule(plan, coordinate, segment_index):
    """Return the local numerical method/order without changing interval bounds."""
    methods = plan.segment_methods
    method = 'gauss_legendre'
    if coordinate < len(methods) and methods[coordinate]:
        if segment_index >= len(methods[coordinate]):
            raise ValueError('segment methods do not cover the generated integration intervals')
        method = methods[coordinate][segment_index]
    return method, relative_interval_order(plan, coordinate, segment_index)


def relative_quadrature(lower, upper, *, method='gauss_legendre', order):
    """Supply a numerical rule for a finite interval, independently of geometry.

    Gauss-Legendre currently supports smooth finite intervals; it is not part
    of the definition of a relative time coordinate.
    """
    if method != 'gauss_legendre':
        raise ValueError(f'unsupported relative integration method: {method}')
    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        raise ValueError('relative integration requires a finite increasing interval')
    if isinstance(order, bool) or not np.isfinite(order) or int(order) != order or order < 1:
        raise ValueError('relative integration order must be a positive integer')
    x, w = _legendre_rule(int(order))
    scale = (upper-lower)/2
    return lower+scale*(x+1), scale*w


@lru_cache(maxsize=128)
def _legendre_rule(order):
    return np.polynomial.legendre.leggauss(order)


def origin_reuse_info(segment, *, field_slopes, observation_slope):
    """Return (observation slope, anchor) when origin reuse is exact.

    Applied and readout field times and both active origin bounds must be
    coordinate-invariant. The affine observation phase is then the only
    remaining dependence: exp(i*omega*slope*(q-anchor)). Unknown/nonfinite
    dependencies are rejected explicitly; known nonzero slopes refuse reuse.
    """
    slopes = (*field_slopes, segment.origin_lower[1], segment.origin_upper[1])
    if not np.isfinite(observation_slope) or any(not np.isfinite(s) for s in slopes):
        raise ValueError('origin reuse requires finite affine temporal dependencies')
    if any(s != 0 for s in slopes):
        return None
    return float(observation_slope), (segment.lower+segment.upper)/2


def observation_coordinate_slope(coordinate, interval_count):
    """Return the observation-time coefficient of one relative duration.

    Observation follows the full interaction sequence, so its absolute time is
    the global origin plus the sum of all relative durations. This coefficient
    is derived from that coordinate graph rather than assumed by the resolver.
    """
    if (isinstance(coordinate, bool) or int(coordinate) != coordinate
            or isinstance(interval_count, bool) or int(interval_count) != interval_count
            or interval_count < 0 or coordinate < 0 or coordinate >= interval_count):
        raise ValueError('coordinate must identify an existing relative interval')
    return 1.0


def relative_nodes(plan, *, _segments=None, _intervals=None, _geometry=None,
                   _coordinate=None, _quadrature_overrides=None):
    """Molecular durations, with origin intersections pruned before evaluation.

    For example event times are s, s+tau1, s+tau1+tau2, and observation is
    s+tau1+tau2+tau3. Only durations enter the molecular response. The common
    absolute translation s is integrated later, using fields alone. This
    change of variables has unit Jacobian.
    """
    windows = plan.event_windows
    n = len(plan.interval_orders)
    rows, weights, origins = [], [], []
    candidates = 0
    next_segment_ordinal = [0] * n

    def visit(index, row, weight, offset, lo, hi, pinned):
        nonlocal candidates
        if index == n:
            candidates += 1
            if lo < hi or pinned:
                rows.append(row); weights.append(weight); origins.append((lo, hi))
            return
        a, b = windows[index+1]
        point = a == b
        b = min(b, *(w[1] for w in windows[index+1:]))
        if a > b or (a == b and not point):
            return
        if point and pinned:
            tau = a-lo-offset
            if tau >= 0:
                visit(index+1, row+[float(tau)], weight, offset+tau, lo, hi, True)
            return
        for segment in _relative_segments(a,b,offset,lo,hi):
            segment_index = next_segment_ordinal[index]
            next_segment_ordinal[index] += 1
            if _intervals is not None and index == (_coordinate if _coordinate is not None else n-1):
                _intervals.append((tuple(row), (segment.lower, segment.upper)))
                continue
            if _geometry is not None and index == (_coordinate if _coordinate is not None else n-1):
                _geometry.append(RelativeSegmentGeometry(
                    index, segment_index, tuple(float(x) for x in row),
                    float(weight), segment))
                continue
            override = None
            if _quadrature_overrides is not None:
                override = _quadrature_overrides.get(index)
            if override is None:
                method, order = relative_integration_rule(plan, index, segment_index)
                nodes, factors = relative_quadrature(
                    segment.lower, segment.upper, method=method, order=order)
            else:
                nodes, factors = override(index, segment_index, segment)
                nodes, factors = np.asarray(nodes, float), np.asarray(factors, float)
                if nodes.ndim != 1 or factors.shape != nodes.shape:
                    raise ValueError('quadrature override must return matching one-dimensional nodes and weights')
                if np.any(nodes < segment.lower) or np.any(nodes > segment.upper):
                    raise ValueError('quadrature override produced nodes outside the generated segment')
            start = len(rows)
            for tau, factor in zip(nodes, factors):
                delta = offset+tau
                new_lo, new_hi = max(lo,a-delta), min(hi,b-delta)
                new_pinned = pinned or point
                if new_lo < new_hi or (new_pinned and new_lo == new_hi):
                    visit(index+1, row+[float(tau)], weight*float(factor), delta, new_lo, new_hi, new_pinned)
            if _segments is not None and index == n-1:
                _segments.append((start, len(rows), segment, order))

    lo, hi = windows[0]
    hi = min(hi, *(w[1] for w in windows))
    pinned = windows[0][0] == windows[0][1]
    if lo < hi or (pinned and lo == hi):
        visit(0, [], 1., 0., lo, hi, pinned)
    return (np.asarray(rows).reshape(-1,n), np.asarray(weights),
            np.asarray(origins).reshape(-1,2), candidates)


def relative_coordinate_segments(plan, coordinate=None, *, _quadrature_overrides=None):
    """Return smooth intervals for a selected coordinate at fixed outer nodes.

    Splits occur only where active field or observation constraints change.
    These are numerical pieces of one coordinate, with no extra physical
    meaning and no inherent integration method. The same traversal generates
    quadrature and exposes geometry, avoiding a second set of support formulas.
    """
    segments = []
    if coordinate is not None and not 0 <= coordinate < len(plan.interval_orders):
        raise ValueError('relative coordinate index is outside the temporal plan')
    relative_nodes(plan, _intervals=segments, _coordinate=coordinate,
                   _quadrature_overrides=_quadrature_overrides)
    return tuple(segments)


def relative_segment_geometry(plan, coordinate, *, _quadrature_overrides=None):
    """Expose geometry using the same support traversal as node generation.

    Ordinals are flat and deterministic across the full outer-coordinate
    traversal, so a prepared per-segment order map can be consumed unchanged
    by :func:`relative_nodes`.
    """
    if not 0 <= coordinate < len(plan.interval_orders):
        raise ValueError('relative coordinate index is outside the temporal plan')
    result = []
    relative_nodes(plan, _geometry=result, _coordinate=coordinate,
                   _quadrature_overrides=_quadrature_overrides)
    return tuple(result)


def origin_nodes(intervals, bounds, order):
    """Translate relative events through supports using field-only origin s.

    Absolute event times equal s plus cumulative previous durations; observation
    includes the final duration. Never call a molecular evaluator here.
    """
    if np.all(bounds[:,0] == bounds[:,1]):
        origin = bounds[:,0,None]
        quadrature = np.ones((len(bounds),1))
    else:
        x, w = np.polynomial.legendre.leggauss(order)
        scale = (bounds[:,1]-bounds[:,0])/2
        origin = bounds[:,0,None]+scale[:,None]*(x+1)
        quadrature = scale[:,None]*w
    offsets = np.column_stack((np.zeros(len(intervals)), np.cumsum(intervals,axis=1)))
    events = origin[:,:,None]+offsets[:,None,:-1]
    observation = origin+offsets[:,-1,None]
    return events.reshape(-1,intervals.shape[1]), observation.ravel(), quadrature.ravel()
