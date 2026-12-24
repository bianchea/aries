"""Bind graph intervals to numerical coordinates, independently of closure."""
from dataclasses import dataclass
from .convergence import preparation_phase
import numpy as np


@dataclass(frozen=True)
class IntervalExecutionPlan:
    interval_id: str
    coordinate: str
    operation: str
    values: tuple[float, ...]
    ket_surface: str
    bra_surface: str
    sign: int = 1
    frequency_coordinate: str | None = None
    dephasing: float = 0.0
    frequency_values: tuple[float, ...] = ()

    def __post_init__(self):
        if self.operation not in {'fixed', 'sample', 'keep', 'integrate', 'fourier'}:
            raise ValueError(f'unknown interval operation {self.operation!r}')
        if self.sign not in {-1, 1}:
            raise ValueError("Fourier sign must be +1 or -1")
        values = tuple(float(value) for value in self.values)
        if not values or any(not np.isfinite(x) or x < 0 for x in values):
            raise ValueError('interval values must be finite and nonnegative')
        if self.operation == 'fixed' and len(values) != 1:
            raise ValueError('a fixed interval needs exactly one value')
        if self.dephasing < 0 or not np.isfinite(self.dephasing):
            raise ValueError('interval dephasing must be finite and nonnegative')
        object.__setattr__(self, 'values', values)
        frequencies = tuple(float(value) for value in self.frequency_values)
        if (frequencies and (not np.isfinite(frequencies).all() or
                any(b <= a for a, b in zip(frequencies, frequencies[1:])))):
            raise ValueError('physical frequency values must be finite and increasing')
        object.__setattr__(self, 'frequency_values', frequencies)




def _generate_rule_nodes(plan):
    """Generate canonical relative molecular rows and product quadrature weights.

    Fixed coordinates create no axis; retained coordinates are not integrated.
    A stationary global origin creates no molecular axis and remains field-only.
    The affine event map converts independent coordinates to physical durations.
    This routine makes no tolerance or scheduling decisions.
    """
    from .geometry import _legendre_rule
    if plan.problem.ordered_event_coordinates:
        from .geometry import ordered_event_nodes
        supports = tuple(c.bounds for c in plan.problem.coordinates[:-1])
        orders = tuple(r.order for r in plan.rules[:-1])
        observation = plan.problem.coordinates[-1].values[0]
        events, weights = ordered_event_nodes(supports, orders, observation)
        q = np.column_stack((events, np.full(len(events), observation)))
        rows = np.column_stack((np.diff(events, axis=1), observation-events[:, -1]))
        for a in (q, rows, weights):
            a.setflags(write=False)
        return q, rows, weights
    axes, weight_axes = [], []
    for coordinate, rule in zip(plan.problem.coordinates, plan.rules):
        if coordinate.role == 'global_origin':
            if not plan.problem.stationary:
                raise ValueError('nonstationary global-origin sampling is not implemented')
            nodes, weights = np.array([0.]), np.array([1.])
        elif coordinate.role in {'fixed', 'retained'}:
            nodes = np.asarray(coordinate.values, float)
            weights = np.ones(len(nodes))
        elif rule.nodes:
            nodes = np.asarray(rule.nodes, float)
            weights = np.asarray(rule.weights, float)
        else:
            x, w = _legendre_rule(rule.order)
            lo, hi = coordinate.bounds
            nodes = .5*(lo+hi) + .5*(hi-lo)*x
            weights = .5*(hi-lo)*w
        axes.append(nodes)
        weight_axes.append(weights)
    if not axes:
        q = np.empty((1, 0))
        rows = np.empty((1, max(len(plan.problem.event_map.offsets)-1, 0)))
        weights = np.ones(1)
        for array in (q, rows, weights):
            array.setflags(write=False)
        return q, rows, weights
    meshes = np.meshgrid(*axes, indexing='ij')
    q = np.column_stack([a.ravel() for a in meshes])
    wm = np.meshgrid(*weight_axes, indexing='ij')
    weights = np.prod(np.stack(wm), axis=0).ravel()
    # Form durations directly from affine differences, avoiding subtraction of
    # large absolute times and preserving fixed physical delays exactly.
    rows = q @ plan.problem.event_map.duration_slopes.T + np.diff(
        np.asarray(plan.problem.event_map.offsets))
    if np.any(rows < 0):
        raise ValueError('affine temporal rule generates negative propagation durations')
    for a in (q, rows, weights):
        a.setflags(write=False)
    return q, rows, weights


@dataclass(frozen=True)
class TemporalNodes:
    """One immutable coordinate slice, including field-only event geometry.

    Relative rows are the molecular input. Absolute events, retained values and
    affine origin bounds are separate field/assembly metadata. Segment records
    preserve canonical traversal order; no execution scheduling is represented.
    """
    coordinates: np.ndarray
    molecular_rows: np.ndarray
    weights: np.ndarray
    event_times: np.ndarray | None = None
    origin_bounds: np.ndarray | None = None
    retained_value: float | None = None
    segments: tuple = ()
    candidate_count: int = 0

    def __post_init__(self):
        for a in (self.coordinates, self.molecular_rows, self.weights,
                  self.event_times, self.origin_bounds):
            if a is not None:
                a.setflags(write=False)


@dataclass(frozen=True)
class OriginRule:
    """Prepared field-only GL operator applied to affine origin bounds.

    Expanding a frozen operator in batches changes neither nodes nor tolerance.
    The origin is never included in stationary molecular evaluations.
    """
    abscissas: np.ndarray
    weights: np.ndarray

    def expand(self, intervals, bounds):
        if np.all(bounds[:, 0] == bounds[:, 1]):
            origin = bounds[:, 0, None]
            quadrature = np.ones((len(bounds), 1))
        else:
            scale = (bounds[:, 1]-bounds[:, 0])/2
            origin = bounds[:, 0, None]+scale[:, None]*(self.abscissas+1)
            quadrature = scale[:, None]*self.weights
        offsets = np.column_stack((np.zeros(len(intervals)), np.cumsum(intervals, axis=1)))
        events = origin[:, :, None]+offsets[:, None, :-1]
        observation = origin+offsets[:, -1, None]
        return events.reshape(-1, intervals.shape[1]), observation.ravel(), quadrature.ravel()


def freeze_nodes(plan):
    """Materialize declared geometry once during preparation, without a kernel.

    All operators consume resolved rules. This is geometry expansion, never an
    adaptive controller or tolerance decision. Cached arrays do not enter identity
    because the scientific rules already reproduce them exactly.
    """
    from dataclasses import replace
    from .geometry import chronological_nodes, relative_nodes
    blocks, origin_rule = [], None
    if plan.problem.event_supports:
        supports = plan.problem.event_supports
        count = len(supports)
        orders = tuple(r.order for c, r in zip(plan.problem.coordinates[:count], plan.rules[:count])
                       if c.role == 'integrated')
        observations = (plan.problem.coordinates[-1].values if len(plan.rules) > count else (None,))
        for observation in observations:
            events, weights = chronological_nodes(supports, orders,
                np.inf if observation is None else observation)
            q = events if observation is None else np.column_stack((events, np.full(len(events), observation)))
            rows = np.diff(q, axis=1)
            blocks.append(TemporalNodes(q, rows, weights, event_times=events,
                                       retained_value=observation, candidate_count=len(rows)))
    elif plan.support_plan is not None:
        geometry = plan.support_plan.transformed_observation
        segments = []
        rows, weights, origins, candidates = relative_nodes(geometry, _segments=segments)
        q = np.column_stack((rows, np.zeros(len(rows))))
        blocks.append(TemporalNodes(q, rows, weights, origin_bounds=origins,
                                   segments=tuple(segments), candidate_count=candidates))
        x, w = np.polynomial.legendre.leggauss(geometry.field_origin_order)
        x.setflags(write=False)
        w.setflags(write=False)
        origin_rule = OriginRule(x, w)
    else:
        q, rows, weights = _generate_rule_nodes(plan)
        event_times = plan.problem.event_map.event_times(q)
        blocks.append(TemporalNodes(q, rows, weights, event_times=event_times,
                                   retained_value=(q[0, -1] if q.shape[1] and
                                       plan.problem.coordinates[-1].role == 'retained' else None),
                                   candidate_count=len(rows)))
    return replace(plan, node_blocks=tuple(blocks), origin_rule=origin_rule)


def generate_nodes(plan):
    """Read prepared canonical nodes; never build or refine a rule at execution."""
    if not plan.node_blocks:
        raise ValueError('temporal nodes must be frozen during preparation')
    if len(plan.node_blocks) != 1:
        raise ValueError('retained slices must be consumed through plan.node_blocks')
    block = plan.node_blocks[0]
    return block.coordinates, block.molecular_rows, block.weights


def iter_retained_blocks(plan, block_size=256):
    """Traverse frozen sampled coordinates in C order without a meshgrid.

    Samples are physical output points, with unit weights, never quadrature.
    The immutable affine problem and rules fully determine every block.
    """
    if block_size < 1 or any(c.role not in {'retained', 'fixed'}
                             for c in plan.problem.coordinates):
        raise ValueError('retained traversal requires sampled/fixed coordinates and a positive block size')
    axes = tuple(np.asarray(c.values) for c in plan.problem.coordinates)
    shape = tuple(len(a) for a in axes)
    from math import prod
    count = prod(shape)
    for start in range(0, count, block_size):
        stop = min(count, start + block_size)
        indices = np.unravel_index(np.arange(start, stop), shape) if shape else ()
        q = np.column_stack([a[i] for a, i in zip(axes, indices)]) if axes else np.empty((1, 0))
        events = plan.problem.event_map.event_times(q)
        durations = q @ plan.problem.event_map.duration_slopes.T + np.diff(plan.problem.event_map.offsets)
        yield start, stop, q, events, durations


def iter_rule_blocks(plan, block_size=256):
    """Bounded traversal of frozen rectangular rules, including quadrature.

    Resolution is complete: this routine only reads prepared nodes/weights.
    No exponential meshgrid or source-sized molecular tensor is allocated.
    """
    from math import prod
    if block_size < 1:
        raise ValueError('block size must be positive')
    axes, weights = [], []
    for c, r in zip(plan.problem.coordinates, plan.rules):
        if c.role in {'fixed', 'retained'}:
            axes.append(np.asarray(c.values)); weights.append(np.ones(len(c.values)))
        elif r.nodes and len(r.nodes) == len(r.weights):
            axes.append(np.asarray(r.nodes)); weights.append(np.asarray(r.weights))
        else:
            raise ValueError('bounded traversal requires frozen coordinate nodes and weights')
    shape = tuple(map(len, axes))
    for start in range(0, prod(shape), block_size):
        stop = min(start+block_size, prod(shape))
        indices = np.unravel_index(np.arange(start,stop), shape) if shape else ()
        q = np.column_stack([a[i] for a,i in zip(axes,indices)]) if axes else np.empty((1,0))
        weight = np.prod(np.column_stack([w[i] for w,i in zip(weights,indices)]),axis=1) if axes else np.ones(1)
        events = plan.problem.event_map.event_times(q)
        rows = q @ plan.problem.event_map.duration_slopes.T + np.diff(plan.problem.event_map.offsets)
        yield start, stop, q, events, rows, weight


@preparation_phase('quadrature_freezing')
def freeze_coordinate_rules(plan):
    """Freeze independent GL axes without materializing their Cartesian product."""
    from dataclasses import replace
    from .geometry import _legendre_rule
    rules = []
    for c,r in zip(plan.problem.coordinates,plan.rules):
        if c.role in {'integrated','transformed'} and not r.nodes:
            x,w = _legendre_rule(r.order)
            lo,hi = c.bounds
            r=replace(r,method=r.method or 'gauss_legendre',nodes=tuple((lo+hi)/2+(hi-lo)/2*x),
                      weights=tuple((hi-lo)/2*w))
        rules.append(r)
    return replace(plan,rules=tuple(rules))


def iter_blocks(plan, block_size=256):
    """Traverse conditional affine source rules with bounded live storage.

    Unit-interval rules are mapped to their actual chronological bounds. Every
    Jacobian is applied once. Impossible points have zero measure and are
    removed without calling the opaque molecular evaluator.
    """
    from math import prod
    from .model import IntegralBlock
    from .phase import scalar_factor_values
    if block_size<1:raise ValueError('block size must be positive')
    if plan.parameter_cases:
        from dataclasses import replace
        children=tuple(child for _,child in plan.parameter_cases)
        first=children[0]
        source_identity=first.resolved.identity;geometry_identity=first.integral.problem.identity
        shared=all(not child.parameter_cases and not child.resolved.node_blocks and child.integral.scalar_kernel is None
            and child.resolved.identity==source_identity
            and child.integral.problem.identity==geometry_identity
            and child.constraints==first.constraints
            and child.integral.constraints==first.integral.constraints for child in children)
        if shared:
            # Identical source measures need one bounded traversal. Vary only
            # scalar factors at each parameter, keeping molecular samples hot
            # even when the complete source grid exceeds an evaluator's cache.
            base=replace(first,integral=replace(first.integral,factors=(),coefficient=1.))
            for block in iter_blocks(base,block_size):
                for case,child in enumerate(children):
                    if child.integral.coefficient==0:continue
                    weights=block.weights*child.integral.coefficient
                    weights=weights*scalar_factor_values(child.integral.factors,block.coordinates)
                    yield replace(block,weights=weights,parameter_case=case)
            return
        for case,(_indices,child) in enumerate(plan.parameter_cases):
            for block in iter_blocks(child,block_size):
                yield replace(block,parameter_case=case)
        return
    p=plan.integral.problem;r=plan.resolved
    if plan.integral.coefficient==0:return
    if r.node_blocks and not plan.constraints and not plan.integral.factors:
        for source in r.node_blocks:
            for first in range(0,len(source.weights),block_size):
                sl=slice(first,first+block_size)
                q=source.coordinates[sl]
                yield IntegralBlock(q,p.event_map.event_times(q),source.molecular_rows[sl],source.weights[sl]*plan.integral.coefficient)
        return
    from .phase import AffineImpulseContraction
    if isinstance(plan.integral.scalar_kernel,AffineImpulseContraction):
        yield from _iter_affine_rule(r,plan.integral.scalar_kernel,block_size)
        return
    numerical={j for j,c in enumerate(p.coordinates) if c.role in {'integrated','transformed'}}
    axes=[];weights=[]
    for j,(c,rule) in enumerate(zip(p.coordinates,r.rules)):
        if j in numerical:
            if rule.nodes:
                x,w=np.asarray(rule.nodes),np.asarray(rule.weights)
            else:
                from .geometry import _legendre_rule
                nodes,weight=_legendre_rule(rule.order);lo,hi=c.bounds
                x=.5*(lo+hi)+.5*(hi-lo)*nodes;w=.5*(hi-lo)*weight
            if plan.constraints:
                lo,hi=c.bounds;x=(x-lo)/(hi-lo);w=w/(hi-lo)
            axes.append(x);weights.append(w)
        elif c.role in {'fixed','retained'}:
            axes.append(np.asarray(c.values));weights.append(np.ones(len(c.values)))
        elif c.role=='global_origin':
            axes.append(np.array([0.]));weights.append(np.array([1.]))
        else:raise ValueError('source coordinate has no numerical disposition')
    traversal=(tuple(j for j,c in enumerate(p.coordinates) if c.role not in {'integrated','transformed'})+
               tuple(j for j,_,_ in plan.constraints)) if plan.constraints else tuple(range(len(axes)))
    shape=tuple(len(axes[j]) for j in traversal);slopes=np.asarray(p.event_map.slopes)
    for first in range(0,prod(shape),block_size):
        stop=min(first+block_size,prod(shape))
        index=np.unravel_index(np.arange(first,stop),shape) if shape else ()
        q=np.empty((stop-first,len(axes)))
        for j,i in zip(traversal,index):q[:,j]=axes[j][i]
        w=np.prod(np.column_stack([weights[j][i] for j,i in zip(traversal,index)]),axis=1) if axes else np.ones(1)
        unit=q.copy()
        if plan.constraints:q[:,tuple(numerical)]=0.
        for j,matrix,rhs in plan.constraints:
            G=np.asarray(matrix);h=np.asarray(rhs)
            remainder=h[None,:]-q@G.T
            pos=G[:,j]>0;neg=G[:,j]<0
            lower=np.max(remainder[:,neg]/G[neg,j],axis=1)
            upper=np.min(remainder[:,pos]/G[pos,j],axis=1)
            width=np.maximum(upper-lower,0.)
            q[:,j]=lower+width*unit[:,j];w*=width
        t=p.event_map.event_times(q)
        rows=q@p.event_map.duration_slopes.T+np.diff(p.event_map.offsets)
        valid=(w!=0)&np.all(rows>=-1e-12,axis=1)
        for affine,lo,hi in plan.integral.constraints:
            x=affine.event_times(q).ravel();valid&=(x>=lo)&(x<=hi)
        q,t,rows,w=q[valid],t[valid],np.maximum(rows[valid],0.),w[valid]
        if not len(w):continue
        w=w.astype(complex)*plan.integral.coefficient
        w*=scalar_factor_values(plan.integral.factors,q)
        yield IntegralBlock(q,t,rows,w)


def _iter_affine_rule(resolved, optical, block_size):
    """Traverse the existing Duffy rule without a full source mesh."""
    from math import prod
    from .affine import convex_simplices
    from .geometry import _legendre_rule
    from .model import IntegralBlock
    k=len(optical.source_signs);rules=resolved.rules
    simplices=convex_simplices(np.asarray(optical.vertices))
    shape=tuple(rule.order for rule in rules)
    axes=[];weights=[]
    for j,rule in enumerate(rules):
        if j<k:
            x,w=_legendre_rule(rule.order);axes.append((x+1)/2);weights.append(w/2)
        else:axes.append(np.asarray(rule.nodes));weights.append(np.asarray(rule.weights))
    p=resolved.problem
    for simplex in simplices:
        edges=simplex[1:]-simplex[0]
        determinant=abs(np.linalg.det(edges)) if k else 1.
        if determinant==0:continue
        for first in range(0,prod(shape),block_size):
            ids=np.unravel_index(np.arange(first,min(first+block_size,prod(shape))),shape)
            u=np.column_stack([axes[j][ids[j]] for j in range(k)]) if k else np.empty((len(ids[0]),0))
            w=np.prod(np.column_stack([weights[j][ids[j]] for j in range(k)]),axis=1) if k else np.ones(len(ids[0]))
            bary=np.empty_like(u);remaining=np.ones(len(u));jacobian=np.ones(len(u))
            for j in range(k):
                bary[:,j]=remaining*u[:,j];remaining*=1-u[:,j];jacobian*=(1-u[:,j])**(k-1-j)
            q=simplex[0]+bary@edges
            coordinates=np.c_[q,axes[-1][ids[-1]]]
            rows=coordinates@p.event_map.duration_slopes.T+np.diff(p.event_map.offsets)
            if np.any(rows < -1e-12*max(1.,np.max(abs(rows),initial=0.))):
                raise ValueError('affine causal rule generated a negative duration')
            yield IntegralBlock(coordinates,p.event_map.event_times(coordinates),np.maximum(rows,0.),
                w*jacobian*determinant*weights[-1][ids[-1]])


def coordinate_rule_values(coordinate,rule):
    """Recover one frozen 1D source rule without forming a product mesh."""
    if coordinate.role in {'fixed','retained'}:
        values=np.asarray(coordinate.values);return values,np.ones(len(values))
    if coordinate.role=='global_origin':return np.array([0.]),np.array([1.])
    if rule.nodes:return np.asarray(rule.nodes),np.asarray(rule.weights)
    from .geometry import _legendre_rule
    x,w=_legendre_rule(rule.order);lo,hi=coordinate.bounds
    return .5*(lo+hi)+.5*(hi-lo)*x,.5*(hi-lo)*w


def freeze_axis_rules(plan):
    """Keep frozen one-dimensional operators, discard their product mesh."""
    from dataclasses import replace
    rules=[]
    for c,r in zip(plan.problem.coordinates,plan.rules):
        if c.role in {'integrated','transformed'} and not r.nodes:
            x,w=coordinate_rule_values(c,r);r=replace(r,method=r.method or 'gauss_legendre',nodes=tuple(x),weights=tuple(w))
        rules.append(r)
    return replace(plan,rules=tuple(rules),node_blocks=())


def materialize_source_nodes(plan,scalar_kernel=None):
    """Optional high-throughput storage of the same frozen source traversal."""
    from .phase import AffineImpulseContraction
    if not isinstance(scalar_kernel,AffineImpulseContraction):
        return freeze_nodes(plan)
    from dataclasses import replace
    parts=list(_iter_affine_rule(plan,scalar_kernel,65536))
    q=np.concatenate([b.coordinates for b in parts]);rows=np.concatenate([b.molecular_intervals for b in parts])
    weights=np.concatenate([b.weights for b in parts])
    return replace(plan,node_blocks=(TemporalNodes(q,rows,weights,candidate_count=len(rows)),))
