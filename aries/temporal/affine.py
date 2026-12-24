"""Finite affine causal domains and their frozen simplex quadrature.

These are numerical geometry operations, independent of fields and molecules.
The caller supplies physical bounds; no damping or tail window is invented here.
"""
import numpy as np


def gaussian_source_radius(tolerance, factors=1):
    """Normal-envelope support with a declared union tail probability."""
    from scipy.special import erfcinv
    probability=min(float(tolerance)**2,np.finfo(float).eps)/max(1,int(factors))
    return float(np.sqrt(2)*erfcinv(probability)),probability


def equal_affine_parameters(offset_a,slopes_a,offset_b,slopes_b,coordinates):
    """Exact equality after substituting fixed parameters, not scan values."""
    offset=float(offset_a-offset_b);delta=np.asarray(slopes_a)-slopes_b
    for j,c in enumerate(coordinates):
        if c.role=='fixed':offset+=delta[j]*c.values[0];delta[j]=0.
    return offset==0. and not np.any(delta)


def affine_causal_vertices(offsets, slopes, domains, upper_bounds=()):
    """Vertices of q in domains with 0 <= offsets+slopes@q <= upper_bounds.

    An infinite upper bound imposes no constraint. None denotes zero volume.
    One dimension is solved by interval intersection, including negative slopes.
    """
    from scipy.optimize import linprog
    from scipy.spatial import HalfspaceIntersection
    a, B = np.asarray(offsets,float), np.asarray(slopes,float)
    k = len(domains)
    if B.shape != (len(a),k):
        raise ValueError('causal offsets/slopes and coordinate domains disagree')
    upper = np.full(len(a),np.inf) if not len(upper_bounds) else np.asarray(upper_bounds,float)
    if not k:
        return np.empty((1,0)) if np.all(a>=0) and np.all(a<=upper) else None
    G, h = [], []
    for row,offset,limit in zip(B,a,upper):
        G.append(-row);h.append(offset)
        if np.isfinite(limit):G.append(row);h.append(limit-offset)
    for j,(lo,hi) in enumerate(domains):
        unit=np.eye(k)[j]
        if lo is not None and np.isfinite(lo):G.append(-unit);h.append(-lo)
        if hi is not None and np.isfinite(hi):G.append(unit);h.append(hi)
    G,h=np.asarray(G),np.asarray(h)
    zero=np.all(G==0,axis=1)
    if np.any(h[zero]<0):return None
    G,h=G[~zero],h[~zero]
    if k==1:
        lo,hi=-np.inf,np.inf
        for row,limit in zip(G[:,0],h):
            if row>0:hi=min(hi,limit/row)
            else:lo=max(lo,limit/row)
        if hi<=lo:return None
        if not np.isfinite([lo,hi]).all():
            raise ValueError('impulsive delay integral has a nonlocalized undamped direction; an ordinary finite quadrature is not defined')
        return np.array([[lo],[hi]])
    # A strictly interior point is needed by Qhull. Maximize its distance to
    # every face, using normalized inequalities for stable mixed-unit geometry.
    scale=np.linalg.norm(G,axis=1);G=G/scale[:,None];h=h/scale
    result=linprog(np.r_[np.zeros(k),-1.],A_ub=np.c_[G,np.ones(len(G))],
        b_ub=h,bounds=[(None,None)]*k+[(0,None)],method='highs')
    if result.status==2 or (result.success and result.x[-1]<=0):return None
    if not result.success:
        raise ValueError('impulsive delay integral has no bounded causal interior: '+result.message)
    # A region can have a finite inradius and still extend to infinity.
    for direction in np.r_[np.eye(k),-np.eye(k)]:
        extent=linprog(direction,A_ub=G,b_ub=h,bounds=[(None,None)]*k,method='highs')
        if extent.status==3:
            raise ValueError('impulsive delay integral has a nonlocalized undamped direction; an ordinary finite quadrature is not defined')
        if not extent.success:raise ValueError('could not bound affine causal domain: '+extent.message)
    return HalfspaceIntersection(np.c_[G,-h],result.x[:-1]).intersections


def convex_simplices(vertices):
    """Partition a full-dimensional convex body without an arity limit."""
    from scipy.spatial import ConvexHull
    vertices=np.asarray(vertices,float);k=vertices.shape[1]
    if k==0:return vertices.reshape(1,1,0)
    if k==1:return np.array([[vertices[np.argmin(vertices[:,0])],vertices[np.argmax(vertices[:,0])]]])
    if len(vertices)==k+1:return vertices[None]
    center=vertices.mean(axis=0)
    return np.array([np.vstack((center,vertices[facet])) for facet in ConvexHull(vertices).simplices])


def simplex_nodes(simplices, rules):
    """Duffy-map frozen GL rules onto each simplex, with exact Jacobians."""
    from .geometry import _legendre_rule
    k=len(rules)
    if not k:return np.empty((1,0)),np.ones(1)
    axes=[];weights=[]
    for rule in rules:
        x,w=_legendre_rule(rule.order)
        axes.append((x+1)/2);weights.append(w/2)
    grids=np.meshgrid(*axes,indexing='ij');u=np.column_stack([x.ravel() for x in grids])
    wg=np.meshgrid(*weights,indexing='ij');weight=np.prod(np.stack(wg),axis=0).ravel()
    bary=np.empty_like(u);remaining=np.ones(len(u));jacobian=np.ones(len(u))
    for j in range(k):
        bary[:,j]=remaining*u[:,j]
        remaining*=1-u[:,j]
        jacobian*=(1-u[:,j])**(k-1-j)
    points=[];quadratures=[]
    for simplex in simplices:
        edges=simplex[1:]-simplex[0]
        determinant=abs(np.linalg.det(edges))
        if determinant==0:continue
        points.append(simplex[0]+bary@edges)
        quadratures.append(weight*jacobian*determinant)
    return np.concatenate(points),np.concatenate(quadratures)


def decay_localized_vertices(offsets, slopes, domains, rates, tolerance):
    """Resolve causal support first, then truncate only infinite decay tails.

    Bounded domains and fixed durations are never clipped by a tail criterion.
    For an unbounded domain use total *physical* decay relative to its minimum,
    not separate interval cutoffs which can erase a long fixed-delay history.
    The gamma survival function accounts for polynomial shell growth in the
    number of integrated coordinates. This is the exponential-envelope policy,
    not a rigorous bound on arbitrary molecular polynomial moments.
    """
    from scipy.optimize import linprog
    from scipy.special import gammainccinv
    a,B=np.asarray(offsets,float),np.asarray(slopes,float)
    rates=np.asarray(rates,float);k=len(domains)
    if not k:return affine_causal_vertices(a,B,domains),()
    options=dict(A_ub=-B,b_ub=a,bounds=list(domains),method='highs')
    feasible=linprog(np.zeros(k),**options)
    if feasible.status==2:return None,()
    if not feasible.success:raise ValueError('cannot resolve affine impulse causality: '+feasible.message)
    unbounded=any(linprog(direction,**options).status==3 for direction in np.r_[np.eye(k),-np.eye(k)])
    if not unbounded:return affine_causal_vertices(a,B,domains),()
    decay=rates@B;origin=float(rates@a)
    minimum=linprog(decay,**options)
    if not minimum.success:raise ValueError('cannot determine physical decay on the causal impulse domain')
    lowest=max(0.,origin+float(minimum.fun))
    upper=lowest+float(gammainccinv(k,tolerance))
    vertices=affine_causal_vertices(np.r_[a,origin],np.vstack((B,decay)),domains,
        upper_bounds=(*([np.inf]*len(a)),upper))
    return vertices,(tuple(rates),lowest,upper,float(tolerance))


def localized_coordinate_bounds(offsets, slopes, domains, rates, tolerance):
    """Finite coordinate enclosures from causal support and supplied decay.

    Domain bounds may already express Gaussian localization. A decay constraint
    is added only if the physical domain has unbounded directions. An undamped
    variable bounded by the other factors is therefore entirely legitimate.
    None means an empty causal domain, not a truncated-tail exact zero.
    """
    from scipy.optimize import linprog
    from scipy.special import gammainccinv
    a,B=np.asarray(offsets,float),np.asarray(slopes,float)
    rates=np.asarray(rates,float);n=B.shape[1]
    G,h=-B,a
    options=dict(A_ub=G,b_ub=h,bounds=list(domains),method='highs')
    initial=linprog(np.zeros(n),**options)
    if initial.status==2:return None
    if not initial.success:raise ValueError('causal domain feasibility failed: '+initial.message)
    extrema=[linprog(direction,**options) for direction in np.r_[np.eye(n),-np.eye(n)]]
    if any(r.status==3 for r in extrema):
        decay=rates@B;origin=float(rates@a)
        minimum=linprog(decay,**options)
        if not minimum.success:raise ValueError('physical decay is not bounded on the causal domain')
        dimension=sum(lo is None or hi is None for lo,hi in domains)
        limit=float(minimum.fun)+float(gammainccinv(max(1,dimension),tolerance))
        options.update(A_ub=np.vstack((G,decay)),b_ub=np.r_[h,limit])
        extrema=[linprog(direction,**options) for direction in np.r_[np.eye(n),-np.eye(n)]]
    if any(r.status==3 for r in extrema):
        raise ValueError('nonlocalized temporal direction: neither Gaussian factors nor physical decay define an ordinary finite transform')
    if any(not r.success for r in extrema):raise ValueError('could not enclose the causal temporal integral')
    return tuple((float(extrema[j].fun),float(-extrema[j+n].fun)) for j in range(n))


def conditional_affine_constraints(event_map, coordinates, order, constraints=()):
    """Project future variables out of linear causal inequalities exactly.

    Fourier–Motzkin elimination yields the bounds of each chronological source
    traversal conditional on preceding variables and retained parameters. This
    is geometry prepared once, never quadrature adaptation during execution.
    """
    n=len(coordinates)
    G=list(-event_map.duration_slopes);h=list(np.diff(event_map.offsets))
    for affine,lo,hi in constraints:
        row=np.asarray(affine.slopes)[0];offset=affine.offsets[0]
        if np.isfinite(hi):G.append(row);h.append(hi-offset)
        if np.isfinite(lo):G.append(-row);h.append(offset-lo)
    for j in order:
        unit=np.eye(n)[j];lo,hi=coordinates[j].bounds
        G.extend((unit,-unit));h.extend((hi,-lo))
    G,h=np.asarray(G,float),np.asarray(h,float)
    systems=[]
    for j in reversed(order):
        systems.append((j,tuple(map(tuple,G)),tuple(h)))
        pos=G[:,j]>0;neg=G[:,j]<0;zero=G[:,j]==0
        positive=G[pos]/G[pos,j,None];hp=h[pos]/G[pos,j]
        negative=G[neg]/(-G[neg,j,None]);hn=h[neg]/(-G[neg,j])
        rows=[*G[zero]];rhs=[*h[zero]]
        for a,b in zip(positive,hp):
            rows.extend(a+negative);rhs.extend(b+hn)
        joined=np.c_[np.asarray(rows).reshape(-1,n),rhs]
        # Exact duplicates only; no tolerance-based geometry relaxation.
        joined=np.unique(joined,axis=0);G,h=joined[:,:n],joined[:,n]
    return tuple(reversed(systems))


def _traversal_candidates(event_map,order,dependencies,outer_coordinates):
    from itertools import permutations
    graph={j:set() for j in order}
    for row in event_map.duration_slopes:
        group=set(np.flatnonzero(row))&set(order)
        for j in group:graph[j]|=group-{j}
    for group in dependencies:
        group=set(group)&set(order)
        for j in group:graph[j]|=group-{j}
    greedy=tuple(sorted(order,key=lambda j:(len(graph[j]),j)))
    candidates=tuple(permutations(order)) if len(order)<=4 else (tuple(order),tuple(reversed(order)),greedy)
    outer=set(outer_coordinates)
    if outer:
        grouped=tuple(j for j in order if j in outer)+tuple(j for j in order if j not in outer)
        candidates=(grouped,)+tuple(c for c in candidates if set(c[:len(outer)])==outer)
    return tuple(dict.fromkeys(candidates))


def plan_affine_traversal(event_map,coordinates,order,source_orders,dependencies=(),constraints=(), *, outer_coordinates=()):
    """Bounded deterministic search minimizing conditional projection work.

    Exact reductions have already minimized molecular dimensionality. Traversal
    order cannot change that product budget, but can change projection fill and
    conditional-bound work substantially. Search is exhaustive only for small
    graphs; larger graphs use degree-based greedy candidates, without an arity
    limit on the integral itself.
    """
    candidates=_traversal_candidates(event_map,order,dependencies,outer_coordinates)
    best=None;failure=None
    for candidate in dict.fromkeys(candidates):
        try:systems=conditional_affine_constraints(event_map,coordinates,candidate,constraints)
        except MemoryError as exc:failure=exc;continue
        work=sum(len(G)*source_orders[j] for j,G,h in systems)
        storage=sum(len(G)*(len(coordinates)+1)*8 for j,G,h in systems)
        molecular=molecular_dependency_budget(event_map,coordinates,systems,source_orders)
        score=(molecular,work,storage,tuple(candidate))
        if best is None or score<best[0]:best=(score,systems)
    if best is None:raise failure
    return best[1],best[0][:3]



def conditional_phase_shifts(event_map,coordinates,order,phase_intervals,dependencies=(),constraints=(), *, outer_coordinates=()):
    """Enclose phases induced by the actual conditional bound substitutions.

    At each active affine face the source derivative is known. Interpolating
    between lower/upper bounds is a convex combination of those derivatives.
    Interval propagation covers every active face and every candidate order
    eligible for execution, without sampling molecular correlations.
    """
    targets=tuple(outer_coordinates);n=len(coordinates);bounds={j:[] for j in targets}
    for candidate in _traversal_candidates(event_map,order,dependencies,outer_coordinates):
        systems=conditional_affine_constraints(event_map,coordinates,candidate,constraints)
        for target in targets:
            derivative=np.zeros((n,2));seen=False
            for j,G,h in systems:
                if j==target:derivative[j]=1.;seen=True;continue
                if not seen:continue
                faces=[]
                for row in np.asarray(G):
                    if row[j]==0:continue
                    coefficient=-row/row[j];coefficient[j]=0.
                    ranges=coefficient[:,None]*derivative
                    faces.append((ranges.min(axis=1).sum(),ranges.max(axis=1).sum()))
                if faces:derivative[j]=(min(v[0] for v in faces),max(v[1] for v in faces))
            low=high=0.
            for k,(a,b) in phase_intervals.items():
                if k==target:continue
                products=np.outer((a,b),derivative[k]).ravel()
                low+=float(min(products));high+=float(max(products))
            bounds[target].append((low,high))
    return {j:(min(x[0] for x in rows),max(x[1] for x in rows)) for j,rows in bounds.items() if rows}

def molecular_dependency_budget(event_map,coordinates,systems,source_orders):
    """Propagate conditional-bound dependencies to expensive interval tuples."""
    from math import prod
    roots={j:({j} if c.role!='fixed' else set()) for j,c in enumerate(coordinates)}
    for j,G,h in systems:
        active=set(np.flatnonzero(np.any(np.asarray(G)!=0,axis=0)))-{j}
        roots[j]={j}|set().union(*(roots[k] for k in active))
    columns=np.flatnonzero(np.any(event_map.duration_slopes!=0,axis=0))
    needed=set().union(*(roots[j] for j in columns))
    return prod(source_orders[j] if j in source_orders else len(coordinates[j].values) for j in needed)


def prepare_affine_rule(optical, descriptions, interval_rates, *, tolerance, materialize=True, fixed_order=None):
    """Resolve the neutral affine-delta simplex rule from prebound spectra."""
    from dataclasses import replace
    from .model import Coordinate,CoordinateDifficulty,TemporalProblem,AffineTemporalMap
    from .resolution import resolve_temporal_plan
    from .nodes import TemporalNodes
    from .._semantic_identity import semantic_digest
    vertices=np.asarray(optical.vertices);k=len(optical.source_signs)
    n=len(optical.molecular_bounds)
    # Coordinate roles describe source integration, not the output frequencies.
    coords=[Coordinate(f'optical_delay_{j}','integrated',bounds=(float(vertices[:,j].min()),float(vertices[:,j].max()))) for j in range(k)]
    coords.append(Coordinate('detection_interval','integrated',bounds=optical.molecular_bounds[-1]))
    offsets=tuple(optical.centers.offsets)+(optical.centers.offsets[-1],)
    slopes=np.vstack((np.c_[np.asarray(optical.centers.slopes).reshape(n,k),np.zeros(n)],
                      np.r_[np.asarray(optical.centers.slopes[-1]),1.]))
    problem=TemporalProblem(tuple(coords),AffineTemporalMap(offsets,tuple(map(tuple,slopes))))
    simplices=convex_simplices(vertices)
    if fixed_order is not None:
        from .model import CoordinateRule
        resolved=resolve_temporal_plan(problem,tolerance=tolerance,materialize=False,
            fixed_rules={j:CoordinateRule(fixed_order) for j in range(len(coords))})
    else:
        ranges=np.array([(min(values),max(values)) for _,values in optical.output_axes])
        # Exact cancellation of known electronic carriers and Fourier phases must
        # precede taking a conservative envelope of the remaining simplex phases.
        differences=np.concatenate([s[:,None,:]-s[None,:,:] for s in simplices]).reshape(-1,k) if k else np.empty((1,0))
        B=np.diff(np.asarray(optical.centers.slopes).reshape(n,k),axis=0)
        duration_changes=differences@B.T
        detection_changes=differences@(np.asarray(optical.centers.slopes[-1])-optical.reference_slopes)
        difficulty={};dephasing={}
        for j,c in enumerate(coords):
            lows=[];highs=[];decays=[]
            for rates,items in zip(interval_rates,descriptions):
                rates=np.asarray(rates)
                if j<k:
                    lo=duration_changes@np.array([d.carrier for d in items[:-1]])
                    hi=lo.copy()
                    for m,d in enumerate(items[:-1]):
                        span=duration_changes[:,m,None]*np.asarray(d.residual_interval)
                        lo+=span.min(axis=1);hi+=span.max(axis=1)
                    frequency_index=0
                    for m,sign in enumerate(optical.source_signs):
                        if sign:
                            span=sign*differences[:,m,None]*ranges[frequency_index]
                            lo+=span.min(axis=1);hi+=span.max(axis=1)
                            frequency_index+=1
                    span=optical.detection_sign*detection_changes[:,None]*ranges[-1]
                    lo+=span.min(axis=1);hi+=span.max(axis=1)
                    width=c.bounds[1]-c.bounds[0]
                    lows.append(float(lo.min()/width));highs.append(float(hi.max()/width))
                    decays.append(float(np.max(np.abs(duration_changes)@rates[:-1])/width))
                else:
                    d=items[-1];freq=optical.detection_sign*ranges[-1]
                    lows.append(d.carrier+d.residual_interval[0]+freq.min())
                    highs.append(d.carrier+d.residual_interval[1]+freq.max())
                    decays.append(float(rates[-1]))
            rate=max(decays);origin=c.bounds[0]
            # Only the final duration has a context-independent scalar decay.
            # Other simplex directions retain their conditional affine factors.
            dephasing[j]=min(decays) if j==k else 0.
            # The Duffy Jacobian is an actual scalar factor, not an order multiplier.
            power = max(k-1-j, 0) if j < k else 0
            width = c.bounds[1]-origin
            difficulty[j]=CoordinateDifficulty((min(lows),max(highs)),0.,
                lambda q,rate=rate,origin=origin,power=power,width=width:
                    np.exp(-rate*(np.asarray(q)-origin)) *
                    (1-(np.asarray(q)-origin)/width)**power,
                representation='affine spectral enclosure, physical decay and Duffy Jacobian')
        resolved=resolve_temporal_plan(problem,difficulty,tolerance=tolerance,dephasing=dephasing,materialize=False)
    if not materialize:return replace(resolved,policy_identity=semantic_digest(optical.as_dict()))
    q,w=simplex_nodes(simplices,resolved.rules[:k])
    r=resolved.rules[-1];times=np.asarray(r.nodes);weights=np.asarray(r.weights)
    source=np.repeat(q,len(times),axis=0)
    coordinate=np.c_[source,np.tile(times,len(q))]
    rows=coordinate@problem.event_map.duration_slopes.T+np.diff(problem.event_map.offsets)
    scale=max(1.,float(np.max(np.abs(rows))))
    if np.any(rows < -1e-12*scale):raise ValueError('affine causal quadrature produced a negative duration')
    rows=np.maximum(rows,0.)
    product_weights=np.repeat(w,len(times))*np.tile(weights,len(q))
    for array in (coordinate,rows,product_weights):array.setflags(write=False)
    block=TemporalNodes(coordinate,rows,product_weights,candidate_count=len(rows))
    return replace(resolved,node_blocks=(block,),policy_identity=semantic_digest(optical.as_dict()))


def affine_difference_geometry(names, edges, anchor, coordinate_domains):
    """Solve affine differences b-a=offset+slope@q in one connected graph.

    Redundant declarations must agree over the entire supplied parameter
    domain. Names are labels only; this operation knows no event/field kinds.
    """
    n=len(coordinate_domains);adjacency={name:[] for name in names}
    for a,b,offset,slopes in edges:
        delta=np.r_[float(offset),np.asarray(slopes,float)]
        if delta.shape!=(n+1,):raise ValueError('affine difference dimension mismatch')
        adjacency.setdefault(a,[]).append((b,delta));adjacency.setdefault(b,[]).append((a,-delta))
    known={anchor:np.zeros(n+1)};pending=[anchor]
    while pending:
        a=pending.pop()
        for b,delta in adjacency.get(a,()):
            candidate=known[a]+delta
            if b not in known:known[b]=candidate;pending.append(b);continue
            defect=candidate-known[b];low=high=defect[0]
            for slope,domain in zip(defect[1:],coordinate_domains):
                if slope==0:continue
                lo,hi=domain
                low+=min(slope*lo,slope*hi);high+=max(slope*lo,slope*hi)
            if not np.isfinite((low,high)).all() or not np.allclose((low,high),0.,atol=1e-10,rtol=0):
                variable=any(slope!=0 and domain[0]!=domain[1]
                             for slope,domain in zip(defect[1:],coordinate_domains))
                if variable:
                    raise ValueError('dependent time differences cannot be declared as independent scan or Fourier axes; specify an independent set')
                raise ValueError('contradictory fixed time differences or physical time references')
    missing=set(names)-set(known)
    if missing:raise ValueError('unresolved relative timing for '+', '.join(sorted(missing))+
        '; connect the required observation/pulse references with time differences or explicit physical pins')
    return known


def instantaneous_word_coefficient(centers,coordinates):
    """Ordered-word coefficient for the established simultaneous-kick limit.

    Entries are affine centers of delta-supported vertices, or None for a
    continuous/observation insertion. A product of deltas at one vertex is not
    represented here and must be rejected by its physical binding.
    """
    from math import factorial
    coefficient=1.;block=0;previous=None
    for center in (*centers,None):
        same=(previous is not None and center is not None and equal_affine_parameters(
            previous.offsets[0],previous.slopes[0],center.offsets[0],center.slopes[0],coordinates))
        if same:block+=1
        else:
            coefficient/=factorial(block);block=1 if center is not None else 0
        previous=center
    return coefficient
