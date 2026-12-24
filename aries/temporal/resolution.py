"""Preparation-time resolution of transformed relative-time quadrature.

Temporal planning owns support geometry.  This pass combines that immutable
geometry with prebound numerical difficulty metadata and the policy, then
returns a concrete local Gauss--Legendre order map for execution.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
from math import prod
import time

import numpy as np
from scipy.special import roots_legendre, jv, gammaln
from .convergence import budgeted_preparation,preparation_phase

from .._semantic_identity import semantic_digest
from .geometry import (
    origin_reuse_info, relative_nodes, relative_segment_geometry,
)


@dataclass(frozen=True)
class AutomaticTemporalOrderSettings:
    gaussian_tail_probability: float = 1e-14
    phase_tolerance: float = 1e-10
    short_global_eta: float = 1e-6
    short_safety_factor: float = 1.05
    long_order_granularity: int = 8
    origin_order: int = 32
    candidate_source_orders: tuple[int, ...] = (8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32)
    source_global_eta: float = 1e-8
    source_probe_count: int = 33
    candidate_short_orders: tuple[int, ...] = (
        2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 20, 24)

    def __post_init__(self):
        candidates = tuple(int(x) for x in self.candidate_source_orders)
        if not candidates or candidates != tuple(sorted(set(candidates))) or candidates[0] < 1:
            raise ValueError('source-order candidates must be unique increasing positive integers')
        if self.source_probe_count < 3:
            raise ValueError('conditional source-weight resolution requires at least three probes')
        if self.source_global_eta <= 0 or self.phase_tolerance <= 0:
            raise ValueError('automatic temporal tolerances must be positive')


_SETTINGS = AutomaticTemporalOrderSettings()


@lru_cache(maxsize=32)
def _direct_rule(order):
    """Cached Gauss–Legendre nodes and weights."""
    nodes, weights = roots_legendre(int(order))
    for value in (nodes, weights):
        value.setflags(write=False)
    return nodes, weights


@dataclass(frozen=True)
class TemporalResolutionDiagnostics:
    mode: str
    rule: str
    invariant_segment_count: int
    varying_segment_count: int
    invariant_order: int
    varying_min_order: int
    varying_median_order: float
    varying_max_order: int
    selected_nodes: int
    uniform_baseline_nodes: int
    phase_min: float
    phase_max: float
    kappa_max: float
    planning_seconds: float
    order_map_sha256: str
    resolution_identity: str
    settings: AutomaticTemporalOrderSettings
    source_orders: tuple[int, ...] = ()
    source_order_diagnostics: tuple[dict, ...] = ()

    def as_dict(self):
        return {
            'mode': self.mode, 'rule': self.rule,
            'invariant_segment_count': self.invariant_segment_count,
            'varying_segment_count': self.varying_segment_count,
            'invariant_order': self.invariant_order,
            'varying_min_order': self.varying_min_order,
            'varying_median_order': self.varying_median_order,
            'varying_max_order': self.varying_max_order,
            'selected_nodes': self.selected_nodes,
            'uniform_baseline_nodes': self.uniform_baseline_nodes,
            'phase_min': self.phase_min, 'phase_max': self.phase_max,
            'kappa_max': self.kappa_max,
            'planning_seconds': self.planning_seconds,
            'order_map_sha256': self.order_map_sha256,
            'resolution_identity': self.resolution_identity,
            'source_orders': list(self.source_orders),
            'source_order_diagnostics': list(self.source_order_diagnostics),
            'settings': {
                **vars(self.settings),
                'candidate_short_orders': list(self.settings.candidate_short_orders),
                'candidate_source_orders': list(self.settings.candidate_source_orders),
            },
        }


def _field_carrier_slope(integrand, coordinate):
    monomials = integrand.monomials
    slope = 0.
    for event_index, factors in enumerate(monomials):
        if event_index <= coordinate:
            continue
        for width, center, carrier, phase, amp, sign in factors:
            positive = sign > 0
            slope -= (1. if positive else -1.)*carrier
    for width, center, carrier, phase, amp, sign in integrand.readout_factors:
        positive = sign > 0
        slope -= (1. if positive else -1.)*carrier
    return slope


@budgeted_preparation
@preparation_phase('quadrature_resolution')
def resolve_temporal_plan(problem, bandwidth_provider=None, *, tolerance=1e-8,
                          settings=_SETTINGS, explicit_nodes=None,
                          fixed_rules=None, materialize=True, intervals=None, dephasing=None, _allow_sinh=True, method_preferences=None):
    """Resolve mathematical coordinates in deterministic dependency order.

    Experimental affine phases, physical decay and localization initialize
    immutable rules. Advisory callback amplitudes are not sampled. The actual
    complex molecular response is assessed only by the execution layer.
    """
    from .model import CoordinateRule, ResolvedTemporalPlan
    from .nodes import freeze_nodes, freeze_coordinate_rules
    finish = freeze_nodes if materialize else freeze_coordinate_rules
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('temporal tolerance must be positive and finite')
    settings = replace(settings,
        phase_tolerance=min(settings.phase_tolerance, tolerance),
        source_global_eta=min(settings.source_global_eta, tolerance),
        short_global_eta=min(settings.short_global_eta, tolerance))
    if problem.empty_domain and fixed_rules is None:
        raise ValueError('automatic temporal resolution has an empty physical support intersection')
    rules = [CoordinateRule() for _ in problem.coordinates]
    explicit_nodes = {} if explicit_nodes is None else explicit_nodes
    automatic = any(c.role in {'integrated', 'transformed'} and j not in explicit_nodes
                    and (fixed_rules is None or j not in fixed_rules)
                    for j, c in enumerate(problem.coordinates))
    policy_identity = semantic_digest({'policy':'experiment_scalar_v1','tolerance':tolerance}) if automatic else ''
    support = None
    if problem.support_plan is not None and fixed_rules is None:
        if bandwidth_provider is None:
            raise ValueError('clipped-support automatic resolution requires prebound difficulty metadata')
        support = _SupportResolutionContext(problem, bandwidth_provider, settings)
        support.tolerance=tolerance
    for coordinate in problem.resolution_order():
        if fixed_rules is not None and coordinate in fixed_rules:
            from .model import Interval
            c=problem.coordinates[coordinate]
            if c.role in {'integrated','transformed'}:
                rules[coordinate]=plan_interval(Interval(c.label,c.bounds,role=c.role),0.,0.,tolerance,
                    fixed_rule=fixed_rules[coordinate],settings=settings)
            else:rules[coordinate]=fixed_rules[coordinate]
            continue
        if problem.coordinates[coordinate].role in {'transformed', 'integrated'}:
            if coordinate in explicit_nodes:
                nodes = np.asarray(explicit_nodes[coordinate], float)
                if nodes.ndim != 1 or len(nodes) < 2 or not np.isfinite(nodes).all() or np.any(np.diff(nodes) <= 0):
                    raise ValueError('explicit temporal nodes must be finite and strictly increasing')
                dx = np.diff(nodes)
                weights = np.r_[dx[0]/2, (dx[:-1]+dx[1:])/2, dx[-1]/2]
                rules[coordinate] = CoordinateRule(len(nodes),
                    amplitude_representation='explicit_user_grid',method='trapezoidal',selection='explicit',reason='explicit source samples with trapezoidal weights',
                    nodes=tuple(nodes), weights=tuple(weights))
                continue
            if support is not None:
                rules[coordinate] = support.resolve_coordinate(coordinate)
                continue
            from .model import CoordinateDifficulty, Interval
            if isinstance(bandwidth_provider,dict):d=bandwidth_provider.get(coordinate)
            elif bandwidth_provider is None:d=None
            else:
                d = describe_coordinate(bandwidth_provider, problem, coordinate, tuple(rules))
            if d is None:d=CoordinateDifficulty((0.,0.),0.,estimator_status='unavailable')
            lo,hi=problem.transform_phase_interval(coordinate)
            d=replace(d,phase_shift_interval=(d.phase_shift_interval[0]+lo,d.phase_shift_interval[1]+hi)) if d.encodes_residual_phase else replace(d,residual_interval=(d.residual_interval[0]+lo,d.residual_interval[1]+hi))
            oscillation=max(abs(d.carrier+d.residual_interval[0]+d.phase_shift_interval[0]),
                            abs(d.carrier+d.residual_interval[1]+d.phase_shift_interval[1]))
            c=problem.coordinates[coordinate]
            interval=(intervals or {}).get(coordinate,Interval(c.label,c.bounds))
            if interval.localization_scale is None and d.localization_scale is not None:
                interval=replace(interval,localization_scale=d.localization_scale)
            rules[coordinate]=plan_interval(interval,oscillation,(dephasing or {}).get(coordinate,0.),tolerance,
                difficulty=replace(d,context_points=()),settings=settings,_allow_sinh=_allow_sinh and (method_preferences or {}).get(coordinate)!='gauss_legendre')
    # Preserve the audited full-product resource policy in this coordinator,
    # independently of which exact optical contraction produced the intervals.
    if (_allow_sinh and any(r.method=='sinh_mapped_midpoint' and r.selection=='automatic' for r in rules)
            and prod(r.order or 1 for c,r in zip(problem.coordinates,rules)
                     if c.role in {'integrated','transformed'})>262144):
        from .. import setting
        setting.inspect_print('  Mapped tensor-product work exceeds 262144 rows; evaluating existing finite-domain rules')
        retained_fixed={j:r for j,r in (fixed_rules or {}).items()
            if not (r.method=='sinh_mapped_midpoint' and r.selection=='automatic')}
        from .model import Interval
        original_intervals=dict(intervals or {});original_dephasing=dict(dephasing or {})
        for j,rule in enumerate(rules):
            if rule.method=='sinh_mapped_midpoint' and rule.selection=='automatic':
                mapping=dict(rule.mapping_parameters)
                original_intervals.setdefault(j,Interval(problem.coordinates[j].label,
                    problem.coordinates[j].bounds,original_bounds=(mapping['lower'],np.inf),tail_omitted=True))
                original_dephasing.setdefault(j,mapping['damping_min'])
        finite=resolve_temporal_plan(problem,bandwidth_provider,tolerance=tolerance,
            settings=settings,explicit_nodes=explicit_nodes,
            fixed_rules=retained_fixed or None,materialize=materialize,intervals=original_intervals,
            dephasing=original_dephasing,_allow_sinh=False)
        return replace(finite,rules=tuple(replace(r,reason=r.reason+'; finite rule after mapped-product resource preflight')
            if r.selection=='automatic' else r for r in finite.rules))
    if support is not None:
        projected, diagnostics = support.finish()
        return finish(ResolvedTemporalPlan(problem, tuple(rules), tolerance, projected, diagnostics,
                                    policy_identity))
    return finish(ResolvedTemporalPlan(problem, tuple(rules), tolerance, problem.support_plan,
                                policy_identity=policy_identity))


def describe_coordinate(provider,problem,index,rules):
    """The same prospective metadata boundary for every preparation route."""
    from .model import CoordinateDifficulty
    from .convergence import optional_estimate
    try:
        estimate=getattr(provider,'estimate_cost',None)
        if estimate is None:return provider.describe_coordinate(problem,index,rules)
        with optional_estimate('provider_description',**estimate(problem,index,rules)):
            return provider.describe_coordinate(problem,index,rules)
    except (ValueError,ArithmeticError,MemoryError) as exc:
        return CoordinateDifficulty((0.,0.),0.,representation=str(exc),estimator_status='unavailable')


def plan_interval(interval, phase_band, dephasing, tolerance, *, difficulty=None,
                  fixed_rule=None, settings=_SETTINGS, _allow_sinh=True):
    """Select and freeze exactly one rule from scalar mathematical data.

    The coordinator supplies signed experimental phases and scalar features.
    No molecular spectral estimate is used by this initial rule selector.
    """
    from .model import CoordinateDifficulty, CoordinateRule
    from .. import setting
    if np.ndim(phase_band):
        low,high=map(float,phase_band)
        if low>high:raise ValueError('ordered experimental phase range required')
        difficulty=replace(difficulty,residual_interval=(low,high),carrier=0.,phase_shift_interval=(0.,0.)) if difficulty is not None else CoordinateDifficulty((low,high),0.)
        oscillation=max(abs(low),abs(high))
    else:oscillation=float(phase_band)
    if not np.isfinite((oscillation,dephasing,tolerance)).all() or oscillation<0 or dephasing<0 or tolerance<=0:
        raise ValueError('finite nonnegative difficulty and positive tolerance required')
    settings=replace(settings,phase_tolerance=min(settings.phase_tolerance,tolerance),
        source_global_eta=min(settings.source_global_eta,tolerance),short_global_eta=min(settings.short_global_eta,tolerance))
    if interval.role not in {'integrated','transformed'} or interval.bounds[0]==interval.bounds[1]:
        return CoordinateRule()
    if fixed_rule is not None:
        rule=replace(fixed_rule,method=fixed_rule.method or 'gauss_legendre',
                     selection=fixed_rule.selection or 'explicit',reason=fixed_rule.reason or 'supplied frozen rule')
    else:
        # Initial rules resolve the supplied experimental scalar descriptor.
        # Opaque molecular tensors are assessed only after frozen execution.
        band = ((-oscillation,oscillation) if difficulty is None else tuple(
            difficulty.carrier+difficulty.residual_interval[k]+difficulty.phase_shift_interval[k]
            for k in (0,1)))
        if difficulty is not None:
            interval=replace(interval,breakpoints=tuple(sorted(set(interval.breakpoints)|
                set(difficulty.integration_breaks))),
                localization_scale=interval.localization_scale or difficulty.localization_scale)
        rule=_experimental_rule(interval,band,dephasing,tolerance,_allow_sinh=_allow_sinh)
    if rule.order is not None and not rule.nodes:
        from .geometry import _legendre_rule
        x,w=_legendre_rule(rule.order);lo,hi=interval.bounds
        rule=replace(rule,nodes=tuple((lo+hi)/2+(hi-lo)/2*x),weights=tuple((hi-lo)/2*w))
    original=interval.original_bounds or interval.bounds
    sinh_geometry=bool(np.isfinite(original[0]) and np.isposinf(original[1]) and dephasing>0)
    setting.inspect_print(f'INTERNAL QUADRATURE {interval.label}\n'
        f'  Role: {interval.role}\n  Optical feature scale: {interval.localization_scale}\n'
        f'  Original domain: {interval.original_bounds or interval.bounds}\n'
        f'  Numerical domain: {interval.bounds}\n'
        f'  Experimental phase range: {rule.residual_interval}\n  Effective dephasing: {dephasing}\n'
        f'  Sinh geometric eligibility: {sinh_geometry}\n  Selected method: {rule.method}\n  Number of points: {rule.order}\n'
        f'  Selection reason: {rule.reason}\n  Estimator status: {rule.estimator_status}\n  Segments: {rule.segment_bounds} {rule.segment_orders}\n'
        f'  Mapping: {rule.mapping_parameters}\n  Tail omitted: {interval.tail_omitted}')
    return rule


class _SupportResolutionContext:
    """Project cheap one-coordinate experimental rules onto clipped traversal.

    The existing conditional support executor retains exact causal bounds.
    Its uniform local GL representation uses the sum of feature-panel orders;
    no downstream scalar integral or Cartesian probe grid is constructed here.
    """
    def __init__(self,problem,channels,settings):
        self.problem=problem;self.plan=problem.support_plan
        self.channels=channels;self.settings=settings;self.started=time.perf_counter()
        self.rules={}

    def resolve_coordinate(self,coordinate):
        from .model import Interval,CoordinateRule
        c=self.problem.coordinates[coordinate]
        if c.role not in {'integrated','transformed'}:return CoordinateRule()
        lo,hi=self.problem.transform_phase_interval(coordinate)
        carriers=[_field_carrier_slope(item,coordinate) for item in self.channels]
        rates=[item.interval_dephasing[coordinate] for item in self.channels if item.interval_dephasing]
        widths=[f[0] for item in self.channels for factors in (*item.monomials,item.readout_factors) for f in factors]
        interval=Interval(c.label,c.bounds,localization_scale=min(widths) if widths else None)
        band=(lo+min(carriers,default=0.),hi+max(carriers,default=0.))
        rule=plan_interval(interval,band,max(rates,default=0.),self.problem_tolerance)
        # This established support traversal applies one GL order to every
        # affine smooth segment, rather than using rectangular fixed panels.
        x,w=_direct_rule(rule.order);a,b=c.bounds
        rule=replace(rule,nodes=tuple((a+b)/2+(b-a)*x/2),weights=tuple((b-a)*w/2),
            segment_bounds=(),segment_orders=(),segment_methods=(),method='conditional_gauss_legendre',
            reason='experimental phase/features; existing clipped affine GL traversal')
        self.rules[coordinate]=rule
        return rule

    @property
    def problem_tolerance(self):return self.tolerance

    def finish(self):
        original=self.plan.transformed_observation
        orders=tuple(self.rules[j].order if j in self.rules else n for j,n in enumerate(original.interval_orders))
        identity=semantic_digest({'experimental_orders':orders,'windows':original.event_windows})
        transformed=replace(original,interval_orders=orders,segment_orders=(),segment_methods=(),resolution_identity=identity)
        self.plan=replace(self.plan,transformed_observation=transformed)
        last=self.rules[max(self.rules)]
        diagnostic=TemporalResolutionDiagnostics('experimental_scalar','conditional_gauss_legendre',0,0,
            last.order,last.order,float(last.order),last.order,None,None,*last.residual_interval,last.kappa_max,
            time.perf_counter()-self.started,hashlib.sha256(np.asarray(orders,dtype='<i8').tobytes()).hexdigest(),
            identity,self.settings,source_orders=orders[:-1])
        return self.plan,diagnostic


def _experimental_rule(interval, phase_band, dephasing, tolerance, *, _allow_sinh=True):
    """Cheap elementary calibration on one mathematical interval.

    Sampled scalar errors are initialization evidence, never a molecular or
    continuous-frequency certificate. Weights contain the measure only.
    """
    from .model import CoordinateRule,CoordinateDifficulty
    lo,hi=interval.bounds
    low,high=map(float,phase_band)
    if low>high or not np.isfinite((low,high,dephasing)).all():
        raise ValueError('finite ordered experimental phase range required')
    if not np.isfinite((lo,hi)).all():
        if _allow_sinh and np.isfinite(lo) and np.isposinf(hi) and dephasing>0:
            from .sinh import resolve_sinh_rule
            return replace(resolve_sinh_rule(CoordinateDifficulty((low,high),0.,
                representation='experimental exponential probes'),lower=lo,
                damping=(dephasing,),tolerance=tolerance,phase_interval=(low,high)),
                estimator_status='inconclusive',estimator_note='scalar initialization only; molecular convergence unverified')
        raise ArithmeticError('unresolved original domain: finite enclosure or positive physical decay required')
    length=hi-lo
    fractions=np.r_[np.linspace(0.,1.,17),.137,.293,.419,.613,.887]
    nu=np.unique(np.r_[low+(high-low)*fractions, [0.] if low<=0<=high else []])
    orders_to_try = (8,12,16,24,32,48,64,96,128,192,256)
    edges={lo,hi,*[v for v in interval.breakpoints if lo<v<hi]}
    scale=interval.localization_scale
    if scale is not None:
        if interval.localization_center is None:
            count=max(1,int(np.ceil(length/(4*scale))))
            edges.update(np.linspace(lo,hi,count+1))
        else:
            edges.update(interval.localization_center+scale*v for v in (-8,-4,-2,-1,0,1,2,4,8)
                         if lo<interval.localization_center+scale*v<hi)
    if dephasing:
        edges.update(lo+v/dephasing for v in (1,2,4,8,16,32,64,128) if lo+v/dephasing<hi)
    # Bounded phase panels avoid giant dense rules and large scalar workspaces.
    panels=[];edges=sorted(edges);phase=max(abs(low),abs(high))
    envelope=-np.expm1(-dephasing*length)/dephasing if dephasing else length
    # For a truncated Laplace integral, the zero-frequency envelope can
    # dwarf the response at large detuning. Bound the smallest probe scale
    # using |1-exp((-gamma+i*nu)*L)| >= 1-exp(-gamma*L).
    probe_scale = envelope
    if dephasing > 0 and interval.tail_omitted and interval.original_bounds and np.isposinf(interval.original_bounds[1]):
        probe_scale *= dephasing / np.hypot(dephasing, phase)
    for a,b in zip(edges,edges[1:]):
        # Positive GL weights and |exp(i nu t)|=1 bound the entire scalar
        # panel defect by 2*length*decay. Keep distant tail panels, but do not
        # subdivide a provably negligible exponential probe for its phase.
        negligible=2*(b-a)*np.exp(-dephasing*(a-lo))<=tolerance*probe_scale/(len(edges)-1)
        count=1 if negligible else max(1,int(np.ceil((b-a)*phase/128)))
        bounds=np.linspace(a,b,count+1);panels.extend(zip(bounds,bounds[1:]))
    def exact(L):
        z=-dephasing+1j*nu
        return np.divide(np.expm1(z*L),z,out=np.full(z.shape,L,dtype=complex),where=z!=0)
    nodes=[];weights=[];orders=[];defects=[]
    for a,b in panels:
        L=b-a;ref=exact(L);decay=np.exp(-dephasing*(a-lo))
        for order in orders_to_try:
            x,w=_direct_rule(order);t=L*(1+x)/2;q=L*w/2
            defect=float(np.max(abs(q@np.exp(t[:,None]*(-dephasing+1j*nu))-ref)))*decay/probe_scale
            if scale is not None and interval.localization_center is None:
                # The pulse center may move with another integration variable.
                # A nearly stationary carrier alone cannot resolve its envelope.
                from scipy.special import ndtr
                centers = L * fractions
                ref_mass = ndtr((L-centers)/scale) - ndtr(-centers/scale)
                sample = q @ np.exp(-.5*((t[:, None]-centers)/scale)**2)
                defect = max(defect, float(np.max(abs(
                    sample/(scale*np.sqrt(2*np.pi)) - ref_mass))))
            if defect<=tolerance/len(panels):break
        else:raise ArithmeticError('experimental scalar GL ladder exhausted; resolution not reduced')
        nodes.extend(a+t);weights.extend(q);orders.append(order);defects.append((order,defect))
    segmented=len(panels)>1
    rule=CoordinateRule(len(nodes),nodes=tuple(nodes),weights=tuple(weights),
        carrier=0.,residual_interval=(low,high),kappa_max=phase*length,
        method='segmented_gauss_legendre' if segmented else 'gauss_legendre',selection='automatic',
        segment_bounds=tuple(panels) if segmented else (),segment_orders=tuple(orders) if segmented else (),
        segment_methods=('gauss_legendre',)*len(panels) if segmented else (),defects=tuple(defects),
        reason='experimental signed exponential calibration and known optical features',
        amplitude_representation='experimental scalar geometry',
        estimator_status='inconclusive',estimator_note='sampled scalar error/envelope; molecular convergence unverified',
        error_scope='finite numerical domain scalar initialization; molecular, optical and domain errors assessed separately')

    # A whole-panel GL rule can be cheaper than unconditional feature panels.
    # Test the known scalar Gaussian family directly, without evaluating W.
    # A spacing check prevents accepting a rule that simply misses its feature.
    if segmented and not interval.breakpoints:
        from scipy.special import ndtr
        centers=(np.array([]) if scale is None else np.array([interval.localization_center-lo]) if interval.localization_center is not None
                 else length*fractions)
        if np.all((centers>=0)&(centers<=length)):
            z=-dephasing+1j*nu
            with np.errstate(over='ignore',invalid='ignore',under='ignore'):
                for n in (8,12,16,24,32,48,64,96,128):
                    if n>=rule.order:break
                    x,w=_direct_rule(n);t=length*(x+1)/2;q=length*w/2
                    if scale is not None and np.max(np.diff(np.r_[0.,t,length]))>2*scale:continue
                    exponential=q@np.exp(t[:,None]*z)
                    defect=float(np.max(abs(exponential-exact(length))))/probe_scale
                    for center in centers:
                        def moment(zz):
                            return scale*np.sqrt(2*np.pi)*np.exp(zz*center+.5*(scale*zz)**2)*(                                ndtr((length-center-scale*scale*zz)/scale)-ndtr((-center-scale*scale*zz)/scale))
                        reference=moment(z);norm=float(moment(-dephasing).real)
                        if not np.isfinite(reference).all() or not np.isfinite(norm) or norm<=0:
                            defect=np.inf;break
                        actual=(q*np.exp(-.5*((t-center)/scale)**2))@np.exp(t[:,None]*z)
                        defect=max(defect,float(np.max(abs(actual-reference)))/norm)
                    if defect<=tolerance:
                        rule=replace(rule,order=n,nodes=tuple(lo+t),weights=tuple(q),segment_bounds=(),segment_orders=(),segment_methods=(),
                            method='gauss_legendre',defects=((n,defect),),
                            reason=('experimental exponential and Gaussian-family scalar calibration; whole-panel GL uses fewer nodes' if scale is not None else
                                'experimental exponential scalar calibration; whole-panel GL uses fewer nodes'))
                        break
    return rule
