"""Empirical complex-tensor assessment of immutable frozen temporal plans.

The callback executes an existing plan. No molecular, quantum or measurement
operation is implemented here. Agreement is evidence, never a universal bound.
"""
from dataclasses import dataclass,replace,asdict
from math import prod,ceil
from contextlib import contextmanager
from contextvars import ContextVar
import os
import time
from functools import wraps
import numpy as np


_execution_budget=ContextVar('temporal_execution_budget',default=None)
_planning_budget=ContextVar('temporal_planning_budget',default=None)


class OptionalEstimateLimit(ArithmeticError):
    """Optional preparation exhausted its evidence budget, not the integral."""


@contextmanager
def planning_budget():
    """One deterministic optional-work policy per preparation."""
    existing=_planning_budget.get()
    if existing is not None:
        yield existing;return
    def limit(name,default):
        value=int(os.environ.get(name,default))
        if value<1:raise ValueError(f'{name} must be positive')
        return value
    ledger=dict(work=0,probes=0,reference_nodes=0,
        work_limit=limit('ARIES_TEMPORAL_ESTIMATOR_WORK',256_000_000),
        # Weighted one-dimensional families use many cheap scalar rows. The
        # contour/output-dependent work limits remain independent.
        probe_limit=limit('ARIES_TEMPORAL_ESTIMATOR_PROBES',16_000_000),
        reference_limit=limit('ARIES_TEMPORAL_REFERENCE_NODES',524288),
        column_limit=limit('ARIES_TEMPORAL_IMPORTANCE_COLUMNS',256),
        operations={})
    from .._semantic_identity import semantic_digest
    ledger['policy_identity']=semantic_digest({k:v for k,v in ledger.items() if k.endswith('_limit')})
    token=_planning_budget.set(ledger)
    try:yield ledger
    finally:_planning_budget.reset(token)


def planning_record(ledger=None):
    ledger=_planning_budget.get() if ledger is None else ledger
    from copy import deepcopy
    return {} if ledger is None else deepcopy(ledger)


def preparation_phase(kind):
    """Owner-recorded inclusive stage timing; no extra numerical operations."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args,**kwargs):
            ledger=_planning_budget.get()
            if ledger is None:return function(*args,**kwargs)
            entry=ledger.setdefault('stages',{}).setdefault(kind,dict(calls=0,seconds=0.))
            entry['calls']+=1;started=time.perf_counter()
            try:return function(*args,**kwargs)
            finally:entry['seconds']+=time.perf_counter()-started
        return wrapped
    return decorate


def budgeted_preparation(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        with planning_budget() as ledger:
            try:result=function(*args,**kwargs)
            except Exception as exc:
                if not hasattr(exc,'planning_work'):exc.planning_work=planning_record(ledger)
                raise
            return replace(result,planning_work=planning_record(ledger)) if hasattr(result,'planning_work') else result
    return wrapped


@contextmanager
def optional_estimate(kind, *, probes=0,columns=1,panels=1,terms=1,reference_nodes=0,workspace=0):
    """Reserve the actual algorithm's prospective scalar work before allocation."""
    with planning_budget() as ledger:
        work=int(probes)*int(columns)*int(panels)*int(terms)
        count=int(probes)*int(columns)
        entry=ledger['operations'].setdefault(kind,dict(calls=0,skipped=0,work=0,probes=0,
            reference_nodes=0,seconds=0.,maximum_workspace=0,maximum_columns=0))
        entry['maximum_workspace']=max(entry['maximum_workspace'],int(workspace))
        entry['maximum_columns']=max(entry['maximum_columns'],int(columns))
        if (ledger['work']+work>ledger['work_limit'] or
            ledger['probes']+count>ledger['probe_limit'] or
            ledger['reference_nodes']+reference_nodes>ledger['reference_limit'] or
            columns>ledger['column_limit']):
            entry['skipped']+=1
            raise OptionalEstimateLimit(f'optional {kind} skipped by work preflight: '
                f'work={work}, probes={count}, columns={columns}, reference_nodes={reference_nodes}, workspace={workspace}')
        ledger['work']+=work;ledger['probes']+=count;ledger['reference_nodes']+=reference_nodes
        entry['calls']+=1;entry['work']+=work;entry['probes']+=count;entry['reference_nodes']+=reference_nodes
        start=time.perf_counter()
        try:yield
        finally:entry['seconds']+=time.perf_counter()-start


def reserve_molecular(rows):
    """Cooperative preflight, called before an existing evaluator launches work."""
    ledger=_execution_budget.get()
    if ledger is not None:
        if (ledger['molecular_budget'] is not None and
                ledger['reserved_molecular_rows']+rows>ledger['molecular_budget']):
            raise MemoryError(f'molecular work reservation exceeds remaining budget: next={rows}, '
                f"reserved={ledger['reserved_molecular_rows']}, budget={ledger['molecular_budget']}")
        ledger['reserved_molecular_rows']+=rows


def preflight_sources(plans):
    """Reject a provably unaffordable rectangular traversal before callbacks.

    Conditional/parameter families retain incremental preflight: an upper row
    estimate is not an exact lower cost. Callers supply actual traversals.
    """
    ledger=_execution_budget.get()
    if ledger is None or not plans:return
    if any(p.parameter_cases or p.inner_coordinates or p.constraints for p in plans):return
    rows=sum(p.estimated_rows for p in plans)
    from .partition import source_rows_bound
    bounded=[source_rows_bound(p) for p in plans]
    if bounded and bounded[0] is not None:rows=sum(bounded)
    if (ledger['source_budget'] is not None and
            rows+ledger['source_rows']>ledger['source_budget']):
        evidence=NumericalEvidence('resource_limit',
            f'complete rectangular source traversal exceeds remaining budget before callbacks: '
            f"required={rows}, visited={ledger['source_rows']}, budget={ledger['source_budget']}",
            plans[0].resolved.tolerance,0.)
        raise ConvergenceLimit(evidence,plan=plans[0])


@contextmanager
def execution_budget():
    """One measured work ledger across a calculation's coherent history groups."""
    existing=_execution_budget.get()
    if existing is not None:
        yield existing;return
    def limit(name):
        raw=os.environ.get(name)
        if raw is None:return None
        value=int(raw)
        if value<1:raise ValueError(f'{name} must be a positive integer')
        return value
    ledger=dict(source_rows=0,molecular_evaluations=0,reserved_molecular_rows=0,
        # Work is measured and reported, but is not capped by an arbitrary
        # process-wide default. Explicit operator limits remain available.
        source_budget=limit('ARIES_TEMPORAL_MAX_SOURCE_ROWS'),
        molecular_budget=limit('ARIES_TEMPORAL_MAX_MOLECULAR_ROWS'))
    token=_execution_budget.set(ledger)
    try:yield ledger
    finally:_execution_budget.reset(token)


def budgeted_execution(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        with execution_budget():return function(*args,**kwargs)
    return wrapped


@dataclass(frozen=True)
class NumericalEvidence:
    status: str
    reason: str
    requested_relative: float
    absolute_tolerance: float | tuple
    plans: tuple = ()
    comparisons: tuple = ()
    measured_work: tuple = ()
    certified_error: None = None
    domain_assessment: str = 'physical domain unchanged'
    optical_assessment: str = 'no deferred external integral'

    def as_dict(self):return asdict(self)


class ConvergenceLimit(ArithmeticError):
    """Last evaluated tensor and evidence survive an unsuccessful assessment."""
    def __init__(self,evidence,value=None,plan=None):
        super().__init__(evidence.reason)
        self.evidence=evidence;self.last_value=value;self.last_plan=plan
        self.classification='resource_limitation' if evidence.status=='resource_limit' else 'numerical_limitation'
        self.preparation_stage='numerical_convergence_assessment'
        first=plan[0] if isinstance(plan,tuple) else plan
        if first is not None:self.temporal_integral=first.original_integral or first.integral


def needs_assessment(plan):
    """Identify weak estimates for diagnostics and execution grouping only.

    ``estimated`` describes a surrogate result, not a molecular certificate.
    ``assess(..., verify=True)`` still explicitly checks such frozen plans.
    """
    if isinstance(plan,tuple):return any(needs_assessment(p) for p in plan)
    return any(needs_assessment(p) for _,p in plan.parameter_cases) if plan.parameter_cases else any(
        r.estimator_status not in {'available', 'estimated'} for r in plan.resolved.rules)


def numerical_coordinates(plan):
    if isinstance(plan,tuple):
        return tuple((k,j) for k,p in enumerate(plan) for j in numerical_coordinates(p))
    return tuple(j for j,c in enumerate(plan.integral.problem.coordinates)
                 if c.role in {'integrated','transformed'})


def refine(plan,coordinate):
    """Increase one source rule without changing factors, domains or outputs."""
    if isinstance(plan,tuple):
        k,j=coordinate;return tuple(refine(p,j) if i==k else p for i,p in enumerate(plan))
    if plan.parameter_cases:
        cases=tuple((i,refine(p,coordinate)) for i,p in plan.parameter_cases)
        rules=list(plan.resolved.rules);rules[coordinate]=cases[0][1].resolved.rules[coordinate]
        return replace(plan,parameter_cases=cases,resolved=replace(plan.resolved,rules=tuple(rules),node_blocks=()),
                       estimated_rows=sum(p.estimated_rows for _,p in cases))
    from .sinh import sinh_midpoint
    from .resolution import _direct_rule
    j=coordinate;r=plan.resolved.rules[j];c=plan.integral.problem.coordinates[j]
    order=max(r.order+4,int(ceil(r.order*1.5)))
    if r.method=='sinh_mapped_midpoint':
        order=2*r.order;m=dict(r.mapping_parameters)
        x,w=sinh_midpoint(order,m['cutoff'],m['beta'],lower=m['lower'])
        new=replace(r,order=order,nodes=tuple(x),weights=tuple(w))
    elif r.method=='trapezoidal':
        # Midpoint insertion is genuinely nested for this explicit grid.
        old=np.asarray(r.nodes);x=np.sort(np.r_[old,(old[1:]+old[:-1])/2])
        dx=np.diff(x);w=np.r_[dx[0]/2,(dx[:-1]+dx[1:])/2,dx[-1]/2]
        new=replace(r,order=len(x),nodes=tuple(x),weights=tuple(w))
    else:
        bounds=r.segment_bounds or (c.bounds,);orders=r.segment_orders or (r.order,)
        nodes=[];weights=[];refined=[]
        for (lo,hi),n in zip(bounds,orders,strict=True):
            n=max(n+4,int(ceil(n*1.5)));x,w=_direct_rule(n)
            nodes.extend((lo+hi)/2+(hi-lo)/2*x);weights.extend((hi-lo)/2*w);refined.append(n)
        new=replace(r,order=len(nodes),nodes=tuple(nodes),weights=tuple(weights),
            segment_orders=tuple(refined) if len(bounds)>1 else (),
            segment_methods=('gauss_legendre',)*len(bounds) if len(bounds)>1 else (),
            method='segmented_gauss_legendre' if len(bounds)>1 else 'gauss_legendre')
    rules=list(plan.resolved.rules);rules[j]=new
    resolved=replace(plan.resolved,rules=tuple(rules),node_blocks=())
    count=prod(len(c.values) if c.role in {'fixed','retained'} else (r.order or 1)
               for c,r in zip(resolved.problem.coordinates,resolved.rules))
    return replace(plan,resolved=resolved,estimated_rows=count,
        operations=plan.operations+(('frozen_rule_refinement',(j,r.order,new.order,plan.identity)),))


def resource_estimate(plan):
    """Count source rows across histories and parameter cases."""
    if isinstance(plan, tuple):
        return dict(source_rows=sum(resource_estimate(p)['source_rows'] for p in plan))
    if plan.parameter_cases:
        return resource_estimate(tuple(p for _, p in plan.parameter_cases))
    return dict(source_rows=plan.estimated_rows)


@budgeted_execution
def assess(plan,evaluate, *, tolerance=None,absolute_tolerance=None,verify=False,
           max_source_rows=None,max_passes=8):
    """Return (complex tensor, frozen plan, evidence, accumulated callback work).

    Callback: evaluate(plan) -> (complex ndarray, measured-work dict). The
    default component criterion is atol=0 (no invented dimensional floor),
    plus rtol*max(abs(old_k),abs(new_k)), independently for each element. Callers
    with dimensional absolute knowledge can supply atol explicitly. No global
    strongest-band normalization or artificial relative denominator is used.
    """
    if max_source_rows is None:
        ledger=_execution_budget.get()
        max_source_rows=(ledger['source_budget'] if ledger is not None else
            (int(os.environ['ARIES_TEMPORAL_MAX_SOURCE_ROWS'])
             if 'ARIES_TEMPORAL_MAX_SOURCE_ROWS' in os.environ else None))
        if max_source_rows is not None and max_source_rows<1:
            raise ValueError('ARIES_TEMPORAL_MAX_SOURCE_ROWS must be positive')
    first=plan[0] if isinstance(plan,tuple) else plan
    tol=first.resolved.tolerance if tolerance is None else tolerance
    atol=np.asarray(0. if absolute_tolerance is None else absolute_tolerance,float)
    if not np.isfinite(tol) or tol<=0 or not np.isfinite(atol).all() or np.any(atol<0):
        raise ValueError('positive finite relative and nonnegative finite absolute tolerances required')
    def frozen_absolute(v):return tuple(frozen_absolute(x) for x in v) if isinstance(v,list) else float(v)
    absolute_record=frozen_absolute(atol.tolist())
    identities=[];comparisons=[];work=[];visited=0;last=None;current=plan
    from collections import OrderedDict
    values=OrderedDict()
    def identity(p):return tuple(identity(x) for x in p) if isinstance(p,tuple) else p.identity
    def evidence(status,reason):
        from .. import setting
        domain=domain_assessment(current)
        optical=optical_assessment(current)
        setting.inspect_print('EXECUTION AND CONVERGENCE\n'
            f'  Quadrature assessment: {status}: {reason}\n'
            f'  Optical integration assessment: {optical}\n  Domain assessment: {domain}')
        return NumericalEvidence(status,reason,tol,absolute_record,tuple(identities),tuple(comparisons),
            tuple({k:v for k,v in item.items() if isinstance(v,(int,float,str,bool))} for item in work),
            domain_assessment=domain,optical_assessment=optical)
    def execute(p):
        nonlocal visited
        key=identity(p)
        if key in values:
            values.move_to_end(key);identities.append(key)
            value,stats=values[key]
            cached={k:0 if isinstance(v,(int,float)) else set() if isinstance(v,set) else {} if isinstance(v,dict) else v
                    for k,v in stats.items()}
            cached.update(source_rows=0,molecular_evaluations=0,frozen_result_cache_hits=1)
            work.append(cached)
            return value
        estimate=resource_estimate(p)
        prospective=getattr(evaluate,'estimate_work',None)
        proposed={} if prospective is None else prospective(p)
        source_rows=proposed.get('source_rows',estimate['source_rows'])
        from .partition import source_rows_bound
        partition_rows=source_rows_bound(p)
        if partition_rows is not None:source_rows=min(source_rows,partition_rows)
        if int(source_rows)!=source_rows or source_rows<0:
            raise ValueError('callback source-work estimate must be a nonnegative integer')
        if (max_source_rows is not None and visited+source_rows>max_source_rows):
            raise ConvergenceLimit(evidence('resource_limit',
                f'frozen-plan budget exceeded before execution: {estimate}; visited {visited} source rows'),last,current)
        ledger=_execution_budget.get()
        if (ledger is not None and ledger['source_budget'] is not None and
                ledger['source_rows']+source_rows>ledger['source_budget']):
            raise ConvergenceLimit(evidence('resource_limit',f"calculation source budget exceeded before frozen execution: {ledger}, candidate {estimate}"),last,current)
        before_reserved=0 if ledger is None else ledger['reserved_molecular_rows']
        if prospective is not None:
            if (ledger is not None and
                    ledger['molecular_budget'] is not None and
                    before_reserved+proposed.get('molecular_evaluations',0)>ledger['molecular_budget']):
                raise ConvergenceLimit(evidence('resource_limit',f'callback work preflight exceeds remaining budget: {proposed}'),last,current)
        try:value,stats=evaluate(p)
        except MemoryError as exc:
            raise ConvergenceLimit(evidence('resource_limit',str(exc)),last,current) from exc
        value=np.asarray(value,complex)
        if ledger is not None:
            ledger['source_rows']+=int(stats.get('source_rows',estimate['source_rows']))
            measured=int(stats.get('molecular_evaluations',stats.get('evaluated_rows',0)))
            ledger['molecular_evaluations']+=measured
            ledger['reserved_molecular_rows']+=max(0,measured-(ledger['reserved_molecular_rows']-before_reserved))
            if (ledger['molecular_budget'] is not None and
                    ledger['reserved_molecular_rows']>ledger['molecular_budget']):
                raise ConvergenceLimit(evidence('resource_limit','calculation molecular work budget exhausted; last complete tensor retained'),value,p)
        if not np.isfinite(value).all():
            raise ConvergenceLimit(evidence('inconclusive','nonfinite complex tensor'),value,p)
        visited+=int(stats.get('source_rows',estimate['source_rows']))
        identities.append(identity(p));work.append(stats)
        values[key] = (value, stats)
        if len(values) > max_passes:
            values.popitem(last=False)
        return value
    last=execute(plan)
    if verify and has_deferred_optical(current):
        # Residual external-time integration is refined with identical internal
        # rules. Molecular caches can reuse every tuple; this comparison is
        # recorded separately from molecular quadrature and domain errors.
        for _ in range(max_passes):
            candidate=refine_optical(current)
            value=execute(candidate)
            threshold=atol+tol*np.maximum(abs(last),abs(value))
            difference=abs(value-last);ok=bool(np.all(difference<=threshold))
            comparisons.append(dict(coordinate='optical',passed=ok,previous=identity(current),
                refined=identity(candidate),maximum_absolute_difference=float(difference.max(initial=0))))
            current,last=candidate,value
            if ok:break
        else:raise ConvergenceLimit(evidence('tolerance_not_established','independent optical refinement exhausted its pass budget'),last,current)
    def analytically_resolved(p):
        if isinstance(p,tuple):return all(analytically_resolved(q) for q in p)
        if p.parameter_cases:return all(analytically_resolved(q) for _,q in p.parameter_cases)
        return p.integral.coefficient==0 or not numerical_coordinates(p) and not has_deferred_optical(p)
    if analytically_resolved(current):
        return last,current,evidence('exact','all temporal measures eliminated analytically or proven zero'),tuple(work)
    if not verify:
        return last,current,evidence('a_priori_estimate','frozen explicit/cheap-estimate rule; complete-tensor convergence not independently certified'),tuple(work)
    coordinates=numerical_coordinates(current)
    if not coordinates:
        return last,current,evidence('empirical_convergence' if has_deferred_optical(current) else 'exact','no unresolved internal numerical coordinates; external assessment recorded separately'),tuple(work)
    pending=coordinates
    for _ in range(max_passes):
        failed=[]
        for j in pending:
            try:candidate=refine(current,j)
            except MemoryError as exc:
                raise ConvergenceLimit(evidence('resource_limit',str(exc)),last,current) from exc
            if identity(candidate)==identity(current):
                raise ConvergenceLimit(evidence('inconclusive','refinement produced an identical frozen rule'),last,current)
            value=execute(candidate)
            if value.shape!=last.shape:
                raise ConvergenceLimit(evidence('inconclusive','callback changed the complex tensor axes between frozen rules'),last,current)
            threshold=atol+tol*np.maximum(abs(last),abs(value))
            difference=abs(value-last);ok=bool(np.all(difference<=threshold))
            comparisons.append(dict(coordinate=j,maximum_absolute_difference=float(difference.max(initial=0)),
                maximum_criterion_ratio=float(np.max(np.divide(difference,threshold,out=np.where(difference==0,0.,np.inf),where=threshold>0))),
                passed=ok,previous=identity(current),refined=identity(candidate)))
            if not ok:
                current,last=candidate,value;failed.append(j)
        if not failed:
            if pending!=coordinates:
                pending=coordinates  # final audit in the accepted coupled chart
            else:
                joint=current
                try:
                    for j in coordinates:joint=refine(joint,j)
                except MemoryError as exc:
                    raise ConvergenceLimit(evidence('resource_limit',str(exc)),last,current) from exc
                value=execute(joint)
                difference=abs(value-last);threshold=atol+tol*np.maximum(abs(last),abs(value))
                ok=bool(np.all(difference<=threshold))
                comparisons.append(dict(coordinate='joint',passed=ok,previous=identity(current),
                    refined=identity(joint),maximum_absolute_difference=float(difference.max(initial=0))))
                if ok:
                    if not np.any(last) and not np.any(value):
                        raise ConvergenceLimit(evidence('inconclusive',
                            'sampled-zero tensor on independent grids does not establish an exact zero'),last,current)
                    return last,current,evidence('empirical_convergence','componentwise and joint frozen-rule agreement; not a rigorous tensor bound'),tuple(work)
                current,last=joint,value;pending=coordinates
        else:pending=tuple(failed)
    raise ConvergenceLimit(evidence('tolerance_not_established','complex tensor refinement exhausted its pass budget'),last,current)


def domain_assessment(plan):
    """Grid agreement never certifies an omitted infinite-domain tail."""
    if isinstance(plan,tuple):return '; '.join(sorted(set(domain_assessment(p) for p in plan)))
    if plan.parameter_cases:return '; '.join(sorted(set(domain_assessment(p) for _,p in plan.parameter_cases)))
    omitted=plan.integral.tail_estimates or any(not step.exact for step in plan.integral.preparation_history)
    return ('approximate localization; quadrature agreement applies only to the numerical domain; '
            'opaque molecular tail not bounded') if omitted else 'physical domain unchanged'


def optical_assessment(plan):
    if isinstance(plan,tuple):return '; '.join(sorted(set(optical_assessment(p) for p in plan)))
    if plan.parameter_cases:return '; '.join(sorted(set(optical_assessment(p) for _,p in plan.parameter_cases)))
    kernel=plan.integral.scalar_kernel
    from .weight import OpticalWeight
    return ('deferred scalar quadrature; optical refinement available with explicit verification; '
            f'local maximum error estimate {kernel._work["maximum_error_estimate"] if kernel._work["evaluations"] else "not evaluated"}') if isinstance(kernel,OpticalWeight) and not kernel.analytical else 'analytical or specialized scalar contraction; see kernel evidence'


def expand_domain(plan,factor=2.):
    """Create a new frozen enclosure within the original physical domain.

    This is an empirical domain check, not an error bound. A declared physical
    finite domain is never enlarged. Coordinate changes require re-preparation
    from the original integral rather than guessing a chart correspondence.
    """
    if not np.isfinite(factor) or factor<=1:raise ValueError('domain expansion factor must exceed one')
    if isinstance(plan,tuple):return tuple(expand_domain(p,factor) for p in plan)
    if plan.parameter_cases:raise ValueError('expand individual conditional plans in their original affine charts')
    p=plan.integral.problem;coordinates=list(p.coordinates);changed=False
    for step in plan.integral.preparation_history:
        if step.exact or step.kind in {'declared_finite_source_grid','declared_numerical_domains','empirical_domain_expansion'} or step.input_problem.event_map!=p.event_map or len(step.input_problem.coordinates)!=len(coordinates):continue
        for j,(old,new) in enumerate(zip(step.input_problem.coordinates,step.output_problem.coordinates)):
            if not old.bounds or not new.bounds or coordinates[j].role not in {'integrated','transformed'}:continue
            lo,hi=coordinates[j].bounds;width=hi-lo
            a=max(old.bounds[0],lo-(factor-1)*width) if lo>old.bounds[0] else lo
            b=min(old.bounds[1],hi+(factor-1)*width) if hi<old.bounds[1] else hi
            if (a,b)!=(lo,hi):coordinates[j]=replace(coordinates[j],bounds=(a,b));changed=True
    if not changed:return plan
    from .integral import prepare
    from .model import CoordinateRule,TemporalPreparationStep
    new_problem=replace(p,coordinates=tuple(coordinates))
    integral=replace(plan.integral,problem=new_problem,preparation_history=plan.integral.preparation_history+(
        TemporalPreparationStep('empirical_domain_expansion',p,new_problem,exact=False),))
    fixed={j:CoordinateRule(max(16,r.order or 1),selection='automatic',estimator_status='inconclusive',
        estimator_note='new empirical domain enclosure requires full complex tensor assessment',
        error_scope='domain expansion is not a quadrature certificate') for j,(c,r) in enumerate(zip(coordinates,plan.resolved.rules))
        if c.role in {'integrated','transformed'}}
    return replace(prepare(integral,tolerance=plan.resolved.tolerance,fixed_rules=fixed),
        original_integral=plan.original_integral)


def has_deferred_optical(plan):
    if isinstance(plan,tuple):return any(has_deferred_optical(p) for p in plan)
    if plan.parameter_cases:return any(has_deferred_optical(p) for _,p in plan.parameter_cases)
    from .weight import OpticalWeight
    return isinstance(plan.integral.scalar_kernel,OpticalWeight) and bool(plan.integral.scalar_kernel.external) and not plan.integral.scalar_kernel.analytical


def refine_optical(plan):
    """Refine optical work only; preserve every frozen molecular quadrature."""
    if isinstance(plan,tuple):return tuple(refine_optical(p) for p in plan)
    if plan.parameter_cases:
        return replace(plan,parameter_cases=tuple((i,refine_optical(p)) for i,p in plan.parameter_cases))
    if not has_deferred_optical(plan):return plan
    return replace(plan,integral=replace(plan.integral,scalar_kernel=plan.integral.scalar_kernel.refined()))
