"""Affine scalar factors, frozen causal traversal, and tensor accumulation.

Molecular tensors are opaque samples supplied by the caller. Neither their
implementation nor laboratory optical contractions belong to this module.
"""
from dataclasses import replace
from math import prod
import numpy as np
from .model import (AffineTemporalMap,TemporalProblem,ResolvedTemporalPlan,TemporalIntegral,
                    GaussianFactor,ExponentialFactor,DeltaFactor,QuadraticFactor,IntegralPlan,IntegralBlock)
from .resolution import resolve_temporal_plan,describe_coordinate
from .reduction import reduce_integral,factor_dependencies,localize_gaussian_domain
from .nodes import iter_blocks
from .transforms import accumulate


class UnboundedTemporalDomain(ArithmeticError):
    """The available factors do not establish a finite integration domain."""


def affine_difficulty(problem, interval_bands, interval_rates):
    """Push prebound interval spectra/decay through an affine substitution.

    This combines scalar carrier phases before resolution; no molecular or
    field implementation is inspected. The weight is a cheap importance probe,
    not an a posteriori molecular error certificate.
    """
    from .model import CoordinateDifficulty
    slopes=problem.event_map.duration_slopes;bands=np.asarray(interval_bands)
    rates=np.asarray(interval_rates);difficulty={}
    for j,c in enumerate(problem.coordinates):
        if c.role not in {'transformed','integrated'}:continue
        spans=slopes[:,j,None]*bands
        low=float(spans.min(axis=1).sum());high=float(spans.max(axis=1).sum())
        rate=float(rates@slopes[:,j])
        def weight(q,rate=rate,origin=c.bounds[0] if rate>=0 else c.bounds[1]):
            q=np.asarray(q)
            return np.exp(-rate*(q-origin))
        difficulty[j]=CoordinateDifficulty((low,high),0.,weight,
            representation='affine opaque interval spectrum and decay')
    return difficulty



from .convergence import budgeted_preparation


@budgeted_preparation
def prepare(integral, difficulty_provider=None, *, tolerance=1e-8, fixed_rules=None, optimize=True, resolved=None, explicit_grid=None, quadrature=None, strict_quadrature=False):
    """Prepare once for execution and inspection; preserve the binding on failure."""
    original_integral=integral
    requests={}
    if quadrature is not None:
        requests=dict(quadrature)
    try:
        if explicit_grid is not None:
            if fixed_rules is not None or resolved is not None:
                raise ValueError('explicit grids and supplied frozen rules cannot be combined')
            from .reduction import orient_half_lines
            from .model import CoordinateRule,TemporalPreparationStep
            integral,_,_=reduce_integral(integral,optimize=optimize)
            integral,_=localize_gaussian_domain(integral,tolerance)
            integral,_=orient_half_lines(integral)
            numerical=[j for j,c in enumerate(integral.problem.coordinates) if c.role in {'integrated','transformed'}]
            if len(numerical)!=1:
                raise ValueError('time_max/time_points needs exactly one unresolved causal source coordinate; use source_order for multiple physical domains')
            j=numerical[0];c=integral.problem.coordinates[j]
            if not c.bounds or c.bounds[0]!=0 or not np.isposinf(c.bounds[1]):
                raise ValueError('time_max/time_points requires one causal half-line after exact constraints; use source_order for finite or ambiguous domains')
            end,count=explicit_grid
            if count!=int(count):raise ValueError('explicit grid point count must be integral')
            count=int(count)
            if end<=0 or count<2:raise ValueError('explicit source grid requires positive endpoint and at least two points')
            x=np.linspace(0.,end,count);w=np.full(count,end/(count-1));w[[0,-1]]*=.5
            before=integral.problem;coordinates=list(before.coordinates);coordinates[j]=replace(c,bounds=(0.,end))
            after=replace(before,coordinates=tuple(coordinates))
            integral=replace(integral,problem=after,preparation_history=integral.preparation_history+(
                TemporalPreparationStep('declared_finite_source_grid',before,after,exact=False),))
            fixed_rules={j:CoordinateRule(count,nodes=tuple(x),weights=tuple(w),method='trapezoidal',selection='explicit',reason='declared causal source grid')}
            difficulty_provider=None
        plan=_prepare(integral,difficulty_provider,tolerance=tolerance,fixed_rules=fixed_rules,
                      optimize=optimize,resolved=resolved,quadrature_requests=requests,strict_quadrature=strict_quadrature)
    except (ValueError, ArithmeticError, MemoryError) as exc:
        if not hasattr(exc,'temporal_integral'):
            exc.temporal_integral=integral
            exc.preparation_stage='temporal_preparation'
        raise
    from .. import setting
    setting.inspect_print('EXECUTION PREPARATION\n'
        f'  Numerical source rows (upper bound): {plan.estimated_rows}\n'
        f'  Frozen plan: {plan.identity}\n'
        '  Quadrature assessment: preparation only; no molecular evaluations performed')
    return replace(plan,original_integral=original_integral)


def _prepare(integral, difficulty_provider=None, *, tolerance=1e-8, fixed_rules=None, optimize=True, resolved=None, quadrature_requests=None, strict_quadrature=False):
    """Freeze one numerical rule and choose dependency-based traversal.

    Pure integrated event variables with one unit event slope are traversed
    conditionally between pinned affine events. Other coordinates form the
    external rectangular rule. No output-frequency grid enters source work.
    """
    original=integral.problem
    quadrature_requests=quadrature_requests or {}
    # Explicit numerical prescriptions disable optional chart changes and
    # implicit localization; exact delta/origin reductions remain available.
    if quadrature_requests and fixed_rules is None:fixed_rules={}
    original_domains=[c.bounds for c in original.coordinates]
    for step in integral.preparation_history:
        if (step.kind in {'domain_localization','damped_half_line_localization'} and step.input_problem.event_map==original.event_map
                and len(step.input_problem.coordinates)==len(original.coordinates)):
            for j,c in enumerate(step.input_problem.coordinates):
                if c.bounds and not np.isfinite(c.bounds).all():original_domains[j]=c.bounds
    # A delta can consume a Fourier source measure while its frequency output
    # remains. Bind that output as a retained scalar parameter, using the same
    # exact reduction and frozen executor; never sample a delta or use output
    # frequencies as integration nodes. The ordinary vectorized Fourier path
    # is unchanged whenever integrated coordinates localize all deltas.
    delta=tuple(f for f in integral.factors if isinstance(f,DeltaFactor))
    transformed=tuple((j,c) for j,c in enumerate(original.coordinates) if c.role=='transformed')
    integrated=tuple(j for j,c in enumerate(original.coordinates) if c.role in {'integrated','global_origin'})
    if resolved is None and integral.scalar_kernel is None and integral.coefficient!=0 and delta and transformed:
        matrix=np.asarray([f.argument.slopes[0] for f in delta])
        active=integrated+tuple(j for j,_ in transformed)
        rank=lambda indices: np.linalg.matrix_rank(matrix[:,indices]) if indices else 0
        if rank(integrated)<len(delta) and rank(active)==len(delta):
            from itertools import product
            from .model import Coordinate
            axes=integral.output_axes or tuple((c.output_label or c.label,c.values) for c in original.coordinates
                if c.role in {'retained','transformed'})
            labels=tuple(c.output_label or c.label for _,c in transformed)
            coordinates=tuple(replace(c,role='integrated',values=(),frequency_range=(),output_label=None)
                              if c.role=='transformed' else c for c in original.coordinates)
            problem=replace(original,coordinates=coordinates,transform_slopes=())
            offsets=np.asarray(integral.fourier_offsets or (0.,)*len(transformed))
            precision=np.asarray(integral.frequency_precision or tuple((0.,)*len(transformed) for _ in transformed))
            cases=[]
            for indices in product(*(range(len(c.values)) for _,c in transformed)):
                omega=np.array([c.transform_sign*c.values[i] for (_,c),i in zip(transformed,indices,strict=True)])
                factors=integral.factors+tuple(ExponentialFactor(AffineTemporalMap((0.,),(row,)),-1j*value)
                    for row,value in zip(original.transform_slopes,omega,strict=True))
                coefficient=integral.coefficient*np.exp(1j*(omega@offsets)-.5*omega@precision@omega)
                child=replace(integral,problem=problem,factors=factors,coefficient=coefficient,
                    output_axes=tuple(a for a in axes if a[0] not in labels),fourier_offsets=(),frequency_precision=())
                cases.append((indices,prepare(child,difficulty_provider,tolerance=tolerance,
                    fixed_rules=fixed_rules,optimize=optimize,
                    quadrature=quadrature_requests,
                    strict_quadrature=strict_quadrature)))
            parameters=tuple(Coordinate(label,'retained',values=c.values) for label,(_,c) in zip(labels,transformed,strict=True))
            plan=retained_plan(cases,parameters,axes)
            return replace(plan,operations=plan.operations+(('delta_fourier_parameters',labels),))
    if resolved is not None and integral.scalar_kernel is not None:
        # Reuse already frozen analytic/affine reductions. In particular their
        # source rules and common-origin quotient must not be resolved twice.
        if resolved.problem != original:raise ValueError('resolved integral geometry differs')
        count=(sum(len(b.weights) for b in resolved.node_blocks) if resolved.node_blocks else
               prod(r.order or len(c.values) or 1 for c,r in zip(original.coordinates,resolved.rules)))
        return IntegralPlan(integral,resolved,(),(),
            (('reuse_frozen_rule',True),('reduced_scalar_kernel',None if integral.scalar_kernel is None else type(integral.scalar_kernel).__name__),
             ('frequency_reuse',True)),count)
    integral,reductions,kept=reduce_integral(integral,optimize=optimize and not quadrature_requests) if resolved is None else (integral,(),tuple(range(len(original.coordinates))))
    if quadrature_requests:
        from .quadrature import apply_domains
        quadrature_requests={j:quadrature_requests[k] for j,k in enumerate(kept) if k in quadrature_requests}
        integral=apply_domains(integral,quadrature_requests)
    if resolved is None and optimize and fixed_rules is None and integral.coefficient!=0:
        from .weight import defer_external_integral
        integral,external=defer_external_integral(integral,tolerance=tolerance*.1,
            interval_decay=getattr(difficulty_provider,'interval_decay',()))
        if external:
            kept=tuple(k for j,k in enumerate(kept) if j not in external)
            reductions+=(('lazy_external_weight',external),)
    flips={}
    substitution=None
    if resolved is None and fixed_rules is None and integral.coefficient!=0:
        # Keep the established Gaussian/affine localization and importance
        # chart when real quadratic envelopes remain. Linear damped charts
        # can first prove endpoint bounds and reflect left half-lines exactly.
        from .reduction import orient_half_lines,combined_decay_geometry,independent_durations
        precision,_,_=combined_decay_geometry(integral)
        if not np.any(precision):
            integral,substitution=independent_durations(integral)
            if substitution is None:
                integral,localization=localize_gaussian_domain(integral,tolerance)
                reductions+=localization
                integral,flips=orient_half_lines(integral)
                if flips:
                    integral,substitution=independent_durations(integral)
    if isinstance(difficulty_provider,dict):
        difficulty_provider={j:difficulty_provider[k] for j,k in enumerate(kept) if k in difficulty_provider}
        for j,endpoint in flips.items():
            if j not in difficulty_provider:continue
            d=difficulty_provider[j];original_weight=d.weight
            difficulty_provider[j]=replace(d,carrier=-d.carrier,
                residual_interval=(-d.residual_interval[1],-d.residual_interval[0]),
                phase_shift_interval=(-d.phase_shift_interval[1],-d.phase_shift_interval[0]),
                weight=None if original_weight is None else lambda x,w=original_weight,a=endpoint:w(a-np.asarray(x)),
                integration_breaks=tuple(sorted(endpoint-v for v in d.integration_breaks)))
    if substitution is not None:
        reductions += (('independent_durations', True),)
        estimate = getattr(difficulty_provider, 'estimate_durations', None)
        if estimate is not None:
            result = estimate(integral, tolerance)
            if result is not None:
                integral, resolved, details = result
                reductions += details
        for k, coordinate in zip(kept, integral.problem.coordinates):
            original_domains[k] = coordinate.bounds
        if isinstance(difficulty_provider, dict):
            # Signed phase intervals transform linearly. Custom sampled
            # weights in the old variables cannot be reused on the new axes.
            T = np.asarray(substitution.slopes)
            before = difficulty_provider
            from .model import CoordinateDifficulty
            difficulty_provider = {}
            for j,c in enumerate(integral.problem.coordinates):
                if c.role not in {'integrated','transformed'}:
                    continue
                interval = np.zeros(2)
                for k,d in before.items():
                    band = d.carrier + np.asarray(d.residual_interval) + d.phase_shift_interval
                    interval += np.sort(T[k,j] * band)
                difficulty_provider[j] = CoordinateDifficulty(tuple(interval), 0.,
                    constant_weight=True, representation='physical duration phase range')
    sinh_candidates={}
    decay_localized=set()
    if (not strict_quadrature and resolved is None and integral.coefficient!=0 and (fixed_rules is None or
            any(c.role in {'integrated','transformed'} and c.bounds and
                not np.isfinite(c.bounds).all() for c in integral.problem.coordinates))):
        # Preserve exact reductions first. Prove decay on the complete causal
        # recession cone; conditional domains retain their existing traversal.
        # Decay in opaque propagation is planning metadata, never a new factor.
        rates=np.asarray(getattr(difficulty_provider,'interval_decay',()),float)
        from .reduction import positive_recession_decay,combined_decay_geometry
        recession_coordinates=list(integral.problem.coordinates)
        for j,c in enumerate(recession_coordinates):
            if j>=len(kept) or j in flips:continue
            domain=original_domains[kept[j]]
            if c.role in {'integrated','transformed'} and domain and not np.isfinite(domain).all():
                recession_coordinates[j]=replace(c,bounds=domain)
        recession_integral=replace(integral,problem=replace(integral.problem,coordinates=tuple(recession_coordinates)))
        coercive=positive_recession_decay(recession_integral,rates)
        precision,decay_vector,decay_constant=combined_decay_geometry(integral,rates)
        unsafe_quadratic_offset=(np.any(precision) and (decay_constant!=0 or np.any(decay_vector<0) or
            any(decay_vector[j]!=0 for j,c in enumerate(integral.problem.coordinates) if c.role in {'retained','fixed'})))
        reductions+=((('sinh_recession_decay' if fixed_rules is None else 'exponential_recession_decay'),
            'strict positive decay proved' if coercive else 'not proved; retain generic preparation'),)
        slopes=integral.problem.event_map.duration_slopes
        coordinates=list(integral.problem.coordinates)
        for j,c in enumerate(coordinates):
            domain=original_domains[kept[j]] if j<len(kept) and j not in flips else c.bounds
            if (not coercive or unsafe_quadratic_offset or c.role not in {'integrated','transformed'} or not c.bounds
                    or not domain or not np.isfinite(domain[0]) or not np.isposinf(domain[1])
                    or not np.any(slopes[:,j]) or np.any(slopes[:,j]<0)
                    or any((a.slopes[0][j]>0 and np.isfinite(hi)) or
                           (a.slopes[0][j]<0 and np.isfinite(lo))
                           for a,lo,hi in integral.constraints)):
                continue
            damping=float(decay_vector[j])
            if np.any(precision[:,j]) or damping<=0:continue
            cutoff=(c.bounds[1]-c.bounds[0] if np.isfinite(c.bounds).all() else
                    -np.log(min(.01,tolerance*.02)**2)/damping)
            decay_localized.add(j)
            if fixed_rules is None:sinh_candidates[j]=(c.bounds[0],damping)
            coordinates[j]=replace(c,bounds=(c.bounds[0],c.bounds[0]+cutoff))
        if decay_localized:
            from .model import TemporalPreparationStep
            before=integral.problem;after=replace(before,coordinates=tuple(coordinates))
            step=TemporalPreparationStep('damped_half_line_localization',before,after,exact=False,
                details=(('criterion','scalar exponential envelope; opaque tensor bound unavailable'),))
            integral=replace(integral,problem=after,preparation_history=integral.preparation_history+((step,) if before!=after else ()))
    if resolved is None and integral.coefficient!=0 and not strict_quadrature:
        decay=getattr(difficulty_provider,'interval_decay',())
        from .model import FourierWindowFactor
        if any(isinstance(f,FourierWindowFactor) for f in integral.factors) and any(
                c.bounds and not np.isfinite(c.bounds).all() for c in integral.problem.coordinates):
            from .reduction import localize_affine_factors
            integral,localization=localize_affine_factors(integral,
                decay or (0.,)*(len(integral.problem.event_map.offsets)-1),tolerance,
                preserve_analytic_origin=False)
            reductions+=localization
        # Mapped bounds already use the combined scalar + opaque decay. A
        # second cap from opaque-decay metadata alone would shorten the rule
        # inconsistently (and can ignore a cancelling scalar exponential).
        if len(decay) and not decay_localized and any(c.bounds and not np.isfinite(c.bounds).all()
                         for c in integral.problem.coordinates):
            from .reduction import localize_affine_factors
            integral,localization=localize_affine_factors(integral,decay,tolerance)
            reductions+=localization
        integral,localization=localize_gaussian_domain(integral,tolerance)
        reductions+=localization
    if fixed_rules is not None:fixed_rules={j:fixed_rules[k] for j,k in enumerate(kept) if k in fixed_rules}
    problem=integral.problem
    from .quadrature import resolve_requests
    requests=quadrature_requests
    requested_rules,method_preferences=resolve_requests(problem,requests,strict=strict_quadrature)
    if requested_rules:fixed_rules={**(fixed_rules or {}),**requested_rules}
    if integral.coefficient==0:
        from .model import CoordinateRule
        rules=tuple(CoordinateRule(1,nodes=(0.,),weights=(0.,)) if c.role in {'integrated','transformed'}
                    else CoordinateRule() for c in problem.coordinates)
        exact=(original.empty_domain or any(k in {'inconsistent_delta','exact_empty_causal_domain','zero_scalar_factor'} for k,_ in reductions))
        return IntegralPlan(integral,resolved if resolved is not None else ResolvedTemporalPlan(problem,rules,tolerance),(),(),
                            reductions+((('exact_zero' if exact else 'zero_scalar_weight'),True),),0)
    # Physical decay remains advisory resolution metadata when its domain is
    # already finite too. It is never multiplied into the stored measure.
    physical_decay=np.zeros(len(problem.coordinates))
    interval_rates=tuple(getattr(difficulty_provider,'interval_decay',()))
    if interval_rates:physical_decay+=np.asarray(interval_rates)@problem.event_map.duration_slopes
    for f in integral.factors:
        if isinstance(f,ExponentialFactor):physical_decay+=float(np.real(f.rate))*np.asarray(f.argument.slopes)[0]
    inner=[];events=[]
    for j,c in enumerate(problem.coordinates):
        if c.role != 'integrated':continue
        column=np.asarray(problem.event_map.slopes)[:,j]
        rows=np.flatnonzero(column)
        if len(rows)==1:
            inner.append(j);events.append(int(rows[0]))
    order=np.argsort(events)
    inner=tuple(inner[j] for j in order);events=tuple(events[j] for j in order)
    if (difficulty_provider is not None and not isinstance(difficulty_provider,dict)
            and not any(problem.dependencies)):
        difficulty_provider={j:describe_coordinate(difficulty_provider,problem,j,{})
            for j,c in enumerate(problem.coordinates) if c.role in {'integrated','transformed'}}
    if resolved is None and any(c.role in {'integrated','transformed'} and not np.isfinite(c.bounds).all()
            for c in problem.coordinates):
        raise UnboundedTemporalDomain('temporal source localization is not established: a convergence prescription or '
            'additional numerical coverage/difficulty information is required; the original integral is retained')
    if difficulty_provider is None and resolved is None:
        from .model import CoordinateDifficulty
        difficulty_provider={j:CoordinateDifficulty((0.,0.),0.,constant_weight=True)
            for j,c in enumerate(problem.coordinates) if c.role in {'integrated','transformed'}}
    if isinstance(difficulty_provider,dict):
        # Combine the molecular carrier with all scalar phases, including
        # the stationary reference that cancels the absolute energy origin.
        difficulty_provider=dict(difficulty_provider)
        for j,d in difficulty_provider.items():
            carrier=0.
            for f in integral.factors:
                if isinstance(f,GaussianFactor):carrier-=f.carrier*f.argument.slopes[0][j]
                elif isinstance(f,ExponentialFactor):carrier-=complex(f.rate).imag*f.argument.slopes[0][j]
                elif isinstance(f,QuadraticFactor):carrier+=complex(f.linear[j]).imag
            from .reduction import combined_decay_geometry
            precision,_,_=combined_decay_geometry(integral)
            curvature=float(precision[j,j])
            scale=d.localization_scale or (1/np.sqrt(curvature) if curvature>0 else None)
            d=replace(d,carrier=d.carrier+carrier,localization_scale=scale)
            c=problem.coordinates[j]
            breaks=list(d.integration_breaks)
            # Split where a moving causal boundary crosses a Gaussian center
            # or support endpoint. A long delay must not hide a narrow CDF
            # onset from a decay-only source importance estimate.
            slopes=np.asarray(problem.event_map.slopes)
            for event,variable in zip(events,inner):
                if j==variable:continue
                pins=[k for k in range(len(slopes)) if k not in events]
                adjacent=([max(k for k in pins if k<event)] if any(k<event for k in pins) else [])
                adjacent+=([min(k for k in pins if k>event)] if any(k>event for k in pins) else [])
                for pinned in adjacent:
                    delta=slopes[event]-slopes[pinned];delta=delta.copy();delta[variable]=0.
                    if not delta[j]:continue
                    offset=problem.event_map.offsets[event]-problem.event_map.offsets[pinned]
                    extrema=[offset]
                    for k,other in enumerate(problem.coordinates):
                        if k==j or delta[k]==0:continue
                        domain=other.bounds if other.bounds else (min(other.values),max(other.values))
                        extrema=[a+delta[k]*v for a in extrema for v in domain]
                    for a in extrema:
                        for v in (*problem.coordinates[variable].bounds,0.):
                            point=-(a+v)/delta[j]
                            if c.bounds[0]<point<c.bounds[1]:breaks.append(point)
            difficulty_provider[j]=replace(d,integration_breaks=tuple(sorted(set(breaks))))
    from .weight import OpticalWeight
    if isinstance(integral.scalar_kernel,OpticalWeight):
        from .optical import ExperimentalWeightProvider
        from .model import CoordinateDifficulty
        descriptors=difficulty_provider if isinstance(difficulty_provider,dict) else {}
        descriptors={j:descriptors.get(j,CoordinateDifficulty((0.,0.),0.,estimator_status='unavailable',
            representation='experimental scalar geometry'))
            for j,c in enumerate(problem.coordinates) if c.role in {'integrated','transformed'}}
        spans=tuple((min(values),max(values)) for _,values in integral.output_axes)
        combined=ExperimentalWeightProvider(integral.scalar_kernel,spans,base=descriptors)
        difficulty_provider={j:combined.describe_coordinate(problem,j,{}) for j in descriptors}
    phase_outer=tuple(sinh_candidates)
    if phase_outer and isinstance(difficulty_provider,dict):
        from .affine import conditional_phase_shifts
        order=tuple(j for j,c in enumerate(problem.coordinates) if c.role in {'integrated','transformed'} and j not in inner)+inner
        bands={}
        for j,d in difficulty_provider.items():
            lo,hi=problem.transform_phase_interval(j)
            extra=d.phase_shift_interval if d.encodes_residual_phase else (0.,0.)
            bands[j]=(d.carrier+d.residual_interval[0]+extra[0]+lo,d.carrier+d.residual_interval[1]+extra[1]+hi)
        shifts=conditional_phase_shifts(problem.event_map,problem.coordinates,order,bands,
            tuple(factor_dependencies(f) for f in integral.factors),integral.constraints,outer_coordinates=phase_outer)
        for j,(lo,hi) in shifts.items():
            d=difficulty_provider[j]
            if d.encodes_residual_phase:
                difficulty_provider[j]=replace(d,phase_shift_interval=(d.phase_shift_interval[0]+lo,d.phase_shift_interval[1]+hi))
            else:difficulty_provider[j]=replace(d,residual_interval=(d.residual_interval[0]+lo,d.residual_interval[1]+hi))
        reductions+=(('conditional_phase_shifts',tuple(sorted(shifts.items()))),)
    if sinh_candidates:
        from .resolution import plan_interval
        from .model import CoordinateDifficulty, Interval
        fixed_rules={} if fixed_rules is None else dict(fixed_rules)
        for j,(lower,damping) in sinh_candidates.items():
            d=(difficulty_provider[j] if isinstance(difficulty_provider,dict) else
               describe_coordinate(difficulty_provider,problem,j,{}) if difficulty_provider is not None else
               CoordinateDifficulty((0.,0.),0.,constant_weight=True,estimator_status='unavailable'))
            lo,hi=problem.transform_phase_interval(j)
            if d.encodes_residual_phase:
                d=replace(d,phase_shift_interval=(d.phase_shift_interval[0]+lo,d.phase_shift_interval[1]+hi))
            else:d=replace(d,residual_interval=(d.residual_interval[0]+lo,d.residual_interval[1]+hi))
            phase=max(abs(d.carrier+d.residual_interval[0]+d.phase_shift_interval[0]),
                      abs(d.carrier+d.residual_interval[1]+d.phase_shift_interval[1]))
            fixed_rules[j]=plan_interval(Interval(problem.coordinates[j].label,problem.coordinates[j].bounds,
                original_bounds=(lower,np.inf),tail_omitted=True,localization_scale=d.localization_scale),phase,damping,tolerance,
                difficulty=replace(d,context_points=()))

        if fixed_rules:
            reductions+=(('sinh_half_line_coordinates',tuple(fixed_rules)),)
        else:fixed_rules=None
    # A reversed duration grows towards the right endpoint. Its normalized
    # exponential has the same GL defect as the reflected decaying probe.
    # Use a symmetric phase envelope so no left-tail panels are discarded.
    if resolved is None and np.any(physical_decay < 0):
        for j in np.flatnonzero(physical_decay < 0):
            if problem.coordinates[j].role not in {'integrated', 'transformed'}:
                continue
            if isinstance(difficulty_provider, dict) and j in difficulty_provider:
                d = difficulty_provider[j]
                lo, hi = d.residual_interval
                difficulty_provider[j] = replace(d, residual_interval=(
                    lo + physical_decay[j], hi - physical_decay[j]))
    if resolved is None:
        resolved=resolve_temporal_plan(problem,difficulty_provider,tolerance=tolerance,
                                       fixed_rules=fixed_rules,materialize=False,
                                       dephasing={j:max(0.,float(v)) for j,v in enumerate(physical_decay)},
                                       method_preferences=method_preferences)
    if integral.coefficient==0:
        return IntegralPlan(integral,resolved,(),(),reductions+(('exact_zero',True),),0)
    count=prod(len(c.values) if c.role in {'fixed','retained'} else (r.order or 1)
               for c,r in zip(problem.coordinates,resolved.rules))
    dependencies=tuple(factor_dependencies(f) for f in integral.factors)
    molecular=tuple(int(j) for j in np.flatnonzero(np.any(problem.event_map.duration_slopes!=0,axis=0)))
    operations=reductions+(('molecular_dependencies',molecular),('factor_dependencies',dependencies),
                ('conditional_coordinates',inner),('frequency_reuse',True),
                ('quadrature_prescription','explicit_frozen_rules' if fixed_rules is not None and not sinh_candidates else 'difficulty_selected_rules'),
                ('error_scope','scalar-envelope tails and empirical defects, not an opaque-tensor error bound'))
    if integral.tail_estimates:operations+=(('supplied_tail_estimates',integral.tail_estimates),)
    from .affine import plan_affine_traversal,molecular_dependency_budget
    order=tuple(j for j,c in enumerate(problem.coordinates)
                if c.role in {'transformed','integrated'} and j not in inner)+inner
    domains=[(0.,0.) if c.role=='global_origin' else c.bounds if c.bounds else (min(c.values),max(c.values)) for c in problem.coordinates]
    minimum=np.diff(problem.event_map.offsets)+sum(
        np.minimum(problem.event_map.duration_slopes[:,j]*lo,
                   problem.event_map.duration_slopes[:,j]*hi) for j,(lo,hi) in enumerate(domains))
    rectangular=(not integral.constraints and np.all(minimum>=0))
    orders={j:resolved.rules[j].order for j in order}
    if rectangular:constraints=();cost=(molecular_dependency_budget(problem.event_map,problem.coordinates,(),orders),0,0)
    else:constraints,cost=plan_affine_traversal(problem.event_map,problem.coordinates,order,
        {j:resolved.rules[j].order for j in order},dependencies,integral.constraints,
        outer_coordinates=phase_outer)
    if rectangular:
        inner=events=()
        operations=tuple((k,() if k=='conditional_coordinates' else v) for k,v in operations)
    operations+=(('domain','rectangular' if rectangular else 'conditional_affine'),)
    molecular_rows=cost[0]
    outputs=prod(len(c.values) for c in problem.coordinates if c.role in {'retained','transformed'})
    operations+=(('cost',(('molecular_rows_upper_bound',molecular_rows),('source_rows',count),
                         ('output_points',outputs),('conditional_bound_work',cost[1]),('constraint_bytes',cost[2]))),
                 ('integration_order',tuple(j for j,_,_ in constraints)))
    return IntegralPlan(integral,resolved,inner,events,operations,count,constraints)


def retained_plan(cases, parameters, output_axes):
    """Freeze conditional rules under discrete retained output parameters.

    Cases share opaque molecular evaluators; only their numerical domains/rules
    differ. No source mesh is materialized across the parameter product.
    """
    from .model import CoordinateRule
    if not cases:raise ValueError('a retained plan needs at least one conditional rule')
    if any(child.parameter_cases for _,child in cases):
        from .model import Coordinate
        names=[c.label for c in parameters]
        extra=tuple(name for name,_ in output_axes if name not in names and any(
            name in [child.integral.output_axes[j][0] for j in child.parameter_axes] for _,child in cases))
        combined=tuple(parameters)+tuple(Coordinate(name,'retained',values=dict(output_axes)[name]) for name in extra)
        flattened=[]
        for indices,child in cases:
            if child.integral.coefficient==0:continue
            if not child.parameter_cases:
                raise ValueError('conditional scalar plans must share their output parameterization')
            child_names=tuple(child.integral.output_axes[j][0] for j in child.parameter_axes)
            for child_indices,leaf in child.parameter_cases:
                assignments=dict(zip(names,indices,strict=True));assignments.update(zip(child_names,child_indices,strict=True))
                flattened.append((tuple(assignments[c.label] for c in combined),leaf))
        return retained_plan(flattened,combined,output_axes)
    cases=_share_scalar_sources(cases)
    first=cases[0][1];p=first.integral.problem
    coordinates=p.coordinates+tuple(parameters)
    event=AffineTemporalMap(p.event_map.offsets,tuple(tuple(row)+(0.,)*len(parameters) for row in p.event_map.slopes))
    problem=replace(p,coordinates=coordinates,event_map=event,dependencies=(),
        transform_slopes=tuple(tuple(row)+(0.,)*len(parameters) for row in p.transform_slopes))
    resolved=ResolvedTemporalPlan(problem,first.resolved.rules+(CoordinateRule(),)*len(parameters),first.resolved.tolerance)
    integral=TemporalIntegral(problem,output_axes=tuple(output_axes))
    labels=[name for name,_ in output_axes]
    axes=tuple(labels.index(c.label) for c in parameters)
    frozen=[]
    for indices,plan in cases:
        # Rectangular rules contain all nodes/weights in their 1D records. Keep
        # only those rules, not a separate full mesh for every retained value.
        from .nodes import freeze_axis_rules
        plan=replace(plan,resolved=freeze_axis_rules(plan.resolved))
        frozen.append((tuple(int(index) for index in indices),plan))
    return IntegralPlan(integral,resolved,(),(),
        (('retained_parameters',tuple(c.label for c in parameters)),('conditional_rule_sets',len(frozen)),
         ('molecular_dependency_reuse',True)),sum(p.estimated_rows for _,p in frozen),
        parameter_cases=tuple(frozen),parameter_axes=axes)


def _share_scalar_sources(cases):
    """Use one frozen measure for compatible scalar-parameter family leaves.

    This changes neither scalar factors nor quantum identities. The enclosing
    retained plan already declares these cases to share an opaque evaluator.
    Distinct compiled histories never enter this operation together.
    """
    from dataclasses import replace
    from .model import CoordinateDifficulty
    from .sinh import resolve_sinh_rule
    if len(cases)<2:return cases
    first=cases[0][1];p=first.integral.problem
    if any(child.constraints or child.integral.constraints or child.parameter_cases
           or child.integral.scalar_kernel is not None or
           child.integral.problem.event_map != p.event_map or
           tuple((c.role,c.values) for c in child.integral.problem.coordinates)!=tuple((c.role,c.values) for c in p.coordinates)
           for _,child in cases):return cases
    # Numerical bounds may be shared, but Fourier maps, requested axes and
    # mathematical coordinate operations must never be overwritten by a peer.
    if any(replace(child.integral.problem,coordinates=tuple(replace(c,bounds=p.coordinates[j].bounds)
            for j,c in enumerate(child.integral.problem.coordinates)))!=p for _,child in cases):return cases
    numerical=[j for j,c in enumerate(p.coordinates) if c.role in {'integrated','transformed'}]
    if not numerical:return cases
    methods={child.resolved.rules[j].method for _,child in cases for j in numerical}
    if methods <= {'gauss_legendre','segmented_gauss_legendre'}:
        if any(child.resolved.rules[j].selection!='automatic' for _,child in cases for j in numerical):return cases
        # Only separable scalar exponentials are needed for photon/damping
        # parameter families. Other weights retain independent frozen rules.
        if any(not isinstance(f,(ExponentialFactor,QuadraticFactor)) or
               isinstance(f,QuadraticFactor) and np.any(f.precision)
               for _,child in cases for f in child.integral.factors):return cases
        from .model import Interval,CoordinateRule,TemporalPreparationStep
        from .resolution import plan_interval,_direct_rule
        coordinates=list(p.coordinates);common={}
        for j in numerical:
            lo=min(child.integral.problem.coordinates[j].bounds[0] for _,child in cases)
            hi=max(child.integral.problem.coordinates[j].bounds[1] for _,child in cases)
            for _,child in cases:
                c=child.integral.problem.coordinates[j]
                if c.bounds==(lo,hi):continue
                # A common numerical enclosure may extend a decay tail, never
                # a finite physical domain or a user's declared fixed grid.
                allowed=any(not step.exact and step.kind not in {'declared_finite_source_grid','declared_numerical_domains'}
                    and step.input_problem.event_map==p.event_map
                    and len(step.input_problem.coordinates)==len(coordinates)
                    and step.input_problem.coordinates[j].bounds
                    and step.input_problem.coordinates[j].bounds[0]<=lo
                    and step.input_problem.coordinates[j].bounds[1]>=hi
                    for step in child.integral.preparation_history)
                if not allowed:return cases
            coordinates[j]=replace(coordinates[j],bounds=(lo,hi))
            low=min(child.resolved.rules[j].carrier+child.resolved.rules[j].residual_interval[0] for _,child in cases)
            high=max(child.resolved.rules[j].carrier+child.resolved.rules[j].residual_interval[1] for _,child in cases)
            rates=set()
            for _,child in cases:
                rate=0.
                for f in child.integral.factors:
                    rate+=(float(np.real(f.rate))*f.argument.slopes[0][j] if isinstance(f,ExponentialFactor)
                           else -float(np.real(f.linear[j])))
                if rate<0:return cases
                rates.add(rate)
            candidates=[plan_interval(Interval(p.coordinates[j].label,(lo,hi)),(low,high),rate,first.resolved.tolerance)
                        for rate in sorted(rates)]
            if len(candidates)==1:common[j]=candidates[0];continue
            # Restrict the existing context rules to their common refinement.
            # Smaller panels use at least each covering parent's GL order.
            edges=sorted({lo,hi,*[x for r in candidates for bound in r.segment_bounds for x in bound]})
            nodes=[];weights=[];orders=[];bounds=list(zip(edges,edges[1:]))
            for a,b in bounds:
                n=max(next(order for (left,right),order in zip(r.segment_bounds or ((lo,hi),),r.segment_orders or (r.order,))
                           if left<=(a+b)/2<=right) for r in candidates)
                x,w=_direct_rule(n);nodes.extend(a+(b-a)*(x+1)/2);weights.extend((b-a)*w/2);orders.append(n)
            common[j]=replace(candidates[0],order=len(nodes),nodes=tuple(nodes),weights=tuple(weights),
                method='segmented_gauss_legendre' if len(bounds)>1 else 'gauss_legendre',
                segment_bounds=tuple(bounds) if len(bounds)>1 else (),segment_orders=tuple(orders) if len(bounds)>1 else (),
                segment_methods=('gauss_legendre',)*len(bounds) if len(bounds)>1 else (),
                reason='common refinement of physical-decay parameter rules',estimator_status='inconclusive')
        # Sharing is an optimization, not a reason to increase prospective work.
        count=prod(common[j].order for j in numerical)
        if count>sum(prod(child.resolved.rules[j].order for j in numerical) for _,child in cases):return cases
        problem=replace(p,coordinates=tuple(coordinates));result=[]
        for indices,child in cases:
            history=child.integral.preparation_history
            if child.integral.problem!=problem:
                history=history+(TemporalPreparationStep('shared_source_domain',child.integral.problem,problem,exact=False),)
            updated=prepare(replace(child.integral,problem=problem,preparation_history=history),
                fixed_rules=common,tolerance=child.resolved.tolerance)
            result.append((indices,replace(updated,original_integral=child.original_integral,
                operations=child.operations+updated.operations+(('shared_scalar_parameter_grid',True),))))
        return tuple(result)
    if methods!={'sinh_mapped_midpoint'}:return cases
    common={};coordinates=list(p.coordinates)
    for j in numerical:
        rules=[child.resolved.rules[j] for _,child in cases]
        mapping=[dict(r.mapping_parameters) for r in rules]
        lower=mapping[0]['lower']
        if any(m['lower']!=lower for m in mapping):return cases
        rates=(min(m['damping_min'] for m in mapping),max(m['damping_max'] for m in mapping))
        intervals=[]
        for (_,child),r in zip(cases,rules):
            a,b=child.integral.problem.transform_phase_interval(j)
            intervals.append((r.carrier+r.residual_interval[0]+a,r.carrier+r.residual_interval[1]+b))
        low=min(a for a,b in intervals);high=max(b for a,b in intervals)
        def weight(t,rates=rates,lower=lower):
            return np.exp(-(np.asarray(t)-lower)[:,None]*np.asarray(rates)[None,:])
        difficulty=CoordinateDifficulty((low,high),0.,weight=weight,
            representation='shared signed spectral and damping envelope of retained scalar parameters')
        common[j]=resolve_sinh_rule(difficulty,lower=lower,damping=rates,
            tolerance=first.resolved.tolerance,phase_interval=(low,high))
        ftlo,fthi=p.transform_phase_interval(j)
        common[j]=replace(common[j],residual_interval=(low-ftlo,high-fthi))
        if any(r.estimator_status!='available' for r in rules):
            common[j]=replace(common[j],estimator_status='inconclusive',
                estimator_note='shared measure retains unavailable molecular importance evidence',
                error_scope='complex tensor convergence unverified; scalar damping envelope only')
        coordinates[j]=replace(coordinates[j],bounds=(lower,lower+dict(common[j].mapping_parameters)['cutoff']))
    problem=replace(p,coordinates=tuple(coordinates))
    result=[]
    for indices,child in cases:
        from .model import TemporalPreparationStep
        history=child.integral.preparation_history
        if child.integral.problem!=problem:
            history=history+(TemporalPreparationStep('shared_source_domain',child.integral.problem,problem,
                exact=False,details=(('criterion','common positive-damping family envelope'),)),)
        updated=prepare(replace(child.integral,problem=problem,preparation_history=history),
            fixed_rules=common,tolerance=child.resolved.tolerance)
        updated=replace(updated,original_integral=child.original_integral,
            operations=child.operations+updated.operations+(('shared_sinh_scalar_parameter_grid',True),))
        result.append((indices,updated))
    return tuple(result)
