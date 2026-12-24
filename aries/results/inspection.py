"""Read-only extraction and presentation of the plans used by execution.

No quadrature selection, field binding or molecular evaluation lives here.
The JSON contract is presentation data, not an executable temporal schema.
"""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
import hashlib
import json
import math
import numpy as np

SCHEMA = 'aries-inspection/1'
SECTIONS = ('all', 'pathways', 'temporal', 'numerics', 'acquisition', 'molecular_reduction')


def value(x, *, arrays=False):
    """Portable finite JSON, with explicit infinities and compact large arrays."""
    if x is None or isinstance(x, (str, bool, int)):
        return x
    if isinstance(x, Enum):
        return value(x.value, arrays=arrays)
    if isinstance(x, np.generic):
        return value(x.item(), arrays=arrays)
    if isinstance(x, float):
        return x if math.isfinite(x) else '+infinity' if x > 0 else '-infinity' if x < 0 else 'nan'
    if isinstance(x, complex):
        return {'real': value(x.real), 'imag': value(x.imag)}
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.ndarray):
        if arrays or x.size <= 64:
            return value(x.tolist(), arrays=arrays)
        return {'shape': list(x.shape), 'dtype': str(x.dtype),
                'sha256': hashlib.sha256(x.tobytes()).hexdigest(), 'preview': value(x.flat[:6].tolist())}
    if isinstance(x, Mapping):
        return {str(k): value(v, arrays=arrays) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [value(v, arrays=arrays) for v in x]
    if is_dataclass(x):
        return {f.name: value(getattr(x, f.name), arrays=arrays) for f in fields(x)}
    raise TypeError(f'inspection has no portable representation for {type(x).__name__}')


def _samples(xs, detail=False):
    # Exact count, bounded preview. Nodes are exported explicitly, not by detail.
    return list(xs) if len(xs) <= 12 else {'count': len(xs), 'first': list(xs[:3]), 'last': list(xs[-3:])}


def affine(a):
    return {'offsets': list(a.offsets), 'slopes': [list(row) for row in a.slopes]}


def problem_record(p):
    durations=p.event_map.duration_slopes
    return {'identity': p.identity, 'units': {'event_times':'atomic time (au)','molecular_durations':'atomic time (au)',
                  'independent_coordinates':'as supplied by mathematical binding; see physical coordinate units'},
        'coordinates': [dict(index=i, label=c.label, operation=c.role, domain=value(c.bounds),
            values=_samples(c.values), value_count=len(c.values), transform_sign=c.transform_sign,
            frequency_range=value(c.frequency_range), output_axis=c.output_label,
            dependencies=list(p.dependencies[i]),
            resolution_dependencies=list(p.dependencies[i]),
            molecular_duration_dependencies=np.flatnonzero(durations[:,i]).tolist())
            for i, c in enumerate(p.coordinates)],
        'affine_event_map': affine(p.event_map),
        'molecular_duration_map': {'offsets': np.diff(p.event_map.offsets).tolist(),
                                  'slopes': durations.tolist()},
        'fourier_slopes': value(p.transform_slopes), 'stationary_molecule': p.stationary,
        'ordered_event_coordinates': value(p.ordered_event_coordinates),
        'event_supports': value(p.event_supports), 'retained_transforms': value(p.retained_transforms)}


def _factors(integral):
    out=[]
    for factor in integral.factors:
        record=value(factor)
        record['kind']=type(factor).__name__
        out.append(record)
    return out


def _physical_binding(source):
    """Project a binder-owned description; no physical geometry is solved here."""
    return dict(problem=problem_record(source.problem),
        external_coordinates=[dict(label=c.label,role=c.role,bounds=value(c.bounds),
            values=_samples(c.values),value_count=len(c.values),transform_sign=c.transform_sign,
            frequency_range=value(c.frequency_range),output_label=c.output_label)
            for c in source.external_coordinates],
        fields=[dict(name=name,profile=profile,envelope_center=None if center is None else affine(center),
                     carrier_phase_reference_au=reference,carrier_frequency_hartree=frequency,
                     phase_convention='declared carrier reference' if profile=='monochromatic' else 'pulse local: argument t - envelope center')
                for name,profile,center,reference,frequency in source.fields],
        occurrences=[dict(event=event,fields=[dict(name=name,sign=sign) for name,sign in fields])
                     for event,fields in source.occurrences],
        observation_pins=[dict(event=event,time=affine(time)) for event,time in source.observation_pins])


def describe_plan(plan, *, detail=False):
    """Extract actual maps, operations and frozen rules; never traverse nodes."""
    from ..temporal.model import IntegralPlan
    from ..temporal.convergence import resource_estimate,domain_assessment,optical_assessment,needs_assessment
    if isinstance(plan, IntegralPlan):
        integral=plan.integral; resolved=plan.resolved
        original=plan.original_integral or integral
        history=integral.preparation_history
        initial=history[0].input_problem if history else original.problem
        operations=value(plan.operations)
    else:
        integral=original=None; resolved=plan; history=(); initial=resolved.problem; operations=[]
    reduced=resolved.problem
    transformations=[]
    for step in history:
        transformations.append(dict(kind=step.kind, exact=step.exact,
            input_coordinates=[c.label for c in step.input_problem.coordinates],
            output_coordinates=[c.label for c in step.output_problem.coordinates],
            input_problem=problem_record(step.input_problem), output_problem=problem_record(step.output_problem),
            substitution=None if step.substitution is None else affine(step.substitution),
            details=value(step.details)))
    rules=[]
    duration_slopes=reduced.event_map.duration_slopes
    for j,(c,r) in enumerate(zip(reduced.coordinates,resolved.rules,strict=True)):
        if c.role in {'fixed','retained'}:method='no_integration'
        elif c.role=='global_origin':method='translation_reference'
        elif r.method:method=r.method
        elif r.segment_methods:method='segmented_'+'_'.join(sorted(set(r.segment_methods)))
        else:method='unrecorded_frozen_rule'
        rules.append(dict(coordinate=j,label=c.label,mathematical_operation=c.role,
            molecular_duration_dependencies=np.flatnonzero(duration_slopes[:,j]).tolist(),
            method=method,selection=r.selection or 'unrecorded',selection_reason=r.reason or None,
            order=r.order,stored_source_nodes=len(r.nodes),bounds=value(c.bounds),
            segments=dict(orders=list(r.segment_orders),methods=list(r.segment_methods),bounds=value(r.segment_bounds)),
            mapping_parameters=value(r.mapping_parameters),error_scope=r.error_scope or None,
            difficulty_estimator=dict(status=r.estimator_status,note=r.estimator_note or None),
            carrier=r.carrier,residual_frequency_interval=list(r.residual_interval),
            phase_complexity=r.kappa_max,phase_candidate_order=r.phase_order,
            defect_estimates=value(r.defects),amplitude_representation=r.amplitude_representation,
            conditional_context_count=r.conditional_context_count,backend_identity=r.backend_identity,
            fourier_contraction='direct_weighted_contraction' if c.role=='transformed' else None,
            node_export='--nodes-output streams complete source blocks and weights'))
    joint_binding=(integral is not None and integral.scalar_kernel is not None and not history
                   and original is not None and original.problem!=reduced)
    if joint_binding:
        transformations.append(dict(kind='joint_scalar_kernel_binding',exact=False,
            input_coordinates=[c.label for c in initial.coordinates],output_coordinates=[c.label for c in reduced.coordinates],
            input_problem=problem_record(initial),output_problem=problem_record(reduced),substitution=None,
            details=value(original.reductions),
            error_scope='Joint scalar contraction and source-domain binding; kernel contract contains analytic/numerical details. No point substitution is asserted.'))
    active=list(range(len(initial.coordinates)))
    eliminated={}
    for step in history:
        removed=dict(step.details).get('removed_indices',())
        for j in removed:
            if j<len(active):eliminated[active[j]]=step.kind
        active=[i for j,i in enumerate(active) if j not in removed]
    original_table=[]
    for i,c in enumerate(initial.coordinates):
        numerical=rules[active.index(i)] if i in active and active.index(i)<len(rules) else None
        original_table.append(dict(index=i,label=c.label,mathematical_operation=c.role,
            original_domain=value(c.bounds),status='jointly_rebound' if joint_binding else 'eliminated' if i in eliminated else 'remaining',
            treatment='joint_scalar_kernel_binding' if joint_binding else eliminated.get(i) or (None if numerical is None else numerical['method'])))
    leaves=[]
    if isinstance(plan, IntegralPlan) and plan.parameter_cases:
        # Share the frozen source description without merging scalar variants
        # or their distinct harmonic/component identities.
        grouped={}
        for indices,child in plan.parameter_cases:
            key=child.resolved.identity
            if key not in grouped:
                grouped[key]=dict(identity=key,parameter_case_count=0,first_indices=list(indices),
                    grouping_basis='identical frozen source geometry and rules; scalar variants remain distinct',
                    variants=[],plan=describe_plan(child,detail=detail))
            grouped[key]['parameter_case_count']+=1
            variant=dict(indices=list(indices),plan_identity=child.identity,
                harmonics=[h.as_dict() for h in child.integral.harmonics],coefficient=value(child.integral.coefficient))
            if detail:variant['scalar_factors']=_factors(child.integral)
            grouped[key]['variants'].append(variant)
        leaves=list(grouped.values())
    record=dict(identity=plan.identity,resolved_identity=resolved.identity,
        scalar_coefficient=None if integral is None else value(integral.coefficient),
        representation='retained_parameter_container; source history is on child plans' if leaves else 'frozen_source_plan',
        original_problem=problem_record(initial),original_coordinate_table=original_table,reduced_problem=problem_record(reduced),
        coordinate_transformations=transformations,operations=operations,quadrature_rules=rules,
        source_rows_estimate=plan.estimated_rows if isinstance(plan,IntegralPlan) else None,
        scalar_gaussian_reductions=[labels for name, labels in operations
                                    if name == 'analytic_gaussian_reduction' and labels],
        uncalibrated_rule=needs_assessment(plan) if isinstance(plan, IntegralPlan) else None,
        original_coordinate_count=len(initial.coordinates),remaining_coordinate_count=len(reduced.coordinates),
        analytically_eliminated_coordinate_count=None if joint_binding else len(eliminated),
        elimination_count_scope='joint scalar binding has no invented independent-coordinate attribution' if joint_binding else 'recorded exact substitutions and reductions',
        numerical_dimensions=sum(c.role in {'integrated','transformed'} for c in reduced.coordinates),
        retained_coordinate_count=sum(c.role=='retained' for c in reduced.coordinates),
        estimation_tolerance=resolved.tolerance,parameter_groups=leaves,
        resource_estimate=None if not isinstance(plan,IntegralPlan) else resource_estimate(plan),
        convergence_metadata={'estimation_tolerance':resolved.tolerance,
            'quadrature_estimate':'empirical difficulty/conditional surrogate; see frozen defects',
            'tail_estimate':None if integral is None else value(integral.tail_estimates),
            'tail_operations':[op for op in operations if 'tail' in op[0]],
            'domain_assessment':None if not isinstance(plan,IntegralPlan) else domain_assessment(plan),
            'optical_assessment':None if not isinstance(plan,IntegralPlan) else optical_assessment(plan),
            'independently_verified_convergence':None,'certified_total_error':None},
        harmonics=[] if integral is None else [h.as_dict() for h in integral.harmonics],
        result_axes=[] if integral is None else [dict(name=n,values=_samples(v),count=len(v)) for n,v in integral.output_axes])
    sources=() if original is None else original.source_provenance
    if not sources and integral is not None:sources=integral.source_provenance
    record['physical_time_bindings']=[_physical_binding(source) for source in sources]
    if detail:
        record.update(scalar_factors=[] if integral is None else _factors(integral),
            original_scalar_coefficient=None if original is None else value(original.coefficient),
            original_scalar_factors=[] if original is None else _factors(original),
            constraints=[] if integral is None else value(integral.constraints),
            traversal_constraints=value(getattr(plan,'constraints',())),
            support_diagnostics=value(resolved.support_diagnostics) if resolved.support_diagnostics is not None else None,
            scalar_kernel=None if integral is None or integral.scalar_kernel is None else value(integral.scalar_kernel.as_dict()))
    return value(record)


def _events(path):
    uses=[step.use for step in path.steps]+([] if path.readout is None else [path.readout])
    records=[]
    for j,use in enumerate(uses):
        fields_=[dict(name=f.name,sign=f.sign) for f in use.fields]
        obs=use.observation
        terminal_readout=path.readout is not None and j==len(path.steps)
        records.append(dict(index=j,kind='observation' if obs is not None or terminal_readout else 'driving' if fields_ else 'field_free_operator',
            name=obs.name if obs is not None else '*'.join(f['name']+('+' if f['sign']==1 else '-') for f in fields_) or use.property_name,
            fields=fields_,property_name=use.property_name,side=use.side))
    return records


def _experimental_coordinates(calculation):
    """Describe normalized physical requests without constructing new maps."""
    from ..spectroscopy.requests import (DifferenceCoordinate,FieldTime,EventTime,
        FrequencyCoordinate,FieldFrequency,ObservationTime)
    records=[]
    for axis in calculation.axes:
        frequency=isinstance(axis.coordinate,FrequencyCoordinate)
        source=axis.coordinate.source if frequency else axis.coordinate
        if isinstance(source,DifferenceCoordinate):
            def endpoint(x):
                if isinstance(x,FieldTime):
                    profile=calculation.experiment.fields[calculation.experiment.bindings.get(x.field,x.field)].profile
                    return dict(name=x.field,meaning='carrier reference (no pulse envelope)' if profile=='monochromatic' else 'pulse envelope center')
                return dict(name=x.event,meaning='microscopic observation event')
            left,right=endpoint(source.left),endpoint(source.right)
            definition=f'{left["name"]} - {right["name"]}'
            meaning=f'{left["meaning"]} minus {right["meaning"]}'
            key=f'coordinates.{right["name"]} -> {left["name"]}'
        elif isinstance(source,ObservationTime):
            definition='terminal observation time relative to the declared driving reference'
            meaning='detected optical frequency' if frequency else 'microscopic observation time'
            key='coordinates.detector' if frequency else 'coordinates.detector_time'
        elif isinstance(source,FieldFrequency):
            definition=source.field;meaning='optical carrier parameter (not a time integration)';key=f'experiment.{source.field}.frequency'
        else:
            definition=str(source.as_dict());meaning='expert molecular coordinate';key=''
        records.append(dict(label=axis.label,definition=definition,physical_meaning=meaning,
            requested_operation='Fourier transform' if frequency else axis.disposition,
            conjugate_to=source.as_dict() if frequency else None,
            fourier_sign=axis.sign if frequency else None,
            sign_scope='explicit request' if frequency and axis.sign is not None else 'resolved by physical binder; see frozen Fourier rows' if frequency else None,
            values=_samples(tuple(np.atleast_1d(axis.values))),
            canonical_units=('hartree' if (frequency or isinstance(source,FieldFrequency)) and axis.units in {'au','atomic','hartree'} else axis.units),
            declared_units=calculation.provenance.get('units',{}).get(key,{}).get('input')))
    return records


def _boundary_phase_records(prepared):
    """Read the actual per-output phase contract, including unspecialized heads."""
    if prepared is None:return []
    if hasattr(prepared,'prepared'):
        children=prepared.prepared or prepared.realizations
        return [record for child in children for record in _boundary_phase_records(child)]
    context=getattr(prepared,'amplitude_transform',None)
    if not context or not context.get('physical_event_binding'):return []
    return [dict(plan_identity=context['integral_plan'].identity,
        output_assignments=value(prepared.program.amplitude_plan.output_assignments),
        coefficients=value(context['boundary_phase_coefficients']),convention='exp(+i sum_j coefficient[j] * actual_event_time[j])',
        application='in scalar integral' if context.get('boundary_phases_bound') else
                    'aries.temporal.transforms.apply_event_phases after raw molecular tuple reuse')]


def inspect_calculation(calculation, prepared=None, *, detail=False, error=None, stage='prepared'):
    """Read an already compiled/prepared calculation, with no preparation here."""
    if prepared is None and (hasattr(calculation,'temporal_plan_bindings') or
                             hasattr(calculation,'inspection_temporal_plans')):
        prepared=calculation
        calculation=getattr(prepared,'source_calculation',None) or getattr(prepared,'calculation',prepared)
    ordinary=hasattr(calculation,'pathways')
    if ordinary:
        from .pathways import pathway_lines
        lines=pathway_lines(calculation)
        histories=[dict(index=i,name=name,source=path.source,closure=path.closure,description=lines[i],
            physical_events=_events(path)) for i,(name,path) in enumerate(calculation.pathways)]
        for i,history in enumerate(calculation.symbolic_pathways):
            histories[i].update(symbolic_id=history.pathway_id,state_pair_history=value(history.state_pair_history),
                liouville_prefactor=value(history.liouville_prefactor),actions=value(history.actions))
        science=calculation.provenance['science_identity'];source_hash=calculation.provenance['source_python_sha256']
        axes=[axis.as_dict() for axis in calculation.axes]
        acquisition=dict(signal=calculation.provenance.get('signal',calculation.acquisition),
            boundaries=value(calculation.boundaries),boundary_sectors=value(calculation.boundary_cases),
            typed_signal=value(calculation.signal_expression),orientation=value(calculation.experiment.orientation_distribution),
            observation_order=list(calculation.observations),analyzers=value(calculation.observation_polarizations),
            operations='linear temporal operations; coherent compatible histories; physical tensor/orientation contraction; nonlinear measurement',
            frequency_dual=value(getattr(prepared,'event_frequency_dual',())),
            signed_channels=[dict(signature=value(signature),pathway_indices=list(indices)) for signature,indices in calculation.groups])
        bindings=() if prepared is None else prepared.temporal_plan_bindings
        bound_calculation=getattr(prepared,'calculation',calculation)
        if prepared is not None and bound_calculation is not calculation:
            # A selected boundary sector can return a prepared child. Its
            # local indices are not indices into the original compiled graph.
            parent={(name,path.semantic_hash):i for i,(name,path) in enumerate(calculation.pathways)}
            own=bound_calculation.pathways
            bindings=tuple((tuple(parent[(own[i][0],own[i][1].semantic_hash)] for i in members),plan)
                           for members,plan in bindings)
        identity=dict(science_identity=science,source_python_sha256=source_hash)
    else:
        # Expert preparation exposes the same frozen plans and canonical AST.
        path=calculation.pathway if prepared is not None else calculation
        histories=[dict(index=0,name='0',source=path.source,closure=path.closure,physical_events=_events(path))]
        axes=[] if prepared is None else [axis.as_dict() for axis in prepared.bundle.request.axes]
        from ..calculation_ini import _source_hash
        identity=dict(science_identity=None if prepared is None else prepared.bundle.semantic_hash,
                      source_python_sha256=_source_hash())
        acquisition=dict(signal=None if prepared is None else prepared.acquisition.kind,
            boundaries=None if prepared is None else value(prepared.bundle.request.boundaries))
        bindings=() if prepared is None else tuple(((0,),p) for p in prepared.inspection_temporal_plans)
    groups={}
    for members,plan in bindings:
        key=plan.identity
        if key not in groups:
            groups[key]=dict(identity=key,pathways=[],plan=describe_plan(plan,detail=detail),physical_time_variants=[])
        groups[key]['pathways'].extend(i for i in members if i not in groups[key]['pathways'])
        original=getattr(plan,'original_integral',None) or getattr(plan,'integral',None)
        sources=[] if original is None else [_physical_binding(source) for source in original.source_provenance]
        variants=groups[key]['physical_time_variants']
        variant=next((v for v in variants if v['bindings']==sources),None)
        if variant is None:
            variant=dict(pathways=[],bindings=sources);variants.append(variant)
        variant['pathways'].extend(i for i in members if i not in variant['pathways'])
    experimental=_experimental_coordinates(calculation) if ordinary else []
    def bound_signs(plan,label):
        signs={c['transform_sign'] for binding in plan['physical_time_bindings']
               for c in binding['external_coordinates'] if c['label']==label and c['role']=='transformed'}
        signs.update(c['transform_sign'] for c in plan['original_problem']['coordinates']
                     if c['label']==label and c['operation']=='transformed')
        for child in plan['parameter_groups']:signs.update(bound_signs(child['plan'],label))
        return signs
    for axis in experimental:
        axis['resolved_fourier_signs']=sorted(set().union(*(bound_signs(g['plan'],axis['label']) for g in groups.values()))) if axis['conjugate_to'] is not None else []
    compiled_requests=[]
    binding_error=None
    if ordinary and prepared is None and calculation.observations and calculation.symbolic_pathways:
        # The same physical binder used by production, without selecting rules
        # or compiling/evaluating molecular correlations.
        from ..spectroscopy.temporal_binding import bind_event_geometry,bind_event_request
        try:
            names,outer=bind_event_geometry(calculation)
            bound={}
            for i,history in enumerate(calculation.symbolic_pathways):
                raw,_=bind_event_request(calculation,names,outer,history)
                key=raw.identity
                if key not in bound:
                    bound[key]=dict(identity=key,pathways=[],problem=problem_record(raw.problem),
                        scalar_factors=_factors(raw),constraints=value(raw.constraints))
                bound[key]['pathways'].append(i)
            compiled_requests=list(bound.values())
        except (ValueError,ArithmeticError) as exc:
            binding_error=dict(stage='physical_time_binding',reason=str(exc))
    failure=None
    if error is not None:
        cause=error
        while getattr(cause,'__cause__',None) is not None and not hasattr(cause,'temporal_integral'):
            cause=cause.__cause__
        raw=getattr(cause,'temporal_integral',None)
        failure=dict(stage=getattr(cause,'preparation_stage','physical_or_numerical_preparation'),
            exception=type(error).__name__,reason=str(error),
            classification=(getattr(cause,'classification',None) or getattr(error,'classification',None)
                            or ('resource_limitation' if isinstance(cause,MemoryError) else None)),
            numerical_evidence=None if not hasattr(cause,'evidence') else value(cause.evidence.as_dict()),
            temporal_request=None if raw is None else dict(problem=problem_record(raw.problem),scalar_factors=_factors(raw),
                coefficient=value(raw.coefficient),constraints=value(raw.constraints),
                physical_time_bindings=[_physical_binding(source) for source in raw.source_provenance]))
    scan=getattr(prepared,'parameter_scan',None)
    scan_record={} if scan is None else {'shared_parameters':dict(
        axes=[a.as_dict() for a in scan.axes],parameter_cases=len(scan.cases),
        molecular_traversals=len(scan.sources),source_policy='one shared molecular grid per physical pathway')}
    if ordinary and prepared is None:
        from ..parameter_scan import shared_parameter_axes
        parameters = shared_parameter_axes(calculation)
        if parameters:
            scan_record={'shared_parameters':dict(axes=[a.as_dict() for a in parameters],
                parameter_cases=math.prod(len(a.values) for a in parameters),molecular_traversals=None,
                source_policy='candidate shared molecular grids; preparation pending')}
    return value(dict(schema_version=SCHEMA,detail=detail,stage='compiled' if prepared is None else 'prepared',
        requested_stage=stage,source_identity=identity,source=str(calculation.source if ordinary else prepared.bundle.source_path if prepared is not None else calculation.source),
        harmonic_models={name: dict(model=info.get('harmonic_model'), mixing=info.get('mode_mixing'))
                         for name, info in getattr(calculation, 'surface_diagnostics', {}).items()},
        quantum_histories=histories,physical_coordinates=axes,
        experimental_time_coordinates=experimental,
        optical_fields=[] if not ordinary else [dict(name=n,profile=f.profile,
            envelope_center_au=None if f.profile=='monochromatic' else f.center,
            carrier_phase_reference_au=float(f.center or 0.) if f.profile=='monochromatic' else None,carrier_frequency_hartree=f.carrier_frequency)
            for n,f in calculation.experiment.fields.items()],compiled_temporal_requests=compiled_requests,
        physical_binding_error=binding_error,temporal_groups=list(groups.values()),
        acquisition=acquisition,quantum_boundary_phases=_boundary_phase_records(prepared),preparation_error=failure,
        planning_work=value(getattr(error,'planning_work',None)) if prepared is None else value(getattr(prepared,'planning_work',None)),
        limitations=[] if prepared is not None else ['No frozen numerical plan: binding/planning has not completed. Affine maps are shown only when supplied by the actual binder.'],
        molecular_reduction=dict(calculation.provenance.get('molecular_reduction', {})) if ordinary else dict(calculation.model.reduction_metadata) if hasattr(calculation, 'model') else {},
        execution_metrics=None,**scan_record))


def attach_result(record, path):
    """Accept only a native result with matching science, source and plan IDs."""
    with np.load(path,allow_pickle=False) as archive:
        manifest=json.loads(str(archive['manifest']))
    if manifest.get('schema')!='aries-native-result/1':
        raise ValueError('unsupported result format for inspection; native NPZ manifest required')
    provenance=manifest.get('provenance',{});binding=provenance.get('inspection_binding')
    expected=dict(schema='aries-plan-binding/1',**record['source_identity'],
                  temporal_plan_identities=sorted(g['identity'] for g in record['temporal_groups']))
    if not binding:
        raise ValueError('Result lacks execution diagnostics. Use --diagnostics when running the calculation.')
    if binding!=expected:
        raise ValueError('result does not match this scientific input, production source and frozen temporal plans; older results without a binding cannot be verified')
    names=('molecular_evaluations','scalar_source_rows','event_source_rows','quadrature_rows','execution_seconds','performance',
           'molecular_cache_hits','numerical_work_budget','numerical_convergence','skipped_zero_measure_nodes','peak_rss','exact_zero_pathways','compiled_molecular_graphs')
    record=dict(record,execution_metrics=dict({key:provenance.get(key) for key in names},
            globally_unique_molecular_tuples=None,
            evaluation_count_scope='actual backend evaluations; not a measured global set of unique time tuples'),
                executed_result_axes=manifest['datasets'])
    return record


def select(record, section='all', pathway=None):
    result=dict(record)
    if section == 'molecular_reduction':
        if record.get('detail'):
            from copy import deepcopy
            from ..molecular.reduction.diagnostics import undefined
            reduction = deepcopy(record.get('molecular_reduction', {}))
            diagnostics = reduction.get('diagnostics', {})
            if diagnostics.get('status') == 'ok' and not diagnostics.get('detail'):
                reason = ('original full-dimensional diagnostic data were not retained; '
                          'reprepare with load_calculation_ini(..., reduction_diagnostic_detail=True) '
                          'or model.reduced(..., diagnostic_detail=True)')
                diagnostics['detail_status'] = undefined(reason)
                for surface in diagnostics['surfaces'].values():
                    surface['sharp_rosenstock_C_a'] = undefined(reason)
                record = dict(record, molecular_reduction=reduction)
        return {key: val for key, val in dict(record, section=section).items()
                if key in {'schema_version', 'detail', 'stage', 'source', 'section', 'molecular_reduction'}}
    if pathway is not None:
        matched=[p for p in result['quantum_histories'] if str(p['index'])==pathway or p['name']==pathway]
        groups=[g for g in result['temporal_groups'] if g['identity']==pathway or any(p['index'] in g['pathways'] for p in matched)]
        if not matched and not groups:raise ValueError('unknown pathway or temporal-plan identifier: '+pathway)
        if not matched:
            indices={i for g in groups for i in g['pathways']}
            matched=[p for p in result['quantum_histories'] if p['index'] in indices]
        result.update(quantum_histories=matched,temporal_groups=groups)
    result['section']=section
    if section in {'pathways','acquisition'}:result.pop('compiled_temporal_requests',None)
    if section=='pathways':result.pop('temporal_groups');result.pop('acquisition')
    if section in {'temporal','numerics'}:result.pop('acquisition')
    if section=='acquisition':result.pop('quantum_histories');result.pop('temporal_groups')
    return result


def dependency_graph(record):
    """Edges are exact nonzero affine dependencies, never positional guesses."""
    nodes=[];edges=[]
    for j,axis in enumerate(record.get('experimental_time_coordinates',())):
        source=f'external{j}'
        nodes.append((source,axis['label']+': '+axis['definition']))
        if axis['conjugate_to'] is not None:
            target=source+'_frequency';nodes.append((target,'Fourier output: '+axis['label']))
            edges.append((source,target,'declared experimental transform'))
    for h in record.get('quantum_histories',()):
        previous=None
        for event in h['physical_events']:
            node=f'h{h["index"]}_e{event["index"]}'
            nodes.append((node,event['name']+' ('+event['kind']+')'))
            if previous is not None:edges.append((previous,node,'chronological'))
            previous=node
    groups=[]
    for group in record.get('temporal_groups',()):
        groups.append(group)
        groups.extend(dict(plan=c['plan']) for c in group['plan']['parameter_groups'][:8])
    for ordinal,group in enumerate(groups):
        p=group['plan'];prefix=f'p{ordinal}_';geometry=p['reduced_problem']
        for k,binding in enumerate(p.get('physical_time_bindings',())):
            chart=binding['problem'];base=prefix+f'b{k}_'
            for c in chart['coordinates']:
                source=base+'q'+str(c['index']);nodes.append((source,'original: '+c['label']))
                for j,axis in enumerate(record.get('experimental_time_coordinates',())):
                    if c['label']==axis['label']:edges.append((f'external{j}',source,'bound physical request'))
            for field in binding['fields']:
                target=base+'field'+str(len(nodes));nodes.append((target,field['name']+(' carrier (no envelope center)' if field['envelope_center'] is None else ' envelope center')))
                if field['envelope_center'] is not None:
                    for i,slope in enumerate(field['envelope_center']['slopes'][0]):
                        if slope:edges.append((base+'q'+str(i),target,str(slope)))
        for c in geometry['coordinates']:
            nodes.append((prefix+f'q{c["index"]}',c['label']+' ['+c['operation']+']'))
        for kind,key,label in (('t','affine_event_map','event'),('tau','molecular_duration_map','tau')):
            mapping=geometry[key]
            for j,row in enumerate(mapping['slopes']):
                target=prefix+kind+str(j);nodes.append((target,f'{label}{j}'))
                for i,slope in enumerate(row):
                    if slope:edges.append((prefix+'q'+str(i),target,str(slope)))
                if kind=='tau':edges.append((target,prefix+'kernel','molecular interval'))
        nodes.append((prefix+'kernel','opaque molecular tensor'))
        for rule in p['quadrature_rules']:
            target=prefix+'rule'+str(rule['coordinate']);nodes.append((target,rule['method']))
            edges.append((prefix+'q'+str(rule['coordinate']),target,rule['mathematical_operation']))
        for j,factor in enumerate(p.get('scalar_factors',())):
            target=prefix+'factor'+str(j);nodes.append((target,factor['kind']))
            argument=factor.get('argument')
            if argument is not None:
                dependencies=np.any(np.asarray(argument['slopes'])!=0,axis=0)
            else:
                dependencies=np.any(np.asarray(factor['precision'])!=0,axis=0)|np.array([complex(v['real'],v['imag'])!=0 if isinstance(v,dict) else v!=0 for v in factor['linear']])
            for i,depends in enumerate(dependencies):
                if depends:edges.append((prefix+'q'+str(i),target,'scalar dependency'))
        for j,axis in enumerate(p['result_axes']):
            target=prefix+'axis'+str(j);nodes.append((target,'output: '+axis['name']))
            for c in geometry['coordinates']:
                if (c['output_axis'] or c['label'])==axis['name']:
                    edges.append((prefix+'q'+str(c['index']),target,c['operation']))
        for j,step in enumerate(p['coordinate_transformations']):
            reduction=prefix+'reduction'+str(j);nodes.append((reduction,step['kind']))
            for i,name in enumerate(step['input_coordinates']):
                node=prefix+f'step{j}_in{i}';nodes.append((node,name))
                edges.append((node,reduction,'input'))
            for i,name in enumerate(step['output_coordinates']):
                node=prefix+f'step{j}_out{i}';nodes.append((node,name))
                edges.append((reduction,node,'output'))
    return nodes,edges


def _expression(offset,row,coordinates):
    terms=[f'{coefficient:g}*{c["label"]}' for coefficient,c in zip(row,coordinates) if coefficient]
    if offset or not terms:terms.insert(0,f'{offset:g}')
    return ' + '.join(terms)


def render(record, format='text', *, companion=False):
    if format=='json':return json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n'
    nodes,edges=dependency_graph(record)
    if format=='dot':
        lines=['digraph temporal {','  rankdir=LR;']
        lines.extend('  '+json.dumps(n)+' [label='+json.dumps(label)+'];' for n,label in nodes)
        lines.extend('  '+json.dumps(a)+' -> '+json.dumps(b)+' [label='+json.dumps(label)+'];' for a,b,label in edges)
        return '\n'.join(lines+['}'])+'\n'
    md=format=='md';out=['# ARIES calculation inspection' if md else 'ARIES CALCULATION INSPECTION',
        '',f'Input: {record["source"]}',f'Stage: {record["stage"]}',f'Schema: {SCHEMA}']
    if companion:
        out = ['# ARIES calculation', '', f'Input: {Path(record["source"]).name}']
    def heading(text):out.extend(['',('## ' if md else '')+text])
    if not companion and record.get('harmonic_models'):
        heading('HARMONIC MODELS')
        for name, info in record['harmonic_models'].items():
            mixing = 'on' if info['mixing'] else 'off'
            out.append(f"{name}: {info['model']} (mode mixing {mixing})")
    if record.get('shared_parameters'):
        scan=record['shared_parameters']
        heading('SHARED OPTICAL PARAMETERS')
        out.append(f"{scan['parameter_cases']} output parameter combinations; molecular traversals: {scan['molecular_traversals'] if scan['molecular_traversals'] is not None else 'not yet prepared'}.")
        for axis in scan['axes']:
            out.append(f"{axis['label']}: {_samples(axis['values'])} {axis['units']}")
    reduction = record.get('molecular_reduction')
    if reduction:
        heading('CONSTRAINED VIBRATIONAL SUBSPACE')
        out.append(f"Reference {reduction['reference_surface']}: {reduction['original_modes']} original modes -> {reduction['retained_modes']} retained modes.")
        original=reduction['explicit_excluded_indices_1based'] if reduction.get('geometric_coordinates') else reduction['excluded_original_indices_1based']
        preview = original if record.get('detail', False) or original is None else original[:6]
        suffix = f' (showing 6 of {len(original)}; use --detail for all)' if original is not None and preview != original else ''
        out.append(f"Excluded original modes (1-based): {preview}{suffix}; cutoff {reduction['exclude_below_au']} hartree.")
        if reduction.get('geometric_coordinates'):
            out.append('Excluded physical coordinates: '+', '.join(a['expression'] for a in reduction['geometric_coordinates'])+'.')
            out.append(f"Independent constraints: {reduction['constraint_rank']}; tangent residual {reduction['constraint_residual']:.3g}; second-order residual {reduction['second_order_constraint_residual']:.3g}.")
            out.append('Local second-order constrained harmonic model; constant tangent kinetic metric.')
            if reduction.get('cutoff_stage'):
                out.append('Frequency cutoff applied after explicit geometric and original-mode constraints.')
        out.append('Excluded coordinates are frozen; their fluctuations and zero-point contributions are absent. Potential energies exclude ZPE.')
        for name, info in reduction['surfaces'].items():
            out.append(f"{name}: constrained minimum {info['minimum_energy_au']:.12g} hartree; original frozen-origin energy {info['energy_at_frozen_origin_au']:.12g} hartree; retained metric condition {info['metric_condition']:.6g}.")
        out.extend(_reduction_diagnostics(reduction.get('diagnostics', {}), detail=record.get('detail', False), md=md))
    if record.get('section') == 'molecular_reduction':
        if not reduction:
            out.append('No vibrational reduction requested; retained/excluded diagnostics are not applicable.')
        return '\n'.join(out)+'\n'
    if record.get('section','all') not in {'pathways','acquisition'}:
        heading('EXPERIMENTAL TIME COORDINATES')
        for field in record.get('optical_fields',()):
            if field['profile']=='monochromatic':
                out.append(f"{field['name']}: CW; no localized pulse-envelope center; carrier {field['carrier_frequency_hartree']} hartree; phase reference {field['carrier_phase_reference_au']} au")
            elif field['envelope_center_au'] is not None:
                out.append(f"{field['name']}: {field['profile']} envelope center {field['envelope_center_au']} au (bound center maps below include external delays)")
            else:out.append(f"{field['name']}: {field['profile']}; center determined by declared relative coordinates")
        for axis in record.get('experimental_time_coordinates',()):
            out.append(f"{axis['label']} = {axis['definition']}: {axis['physical_meaning']}; {axis['requested_operation']}; values {axis['values']} {axis['canonical_units']} (declared units: {axis['declared_units'] or 'expert canonical'})")
            if axis['conjugate_to'] is not None:
                out.append(f"  Fourier conjugate of {json.dumps(axis['conjugate_to'],sort_keys=True)}; requested sign {axis['fourier_sign']}; bound signs {axis.get('resolved_fourier_signs',[])}; {axis['sign_scope']}")
    histories=record.get('quantum_histories',())
    if not histories and 'quantum_histories' in record:
        out.append('No allowed pathways (empty physical pathway set).')
    if histories:
        heading('CHRONOLOGICAL PHYSICAL EVENTS / QUANTUM PATHWAYS')
        shown=histories if record.get('detail') or record.get('section')=='pathways' else histories[:12]
        if len(shown)<len(histories):out.append(f'Showing {len(shown)} of {len(histories)} histories; use --pathway or --detail.')
        for p in shown:
            out.append(f'[{p["index"]}] {p["name"]}: '+p.get('description',p['source']))
            if record.get('section')!='numerics':
                out.append('  '+' -- tau -- '.join(f't{e["index"]}: {e["name"]} ({e["kind"]})' for e in p['physical_events']))
                out.append('  Causality: '+' <= '.join('t'+str(e['index']) for e in p['physical_events']))
        if record.get('section')!='numerics':
            heading('MOLECULAR PROPAGATION INTERVALS')
            for p in shown:
                out.append(f'History {p["index"]}: K('+', '.join('tau'+str(j) for j in range(len(p['physical_events'])-1))+')')
                out.extend(f'  tau{j} = t{j+1} - t{j} >= 0 (not an experimental pulse delay)'
                           for j in range(len(p['physical_events'])-1))
    display=[]
    def append_groups(group):
        display.append(group)
        for child in group['plan']['parameter_groups'][:8]:
            append_groups(dict(identity=child['identity'],pathways=group['pathways'],plan=child['plan']))
    for group in record.get('temporal_groups',()):append_groups(group)
    for group in display:
        p=group['plan'];heading('TEMPORAL PLAN '+group['identity'][:16])
        out.extend([f'Pathways: {group["pathways"]}',f'Plan representation: {p["representation"]}',f'Original coordinates: {p["original_coordinate_count"]}; remaining: {p["remaining_coordinate_count"]}; numerical dimensions: {p["numerical_dimensions"]}',
            f'Scalar coefficient (molecular tensor separate): {p.get("scalar_coefficient")}',
            f'Estimation tolerance: {p["estimation_tolerance"]:g}; certified complete-tensor error: unavailable',
            f'Planned source rows (upper estimate): {p["source_rows_estimate"]}'])
        heading('PHYSICAL-TO-NUMERICAL COORDINATE MAP')
        if len(group.get('physical_time_variants',()))>1:
            out.append('Shared numerical rule; physical source descriptions remain distinct:')
            for variant in group['physical_time_variants']:
                out.append('  Pathways '+str(variant['pathways'])+': '+str([b['occurrences'] for b in variant['bindings']]))
            out.append('Affine equations below show the first source variant; JSON preserves each physical variant.')
        for binding in p.get('physical_time_bindings',()):
            chart=binding['problem'];coordinates=chart['coordinates']
            out.append('Original binding chart: '+', '.join(c['label']+' ['+c['operation']+']' for c in coordinates))
            for field in binding['fields']:
                if field['envelope_center'] is not None:
                    a=field['envelope_center']
                    out.append(f"  T_{field['name']} = "+_expression(a['offsets'][0],a['slopes'][0],coordinates)+' au (envelope center)')
            for pin in binding['observation_pins']:
                a=pin['time'];out.append(f"  observation t{pin['event']} = "+_expression(a['offsets'][0],a['slopes'][0],coordinates)+' au')
            for j,(offset,row) in enumerate(zip(chart['affine_event_map']['offsets'],chart['affine_event_map']['slopes'])):
                out.append(f'  t{j} = '+_expression(offset,row,coordinates))
        if not p.get('physical_time_bindings'):
            out.append('Original physical center mapping not recorded on this plan; no inverse mapping is inferred.')
        heading('EXACT REDUCTIONS AND DOMAIN LOCALIZATION')
        for labels in p.get('scalar_gaussian_reductions', ()):
            out.append('Analytically integrated field variables: ' + ', '.join(labels))
        if p.get('uncalibrated_rule'):
            out.append('The grid uses an unverified scalar estimate. No automatic refinement is performed.')
        for c in p['original_coordinate_table']:
            if c['status'] in {'eliminated','jointly_rebound'}:out.append(f'Original {c["label"]}: {c["mathematical_operation"]}; {c["status"]} by {c["treatment"]}; domain {c["original_domain"]}')
        for step in p['coordinate_transformations']:
            removed=[c for c in step['input_coordinates'] if c not in step['output_coordinates']]
            out.append(f'Reduction group: {step["kind"]}; affected/eliminated: {removed}; exact: {step["exact"]}')
            if step['substitution'] is None:
                out.append('  Marginalization/domain binding: no pointwise equality with a remaining molecular duration is asserted.')
            if step['substitution'] is not None:
                coordinates=step['output_problem']['coordinates'];a=step['substitution']
                out.extend('  '+name+' = '+_expression(offset,row,coordinates) for name,offset,row in zip(step['input_coordinates'],a['offsets'],a['slopes']))
        geometry=p['reduced_problem'];coordinates=geometry['coordinates']
        heading('EVENT TIMES AND MOLECULAR DURATIONS (au)')
        for key,symbol in (('affine_event_map','t'),('molecular_duration_map','tau')):
            mapping=geometry[key]
            out.extend(f'{symbol}{j} = '+_expression(offset,row,coordinates) for j,(offset,row) in enumerate(zip(mapping['offsets'],mapping['slopes'])))
        if not any(geometry['affine_event_map']['slopes'][-1]) and geometry['affine_event_map']['offsets'][-1]==0:
            out.append('The final event is the zero-time reference; earlier negative event times are not negative propagation durations.')
        for harmonic in p['harmonics']:
            out.append('Extracted harmonic exp(-i Omega T): '+json.dumps(harmonic,sort_keys=True)+' (frequency in hartree; reference time in au)')
        if p['harmonics']:
            out.append('The selected event is a time reference. Negative earlier event times denote positive propagation before that reference, not negative molecular durations.')
        heading('REMAINING NUMERICAL OPERATIONS')
        if md:out.extend(['','| Coordinate | Molecular intervals affected | Mathematical operation | Numerical treatment | Order | Bounds (coordinate units) |','|---|---|---|---|---|---|'])
        else:out.append('Coordinate | Molecular intervals affected | Mathematical operation | Numerical treatment | Order | Bounds (coordinate units)')
        for rule in p['quadrature_rules']:
            deps=rule.get('molecular_duration_dependencies')
            dependencies='unavailable' if deps is None else ', '.join('tau'+str(j) for j in deps) or 'none'
            out.append(('| ' if md else '')+f'{rule["label"]} | {dependencies} | {rule["mathematical_operation"]} | {rule["method"]}'+(' + direct Fourier contraction' if rule['fourier_contraction'] else '')+f' | {rule["order"]} | {rule["bounds"]}'+(' |' if md else ''))
        for rule in p['quadrature_rules']:
            estimator=rule.get('difficulty_estimator',{})
            if estimator.get('status') != 'available':
                out.append(f"Estimator {rule['label']}: {estimator.get('status')}; {estimator.get('note') or ''}".rstrip('; '))
        if p.get('resource_estimate') is not None:
            out.append('Scalar traversal/output preflight (Gaussian workspace separate): '+json.dumps(p['resource_estimate'],sort_keys=True))
        for child in p['parameter_groups']:
            out.append(f'Conditional leaf {child["identity"]}: {child["parameter_case_count"]} parameter cases; frozen rules '+str([(r['label'],r['method'],r['order']) for r in child['plan']['quadrature_rules']]))
        if 'scalar_factors' in p:
            heading('DETAIL')
            out.append(json.dumps({k:p[k] for k in ('original_problem','reduced_problem','scalar_factors','constraints','operations','quadrature_rules')},indent=2,sort_keys=True))
        else:
            out.append('Preparation operations: '+', '.join(str(op[0]) for op in p['operations']))
    if record.get('planning_work') is not None:
        heading('NUMERICAL PLANNING AND CONVERGENCE EVIDENCE')
        work=record['planning_work']
        out.append('Optional planning work: '+json.dumps(work if record.get('detail') else
            {k:work[k] for k in ('work','probes','reference_nodes','cache_hits','policy_identity') if k in work},indent=2,sort_keys=True))
        out.append('Planning estimates are advisory; complete-tensor evidence is available only when recorded by execution.')
    if record.get('compiled_temporal_requests'):
        heading('COMPILED PHYSICAL TIME REQUESTS (no quadrature selected)')
        for request in record['compiled_temporal_requests']:
            out.append(json.dumps(request,indent=2,sort_keys=True))
    if record.get('physical_binding_error'):
        heading('PHYSICAL BINDING INCOMPLETE');out.append(json.dumps(record['physical_binding_error']))
    if 'acquisition' in record:
        heading('ACQUISITION');out.append(json.dumps(record['acquisition'],indent=2,sort_keys=True))
    if record.get('quantum_boundary_phases'):
        heading('PREPARED QUANTUM BOUNDARY PHASES')
        out.append(json.dumps(record['quantum_boundary_phases'],indent=2,sort_keys=True))
    if record.get('execution_metrics') is not None:
        heading('EXECUTED STATISTICS (null = unavailable)');out.append(json.dumps(record['execution_metrics'],indent=2,sort_keys=True))
    if record.get('preparation_error'):
        heading('PREPARATION FAILED');out.append(json.dumps(record['preparation_error'],indent=2,sort_keys=True))
    if not companion and record.get('limitations'):
        heading('LIMITATIONS');out.extend(record['limitations'])
    if md and nodes and not companion:
        heading('DEPENDENCY GRAPH')
        out.extend(['```mermaid','graph LR'])
        out.extend(f'  {n}[{json.dumps(label)}]' for n,label in nodes)
        out.extend(f'  {a} -->|{json.dumps(label)}| {b}' for a,b,label in edges)
        out.append('```')
    return '\n'.join(out)+'\n'


def export_nodes(bindings,path):
    """Explicit streaming export: actual affine source rows, never molecules."""
    from ..temporal import iter_blocks
    from ..temporal.model import IntegralPlan
    from ..temporal.nodes import iter_rule_blocks
    seen=set()
    with Path(path).open('w') as stream:
        for _,plan in bindings:
            if plan.identity in seen:continue
            seen.add(plan.identity)
            def frozen_blocks():
                # Read the canonical nonrectangular/stored source blocks, never
                # replace them with a product of nominal 1D rules.
                from ..temporal.model import IntegralBlock
                for source in plan.node_blocks:
                    for first in range(0,len(source.weights),256):
                        sl=slice(first,first+256);q=source.coordinates[sl]
                        yield IntegralBlock(q,plan.problem.event_map.event_times(q),
                            source.molecular_rows[sl],source.weights[sl])
            blocks=(iter_blocks(plan) if isinstance(plan,IntegralPlan) else
                    frozen_blocks() if plan.node_blocks else iter_rule_blocks(plan))
            for block in blocks:
                if not isinstance(plan,IntegralPlan) and not plan.node_blocks:
                    _,_,q,events,rows,weights=block
                    from ..temporal.model import IntegralBlock
                    block=IntegralBlock(q,events,rows,weights)
                stream.write(json.dumps(value(dict(plan_identity=plan.identity,
                    parameter_case=getattr(block,'parameter_case',None),coordinates=block.coordinates,
                    molecular_intervals=block.molecular_intervals,weights=block.weights),arrays=True),allow_nan=False)+'\n')


def _diagnostic_number(record):
    if record.get('status') == 'ok':
        return f"{record['value']:.6g}"
    return record.get('status', 'undefined') + ': ' + str(record.get('reason', 'unavailable'))


def _reduction_diagnostics(diagnostics, *, detail=False, md=False):
    if not diagnostics:
        return []
    if diagnostics['status'] != 'ok':
        return ['Diagnostics: '+diagnostics.get('reason', diagnostics['status'])]
    detail_notice = None
    if detail and not diagnostics.get('detail'):
        detail_notice = diagnostics.get('detail_status', {}).get('reason',
            'Detailed original-model data unavailable; reprepare with diagnostic detail enabled.')
        detail = False
    out=['', '### Coupling and excluded contributions' if md else 'Coupling and excluded contributions',
         '', '| Surface | Potential eta_H | Kinetic eta_M | Excluded force norm (hartree/Q) | Conditional relaxation (hartree) | Curvature chi_H |',
         '| --- | --- | --- | --- | --- | --- |']
    if detail_notice:
        out.insert(0, 'Detailed diagnostics undefined: '+detail_notice)
    for name, surface in diagnostics['surfaces'].items():
        cells=[name]+[_diagnostic_number(surface[key]) for key in
            ('eta_H','eta_M','excluded_force_norm','excluded_relaxation_energy','curvature_relative_norm')]
        out.append('| '+' | '.join(cells)+' |')
    out.extend(['', 'Force = minus gradient. Conditional relaxation holds retained coordinates at the frozen origin.',
        'These characterize the original harmonic model, not spectral error or a mode-selection recommendation.'])
    partitions=diagnostics['partition']
    out.append(f"Excluded dimensions: explicit {partitions['explicit']['excluded_dimension']}; final {partitions['final']['excluded_dimension']}; additional cutoff {partitions['cutoff_additional_rank']}.")
    selection = diagnostics.get('selection', {})
    for label, key in [('Original normal modes explicitly excluded', 'explicit_original_indices_1based'),
                       ('Original modes excluded by cutoff', 'cutoff_original_indices_1based')]:
        if key not in selection:
            continue  # Older schema-1 summaries did not retain selection sources.
        indices = selection[key]
        preview = indices if detail else indices[:6]
        suffix = f' (showing 6 of {len(indices)}; use --detail for all)' if len(preview) < len(indices) else ''
        out.append(label+': '+str(preview)+suffix)
    constrained = selection.get('constrained_reference_cutoff_modes', [])
    if constrained:
        shown = constrained if detail else constrained[:6]
        out.append('Additional constrained-reference modes excluded by cutoff (not original-mode indices): '+
            ', '.join(f"{v['index_1based']} ({v['frequency_au']:.8g} au)" for v in shown))
        if len(shown) < len(constrained):
            out.append(f'Showing {len(shown)} of {len(constrained)} constrained-reference modes; use --detail for all.')
    shown_properties = list(diagnostics['properties'].items())
    if not detail and len(shown_properties) > 8:
        out.append(f'Showing 8 of {len(shown_properties)} properties; use --detail for all.')
        shown_properties = shown_properties[:8]
    for name, prop in shown_properties:
        if prop['status']!='ok':
            out.append(f"{name}: HT diagnostic {prop['status']}: {prop['reason']}.")
            continue
        degrees=prop['degrees']
        summary=[]
        for degree, values in degrees.items():
            if 'any_excluded_norm' in values:
                summary.append(f"degree {degree}: excluded coefficient norm {_diagnostic_number(values['any_excluded_norm'])} ({values['any_excluded_norm']['units']})")
        out.append(f"{name} ({prop.get('property_kind','property')}): "+'; '.join(summary)+'. Not an intensity.')
    if not detail:
        # Keep mode previews bounded even on a large molecule.
        for name, surface in diagnostics['surfaces'].items():
            corr=surface['correspondence']
            if corr['status']!='ok':
                out.append(f"{name}: mode correspondence {corr['status']}: {corr['reason']}.")
                continue
            entries = dict(corr['value']['explicit_original_modes'], **corr['value'].get('cutoff_original_modes', {}))
            for index, mode in sorted(entries.items(), key=lambda item: int(item[0])):
                sources = '+'.join(mode.get('selection_sources', ['explicit']))
                contributions=', '.join(f"{entry['native_mode']} ({entry['weight']:.1%})" for entry in mode['largest_contributions'][:3])
                out.append(f"{name}, excluded original mode {index} ({sources}, {mode['frequency_au']:.8g} au): native contributions {contributions}.")
            total = corr['value'].get('total_correspondence_original_modes', corr['value']['total_explicit_original_modes'])
            if len(entries) < total:
                out.append(f'{name}: showing {len(entries)} of {total} original-mode correspondences; use --detail for all.')
        out.append('Detailed molecular diagnostics: '+diagnostics['detail_command'])
        return out
    out.extend(['', '### Detailed molecular diagnostics' if md else 'Detailed molecular diagnostics',
                'Coefficient coverage is the ARIES normalized variant; no iterative Bloino mode deletion is applied.'])
    for key in ('explicit','final'):
        part=partitions[key]
        weights=', '.join(f"{i+1}: {w:.6g}" for i,w in enumerate(part['original_chart_excluded_weights']))
        out.append(f'{key} excluded projector weights in the canonical original chart: '+weights)
    if 'geometric' in diagnostics:
        geometry=diagnostics['geometric']
        out.append('Geometric-only original-mode projector weights: '+', '.join(
            f"{i+1}: {w:.6g}" for i,w in enumerate(geometry['partition']['original_chart_excluded_weights'])))
        out.append(f"Constraint residual {geometry['constraint_residual']:.6g}; second-order residual {geometry['second_order_constraint_residual']:.6g} Q^-1.")
    for name, surface in diagnostics['surfaces'].items():
        out.extend(['', f'#### Surface {name}' if md else f'Surface {name}'])
        if 'excluded_force' in surface:
            out.append('Excluded force components in the reported excluded basis (hartree/Q): '+str(surface['excluded_force']['value']))
        corr=surface['correspondence']
        if corr['status']=='ok':
            for direction,key in [('forward original (explicit)','explicit_original_modes'),('forward original (cutoff only)','cutoff_original_modes'),('reverse native','reverse_native_modes')]:
                out.append(direction+' mode correspondence:')
                for index, mode in corr['value'].get(key, {}).items():
                    c=mode['coverage_0_7']['value'];order=c['descending_indices_1based']
                    out.append(f"Mode {index} ({mode['frequency_au']:.8g} au): "+', '.join(
                        f"{k}: weight {c['weights'][k-1]:.6g}, cumulative {c['cumulative'][j]:.6g}" for j,k in enumerate(order)))
                    out.append('Coverage 0.7: '+str(c['selected_indices_1based'])+'; 0.9: '+str(mode['coverage_0_9']['value']['selected_indices_1based']))
        else:
            out.append('Mode correspondence '+corr['status']+': '+corr['reason'])
        C=surface.get('sharp_rosenstock_C_a')
        if C is not None:
            if C['status']!='ok':
                out.append('Sharp–Rosenstock C_a '+C['status']+': '+C['reason'])
            else:
                out.append('Sharp–Rosenstock C_a largest off-diagonal entries (full matrix in JSON): '+', '.join(
                    f"({v['i_1based']},{v['j_1based']})={v['value']:.6g}" for v in surface['largest_C_offdiagonal']))
    for name, prop in diagnostics['properties'].items():
        for degree, values in prop.get('degrees',{}).items():
            if 'sectors' in values:
                out.append(f'{name} degree {degree} ordered sector norms: '+', '.join(f"{k}={v['value']:.6g}" for k,v in values['sectors'].items()))
            elif 'sector_analysis' in values:
                out.append(f"{name} degree {degree}: {values['sector_analysis']['reason']}")
    return out
