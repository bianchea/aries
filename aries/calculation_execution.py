"""Prepare and execute ordinary INI calculations through canonical programs.

Input compilation is independent of propagation. Numerical coverage is checked
before molecular work, and export receives already measured native datasets.
"""
from __future__ import annotations

from . import __version__

from dataclasses import dataclass, replace,field
import numpy as np

from .calculation_ini import CalculationInputError, IniCalculation, load_calculation_ini
from .spectroscopy import parse_acquisition, prepare, execute
from .spectroscopy.calculation_bundle import CalculationBundle, NumericsSpec
from .spectroscopy.requests import AxisRequest, FieldFrequency, FrequencyCoordinate, DifferenceCoordinate, Request

@dataclass(frozen=True)
class PreparedIniCalculation:
    calculation: IniCalculation
    prepared: tuple
    pathway_indices: tuple = ()
    event_plan: object = None
    signal_reference: tuple | None = None
    event_frequency_dual: tuple = ()
    realizations: tuple = ()
    retained_axes: tuple = ()
    planning_work: dict | None = field(default=None,compare=False,repr=False,
        metadata={'scientific_identity':False})

    source_calculation: IniCalculation | None = field(default=None,compare=False,repr=False,
        metadata={'scientific_identity':False})
    parameter_scan: object = None

    @property
    def temporal_plan_bindings(self):
        """Pathway memberships and frozen plans; never build a reporting grid."""
        if self.parameter_scan is not None:
            return tuple(((i,),p) for i,p in zip(self.pathway_indices,self.parameter_scan.sources,strict=True))
        if self.realizations and not self.prepared:
            parent={(name,path.semantic_hash):i for i,(name,path) in enumerate(self.calculation.pathways)}
            return tuple((tuple(parent[(child.calculation.pathways[i][0],child.calculation.pathways[i][1].semantic_hash)]
                                for i in members),plan)
                         for child in self.realizations for members,plan in child.temporal_plan_bindings)
        if self.event_plan is not None:
            plans=self.event_plan[-1]
            indices=self.pathway_indices
            if len(plans)==1:
                return ((indices,plans[0]),)
            return tuple(((i,),plan) for i,plan in zip(indices,plans,strict=True))
        indices=self.pathway_indices or tuple(range(len(self.prepared)))
        return tuple(((i,),plan) for i,item in zip(indices,self.prepared,strict=True)
                     for plan in item.inspection_temporal_plans)

    def explain(self):
        if self.parameter_scan is not None:
            return dict(self.calculation.explain(),parameter_axes=[a.as_dict() for a in self.parameter_scan.axes],
                parameter_cases=len(self.parameter_scan.cases),shared_molecular_traversals=len(self.parameter_scan.sources),
                temporal_plan_identities=[p.identity for p in self.parameter_scan.sources])
        if self.realizations and not self.prepared:
            return dict(self.calculation.explain(), realizations=[p.explain() for p in self.realizations])
        if self.event_plan is not None:
            names, temporal, observations, shape, quadratures = self.event_plan
            return dict(self.calculation.explain(), temporal_identity=temporal.identity,
                observation_order=observations, output_shape=(*shape, *((3,)*sum(
                    n not in dict(self.calculation.observation_polarizations) for n in observations))),
                prepared_pathways=len(self.prepared),
                event_source_orders=tuple(r.order for r in temporal.rules),
                event_source_bounds=tuple(c.bounds for c in temporal.problem.coordinates),
                quadrature_orders=[tuple(r.order for r in plan.resolved.rules) for plan in quadratures])
        return dict(self.calculation.explain(), prepared=[p.explain() for p in self.prepared],
                    retained_temporal_plans=[dict(identity=item.execution_plan.entries[0].plan.integral_plan.identity,
                        operations=item.execution_plan.entries[0].plan.integral_plan.operations,
                        estimated_rows=item.execution_plan.entries[0].plan.integral_plan.estimated_rows)
                        for item in self.prepared if item.execution_plan is not None
                        and item.execution_plan.entries[0].plan.integral_plan is not None
                        and item.execution_plan.entries[0].plan.integral_plan.parameter_cases],
                    optical_factor_binding='temporal_integral')


def prepare_calculation_ini(calculation):
    from .temporal.convergence import planning_budget,planning_record
    with planning_budget() as budget:
        from time import perf_counter
        started=perf_counter()
        try:result=_prepare_calculation_ini(calculation)
        except Exception as exc:
            exc.planning_work=planning_record(budget);raise
        if result.calculation.polarizations and result.calculation.acquisition == 'P':
            from .polarization_scan import bind_response
            optics = tuple(s.experiment(result.calculation.experiment) for s in result.calculation.polarizations)
            paths = (result.parameter_scan.paths if result.parameter_scan is not None else
                     (path for item in result.prepared for entry in item.execution_plan.entries
                      for channel in entry.plan.lowered_executable.channels for path in channel.pathways))
            for path in paths:
                bind_response(path.experiment, optics)
        plans=tuple(p for _,p in result.temporal_plan_bindings)
        budget['mathematics']=dict(quantum_histories=len(result.calculation.pathways),
            temporal_bindings=len(plans),distinct_frozen_plans=len({p.identity for p in plans}),
            numerical_dimensions=[sum(c.role in {'integrated','transformed'} for c in
                (p.integral.problem if hasattr(p,'integral') else p.problem).coordinates) for p in plans],
            affine_constraints=sum(len(getattr(p,'constraints',())) for p in plans),
            prospective_source_rows=sum(p.estimated_rows for p in plans) if all(hasattr(p,'estimated_rows') for p in plans) else None,
            scope='plan traversal upper estimates; grouping does not merge quantum histories')
        budget['total_preparation_seconds']=perf_counter()-started
        return replace(result,planning_work=planning_record(budget))


def _prepare_calculation_ini(calculation):
    """Lower supported v2.0 science through the existing canonical prepare API.

    Unsupported automatic domains fail before molecular evaluation. Output
    points are never reinterpreted as FFT source grids or guessed GL orders.
    """
    if not isinstance(calculation, IniCalculation):
        calculation = load_calculation_ini(calculation)
    from .spectroscopy.requests import DifferenceCoordinate, FieldTime, FrequencyCoordinate
    from .parameter_scan import prepare_shared_parameters, shared_parameter_axes
    if calculation.numerics.get('molecular_cache'):
        from .quadrature_input import uses_interval_chart
        policy=calculation.numerics.get('quadrature',{})
        if (calculation.acquisition!='P' or calculation.observations or calculation.boundary_cases
                or calculation.numerics['integration']!='fixed'
                or any(f.profile!='gaussian' for f in calculation.experiment.fields.values())
                or not uses_interval_chart({'quadrature.'+k+'.type':v for k,v in policy.items()})):
            raise CalculationInputError('molecular_cache currently requires a Gaussian polarization response with fixed interval quadrature')
    shared_axes = shared_parameter_axes(calculation)
    if shared_axes:
        shared = prepare_shared_parameters(calculation, shared_axes)
        if shared is not None:
            return shared
    if calculation.boundary_cases:
        # Same-slot selectors enumerate independent pure initial assignments.
        # Reuse the existing preparation for each boundary sector; no thermal
        # weight or coherence between orthogonal sectors is introduced.
        start,finish=calculation.provenance['endpoint_names']
        views=[];sectors={}
        surfaces=tuple(dict.fromkeys([path.steps[-1].after.surface for _,path in calculation.pathways]+
            [surface for _,surface,_ in calculation.boundary_cases if surface is not None]))
        for before,qualified,finals in calculation.boundary_cases:
            if qualified is not None and qualified not in calculation.model.surfaces:
                raise CalculationInputError('final electronic qualifier names an undeclared surface')
            for surface in surfaces:
                if qualified is not None and qualified!=surface:continue
                rows=sectors.setdefault((before,surface),[])
                rows.extend(q for q in finals if q not in rows)
        for (before,surface),finals in sectors.items():
            indices=[j for j,(_,path) in enumerate(calculation.pathways) if path.steps[-1].after.surface==surface]
            paths=tuple(calculation.pathways[j] for j in indices)
            groups=tuple((signature,tuple(indices.index(j) for j in members if j in indices))
                         for signature,members in calculation.groups if any(j in indices for j in members)) if paths else tuple((signature,()) for signature,_ in calculation.groups)
            child=replace(calculation,pathways=paths,groups=groups,boundary_cases=(),
                boundaries={start:before,finish:tuple(finals)},provenance=dict(calculation.provenance,
                    initial_occupation=before,initial_surface=calculation.provenance['initial_surface'],
                    final_surface=surface))
            views.append(prepare_calculation_ini(child))
        if not views:
            raise CalculationInputError('an empty projected sector needs an explicit electronic qualifier on its final occupation selector; no final surface is invented')
        if len(views)==1:return replace(views[0],source_calculation=calculation)
        return PreparedIniCalculation(calculation,(),realizations=tuple(views))
    if not calculation.pathways and not calculation.observations:
        return PreparedIniCalculation(calculation, (), signal_reference=_prepare_signal(calculation))
    if calculation.pathways and calculation.pathways[0][1].closure=='amplitude':
        from .spectroscopy.prepare import zero_pathway_property
        zero={name for name,block in calculation.model.properties.items() if block.is_identically_zero}
        active=[(index,path) for index,(_,path) in enumerate(calculation.pathways)
                if zero_pathway_property(path,calculation.model.properties,zero) is None]
        if not active:
            return PreparedIniCalculation(calculation,(),signal_reference=_prepare_signal(calculation))
    if (calculation.pathways and calculation.pathways[0][1].closure=='amplitude' and
            (any(f.profile in {'gaussian','impulsive'} for f in calculation.experiment.fields.values())
             or any(not isinstance(a.coordinate,FieldFrequency) for a in calculation.axes))):
        if calculation.numerics.get('time_points'):
            raise CalculationInputError('time_max/time_points does not select a unique finite-field source domain; use integration=fixed with source_order')
        exact=all(f.profile=='impulsive' for f in calculation.experiment.fields.values()) and all(
            all(step.use.fields for step in path.steps) for _,path in active)
        order=calculation.numerics.get('source_order',1 if exact else None)
        # Ordinary relative-delay transforms use the same causal source
        # convention in either closure. Expert declared domains override it;
        # output frequency samples never supply source-time bounds.
        delay_domains={a.label:(0.,'+infinity') for a in calculation.axes
                       if isinstance(a.coordinate,FrequencyCoordinate) and
                       isinstance(a.coordinate.source,DifferenceCoordinate)}
        delay_domains.update(calculation.numerics.get('delay_domains',{}))
        prepared=[];indices=[]
        from .quadrature_input import for_path
        for index,path in active:
            count=sum(any(calculation.experiment.fields[f.name].profile=='gaussian' for f in step.use.fields)
                      for step in path.steps)
            temporal=dict(kind='support_gauss_legendre',orders=[] if order is None else [order]*max(1,count),
                order_mode='auto' if order is None else 'fixed',
                full_gaussian_domain=True,tail_tolerance=calculation.numerics['estimation_tolerance'],
                observation_window=calculation.numerics.get('observation_window',()),
                delay_domains=delay_domains,quadrature=for_path(calculation,path),
                quadrature_fixed=bool(calculation.numerics.get('quadrature')) and calculation.numerics['integration']=='fixed')
            if order is None:temporal.pop('orders')
            bundle=CalculationBundle(calculation.model,calculation.dynamics,calculation.experiment,
                Request(calculation.boundaries,calculation.axes,provenance='strict physical finite-field INI'),
                NumericsSpec({'temporal':temporal, 'workers':calculation.numerics['workers']}),calculation.source,calculation.provenance['science_identity'])
            item=prepare(path,parse_acquisition(calculation.acquisition),bundle)
            item.molecular_kernel.molecular_kernel.runtime_context.gaussian_backend=calculation.numerics['backend']
            prepared.append(item);indices.append(index)
        return PreparedIniCalculation(calculation,tuple(prepared),pathway_indices=tuple(indices),signal_reference=_prepare_signal(calculation))
    retained = tuple((i,a) for i,a in enumerate(calculation.axes)
        if isinstance(a.coordinate,DifferenceCoordinate) and isinstance(a.coordinate.left,FieldTime)
        and a.disposition in {'scan','retain','sample'})
    if retained and not calculation.observations:
        return _prepare_retained_calculation(calculation,retained)
    reference = _prepare_signal(calculation)
    if calculation.acquisition == "C" and not calculation.observations:
        raise CalculationInputError("C requires a named terminal observation and relative event-time coordinates")
    if calculation.observations and calculation.acquisition == "C":
        from .spectroscopy.prepare import prepare_event_grid
        try:
            paths, event_plan = prepare_event_grid(calculation)
        except ValueError as exc:
            raise CalculationInputError(str(exc) + '; use aries pathways for inspection') from exc
        dual = _observation_frequency_dual(calculation,event_plan[0],event_plan[1].problem)
        ids={p.pathway_id for p in paths}
        indices=tuple(i for i,h in enumerate(calculation.symbolic_pathways) if h.pathway_id in ids)
        return PreparedIniCalculation(calculation, paths, event_plan=event_plan,
            pathway_indices=indices,event_frequency_dual=dual,signal_reference=reference)
    if calculation.observations and calculation.acquisition not in {'A','|A|2'}:
        raise CalculationInputError("the supplied internal observation contract has no execution lowering; ordinary ordered P/E requests use the correlation contract",classification='implementation_coverage_blocker',stage='physical_time_binding')
    line = calculation.provenance['input_locations'].get('numerics.integration', 1)
    context = f'{calculation.source}:{line} [numerics].integration: '
    if (calculation.pathways[0][1].closure == 'response' and
            calculation.numerics['integration'] in {'auto','fixed'}):
        if calculation.acquisition!='P':
            raise CalculationInputError(context+'the driven-response assembly requires the internal complex polarization contract before typed Acquisition',classification='implementation_coverage_blocker',stage='physical_time_binding')
        zero_properties = {name for name, block in calculation.model.properties.items()
                           if block.is_identically_zero}
        prepared, indices = [], []
        for index, (_name, path) in enumerate(calculation.pathways):
            bundle=_response_bundle(calculation,path,zero_properties=zero_properties)
            if bundle is None:continue
            prepared.append(prepare(path, parse_acquisition(calculation.acquisition), bundle))
            indices.append(index)
        return PreparedIniCalculation(calculation, tuple(prepared), pathway_indices=tuple(indices), signal_reference=reference)
    if any(field.profile != 'monochromatic' for field in calculation.experiment.fields.values()):
        raise CalculationInputError(context + 'no physical-event lowering was selected for the finite projected source',classification='implementation_coverage_blocker',stage='physical_time_binding')
    if any(not isinstance(axis.coordinate, FieldFrequency) for axis in calculation.axes):
        raise CalculationInputError(context + 'the stationary projected contract does not yet lower the declared external time coordinates',classification='implementation_coverage_blocker',stage='physical_time_binding')
    axes = list(calculation.axes)
    numerics = NumericsSpec({'relative_tolerance':calculation.numerics['estimation_tolerance']}
        if calculation.numerics['integration']=='auto' or calculation.numerics.get('source_order') or calculation.numerics.get('quadrature') else {'projected_transform': {
        'tmax': calculation.numerics['time_max'], 'npoints': calculation.numerics['time_points'], 't0': 0.}})
    if calculation.numerics.get('source_order'):
        numerics=NumericsSpec(dict(numerics.values,temporal={'source_order':calculation.numerics['source_order']}))
    if calculation.numerics.get('quadrature'):
        numerics=NumericsSpec(dict(numerics.values,temporal={'quadrature':calculation.numerics['quadrature'],
            'quadrature_fixed':calculation.numerics['integration']=='fixed'}))
    numerics = NumericsSpec(dict(numerics.values, workers=calculation.numerics['workers']))
    request = Request(calculation.boundaries, tuple(axes), provenance='strict INI v2.0')
    bundle = CalculationBundle(calculation.model, calculation.dynamics,
        calculation.experiment, request, numerics, calculation.source,
        calculation.provenance['science_identity'])
    if calculation.pathways[0][1].closure!='amplitude':
        active=[(i,path) for i,(_,path) in enumerate(calculation.pathways)]
    from .quadrature_input import for_path
    def prepare_path(path):
        local=bundle
        if calculation.numerics.get('quadrature'):
            temporal=dict(numerics.values.get('temporal',{}),quadrature=for_path(calculation,path))
            local=replace(bundle,numerics=NumericsSpec(dict(numerics.values,temporal=temporal)))
        return prepare(path,parse_acquisition(calculation.acquisition),local)
    prepared = tuple(prepare_path(path) for _index,path in active)
    for p in prepared:
        p.molecular_kernel.molecular_kernel.runtime_context.gaussian_backend = calculation.numerics['backend']
    # The physical optical coefficient is already in TemporalIntegral, at its
    # actual event time. No separately evaluated source factor is applied.
    return PreparedIniCalculation(calculation, prepared,pathway_indices=tuple(i for i,_ in active))


def _response_bundle(calculation,path, *, zero_properties=None):
    """Bind physical input once; temporal mathematics owns scalar reduction."""
    from .spectroscopy.temporal_binding import lower_field_coordinates
    from .spectroscopy.prepare import zero_pathway_property
    if zero_pathway_property(path, calculation.model.properties, zero_properties) is not None:
        return None
    if calculation.numerics.get('time_points'):
        raise CalculationInputError('a fixed time_max/time_points grid does not identify source coordinates in a general driven response; use integration=fixed with source_order for its physically bound domains')
    from .quadrature_input import for_path
    quadrature=for_path(calculation,path)
    # An explicitly bounded final duration needs no invented positive lifetime
    # merely to construct an automatic cutoff before applying the fixed rule.
    final_rule={} if quadrature is None else dict(quadrature.get('',{}),
        **quadrature.get(f'interval_{len(path.steps)-1}',{}))
    declared_window=final_rule.get('domain')
    lowered=lower_field_coordinates(path,calculation.experiment,calculation.axes,
        calculation.dynamics,calculation.model,tolerance=calculation.numerics['estimation_tolerance'],
        reference_field=next(n for n,_ in reversed(calculation.event_groups[0]) if n in calculation.experiment.fields),
        observation_window=declared_window)
    if lowered is None:return None
    axes,bounds,contraction,integral=lowered
    experiment=replace(calculation.experiment,response_weighting='applied_fields' if contraction is None else 'bare',
        field_fourier_contraction=contraction,temporal_integral=integral,
        fields={name:replace(field,center=0.) for name,field in calculation.experiment.fields.items()})
    return CalculationBundle(calculation.model,calculation.dynamics,experiment,
        Request(calculation.boundaries,axes,provenance='strict INI v2.0'),
        NumericsSpec({'temporal':{'kind':'multi_axis_scan','order_mode':'auto',
            'interval_bounds':bounds,'tolerance':calculation.numerics['estimation_tolerance'],
            'source_order':calculation.numerics.get('source_order'),
            **({'quadrature':quadrature,'quadrature_fixed':calculation.numerics['integration']=='fixed'}
               if quadrature is not None else {})},
            'workers':calculation.numerics['workers'],'gaussian_backend':calculation.numerics['backend']}),
        calculation.source,calculation.provenance['science_identity'])


def _prepare_retained_calculation(calculation,retained):
    """Compile each physical pathway once and freeze conditional source rules.

    Retained values carry no integration measure. They parameterize the common
    integral plan; compatibility realization views share the compiled program.
    """
    from itertools import product
    from .spectroscopy.prepare import (_prepare_response_execution,plan_request)
    from .temporal.integral import retained_plan
    from .temporal.model import Coordinate
    if calculation.pathways[0][1].closure!='response':
        raise CalculationInputError('the retained-response optimization received a projected history without a physical-event lowering',classification='implementation_coverage_blocker',stage='physical_time_binding')
    points=tuple(product(*(a.values for _,a in retained)))
    parameter_shape=tuple(len(a.values) for _,a in retained)
    realized=[]
    for values in points:
        axes=list(calculation.axes)
        for (index,axis),value in zip(retained,values):axes[index]=replace(axis,disposition='fixed',values=float(value))
        realized.append(replace(calculation,axes=tuple(axes)))
    references=tuple(_prepare_signal(c) for c in realized)
    reference=None if references[0] is None else tuple(tuple(r) for r in references)
    cases=[[] for _ in points];active=[[] for _ in points];parents=[];indices=[]
    output_axes=tuple((a.label,tuple(a.values)) for a in calculation.axes if a.disposition not in {'fixed','integrate'})
    parameters=tuple(Coordinate(a.label,'retained',values=tuple(a.values)) for _,a in retained)
    zero_properties = {name for name, block in calculation.model.properties.items()
                       if block.is_identically_zero}
    for index,(_name,spec) in enumerate(calculation.pathways):
        cache={};base=None;program=None;children=[]
        for point,c in enumerate(realized):
            bundle=_response_bundle(c,spec,zero_properties=zero_properties)
            if bundle is None:
                children.append(None);continue
            if base is None:
                variant=prepare(spec,parse_acquisition(calculation.acquisition),bundle,_pathway_cache=cache)
                base=variant
                # Strict INI adds only the requested temporal operations here;
                # the underlying canonical operator program is reused below.
                definition=replace(base.program.definition,channels={name:replace(channel,axis_operations=())
                    for name,channel in base.program.definition.channels.items()})
                program=replace(base.program,definition=definition,symbolic_ir=replace(base.program.symbolic_ir,definition=definition))
            else:
                request=plan_request(spec,bundle,program)
                compiled,execution=_prepare_response_execution(program,base.acquisition,bundle,request,
                    set(bundle.numerics.values),pathway_cache=cache,materialize=False)
                variant=replace(base,bundle=bundle,program=compiled,request_plan=request,execution_plan=execution)
            entries=[]
            for entry in variant.execution_plan.entries:
                from .temporal.nodes import freeze_axis_rules
                source=entry.plan;resolved=freeze_axis_rules(source.resolved_temporal_plan)
                integral=replace(source.integral_plan,resolved=freeze_axis_rules(source.integral_plan.resolved))
                lowered=replace(source.lowered_executable,temporal_bindings=tuple(
                    (name,intervals,resolved) for name,intervals,_rule in source.lowered_executable.temporal_bindings))
                entries.append(replace(entry,plan=replace(source,resolved_temporal_plan=resolved,
                    integral_plan=integral,lowered_executable=lowered)))
            variant=replace(variant,execution_plan=replace(variant.execution_plan,entries=tuple(entries)))
            if not children or all(child is None for child in children):base=variant
            child=variant.execution_plan.entries[0].plan.integral_plan
            if child is None:raise CalculationInputError('retained response is missing a frozen temporal integral')
            children.append(child);cases[point].append(variant);active[point].append(index)
        if base is None:continue
        template=base.execution_plan.entries[0].plan.integral_plan
        children=[p if p is not None else replace(template,integral=replace(template.integral,coefficient=0.),
            estimated_rows=0,operations=(('exact_zero',True),)) for p in children]
        common=retained_plan(tuple((np.unravel_index(j,parameter_shape),p) for j,p in enumerate(children)),parameters,output_axes)
        from ._semantic_identity import semantic_digest
        entries=tuple(replace(e,plan=replace(e.plan,integral_plan=common,
            plan_hash=semantic_digest((e.plan.plan_hash,common.identity)))) for e in base.execution_plan.entries)
        parents.append(replace(base,execution_plan=replace(base.execution_plan,entries=entries)));indices.append(index)
    views=tuple(PreparedIniCalculation(c,tuple(p),pathway_indices=tuple(i),signal_reference=ref)
                for c,p,i,ref in zip(realized,cases,active,references))
    return PreparedIniCalculation(calculation,tuple(parents),pathway_indices=tuple(indices),
        signal_reference=reference,realizations=views,retained_axes=tuple(a for _,a in retained))


def execute_calculation_ini(prepared, *, molecular_cache=None):
    """Execute canonically, then present coordinates in strict declaration order."""
    if molecular_cache is None and prepared.calculation.numerics.get('molecular_cache'):
        from .molecular_cache import NPZMolecularCache
        from .calculation_ini import _source_hash
        path=prepared.calculation.numerics['molecular_cache']
        from .temporal.partition import current_source_session
        session=current_source_session()
        if session is not None and not hasattr(session,'part'):
            # Source merge replays contracted arrays; it never needs a row archive.
            return execute_calculation_ini(prepared,molecular_cache={})
        if session is not None and hasattr(session,'part'):
            from pathlib import Path
            i,n=session.part
            target=Path(path);path=str(target.with_name(f'{target.stem}.part{i}-of-{n}{target.suffix}'))
        with NPZMolecularCache(path,_source_hash()) as cache:
            result=execute_calculation_ini(prepared,molecular_cache=cache)
            return replace(result,provenance=dict(result.provenance,molecular_cache=dict(
                path=path,schema=cache.metadata['schema'],archive_hits=cache.hits)))
    from time import perf_counter
    started=perf_counter()
    from .temporal.convergence import execution_budget
    with execution_budget() as budget:
        if prepared.calculation.experiment.fields and not prepared.realizations:
            from .temporal.convergence import preflight_sources
            plans=tuple(p for _,p in prepared.temporal_plan_bindings)
            if all(hasattr(p,'integral') for p in plans):preflight_sources(plans)
        result = _execute_calculation_ini(prepared, molecular_cache=molecular_cache)
    result=replace(result,provenance=dict(result.provenance,numerical_work_budget=dict(budget)))
    declared = prepared.calculation.provenance.get('output_coordinate_order', ())
    datasets = []
    for dataset in result.datasets:
        terminal=prepared.calculation.provenance.get('terminal_observation')
        if terminal and 'energy_transfer' in dataset.axes and prepared.calculation.band_grid is not None:
            from .calculation_ini import _ENERGY
            unit=prepared.calculation.provenance['units']['amplitudes.spectrum']['input']
            dataset=replace(dataset,axes=tuple(terminal if x=='energy_transfer' else x for x in dataset.axes),
                coordinates={terminal if k=='energy_transfer' else k:(np.asarray(v)/_ENERGY[unit] if k=='energy_transfer' else v) for k,v in dataset.coordinates.items()},
                axis_units={terminal if k=='energy_transfer' else k:(unit if k=='energy_transfer' else v) for k,v in dataset.axis_units.items()})
        if terminal and any(x in dataset.axes for x in ('detector_frequency','detector_time')):
            rename={x:terminal for x in ('detector_frequency','detector_time') if x in dataset.axes}
            dataset=replace(dataset,axes=tuple(rename.get(x,x) for x in dataset.axes),
                coordinates={rename.get(k,k):v for k,v in dataset.coordinates.items()},
                axis_units={rename.get(k,k):v for k,v in dataset.axis_units.items()})
        if terminal and 'acquisition' in dataset.axes:
            dataset=replace(dataset,axes=tuple(terminal if x=='acquisition' else x for x in dataset.axes),
                coordinates={terminal if k=='acquisition' else k:v for k,v in dataset.coordinates.items()},
                axis_units={terminal if k=='acquisition' else k:v for k,v in dataset.axis_units.items()})
        # Observation execution retains canonical affine coordinate labels;
        # present them in the user's declared physical difference order.
        aliases={name:(name.split('-')[1]+'_to_'+name.split('-')[0])
                 for name in declared if prepared.calculation.observations and '-' in name}
        leading = tuple(aliases.get(name,name) for name in declared if aliases.get(name,name) in dataset.axes)
        desired = leading+tuple(name for name in dataset.axes if name not in leading)
        if desired != dataset.axes:
            dataset = replace(dataset, axes=desired, values=np.transpose(dataset.values,
                tuple(dataset.axes.index(name) for name in desired)))
        datasets.append(dataset)
    provenance=dict(result.provenance)
    provenance['inspection_binding']={
        'schema':'aries-plan-binding/1',
        'science_identity':prepared.calculation.provenance['science_identity'],
        'source_python_sha256':prepared.calculation.provenance['source_python_sha256'],
        'temporal_plan_identities':sorted({plan.identity for _,plan in prepared.temporal_plan_bindings})}
    provenance['execution_seconds']=perf_counter()-started
    from . import setting
    optical_evaluations=0;observed_optical=False
    if setting.INSPECT.get():
        for _,plan in prepared.temporal_plan_bindings:
            kernel=getattr(getattr(plan,'integral',None),'scalar_kernel',None)
            counters=getattr(kernel,'_work',None)
            if counters is not None:
                observed_optical=True;optical_evaluations+=counters.get('evaluations',0)
    setting.inspect_print('EXECUTION AND CONVERGENCE\n'
        f'  Unique molecular tuples: {provenance.get("unique_molecular_tuples","not separately recorded")}\n'
        f'  Optical weight evaluations: {optical_evaluations if observed_optical else "not separately recorded for analytical/specialized weights"}\n'
        f'  Molecular evaluations: {budget.get("molecular_evaluations", "unavailable")}\n'
        f'  Source rows: {budget.get("source_rows", "unavailable")}\n'
        f'  Execution seconds: {provenance["execution_seconds"]}\n'
        f'  Quadrature assessment: {provenance.get("numerical_evidence", "see result numerical evidence")}')
    return replace(result, datasets=tuple(datasets),provenance=provenance)


def _execute_calculation_ini(prepared, *, molecular_cache=None):
    """Evaluate a frozen canonical calculation and create native typed results.

    Projected optical strengths are measured by the existing execution layer.
    Distinguishable final vibrational states are broadened incoherently here in
    the production measurement pipeline, never in an exporter or comparator.
    """
    from .results.calculation import CalculationDataset, CalculationResult
    from .spectroscopy.requests import FrequencyCoordinate, DifferenceCoordinate
    from .postprocessing.broadening import broaden_transition_strengths
    calculation = prepared.calculation
    if prepared.parameter_scan is not None:
        from .parameter_scan import execute_shared_parameters
        return execute_shared_parameters(prepared,molecular_cache=molecular_cache)
    if prepared.realizations and not prepared.prepared and not prepared.retained_axes:
        results=[execute_calculation_ini(child,molecular_cache=molecular_cache) for child in prepared.realizations]
        return CalculationResult(tuple(dataset for result in results for dataset in result.datasets),
            dict(calculation.provenance,boundary_sectors=[dict(r.provenance) for r in results],
                molecular_evaluations=sum(r.provenance.get('molecular_evaluations',0) for r in results)))
    if prepared.realizations and not prepared.prepared:
        from .calculation_ini import _UNITS
        cache = {} if molecular_cache is None else molecular_cache
        results = [execute_calculation_ini(p,molecular_cache=cache) for p in prepared.realizations]
        labels = tuple(f'{a.coordinate.left.field}-{a.coordinate.right.field}' for a in prepared.retained_axes)
        axis_units = {}
        axes = {}
        for label,a in zip(labels,prepared.retained_axes):
            key = f'coordinates.{a.coordinate.right.field} -> {a.coordinate.left.field}'
            unit = calculation.provenance['units'].get(key,{}).get('input','au')
            axes[label] = np.asarray(a.values)/_UNITS['time'][1][unit]
            axis_units[label] = unit
        shape = tuple(len(v) for v in axes.values())
        datasets = []
        for j,base in enumerate(results[0].datasets):
            value = np.stack([r.datasets[j].values for r in results]).reshape((*shape,*base.values.shape))
            names=(*labels,*base.axes)
            datasets.append(replace(base,axes=names,
                coordinates={**axes,**base.coordinates},axis_units={**axis_units,**base.axis_units},values=value))
        return CalculationResult(tuple(datasets),dict(calculation.provenance,
            realizations=[r.provenance for r in results],retained_optical_parameters=labels,
            molecular_evaluations=sum(r.provenance.get('molecular_evaluations', 0) for r in results)))
    if prepared.event_plan is not None:
        from .spectroscopy.execution import execute_event_grid
        result = execute_event_grid(prepared, molecular_cache=molecular_cache)
        from .spectroscopy.prepare import zero_pathway_property
        zeros = {name for name, block in calculation.model.properties.items() if block.is_identically_zero}
        screened = [dict(index=i, pathway=name, **reason)
                    for i, (name, path) in enumerate(calculation.pathways)
                    if (reason := zero_pathway_property(path, calculation.model.properties, zeros)) is not None]
        return replace(result, provenance=dict(result.provenance, exact_zero_pathways=screened))
    if calculation.acquisition not in {'A','|A|2'} and (not calculation.pathways or calculation.pathways[0][1].closure == 'response'):
        return _execute_response_ini(prepared,molecular_cache=molecular_cache)
    if not prepared.prepared:
        # Existing exact-zero property screening leaves symbolic histories
        # intact. A projected channel with no active tensors needs no kernel.
        from .calculation_ini import _UNITS
        from .spectroscopy.prepare import zero_pathway_property
        start,finish=calculation.provenance['endpoint_names']
        assignments=calculation.boundaries[finish]
        initial=calculation.model.surfaces[calculation.provenance['initial_surface']].arrays
        final=calculation.model.surfaces[calculation.provenance['final_surface']].arrays
        i=np.asarray(calculation.boundaries[start])
        Ei=float(initial['energy'])+np.dot(i+.5,initial['frequencies'])
        transfers=np.array([float(final['energy'])+np.dot(np.asarray(q)+.5,final['frequencies'])-Ei for q in assignments])
        coordinates={};units={}
        for name,field in calculation.experiment.fields.items():
            if field.profile=='monochromatic':
                coordinates[name+'_frequency']=np.array([field.carrier_frequency]);units[name+'_frequency']='hartree'
        for axis in calculation.axes:
            if axis.disposition in {'fixed','integrate'}:continue
            source=axis.coordinate.source if isinstance(axis.coordinate,FrequencyCoordinate) else axis.coordinate
            from .spectroscopy.requests import ObservationTime
            if isinstance(source,ObservationTime):
                name='acquisition';kind='energy' if isinstance(axis.coordinate,FrequencyCoordinate) else 'time'
                unit=calculation.provenance['units']['coordinates.detector' if kind=='energy' else 'coordinates.detector_time']['input']
            else:
                left=getattr(source.left,'field',getattr(source.left,'event',None));right=getattr(source.right,'field',getattr(source.right,'event',None))
                name=f'{left}-{right}'
                unit=calculation.provenance['units'][f'coordinates.{right} -> {left}']['input']
                kind='energy' if isinstance(axis.coordinate,FrequencyCoordinate) else 'time'
            coordinates[name]=np.asarray(axis.values)/_UNITS[kind][1][unit];units[name]=unit
        coordinates['transition_energy']=transfers;units['transition_energy']='hartree'
        if calculation.acquisition=='A':
            analyzers=dict(calculation.observation_polarizations)
            for name,_ in calculation.event_groups[0]:
                if name in calculation.provenance['observation_events'] and name not in analyzers:
                    coordinates[name+'.cartesian']=np.arange(3);units[name+'.cartesian']='Cartesian XYZ'
        shape=tuple(len(x) for x in coordinates.values())
        datasets=tuple(CalculationDataset('projected_amplitude' if calculation.acquisition=='A' else 'quadratic_transition_strength',
            'atomic amplitude' if calculation.acquisition=='A' else 'atomic quadratic strength',signature,
            tuple(coordinates),coordinates,units,np.zeros(shape,complex if calculation.acquisition=='A' else float))
            for signature,_ in calculation.groups)
        zeros={name for name,block in calculation.model.properties.items() if block.is_identically_zero}
        screened=[dict(index=i,pathway=name,**zero_pathway_property(path,calculation.model.properties,zeros))
                  for i,(name,path) in enumerate(calculation.pathways)]
        if calculation.broadening is not None:
            kind,width=calculation.broadening
            incident=next(iter(coordinates))
            datasets+=tuple(CalculationDataset('measured_transition_strength_density','atomic quadratic strength/hartree',
                d.channel_signature,(incident,'energy_transfer'),
                {incident:coordinates[incident],'energy_transfer':calculation.band_grid},
                {incident:'hartree','energy_transfer':'hartree'},
                broaden_transition_strengths(d.values,transfers,calculation.band_grid,kind,width)) for d in datasets)
        return _measure_signal(CalculationResult(datasets,dict(calculation.provenance,
            exact_zero_pathways=screened,empty_physical_pathway_set=not calculation.pathways,
            molecular_evaluations=0,contributing_pathway_indices=[])),prepared)
    if len(calculation.groups)>1:
        datasets=[];records=[]
        active=prepared.pathway_indices or tuple(range(len(prepared.prepared)))
        for signature,members in calculation.groups:
            selected=tuple(i for i in members if i in active)
            paths=tuple(calculation.pathways[i] for i in members)
            child=replace(calculation,pathways=paths,groups=((signature,tuple(range(len(paths)))),))
            items=tuple(prepared.prepared[active.index(i)] for i in selected)
            result=_execute_calculation_ini(replace(prepared,calculation=child,prepared=items,
                pathway_indices=tuple(members.index(i) for i in selected)),molecular_cache=molecular_cache)
            datasets.extend(result.datasets);records.append(result.provenance)
        return CalculationResult(tuple(datasets),dict(calculation.provenance,channels=records,
            molecular_evaluations=sum(r.get('molecular_evaluations',0) for r in records)))
    from .spectroscopy.projected_amplitude_executor import (
        evaluate_coherent_amplitudes, evaluate_projected_amplitude, IncompatibleAmplitudeGrid)
    from .spectroscopy.projected_measurement import measure_projected_amplitude, prepare_projected_optics
    item = prepared.prepared[0]
    try:
        tensors = (evaluate_projected_amplitude(item) if len(prepared.prepared) == 1
                   else evaluate_coherent_amplitudes(prepared.prepared))
    except IncompatibleAmplitudeGrid as exc:
        raise CalculationInputError(str(exc)) from exc

    def measure(index, setting):
        view = item
        if setting is not None:
            experiment = setting.experiment(item.bundle.experiment)
            view = replace(item, bundle=replace(item.bundle, experiment=experiment))
            view = replace(view, _projected_optics=prepare_projected_optics(view))
        return _projected_datasets(prepared, measure_projected_amplitude(view, tensors))

    from .polarization_scan import combine
    return combine(calculation.polarizations, measure) if calculation.polarizations else measure(0, None)


def _projected_datasets(prepared, raw):
    from .results.calculation import CalculationDataset, CalculationResult
    from .postprocessing.broadening import broaden_transition_strengths
    from .spectroscopy.requests import FrequencyCoordinate, DifferenceCoordinate
    calculation = prepared.calculation
    assignments = prepared.prepared[0].program.amplitude_plan.output_assignments
    if not assignments:
        plan = prepared.prepared[0].program.amplitude_plan
        assignments = (plan.boundaries[plan.states[-1].boundary],)
    plan = prepared.prepared[0].program.amplitude_plan
    before = np.array(plan.boundaries[plan.states[0].boundary])
    ground = calculation.model.surfaces[plan.states[0].surface].arrays
    final = calculation.model.surfaces[plan.states[-1].surface].arrays
    initial_energy = float(ground['energy']) + np.dot(before+.5, ground['frequencies'])
    transfers = np.array([float(final['energy']) + np.dot(np.array(q)+.5, final['frequencies']) - initial_energy
                          for q in assignments])
    coordinates = dict(raw['coordinates'])
    coordinate_names=tuple(coordinates)
    output_shape=tuple(len(coordinates[name]) for name in coordinate_names)
    free_shape=np.asarray(raw['results'][0]['amplitude']).shape[:-1] if calculation.acquisition=='A' else ()
    optical=prepared.prepared[0]._projected_optics[0]
    bound={label for label,_ in optical.slot_vectors}
    observation_slots={label:step.use.observation.name+'.cartesian'
        for step in prepared.prepared[0].spectroscopy.steps if step.use.observation is not None
        for label in prepared.prepared[0].model.property(step.use.property_name).optical_tensor_slots}
    free_names=tuple(observation_slots.get(label,f'cartesian_{j}') for j,label in enumerate(
        label for label in optical.tensor_indices if label not in bound)) if free_shape else ()
    if len(free_names)!=len(free_shape):raise CalculationInputError('projected free tensor metadata does not match its axes')
    values = np.empty((int(np.prod(output_shape)),len(assignments),*free_shape),
                      complex if calculation.acquisition == 'A' else float)
    for index, entry in enumerate(raw['results']):
        point,output=divmod(index,len(assignments))
        if calculation.acquisition == 'A':
            encoded=np.asarray(entry['amplitude'])
            values[point,output]=encoded[...,0]+1j*encoded[...,1]
        else:values[point,output]=entry['quadratic_strength_au']
    values=values.reshape((*output_shape,len(assignments),*free_shape))
    units={name:'hartree' for name in coordinate_names}
    for axis in calculation.axes:
        if axis.label not in coordinates:continue
        source=axis.coordinate.source if isinstance(axis.coordinate,FrequencyCoordinate) else axis.coordinate
        from .spectroscopy.requests import ObservationTime
        if isinstance(source,ObservationTime):
            from .calculation_ini import _UNITS
            kind='energy' if isinstance(axis.coordinate,FrequencyCoordinate) else 'time'
            unit=calculation.provenance['units']['coordinates.detector' if kind=='energy' else 'coordinates.detector_time']['input']
            coordinates['acquisition']=np.asarray(coordinates.pop(axis.label))/_UNITS[kind][1][unit]
            units.pop(axis.label);units['acquisition']=unit
            coordinate_names=tuple('acquisition' if x==axis.label else x for x in coordinate_names)
        elif isinstance(source,DifferenceCoordinate):
            from .spectroscopy.requests import FieldTime
            left=source.left.field if isinstance(source.left,FieldTime) else source.left.event
            right=source.right.field if isinstance(source.right,FieldTime) else source.right.event
            name=f'{left}-{right}'
            kind='energy' if isinstance(axis.coordinate,FrequencyCoordinate) else 'time'
            from .calculation_ini import _UNITS
            unit=calculation.provenance['units'][f'coordinates.{right} -> {left}']['input']
            coordinates[name]=np.asarray(coordinates.pop(axis.label))/_UNITS[kind][1][unit]
            units.pop(axis.label);units[name]=unit
            coordinate_names=tuple(name if x==axis.label else x for x in coordinate_names)
    desired=tuple(name for name in calculation.provenance.get('output_coordinate_order',()) if name in coordinate_names)
    desired+=tuple(name for name in coordinate_names if name not in desired)
    values=np.transpose(values,tuple(coordinate_names.index(name) for name in desired)+tuple(range(len(coordinate_names),values.ndim)))
    coordinate_names=desired
    signature = calculation.groups[0][0]
    sticks = CalculationDataset('projected_amplitude' if calculation.acquisition == 'A' else 'quadratic_transition_strength',
        'atomic amplitude' if calculation.acquisition == 'A' else 'atomic quadratic strength',
        signature,(*coordinate_names,'transition_energy',*free_names),
        {**coordinates,'transition_energy':transfers,**{name:np.arange(3) for name in free_names}},
        {**units,'transition_energy':'hartree',**{name:'Cartesian XYZ' for name in free_names}},values)
    datasets = [sticks]
    if calculation.broadening is not None:
        incident=coordinate_names[0];frequencies=np.asarray(coordinates[incident])
        kind, width = calculation.broadening
        broadened = broaden_transition_strengths(values, transfers, calculation.band_grid, kind, width)
        datasets.append(CalculationDataset('measured_transition_strength_density',
            'atomic quadratic strength/hartree', signature, (incident, 'energy_transfer'),
            {incident: frequencies, 'energy_transfer': calculation.band_grid},
            {incident: 'hartree', 'energy_transfer': 'hartree'}, broadened))
    provenance = dict(calculation.provenance,
        prepared_plan_identities=[p.plan_identity for p in prepared.prepared],
        final_occupations=[list(q) for q in assignments],
        contributing_pathway_indices=list(prepared.pathway_indices),
        molecular_evaluations=(raw.get('transform') or {}).get('molecular_evaluations',0),
        numerical_convergence=(raw.get('transform') or {}).get('numerical_convergence'),
        scalar_source_rows=(raw.get('transform') or {}).get('interaction_quadrature_nodes'),
        broadening=calculation.broadening, software=f'aries/{__version__}',
        optical_factor_binding='temporal_integral',
        scheduling={'workers_budget': calculation.numerics['workers'],
                    'execution': 'shared projected tensor batch'},
        limitations=['strength is a contracted quadratic observable, not an absolute differential cross section'])
    return _measure_signal(CalculationResult(tuple(datasets), provenance), prepared)


def _execute_response_ini(prepared, *, molecular_cache=None):
    """Own one lazy molecular pool across histories and coherent refinements."""
    from .execution.molecular import molecular_workers
    paths = tuple(path for item in prepared.prepared for entry in item.execution_plan.entries
             for channel in entry.plan.lowered_executable.channels for path in channel.pathways)
    with molecular_workers(paths, prepared.calculation.numerics["workers"]) as pool:
        return _execute_response_ini_impl(prepared, molecular_cache=molecular_cache, process_pool=pool)


def _execute_response_ini_impl(prepared, *, molecular_cache=None, process_pool=None):
    """Coherently assemble native P channels from canonical response results."""
    from .results.calculation import CalculationDataset, CalculationResult
    from .spectroscopy.requests import (DifferenceCoordinate, FieldTime,
                                        FrequencyCoordinate, ObservationTime)
    from .calculation_ini import _ENERGY
    from .temporal.nodes import coordinate_rule_values
    calculation = prepared.calculation
    if calculation.acquisition != 'P':
        raise CalculationInputError('ordinary response assembly requires its internal complex polarization contract',classification='implementation_coverage_blocker',stage='coherent_assembly')
    cache = {} if molecular_cache is None else molecular_cache
    results = {}
    performance = []
    coherent_results={}
    from .temporal.convergence import needs_assessment
    items=dict(zip(prepared.pathway_indices,prepared.prepared))
    settings = calculation.polarizations
    extra = (len(settings),) if settings else ()
    assessed=set()
    for group_index,(_signature,members) in enumerate(calculation.groups):
        active=tuple(i for i in members if i in items)
        plans=tuple(items[i].execution_plan.entries[0].plan for i in active)
        if not plans:
            continue
        if not settings and (len(plans)<2 or not any(
                p.integral_plan is not None and needs_assessment(p.integral_plan) for p in plans)):
            continue
        frozen=tuple(p.integral_plan for p in plans)
        if any(p is None for p in frozen):
            continue
        axes=frozen[0].integral.output_axes or tuple((c.label,c.values)
            for c in frozen[0].integral.problem.coordinates if c.role in {'retained','transformed'})
        for source in frozen[1:]:
            other=source.integral.output_axes or tuple((c.label,c.values)
                for c in source.integral.problem.coordinates if c.role in {'retained','transformed'})
            if other!=axes:
                raise CalculationInputError('coherent polarization histories have incompatible output axes')
        from .spectroscopy.execution import assess_polarization
        values, executed, evidence, work, parameter_evaluations = assess_polarization(
            plans, cache, process_pool)
        coherent_results[group_index]=(tuple(name for name,_ in axes),
            values.reshape(tuple(len(v) for _,v in axes)+extra))
        performance.append(dict(molecular_evaluations=sum(w.get('evaluated_rows',0) for w in work),
            molecular_cache_hits=sum(w.get('cached_rows',0) for w in work),
            source_rows=sum(w.get('source_rows',0) for w in work),
            reused_history_integrals=sum(w.get('reused_history_integrals',0) for w in work),
            molecular_wall_seconds=sum(w.get('molecular_seconds',0.) for w in work),
            fourier_wall_seconds=sum(w.get('fourier_seconds',0.) for w in work),
            numerical_convergence=evidence.as_dict(),
            parameter_molecular_evaluations=parameter_evaluations,
            executed_temporal_plan_identities=tuple(p.identity for p in executed)))
        assessed.update(active)
    for index, item in zip(prepared.pathway_indices, prepared.prepared):
        if index in assessed:continue
        raw = execute(item, molecular_cache=cache, process_pool=process_pool)
        observable = raw.pipeline_result.channels['main'].observable
        if observable is None or len(observable.variables) != 1:
            raise CalculationInputError('canonical P execution did not return one typed polarization quantity')
        quantity_id, spec = next(iter(observable.quantities.items()))
        results[index] = (observable, spec, observable.variables[quantity_id])
        performance.append(dict(raw.timing))
        # Completed pathway factors need not accumulate across independently
        # compiled histories. Scalar molecular row reuse remains in cache.
        from .execution.molecular import _clear_interval_factor_caches
        for channel in item.execution_plan.entries[0].plan.lowered_executable.channels:
            for path in channel.pathways:
                _clear_interval_factor_caches(path.experiment.molecular_kernel.runtime_context)
    axis_names, axes, units = {}, {}, {}
    for axis in calculation.axes:
        if axis.disposition in {'fixed','integrate'}:continue
        frequency=isinstance(axis.coordinate,FrequencyCoordinate)
        source=axis.coordinate.source if frequency else axis.coordinate
        if isinstance(source,ObservationTime):name,key='acquisition','coordinates.detector'
        elif isinstance(source,DifferenceCoordinate) and isinstance(source.left,FieldTime):
            name=f'{source.left.field}-{source.right.field}'
            key=f'coordinates.{source.right.field} -> {source.left.field}'
        else:raise CalculationInputError('unsupported native response output coordinate')
        unit=calculation.provenance['units'][key]['input']
        if frequency:scale=_ENERGY[unit]
        else:
            from .calculation_ini import _UNITS
            scale=_UNITS['time'][1][unit]
        axes[name]=np.asarray(axis.values,float)/scale;units[name]=unit;axis_names[axis.label]=name
    if settings:
        axes['polarization'] = np.arange(len(settings))
        units['polarization'] = 'index'
    datasets = []
    for group_index,(signature, members) in enumerate(calculation.groups):
        if group_index in coherent_results:
            names,values=coherent_results[group_index]
            names=tuple(axis_names[name] for name in names) + (('polarization',) if settings else ())
            desired=tuple(axes)
            values=np.transpose(values,tuple(names.index(name) for name in desired))
            datasets.append(CalculationDataset('complex_polarization','atomic polarization transform',
                signature,desired,axes,units,values))
            continue
        active = [results[index] for index in members if index in results]
        if not active:
            # Empty channels, zero readouts and empty exact-delta domains need no kernel work.
            # Gaussian truncated-support errors keep their separate admission rule.
            datasets.append(CalculationDataset('complex_polarization','atomic polarization transform',
                signature,tuple(axes),axes,units,np.zeros(tuple(len(v) for v in axes.values()),complex)))
            continue
        reference, spec, values = active[0]
        values = np.array(values, copy=True)
        for dataset, other_spec, other_values in active[1:]:
            if other_spec.axes != spec.axes or any(not np.array_equal(
                    dataset.coordinates[name], reference.coordinates[name]) for name in spec.axes):
                raise CalculationInputError('coherent polarization histories have incompatible output axes')
            values += other_values
        names = tuple(axis_names[name] for name in spec.axes)
        desired=tuple(axes)
        values=np.transpose(values,tuple(names.index(name) for name in desired))
        names=desired
        datasets.append(CalculationDataset('complex_polarization', 'atomic polarization transform',
            signature, names, axes, units, values))
    from .spectroscopy.prepare import zero_pathway_property
    zeros = {name for name, block in calculation.model.properties.items() if block.is_identically_zero}
    active_indices = set(prepared.pathway_indices)
    omitted = []
    for i, (name, path) in enumerate(calculation.pathways):
        if i in active_indices:
            continue
        reason = zero_pathway_property(path, calculation.model.properties, zeros)
        if reason is not None:
            entry = dict(index=i, kind=reason['kind'])
            if reason['kind'] == 'identically_zero_interaction':
                entry.update(reason, pathway=name)
        else:
            # Binding omits an empty exact affine/delta domain. Finite
            # Gaussian localization cannot prove a history identically zero.
            entry = dict(index=i, kind='exact_affine_causal_zero')
        omitted.append(entry)
    provenance = dict(calculation.provenance,
        prepared_plan_identities=[item.plan_identity for item in prepared.prepared],
        contributing_pathway_indices=list(prepared.pathway_indices),
        empty_physical_pathway_set=not calculation.pathways,
        temporal_plans=[item.request_plan.as_dict() for item in prepared.prepared],
        numerical_resolution=[item.execution_plan.entries[0].plan.temporal_resolution_diagnostics
                              for item in prepared.prepared],
        frozen_interval_rules=[[
            {'coordinate':coordinate.label,'bounds':coordinate.bounds,
             'role':coordinate.role,'order':rule.order,
             'segment_orders':rule.segment_orders,
             'nodes':tuple(float(value) for value in coordinate_rule_values(coordinate,rule)[0]),
             'carrier':rule.carrier}
            for j,(coordinate,rule) in enumerate(zip(
                item.resolved_temporal_plan.problem.coordinates,item.resolved_temporal_plan.rules))
            if coordinate.role!='global_origin'] for item in prepared.prepared],
        optical_Fourier_contractions=[item.bundle.experiment.field_fourier_contraction.as_dict()
            if item.bundle.experiment.field_fourier_contraction is not None else None
            for item in prepared.prepared],
        performance=performance,
        molecular_evaluations=sum(item.get('molecular_evaluations', 0) for item in performance),
        Fourier_convention='causal external delay: exp(i sigma omega1 tau + i omega3 (t-reference_center)); no 2pi normalization',
        fixed_coordinates=[axis.as_dict() for axis in calculation.axes if axis.disposition == 'fixed'],
        omitted_history_domains=omitted)
    if any(getattr(item.bundle.experiment.field_fourier_contraction,'output_axes',())
           for item in prepared.prepared):
        provenance['Fourier_convention'] = ('external delays: exp(i sum_j sigma_j omega_j q_j); '
            'detection: exp(i sigma_det omega_det (t-reference_center)); no 2pi normalization')
    if prepared.realizations and prepared.prepared:
        provenance['realizations']=[dict(view.calculation.provenance,molecular_evaluations=sum(
            item.get('parameter_molecular_evaluations',{}).get(index,0) for item in performance))
            for index,view in enumerate(prepared.realizations)]
        provenance['retained_optical_parameters']=tuple(a.label for a in prepared.retained_axes)
        provenance['conditional_temporal_rules']=[tuple((indices,child.resolved.identity,
            tuple(r.order for r in child.resolved.rules),child.estimated_rows,child.operations)
            for indices,child in item.execution_plan.entries[0].plan.integral_plan.parameter_cases)
            for item in prepared.prepared]
    provenance['optical_integrations'] = [
        dict(plan=item.bundle.experiment.field_fourier_contraction.as_dict(),
             diagnostics=dict(getattr(item.bundle.experiment.field_fourier_contraction,'_diagnostics',{})))
        for item in prepared.prepared if item.bundle.experiment.field_fourier_contraction is not None]
    return _measure_response(datasets, provenance, prepared)


def _measure_response(datasets, provenance, prepared):
    calculation = prepared.calculation
    settings = calculation.polarizations
    from .results.calculation import CalculationResult
    if settings:
        from .polarization_scan import combine
        def measure(index, setting):
            child = replace(calculation, experiment=setting.experiment(calculation.experiment))
            reference = prepared.signal_reference
            if reference is not None:
                if prepared.retained_axes:
                    reference = tuple(_prepare_signal(replace(view.calculation,
                        experiment=setting.experiment(view.calculation.experiment)))
                        for view in prepared.realizations)
                else:
                    reference = _prepare_signal(child)
            view = replace(prepared, calculation=child, signal_reference=reference)
            selected = tuple(replace(d, axes=d.axes[:-1], values=d.values[...,index],
                axis_units={k:d.axis_units[k] for k in d.axes[:-1]}) for d in datasets)
            return _measure_signal(CalculationResult(selected, provenance), view)
        return combine(settings, measure)
    return _measure_signal(CalculationResult(tuple(datasets), provenance), prepared)


def _observation_frequency_dual(calculation,names,problem):
    from .temporal.transforms import partial_frequency_dual
    observations=tuple(n for n,_ in calculation.event_groups[0] if n in calculation.observations)
    indices=[names.index(n) for n in observations]
    transformed=tuple(j for j,c in enumerate(problem.coordinates) if c.role=='transformed')
    # Pulse-center frequencies are unknown dual variables too. Omitting them
    # can falsely identify an observation frequency with a source-delay bin.
    dual=partial_frequency_dual(problem.event_map,transformed,stationary=True)
    return tuple(dual[j] for j in indices)


def _absorption_reference(calculation):
    """Bind a finite linear driving spectrum in the existing laboratory frame."""
    from .spectroscopy.requests import FrequencyCoordinate,ObservationTime,DifferenceCoordinate,EventTime
    from .fields import FieldSpec,FieldKind
    from .fields.spectra import positive_field_spectrum
    from .spectroscopy.optical_polarization import polarization_state
    from .calculation_ini import CalculationInputError
    fields=calculation.experiment.fields
    if (len(fields)!=1 or len(calculation.event_groups)!=1 or
            len(calculation.event_groups[0])!=2 or len(calculation.groups)!=1):
        raise CalculationInputError('absorption(P) requires one linear field interaction and one observation, in one optical channel')
    if any(len(path.steps)!=1 for _,path in calculation.pathways):
        raise CalculationInputError('absorption(P) is a linear cross section, not a nonlinear absorptive reconstruction')
    name,field=next(iter(fields.items()))
    if field.profile not in {'gaussian','impulsive'}:
        raise CalculationInputError('absorption(P) needs a finite Gaussian or impulsive driving spectrum; a CW delta spectrum cannot be divided pointwise')
    axes=[a for a in calculation.axes if isinstance(a.coordinate,FrequencyCoordinate)]
    if len(axes)!=1 or np.any(np.asarray(axes[0].values)<=0):
        raise CalculationInputError('absorption(P) requires exactly one positive optical-frequency output axis')
    source=axes[0].coordinate.source
    terminal=calculation.provenance['terminal_observation']
    if not (isinstance(source,ObservationTime) or isinstance(source,DifferenceCoordinate)
            and isinstance(source.left,EventTime) and source.left.event==terminal
            and getattr(source.right,'field',None)==name):
        raise CalculationInputError('absorption(P) requires the observation frequency relative to its driving field')
    detector=calculation.experiment.detector.polarization
    if detector.vector is None or not np.isclose(abs(np.vdot(detector.vector,field.polarization.vector)),1.,rtol=0,atol=1e-12):
        raise CalculationInputError('absorption(P) requires an analyzer parallel to the incident polarization')
    center=float(field.center or 0.)
    resolved=FieldSpec(name,FieldKind(field.profile),amplitude=field.amplitude,
        carrier_frequency=field.carrier_frequency,phase=field.phase,center=center,
        width=field.width,polarization=tuple(field.polarization.vector))
    support=(center,center) if field.profile=='impulsive' else (center-10*field.width,center+10*field.width)
    reference=positive_field_spectrum(resolved,axes[0].values,support)*np.vdot(detector.vector,field.polarization.vector)
    if np.any(reference==0) or not np.isfinite(reference).all():
        raise CalculationInputError('absorption(P) driving-field spectrum vanishes or is not finite on the requested grid')
    return tuple(reference)


def _prepare_signal(calculation):
    """Validate the representation and freeze a reference spectrum, if needed."""
    from .acquisition.signals import Expectation, Operator, SignalTransform, quantum_result
    from .spectroscopy.requests import FrequencyCoordinate, ObservationTime
    expression = calculation.signal_expression
    if expression is None:
        return None
    if isinstance(expression,SignalTransform) and expression.operation=='absorption':
        return _absorption_reference(calculation)
    result = quantum_result(expression)
    if not isinstance(result, Expectation):
        return None  # The existing projected Raman Acquisition owns A/abs2(A).
    if calculation.observations:
        observations=tuple(n for n,_ in calculation.event_groups[0] if n in calculation.observations)
        if len(result.operators)!=len(observations):
            raise CalculationInputError('signal tuple arity must match the ordered named observation legs')
        if Operator.E not in result.operators:return None
        if any(isinstance(a.coordinate,FrequencyCoordinate) for a in calculation.axes):
            from .spectroscopy.temporal_binding import bind_event_geometry
            try:
                names,problem=bind_event_geometry(calculation)
            except ValueError as exc:
                raise CalculationInputError(str(exc)) from exc
            dual=_observation_frequency_dual(calculation,names,problem)
        else:dual=(None,)*len(result.operators)
        for name,operator,frequency in zip(observations,result.operators,dual,strict=True):
            if operator is Operator.E and frequency is None:
                raise CalculationInputError(f'each emitted-field observation leg needs a physical frequency: E observation {name} has no uniquely resolved leg frequency in the requested frequency-domain representation; time-domain E has no validated causal propagation operator',classification='missing_physical_backend_capability',stage='acquisition_binding')
        if not isinstance(expression,SignalTransform) or expression.reference is None:return None
    frequency_axes = [axis for axis in calculation.axes
                      if isinstance(axis.coordinate, FrequencyCoordinate)
                      and isinstance(axis.coordinate.source, ObservationTime)]
    if Operator.E in result.operators and len(frequency_axes) != 1:
        raise CalculationInputError('E requires a resolved optical acquisition-frequency axis',classification='missing_physical_backend_capability',stage='acquisition_binding')
    if not isinstance(expression, SignalTransform) or expression.reference is None:
        return None
    # The LO is transformed in the same moving detection reference as P. A
    # different source-delay slope would require doing this inside that Fourier
    # integral, rather than multiplying the completed expectation.
    from .spectroscopy.temporal_binding import affine_field_centers
    from .spectroscopy.requests import DifferenceCoordinate, FieldTime
    sources, detected_axes, centers = affine_field_centers(calculation.experiment, calculation.axes)
    detected = detected_axes[0]
    detection = next(n for n,_ in reversed(calculation.event_groups[0]) if n in calculation.experiment.fields)
    successors = {a.coordinate.right.field: a.coordinate.left.field
                  for a in calculation.axes if a.disposition == 'fixed'
                  and isinstance(a.coordinate, DifferenceCoordinate)
                  and isinstance(a.coordinate.left, FieldTime)}
    visited = set()
    while detection in successors:
        if detection in visited:
            raise CalculationInputError('cyclic detection phase-reference constraints')
        visited.add(detection)
        detection = successors[detection]
    name = expression.reference
    if name not in centers or not np.array_equal(centers[name][1:],centers[detection][1:]):
        raise CalculationInputError('reference field needs a fixed center offset from the detection reference; a source-delay-dependent reference cannot be multiplied after Fourier assembly',classification='implementation_coverage_blocker',stage='acquisition_binding')
    field = calculation.experiment.fields[name]
    collection=calculation.experiment.detector.wavevector
    if collection is not None and not np.allclose(collection,field.wavevector,atol=1e-14,rtol=0):
        raise CalculationInputError('reference and terminal observation define incompatible propagation modes')
    detector = calculation.experiment.detector.polarization
    if detector.vector is None:
        raise CalculationInputError('heterodyne signal requires a coherent detector polarization')
    signature = calculation.groups[0][0]
    if len(calculation.groups) != 1:
        raise CalculationInputError('heterodyne signal requires one resolved optical mode')
    direction = sum(sign * calculation.experiment.fields[n].carrier_frequency *
                    np.asarray(calculation.experiment.fields[n].wavevector)
                    for n, sign in signature)
    if np.linalg.norm(direction) == 0 or not np.allclose(
            direction / np.linalg.norm(direction), field.wavevector, atol=1e-12, rtol=0):
        raise CalculationInputError('reference and signal have incompatible propagation modes')
    from .fields import FieldSpec, FieldKind
    from .fields.spectra import positive_field_spectrum
    center = float(centers[name][0] - centers[detection][0])
    resolved = FieldSpec(name, FieldKind(field.profile), amplitude=field.amplitude,
        carrier_frequency=field.carrier_frequency, phase=field.phase, center=center,
        width=field.width, polarization=tuple(field.polarization.vector))
    if field.profile == 'gaussian':
        support = (center-10*field.width, center+10*field.width)
    elif field.profile == 'impulsive':
        support = (center, center)
    else:
        raise CalculationInputError('heterodyne reference needs a finite Gaussian or impulsive spectrum')
    spectrum = positive_field_spectrum(resolved, detected.values, support)
    spectrum *= np.vdot(detector.vector, field.polarization.vector)
    return tuple(spectrum)


def _measure_signal(result, prepared):
    """Apply typed operations to each completed coherent native channel."""
    from .acquisition.signals import (Expectation, SignalTransform, Operator,
        quantum_result, signal_text, transform_signal)
    from .results.calculation import CalculationResult
    from .spectroscopy.requests import FrequencyCoordinate, ObservationTime
    expression = prepared.calculation.signal_expression
    if expression is None or not isinstance(quantum_result(expression), Expectation):
        return result
    detected = next((axis for axis in prepared.calculation.axes
        if isinstance(axis.coordinate, FrequencyCoordinate)
        and isinstance(axis.coordinate.source, ObservationTime)), None)
    measured = []
    for dataset in result.datasets:
        frequency = None
        reference = None
        if detected is not None:
            shape = [1]*len(dataset.axes)
            shape[dataset.axes.index('acquisition')] = len(detected.values)
            frequency = np.asarray(detected.values).reshape(shape)
            if prepared.signal_reference is not None:
                reference=np.asarray(prepared.signal_reference)
                if prepared.retained_axes:
                    labels=tuple(f'{a.coordinate.left.field}-{a.coordinate.right.field}' for a in prepared.retained_axes)+('acquisition',)
                    sizes=tuple(len(a.values) for a in prepared.retained_axes)+(len(detected.values),)
                    order=tuple(sorted(range(len(labels)),key=lambda j:dataset.axes.index(labels[j])))
                    reference=reference.reshape(sizes).transpose(order).reshape(tuple(
                        sizes[labels.index(name)] if name in labels else 1 for name in dataset.axes))
                else:reference=reference.reshape(shape)
        values = transform_signal(dataset.values, expression,
                                  leg_frequencies=(frequency,), reference=reference)
        is_field = Operator.E in quantum_result(expression).operators
        quantity = 'emitted_field' if is_field else dataset.quantity
        units = 'atomic emitted field transform' if is_field else dataset.units
        if isinstance(expression, SignalTransform):
            if expression.operation=='absorption':quantity,units='absorption_cross_section','m^2'
            elif expression.operation in {'real','imag','negative_imaginary'}:quantity=expression.operation+'_'+quantity
            else:
                quantity = 'heterodyne_signal' if expression.operation == 'dI' else 'quadratic_signal'
                units = '(' + units + ')^2'
        measured.append(replace(dataset, values=values, quantity=quantity, units=units))
    return CalculationResult(tuple(measured), dict(result.provenance, signal=signal_text(expression)))
