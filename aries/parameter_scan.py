"""Parameter tensors: optical weights share one molecular traversal.

Parameter cases are lightweight views of one prepared molecule. Only analytical
weights are rebound; compiled molecular kernels and quadrature nodes are shared.
"""
from dataclasses import dataclass, replace
from itertools import product
from math import prod
import re
import numpy as np


@dataclass(frozen=True)
class ParameterAxis:
    section: str
    key: str
    values: tuple
    unit: str
    display_values: tuple

    @property
    def label(self):
        if self.section == 'coordinate':
            parts=self.key.split('_to_')
            return parts[1]+'-'+parts[0] if len(parts)==2 else self.key
        return self.key if self.section == 'experiment' else self.section + '.' + self.key

    def as_dict(self):
        return dict(section=self.section, key=self.key, values_au=self.values,
                    canonical_quantity=('gaussian_amplitude_time_sigma' if self.key.endswith('.fwhm') else self.key),
                    label=self.label, units=self.unit, values=self.display_values)


def extract_parameters(source):
    """Normalize list-valued scalar parameters before strict scalar compilation.

    FWHM is the Gaussian *intensity* width. Time and spectral widths are
    converted at this input boundary to the existing amplitude-time sigma.
    """
    from .calculation_ini import _UNITS
    axes=[]
    for section, entries in source.sections.items():
        for key, raw in tuple(entries.items()):
            fwhm=section=='experiment' and key.endswith('.fwhm')
            kind = ('carrier' if section == 'experiment' and key.endswith('.frequency') else
                    'time' if section == 'experiment' and key.endswith('.width') else
                    'energy' if section.startswith('transition.') and key == 'dephasing' else
                    'energy' if section.startswith('surface.') and key == 'population_decay' else None)
            text=str(raw).strip()
            if kind is None and not fwhm:continue
            if not fwhm and not (text.startswith(('scan(', '@')) or ',' in text):continue
            match=re.fullmatch(r'(.*?)(?:\s+([^\s,]+))?',text)
            token,unit=match.groups()
            if fwhm:
                name=key.rsplit('.',1)[0]
                if name+'.width' in entries:source.error(section,key,'choose width or fwhm, not both')
                if entries.get(name+'.profile')!='gaussian':source.error(section,key,'fwhm requires a Gaussian pulse')
                if unit in _UNITS['time'][1]:kind='time'
                elif unit in _UNITS['energy'][1]:kind='energy'
                else:source.error(section,key,'Gaussian intensity fwhm requires time or frequency units')
            if kind=='carrier' and unit is None:
                source.error(section,key,'optical carrier parameter axes require an explicit unit')
            unit=unit or _UNITS[kind][0]
            if ',' in token and not token.startswith('scan('):
                try:numbers=tuple(float(x.strip()) for x in token.split(','))
                except ValueError:source.error(section,key,'expected a scalar list with one shared unit suffix')
                values=np.asarray([float(source.quantity(section,key,kind,shape=(),
                    expression=f'{v:.17g} {unit}')) for v in numbers])
            else:
                values=np.asarray(source.quantity(section,key,kind,scan_ok=True))
                if values.ndim==0 and text.startswith('@') and not fwhm:continue
                values=np.atleast_1d(values)
                numbers=tuple(_UNITS[kind][1][unit]/values if unit=='nm' else values/_UNITS[kind][1][unit])
            if values.ndim!=1 or not len(values) or not np.all(np.isfinite(values)):
                source.error(section,key,'parameter axis must be a nonempty finite vector')
            if len(set(map(float,values)))!=len(values):source.error(section,key,'parameter axis contains repeated values')
            if ((kind=='time' or fwhm) and np.any(values<=0)) or (kind=='energy' and np.any(values<0)):
                source.error(section,key,'pulse widths must be positive and damping rates nonnegative')
            if fwhm:
                values=values/(2*np.sqrt(np.log(2))) if kind=='time' else 2*np.sqrt(np.log(2))/values
                del entries[key]
                target=key.rsplit('.',1)[0]+'.width'
                canonical='au'
            else:
                target=key;canonical='au' if kind=='time' else 'hartree'
            if len(values)>1:
                axes.append(ParameterAxis(section,key,tuple(map(float,values)),unit,tuple(map(float,numbers))))
            entries[target]=f'{float(values[0]):.17g} {canonical}'
    return tuple(axes)


def _shared_delay_grid(plans, path):
    """Recalibrate on the union of the numerical windows, then share each axis."""
    from .spectroscopy.temporal_estimator import estimate_rectangular_plan
    from .temporal.nodes import freeze_axis_rules
    first = plans[0]
    template = first.resolved.problem
    # Only numerical cutoffs may vary. A delay must not change the
    # molecular time map, Fourier convention or physical coordinate chart.
    for plan in plans:
        problem = plan.resolved.problem
        if (len(problem.coordinates) != len(template.coordinates)
                or replace(problem, coordinates=template.coordinates) != template):
            return None
        for c, ref, rule in zip(problem.coordinates, template.coordinates, plan.resolved.rules, strict=True):
            if c.role == 'integrated':
                if (c.bounds[0] != ref.bounds[0] or replace(c, bounds=ref.bounds) != ref
                        or rule.estimator_status != 'estimated' or rule.method != 'gauss_legendre'):
                    return None
            elif c.role != 'global_origin' or c != ref:
                return None
    coordinates = []
    for group in zip(*(p.resolved.problem.coordinates for p in plans), strict=True):
        c = group[0]
        if c.role == 'integrated':
            c = replace(c, bounds=(min(v.bounds[0] for v in group), max(v.bounds[1] for v in group)))
        coordinates.append(c)
    problem = replace(first.resolved.problem, coordinates=tuple(coordinates))
    calibrated = []
    for plan in plans:
        resolved = plan.resolved
        if resolved.problem != problem:
            estimate = estimate_rectangular_plan(problem, plan.integral.scalar_kernel, (path,),
                tolerance=resolved.tolerance, localize=False)
            if estimate is None:
                return None
            resolved = estimate[0]
        calibrated.append(resolved.rules)
    rules = tuple(max(group, key=lambda rule: rule.order or 0)
                  for group in zip(*calibrated, strict=True))
    rows = prod(r.order or 1 for r in rules)
    if rows > sum(p.estimated_rows for p in plans):
        return None
    shared = freeze_axis_rules(replace(first.resolved, problem=problem, rules=rules, node_blocks=()))
    return [replace(plan, resolved=shared, integral=replace(plan.integral, problem=problem),
                    estimated_rows=rows) for plan in plans]


@dataclass(frozen=True)
class SharedWeights:
    kernels: tuple
    rates: tuple
    axes: tuple
    coefficients: tuple

    @property
    def size(self):
        return prod(len(v) for _,v in self.axes)

    def weights(self, rows, indices):
        raw=np.asarray(indices)
        if (not np.all(np.isfinite(raw)) or np.any(raw!=raw.astype(int))
                or np.any(raw<0) or np.any(raw>=self.size*len(self.kernels))):
            raise ValueError('shared parameter output index outside the frozen layout')
        indices=raw.astype(int).ravel()
        result=np.empty((len(indices),len(rows)),complex)
        selected_cases=indices//self.size
        # Visit only cases present in this bounded output batch, rather than
        # scanning the full campaign for each frequency tile.
        for case in np.unique(selected_cases):
            kernel=self.kernels[case];rates=self.rates[case]
            chosen=np.flatnonzero(selected_cases==case)
            local=np.unravel_index(indices[chosen]%self.size,tuple(len(v) for _,v in self.axes))
            frequencies=tuple(np.asarray(v)[i] for (_,v),i in zip(self.axes,local,strict=True))
            result[chosen]=self.coefficients[case]*kernel.weights(rows,*frequencies)*np.exp(-rows@np.asarray(rates))[None,:]
        return result

    def as_dict(self):
        return dict(kind='shared_parameter_weights',axes=self.axes,rates=self.rates,coefficients=self.coefficients,
                    kernels=tuple(k.as_dict() for k in self.kernels))


@dataclass(frozen=True)
class MeasurementView:
    """Only the data consumed by ordinary acquisition, without a source executor."""
    calculation: object
    signal_reference: object = None
    retained_axes: tuple = ()


@dataclass(frozen=True)
class SharedParameterPlan:
    axes: tuple
    cases: tuple
    sources: tuple
    paths: tuple


def _case(calculation, axes, values):
    fields=dict(calculation.experiment.fields)
    dynamics=list(calculation.dynamics.propagations)
    coordinates=list(calculation.axes)
    from .spectroscopy.calculation_bundle import PropagationDephasing
    for axis,value in zip(axes,values,strict=True):
        if axis.section=='coordinate':
            j=next(j for j,a in enumerate(coordinates) if a.label==axis.key)
            coordinates[j]=replace(coordinates[j],disposition='fixed',values=(value,))
        elif axis.section=='experiment':
            name,suffix=axis.key.rsplit('.',1)
            fields[name]=replace(fields[name],**{('carrier_frequency' if suffix=='frequency' else 'width'):value})
        else:
            states=axis.section.split('.')[1:]
            a,b=states if len(states)==2 else (states[0],states[0])
            dynamics=[r for r in dynamics if not r.matches(a,b)]
            dynamics.append(PropagationDephasing(a,b,value,symmetric=a!=b))
    return replace(calculation,parameter_axes=(),axes=tuple(coordinates),
        experiment=replace(calculation.experiment,fields=fields),
        dynamics=replace(calculation.dynamics,propagations=tuple(dynamics)))


def shared_parameter_axes(calculation):
    """Read declared optical and retained-delay axes without numerical planning."""
    from .spectroscopy.requests import DifferenceCoordinate,FieldTime
    from .spectroscopy.requests import FrequencyCoordinate
    from .quadrature_input import uses_interval_chart
    explicit = calculation.parameter_axes
    if not explicit and (calculation.acquisition != 'P' or calculation.observations):
        return ()
    axes=list(explicit)
    for a in calculation.axes:
        if (a.disposition in {'retain','scan','sample'} and isinstance(a.coordinate,DifferenceCoordinate)
                and isinstance(a.coordinate.left,FieldTime) and isinstance(a.coordinate.right,FieldTime)):
            from .calculation_ini import _UNITS
            parts=a.label.split('_to_')
            key='coordinates.'+' -> '.join(parts)
            unit=calculation.provenance['units'].get(key,{}).get('input',a.units)
            scale=_UNITS['time'][1].get(unit,1.)
            axes.append(ParameterAxis('coordinate',a.label,tuple(a.values),unit,tuple(np.asarray(a.values)/scale)))
    if not axes:
        return ()
    policy = calculation.numerics.get('quadrature', {})
    if calculation.numerics['integration'] == 'fixed':
        if not explicit and not uses_interval_chart({'quadrature.'+k+'.type': v for k,v in policy.items()}):
            return ()
    elif not explicit:
        # Only the pulse delays vary. The molecular Hamiltonian and decay rates are common.
        delays = {a.key for a in axes}
        outputs = [a for a in calculation.axes if a.disposition != 'fixed' and a.label not in delays]
        if (policy or calculation.boundary_cases or len(outputs) != 1
                or not isinstance(outputs[0].coordinate, FrequencyCoordinate)
                or any(f.profile != 'gaussian' for f in calculation.experiment.fields.values())):
            return ()
    return tuple(axes)


def prepare_shared_parameters(calculation, axes):
    from .calculation_ini import CalculationInputError
    from .calculation_execution import PreparedIniCalculation,_response_bundle,_prepare_signal
    from .spectroscopy import prepare,parse_acquisition
    from .spectroscopy.prepare import _prepare_response_execution,plan_request
    from .temporal.nodes import freeze_axis_rules
    from .quadrature_input import uses_interval_chart
    automatic = calculation.numerics["integration"] == "auto" and not calculation.parameter_axes
    if not automatic and (calculation.numerics['integration']!='fixed' or
            not uses_interval_chart({'quadrature.'+k+'.type':v for k,v in calculation.numerics.get('quadrature',{}).items()})):
        raise CalculationInputError('shared parameter axes require fixed, explicitly bounded interval quadrature')
    if (calculation.acquisition!='P' or calculation.observations or calculation.boundary_cases
            or any(f.profile!='gaussian' for f in calculation.experiment.fields.values())):
        raise CalculationInputError('shared parameter axes currently require a single-terminal polarization response with Gaussian fields')
    visible=[a for a in calculation.axes if a.disposition not in {'fixed','integrate'}
             and not any(axis.section=='coordinate' and axis.key==a.label for axis in axes)]
    if len(visible)!=1:
        raise CalculationInputError('shared parameter axes currently require one detected-frequency output coordinate')
    count=prod(len(a.values) for a in axes)
    views=tuple(_case(calculation,axes,v) for v in product(*(a.values for a in axes)))
    representatives=[];sources=[];bare=[];indices=[]
    zero={name for name,block in calculation.model.properties.items() if block.is_identically_zero}
    from copy import copy
    from .spectroscopy.prepare import zero_pathway_property
    for index,(_,spec) in enumerate(calculation.pathways):
        if zero_pathway_property(spec,calculation.model.properties,zero) is not None:continue
        cache={};base=None;program=None;plans=[];phases=[];rates=[]
        for case,view in enumerate(views):
            bundle=_response_bundle(view,spec,zero_properties=zero)
            if bundle is None:
                if automatic:
                    return None
                raise CalculationInputError('a parameter-dependent empty pathway is not supported on the shared fixed grid')
            if base is None:
                base=prepare(spec,parse_acquisition(calculation.acquisition),bundle,_pathway_cache=cache)
                variant=base
                representatives.append(base)
                definition=replace(base.program.definition,channels={n:replace(ch,axis_operations=())
                    for n,ch in base.program.definition.channels.items()})
                program=replace(base.program,definition=definition,symbolic_ir=replace(base.program.symbolic_ir,definition=definition))
            else:
                request=plan_request(spec,bundle,program)
                compiled,execution=_prepare_response_execution(program,base.acquisition,bundle,request,
                    set(bundle.numerics.values),pathway_cache=cache,materialize=False)
                variant=replace(base,bundle=bundle,program=compiled,request_plan=request,execution_plan=execution)
            if len(variant.execution_plan.entries)!=1:
                if automatic:
                    return None
                raise CalculationInputError('shared parameter axes require one frozen temporal entry per pathway')
            entry=variant.execution_plan.entries[0];source=entry.plan
            plan=source.integral_plan
            if plan is None or plan.parameter_cases or plan.constraints or plan.inner_coordinates or plan.integral.scalar_kernel is None:
                if automatic:
                    return None
                raise CalculationInputError('shared parameter axes require analytical weights on a common molecular interval grid')
            plan=replace(plan,resolved=freeze_axis_rules(plan.resolved));plans.append(plan)
            channel=source.lowered_executable.channels[0]
            if len(channel.pathways)!=1:
                if automatic:
                    return None
                raise CalculationInputError('shared parameter axes require one molecular history per temporal entry')
            path=channel.pathways[0]
            path.experiment.molecular_kernel.runtime_context.gaussian_backend=calculation.numerics['backend']
            phases.append(np.exp(1j*np.angle(source.bound_program.definition.channel(channel.name).response_phase)))
            rates.append(tuple(path.experiment.interval_dephasing))
        if automatic:
            plans = _shared_delay_grid(plans, path)
            if plans is None:
                return None
        first=plans[0]
        key=lambda p:(p.resolved.rules,p.integral.problem.event_map,
            tuple((q.role,q.bounds,q.values) for q in p.resolved.problem.coordinates),
            p.integral.factors,p.integral.fourier_offsets,p.integral.harmonics,p.integral.stationary_reference)
        if any(key(p)!=key(first) for p in plans[1:]):
            raise CalculationInputError('parameter cases require different molecular grids; declare common fixed interval domains and rules')
        if any(p.integral.output_axes!=first.integral.output_axes for p in plans):
            raise CalculationInputError('parameter cases have different output frequency coordinates')
        weights=SharedWeights(tuple(p.integral.scalar_kernel for p in plans),tuple(rates),first.integral.output_axes,
            tuple(phase*p.integral.coefficient for phase,p in zip(phases,plans,strict=True)))
        integral=replace(first.integral,scalar_kernel=weights,coefficient=1.,
            output_axes=(('parameter_output',tuple(range(weights.size*count))),))
        sources.append(replace(first,integral=integral))
        clone=replace(path,experiment=copy(path.experiment))
        clone.experiment.interval_dephasing=(0.,)*len(rates[0]);bare.append(clone);indices.append(index)
    prepared_cases=tuple(MeasurementView(v,_prepare_signal(v)) for v in views)
    scan=SharedParameterPlan(tuple(axes),prepared_cases,tuple(sources),tuple(bare))
    return PreparedIniCalculation(calculation,tuple(representatives),pathway_indices=tuple(indices),parameter_scan=scan)


def execute_shared_parameters(prepared, *, molecular_cache=None):
    from .spectroscopy.execution import _evaluate_temporal_integral_once
    from .execution.molecular import molecular_workers
    from .calculation_execution import _measure_response
    from .results.calculation import CalculationDataset,CalculationResult
    from .calculation_ini import _ENERGY
    scan=prepared.parameter_scan;c=prepared.calculation
    records=[]
    frequency_count=(scan.sources[0].integral.scalar_kernel.size if scan.sources else
        len(next(a.values for a in scan.cases[0].calculation.axes if a.disposition not in {'fixed','integrate'})))
    extra = (len(c.polarizations),) if c.polarizations else ()
    totals=[np.zeros((len(scan.cases),frequency_count,*extra),complex) for _ in c.groups]
    cache={} if molecular_cache is None else molecular_cache
    with molecular_workers(scan.paths, c.numerics["workers"]) as pool:
        for member,source,path in zip(prepared.pathway_indices,scan.sources,scan.paths,strict=True):
            values,stats=_evaluate_temporal_integral_once(source,(path,),backend=c.numerics['backend'],
                workers=c.numerics['workers'],cache=cache,process_pool=pool,tensor_shape=extra)
            for total,(_,members) in zip(totals,c.groups,strict=True):
                if member in members:total+=values.reshape(total.shape)
            records.append(stats)
    results=[]
    for case,p in enumerate(scan.cases):
        view=p.calculation;datasets=[]
        visible=[a for a in view.axes if a.disposition not in {'fixed','integrate'}]
        if len(visible)!=1:
            raise ValueError('shared parameter response requires one detected-frequency output axis')
        axis=visible[0];unit=view.provenance['units']['coordinates.detector']['input']
        coordinates = {'acquisition':np.asarray(axis.values)/_ENERGY[unit]}
        units = {'acquisition':unit}
        if extra:
            coordinates['polarization'] = np.arange(extra[0])
            units['polarization'] = 'index'
        for total,(signature,members) in zip(totals,view.groups,strict=True):
            value=total[case]
            datasets.append(CalculationDataset('complex_polarization','atomic polarization transform',signature,
                tuple(coordinates), coordinates, units, value))
        results.append(_measure_response(datasets,dict(view.provenance),p))
    datasets=[];shape=tuple(len(a.values) for a in scan.axes)
    for j,first in enumerate(results[0].datasets):
        values=np.stack([r.datasets[j].values for r in results]).reshape((*shape,*first.values.shape))
        labels=tuple(a.label for a in scan.axes)
        coords={a.label:np.asarray(a.display_values) for a in scan.axes};coords.update(first.coordinates)
        units={a.label:a.unit for a in scan.axes};units.update(first.axis_units)
        datasets.append(CalculationDataset(first.quantity,first.units,first.channel_signature,
            (*labels,*first.axes),coords,units,values))
    total=sum(s['evaluated_rows'] for s in records)
    return CalculationResult(tuple(datasets),dict(c.provenance,parameter_axes=[a.as_dict() for a in scan.axes],
        parameter_cases=len(scan.cases),shared_molecular_traversals=len(scan.sources),
        molecular_evaluations=total,gaussian_evaluations=total,
        shared_parameter_work=[{k:(sorted(v) if isinstance(v,set) else v) for k,v in s.items()} for s in records]))
