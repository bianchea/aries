"""Incident-frequency campaigns over ordinary, scalar-carrier calculations.

Compatible scalar readouts share the existing frozen temporal executor: only
their analytical optical weights are stacked. Molecular propagation, workers,
quadrature refinement and heterodyne detection retain their existing owners.
Other geometries execute normally; they are not invalid experiments.
"""
from dataclasses import dataclass, replace
from math import prod
from pathlib import Path
import time
import numpy as np


@dataclass(frozen=True)
class _FrequencyWeights:
    # Each output case contains a coherent sum of compatible history weights.
    cases: tuple
    axes: tuple

    @property
    def sizes(self):
        return tuple(prod(len(v) for _,v in axes) for axes in self.axes)

    def weights(self, rows, indices):
        indices=np.asarray(indices)
        edges=np.cumsum((0,*self.sizes))
        if (np.any(indices!=indices.astype(int)) or np.any(indices<0)
                or np.any(indices>=edges[-1])):
            raise ValueError('frequency-case output index outside frozen layout')
        indices=indices.astype(int).ravel()
        answer=np.empty((len(indices),len(rows)),complex)
        for case,(axes,terms) in enumerate(zip(self.axes,self.cases,strict=True)):
            selected=np.flatnonzero((indices>=edges[case])&(indices<edges[case+1]))
            if not len(selected):continue
            local=np.unravel_index(indices[selected]-edges[case],tuple(len(v) for _,v in axes))
            parameters=tuple(np.asarray(v)[j] for (_,v),j in zip(axes,local,strict=True))
            answer[selected]=sum(phase*kernel.weights(rows,*parameters) for phase,kernel in terms)
        return answer

    def as_dict(self):
        return dict(kind='analytical_optical_frequency_cases',axes=self.axes,
                    terms=tuple(tuple((complex(phase),kernel.as_dict()) for phase,kernel in terms)
                                for terms in self.cases))


class _NotShared(Exception):
    pass


def _entries(prepared):
    from .execution.molecular import _molecular_value_shape
    from .shared_pathway_batch import molecular_kernel_reuse_key
    from .temporal.optical import AffineGaussianOpticalContraction
    from .spectroscopy.requests import FrequencyCoordinate,ObservationTime
    c=prepared.calculation
    visible=[a for a in c.axes if a.disposition not in {'fixed','integrate'}]
    if (prepared.realizations or prepared.event_plan is not None or c.acquisition!='P'
            or len(c.groups)!=1 or len(visible)!=1
            or not isinstance(visible[0].coordinate,FrequencyCoordinate)
            or not isinstance(visible[0].coordinate.source,ObservationTime)):
        raise _NotShared('output geometry uses the ordinary execution route')
    out=[]
    for i,item in zip(prepared.pathway_indices,prepared.prepared,strict=True):
        if item.execution_plan is None or len(item.execution_plan.entries)!=1:
            raise _NotShared('execution has more than one temporal entry')
        entry=item.execution_plan.entries[0].plan;plan=entry.integral_plan
        if plan is None or len(entry.lowered_executable.channels)!=1:
            raise _NotShared('no single frozen scalar temporal contract')
        channel=entry.lowered_executable.channels[0]
        if len(channel.pathways)!=1:
            raise _NotShared('multiple molecular paths in one channel')
        path=channel.pathways[0]
        if (_molecular_value_shape(path) or plan.constraints or plan.integral.constraints
                or plan.inner_coordinates or plan.parameter_cases
                or not isinstance(plan.integral.scalar_kernel,AffineGaussianOpticalContraction)
                or plan.integral.scalar_kernel.domains):
            raise _NotShared('scalar Gaussian full-line chart is not applicable')
        phase=np.exp(1j*np.angle(entry.bound_program.definition.channel(channel.name).response_phase))
        out.append((i,plan,path,phase,molecular_kernel_reuse_key(path)))
    if not out:raise _NotShared('no contributing scalar molecular histories')
    return tuple(out)


def _rule_key(plan):
    return tuple((r.nodes,r.weights) if r.nodes else r for r in plan.resolved.rules)


def _anchor(plans):
    first=plans[0];p=first.integral.problem
    if any(other.integral.problem!=p for other in plans[1:]):
        raise _NotShared('frequency cases have different temporal source charts or bounds')
    for other in plans[1:]:
        if any(getattr(other.integral,name) != getattr(first.integral,name) for name in
               ('factors','fourier_offsets','harmonics','stationary_reference')):
            raise _NotShared('different remaining scalar measures retain their own plans')
    if all(_rule_key(other)==_rule_key(first) for other in plans[1:]):return first
    rules=list(first.resolved.rules)
    for j,c in enumerate(p.coordinates):
        if c.role not in {'integrated','transformed'}:continue
        candidates=[other.resolved.rules[j] for other in plans]
        if any(r.selection!='automatic' for r in candidates):
            raise _NotShared('different explicit source rules are preserved')
        if len({r.method for r in candidates})!=1:
            raise _NotShared('different numerical mappings retain their own plans')
        if candidates[0].method not in {'gauss_legendre','segmented_gauss_legendre'}:
            raise _NotShared('different mapped rules retain their own plans')
        if len({r.segment_bounds for r in candidates})!=1:
            raise _NotShared('different feature panels retain their own plans')
        # Choose an existing rule covering every panel's requested order.
        # Never increase a declared fixed rule or guess a new mapping.
        orders=[r.segment_orders or (r.order,) for r in candidates]
        eligible=[r for r,o in zip(candidates,orders) if all(
            all(a>=b for a,b in zip(o,other,strict=True)) for other in orders)]
        if not eligible:raise _NotShared('no existing source rule covers all feature panels')
        rules[j]=min(eligible,key=lambda r:r.order)
    rows=prod(r.order or 1 for r in rules)
    if rows > sum(other.estimated_rows for other in plans):
        raise _NotShared('common covering grid would increase molecular work')
    return replace(first,resolved=replace(first.resolved,rules=tuple(rules),node_blocks=()),
                   estimated_rows=rows)


def execute_frequency_scan(cases, *, molecular_cache=None):
    """Execute fixed-carrier INIs/prepared inputs as one frequency campaign.

    Returns a native CalculationResult with separate datasets per input,
    preserving each physical frequency axis and heterodyne reference. Compatible
    cases stream one molecular traversal; other cases use ordinary execution.
    """
    from .calculation_execution import (PreparedIniCalculation,prepare_calculation_ini,
        execute_calculation_ini,_measure_signal)
    from .calculation_ini import load_calculation_ini,_ENERGY
    from .results.calculation import CalculationResult,CalculationDataset
    from .spectroscopy.execution import _evaluate_temporal_integral_once
    from .execution.molecular import molecular_workers, _clear_interval_factor_caches
    from .execution.histories import assess_histories
    from .temporal.convergence import execution_budget,domain_assessment
    from . import setting
    started=time.perf_counter()
    prepared=tuple(c if isinstance(c,PreparedIniCalculation) else prepare_calculation_ini(
        load_calculation_ini(c) if isinstance(c,(str,bytes,Path)) else c) for c in cases)
    if not prepared:raise ValueError('frequency scan needs at least one calculation')
    try:
        entries=tuple(_entries(p) for p in prepared)
        base=entries[0]
        if any(len(e)!=len(base) for e in entries):raise _NotShared('history counts differ')
        workers=prepared[0].calculation.numerics['workers']
        backend=prepared[0].calculation.numerics['backend']
        if any((p.calculation.numerics['workers'],p.calculation.numerics['backend'])!=(workers,backend) for p in prepared):
            raise _NotShared('worker/backend policies differ')
        for e in entries[1:]:
            if any((a[0],a[4],tuple(a[2].experiment.interval_dephasing))!=
                   (b[0],b[4],tuple(b[2].experiment.interval_dephasing))
                   for a,b in zip(base,e,strict=True)):
                raise _NotShared('molecular histories, polarizations or physical damping differ')
        anchors=[_anchor([e[j][1] for e in entries])
                 for j in range(len(base))]
    except _NotShared as exc:
        results=[execute_calculation_ini(p,molecular_cache=molecular_cache) for p in prepared]
        datasets, records = [], []
        for p, result in zip(prepared, results, strict=True):
            start = len(datasets)
            datasets.extend(result.datasets)
            records.append(dict(source=str(p.calculation.source),
                carriers_au={k:f.carrier_frequency for k,f in p.calculation.experiment.fields.items()},
                dataset_indices=tuple(range(start, len(datasets))), result=result.provenance))
        return CalculationResult(tuple(datasets),dict(
            frequency_scan_mode='ordinary_fallback',frequency_scan_reason=str(exc),
            frequency_scan_cases=records,
            molecular_evaluations=sum(r.provenance.get('molecular_evaluations',0) for r in results)))
    output_axes=tuple(e[0][1].integral.output_axes for e in entries)
    if any(plan.integral.output_axes != output_axes[k] for k,e in enumerate(entries)
           for _,plan,*_ in e):
        raise ValueError('history output axes differ within a frequency case')
    sizes=tuple(prod(len(v) for _,v in axes) for axes in output_axes)
    if any(len(axes)!=1 for axes in output_axes):raise ValueError('scalar frequency scan expects one detected-frequency axis')
    groups={}
    for j,(_,plan,path,phase,key) in enumerate(base):
        anchor=anchors[j]
        geometry=(anchor.integral.problem.identity,anchor.integral.factors,
                  anchor.integral.fourier_offsets,anchor.integral.harmonics,
                  anchor.integral.stationary_reference,anchor.inner_coordinates,anchor.inner_events,
                  _rule_key(anchor),tuple(path.experiment.interval_dephasing))
        groups.setdefault((key,geometry),[]).append(j)
    plans=[];paths=[]
    for members in groups.values():
        anchor=anchors[members[0]]
        kernels=tuple(tuple((e[j][3]*e[j][1].integral.coefficient,e[j][1].integral.scalar_kernel) for j in members) for e in entries)
        weight=_FrequencyWeights(kernels,output_axes)
        integral=replace(anchor.integral,scalar_kernel=weight,coefficient=1.,
                         output_axes=(('frequency_scan_output',tuple(range(sum(sizes)))),))
        plans.append(replace(anchor,integral=integral));paths.append(base[members[0]][2])
    plans=tuple(plans);paths=tuple(paths)
    cache={} if molecular_cache is None else molecular_cache
    def evaluate_history(index, source):
        path = paths[index]
        try:
            return _evaluate_temporal_integral_once(
                source, (path,), backend=backend, workers=workers, cache=cache, process_pool=pool)
        finally:
            _clear_interval_factor_caches(path.experiment.molecular_kernel.runtime_context)

    with molecular_workers(paths, workers) as pool, execution_budget() as budget:
        value, executed, evidence, work = assess_histories(
            plans, evaluate_history, reuse=True,
            tolerance=min(p.calculation.numerics['estimation_tolerance'] for p in prepared))
    edges=np.cumsum((0,*sizes));datasets=[];records=[]
    for case,p in enumerate(prepared):
        c=p.calculation;axis=next(a for a in c.axes if a.disposition not in {'fixed','integrate'})
        unit=c.provenance['units']['coordinates.detector']['input']
        ds=CalculationDataset('complex_polarization','atomic polarization transform',c.groups[0][0],
            ('acquisition',),{'acquisition':np.asarray(axis.values)/_ENERGY[unit]},
            {'acquisition':unit},value[edges[case]:edges[case+1]])
        measured=_measure_signal(CalculationResult((ds,),dict(c.provenance)),p).datasets[0]
        terminal=c.provenance.get('terminal_observation','acquisition')
        datasets.append(replace(measured,axes=(terminal,),coordinates={terminal:measured.coordinates['acquisition']},axis_units={terminal:unit}))
        records.append(dict(source=str(c.source),science_identity=c.provenance['science_identity'],
                            carriers_au={k:f.carrier_frequency for k,f in c.experiment.fields.items()},
                            dataset_indices=(len(datasets)-1,),
                            original_domain_assessment=tuple(domain_assessment(e[1]) for e in entries[case])))
    provenance=dict(frequency_scan_mode='shared_molecular_traversal',frequency_scan_cases=records,
        molecular_evaluations=sum(w['evaluated_rows'] for w in work),
        molecular_cache_hits=sum(w['cached_rows'] for w in work),
        source_rows=sum(w['source_rows'] for w in work),
        numerical_convergence=evidence.as_dict(),numerical_work_budget=dict(budget),
        executed_temporal_plan_identities=tuple(p.identity for p in executed),
        molecular_history_groups=tuple(tuple(base[j][0] for j in members) for members in groups.values()),
        execution_seconds=time.perf_counter()-started)
    setting.inspect_print('INCIDENT FREQUENCY SCAN\n'
        f'  Optical cases: {len(prepared)}; molecular groups: {len(groups)}\n'
        f'  Molecular evaluations: {provenance["molecular_evaluations"]}\n'
        f'  Numerical status: {evidence.status}')
    return CalculationResult(tuple(datasets),provenance)
