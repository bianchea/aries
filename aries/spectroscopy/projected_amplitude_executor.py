"""Evaluation and measurement of Hilbert-space projected amplitudes.

The molecular evaluator stops at a complex tensor.  Requested optical
contraction and quadratic measurement are applied afterward; an E1/E1
spontaneous-radiation conversion requires an explicit measurement contract.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Mapping

import numpy as np

from .kernel_results import extract_kernel_tensor


@dataclass(frozen=True)
class ProjectedAmplitude:
    """Transformed molecular amplitude before any detector measurement."""

    tensors: np.ndarray
    coordinates: Mapping[str, tuple[float, ...]]
    tensor_indices: tuple[str, ...]
    transform: Mapping[str, object] | None = None
    output_assignments: tuple[tuple[int, ...], ...] = ()


def _tensor_indices(prepared):
    return tuple(prepared.molecular_kernel.molecular_kernel.compiled_kernel.path.output.indices)


def _projection_assignments(prepared):
    plan=prepared.program.amplitude_plan
    return plan.output_assignments or (plan.boundaries[plan.states[-1].boundary],)


@dataclass(frozen=True)
class _ProjectionOutputs:
    count: int

    def __call__(self, values):
        if self.count == 1:
            return extract_kernel_tensor(values)
        return np.stack([values[f'output_{i:03d}'] for i in range(self.count)], axis=1)


def _tensor_source(prepared, indices, count):
    from ..execution.molecular import TensorSource
    kernel = prepared.molecular_kernel.molecular_kernel
    labels = tuple(dict.fromkeys(p.time_label for p in kernel.compiled_kernel.path.propagations))
    sizes = {label: size for term in kernel.compiled_kernel.algebra_terms
             for factor in term.coefficient_factors
             for label, size in zip(factor.indices, np.shape(kernel.runtime_context.coefficients[factor.array_ref]))}
    shape = ((count,) if count > 1 else ()) + tuple(sizes[label] for label in indices)
    return TensorSource(kernel, labels, shape, _ProjectionOutputs(count))


def evaluate_projected_amplitude(prepared, *, times=None, _assess=True):
    """Return unmeasured complex tensors, or raw molecular samples at ``times``.

    Explicit times bypass every scalar envelope, damping and reference phase.
    A one-interval input is one-dimensional; general compiled chains accept rows
    of their already declared intervals. Final projections precede optical axes.
    """
    from math import prod
    from collections import OrderedDict
    from .. import temporal
    from ..execution.blocks import integrate_blocks
    plan=prepared.program.amplitude_plan
    assignments=_projection_assignments(prepared);indices=_tensor_indices(prepared)
    from ..execution.molecular import molecular_workers, _evaluate_unique_molecular_rows, _temporal_execution_block_size
    workers = int(prepared.bundle.numerics.values.get('workers', 1))
    source = _tensor_source(prepared, indices, len(assignments))
    backend = source.kernel.runtime_context.gaussian_backend
    # History-dependent phase unwrapping requires a single ordered context.
    if source.kernel.runtime_context.phase_tracking:
        workers = 1

    def sample(rows, pool):
        return _evaluate_unique_molecular_rows(source, rows, 0., cache=None,
            backend=backend, workers=workers, process_pool=pool)

    if times is not None:
        rows=np.asarray(times,float)
        if rows.ndim==0 and len(plan.intervals)==1:rows=rows.reshape(1,1)
        elif rows.ndim==1 and len(plan.intervals)==1:rows=rows[:,None]
        if rows.ndim!=2 or not len(rows) or rows.shape[1]!=len(plan.intervals) or not np.isfinite(rows).all() or np.any(rows<0):
            raise ValueError('raw amplitude times must be finite nonnegative rows of molecular intervals')
        with molecular_workers((source,), workers) as pool:
            tensors, stats = sample(rows, pool)
        coordinate='tau' if rows.shape[1]==1 else 'sample'
        coordinates={coordinate:tuple(rows[:,0]) if rows.shape[1]==1 else tuple(range(len(rows)))}
        return ProjectedAmplitude(tensors,coordinates,indices,
            {'coordinate_axes':(coordinate,),'molecular_intervals':tuple(map(tuple,rows)),
             'raw_molecular_times':True,'molecular_evaluations':len(rows),
             'worker_backend':stats['worker_backend'], 'workers':stats['workers']},assignments)
    if not prepared.amplitude_transform:
        value=prepared.molecular_kernel.molecular_kernel.evaluate({})
        tensor=(np.stack([value[f'output_{i:03d}'] for i in range(len(assignments))])
                if len(assignments)>1 else extract_kernel_tensor(value))
        return ProjectedAmplitude(np.asarray(tensor,complex)[None,...],{},indices,
                                  output_assignments=assignments)
    integral=prepared.amplitude_transform['integral_plan']
    axes=integral.integral.output_axes
    shape=tuple(len(values) for _,values in axes)
    output=None;cache=OrderedDict();evaluations=0;source_rows=0;molecular_seconds=0.;scalar_seconds=0.
    block_size = _temporal_execution_block_size(workers)
    worker_count = 1
    driven=(prepared.amplitude_transform.get('physical_event_binding',False) and
            not prepared.amplitude_transform.get('boundary_phases_bound'))
    def evaluate_block(block, rows, inverse, parallel=False):
        nonlocal evaluations, molecular_seconds, worker_count
        keys=[tuple(row) for row in rows];missing=[j for j,key in enumerate(keys) if key not in cache]
        if missing:
            values, stats = sample(rows[missing], pool)
            molecular_seconds += stats['wall_seconds']
            evaluations += stats['evaluated_rows']
            worker_count = max(worker_count, stats['workers'])
            for j,value in zip(missing,values):cache[keys[j]]=value.copy()
        tensors=np.stack([cache[keys[j]] for j in inverse])
        if driven:
            from ..temporal.transforms import apply_event_phases
            tensors=apply_event_phases(tensors,block.events,prepared.amplitude_transform['boundary_phase_coefficients'],
                output_axis=1 if len(assignments)>1 else None)
        # Exact molecular reuse is bounded independently of the source mesh.
        for key in keys:cache.move_to_end(key)
        while len(cache)>4096:cache.popitem(last=False)
        return tensors

    def evaluate_frozen(frozen):
        nonlocal source_rows, scalar_seconds
        before_evaluations = evaluations
        before_molecular = molecular_seconds
        output = np.zeros((prod(shape), *source.shape), complex)
        count, elapsed = integrate_blocks(frozen, evaluate_block, output, block_size=block_size, pool=pool)
        source_rows += count
        scalar_seconds += elapsed
        return output,dict(molecular_evaluations=evaluations-before_evaluations,source_rows=count,
            molecular_seconds=molecular_seconds-before_molecular,scalar_seconds=elapsed)
    with molecular_workers((source,), workers) as pool:
        if _assess:
            output, executed, evidence, work = temporal.assess(integral, evaluate_frozen)
        else:
            output, stats = evaluate_frozen(integral)
            executed, evidence, work = integral, None, (stats,)
    metadata={'mode':'frozen temporal integral','workers':worker_count,'coordinate_axes':tuple(name for name,_ in axes),
              'molecular_evaluations':evaluations,'interaction_quadrature_nodes':source_rows,
              'molecular_seconds':molecular_seconds,'scalar_seconds':scalar_seconds,
              'temporal_plan_identity':executed.identity,'initial_temporal_plan_identity':integral.identity,
              'numerical_convergence':None if evidence is None else evidence.as_dict()}
    leaves=(tuple(child for _,child in integral.parameter_cases) if integral.parameter_cases else (integral,))
    metadata['harmonics']=tuple(tuple(h.as_dict() for h in child.integral.harmonics) for child in leaves)
    metadata['temporal_operations']=tuple(child.operations for child in leaves)
    metadata['temporal_domains']=tuple(tuple((c.role,c.bounds) for c in child.integral.problem.coordinates)
                                       for child in leaves)
    context=prepared.amplitude_transform
    if 'contexts' in context:
        metadata.update({key:context[key] for key in
            ('reference_energy_au','physical_frequencies','effective_transform_frequencies')})
        metadata['transform_sign']=context.get('sign',1)
        metadata.update(physical_frequency_au=list(context['physical_frequencies']),
            effective_transform_frequency_au=list(context['effective_transform_frequencies']))
        metadata['intervals']=tuple({key:value for key,value in item.items() if key!='quadrature'}
                                    for item in context['contexts'])
        if context.get('quadrature'):
            grid=context['quadrature'];metadata['final']={'tmax_au':grid['tmax'],'npoints':grid['npoints']}
    return ProjectedAmplitude(output.reshape((*(shape or (1,)),*output.shape[1:])),
                              dict(axes),indices,metadata,assignments)


from .projected_measurement import measure_projected_amplitude


def execute_projected_amplitude(prepared):
    """Measure only after the complete coherent molecular time integral."""
    return measure_projected_amplitude(prepared,evaluate_projected_amplitude(prepared))


__all__ = ('ProjectedAmplitude','evaluate_projected_amplitude',
           'measure_projected_amplitude','execute_projected_amplitude')


class IncompatibleAmplitudeGrid(ValueError):
    """Intermediate states do not share the same final tensor grid."""


def _slot_order(item):
    counts={};slots={};bare=0
    for step in item.spectroscopy.steps:
        labels=item.model.property(step.use.property_name).optical_tensor_slots
        for j,label in enumerate(labels):
            if j<len(step.use.fields):
                field=step.use.fields[j]
                key=(item.bundle.experiment.bindings.get(field.name,field.name),field.sign)
                number=counts.get(key,0);counts[key]=number+1
                slots[label]=('field',*key,number)
            else:slots[label]=('bare',bare,j)
        if not step.use.fields:bare+=1
    return tuple(slots[label] for label in item.molecular_kernel.molecular_kernel.compiled_kernel.path.output.indices)


def evaluate_coherent_amplitudes(items):
    """Align field occurrences and sum intermediate states before detection."""
    combined=None
    def coherent_frozen(frozen_plans):
        nonlocal combined
        components = [evaluate_projected_amplitude(replace(item,amplitude_transform=dict(item.amplitude_transform,integral_plan=frozen)),_assess=False)
                      if frozen is not None else evaluate_projected_amplitude(item)
                      for item,frozen in zip(items,frozen_plans,strict=True)]
        reference = components[0]
        # Chronological vertex slots differ when pulses exchange their causal
        # order. Align *physical occurrence* tensor axes before coherent sum.
        target=_slot_order(items[0])
        for j in range(1,len(components)):
            component=components[j];order=_slot_order(items[j])
            prefix=component.tensors.ndim-len(order)
            permutation=tuple(range(prefix))+tuple(prefix+order.index(key) for key in target)
            components[j]=replace(component,tensors=np.transpose(component.tensors,permutation),tensor_indices=reference.tensor_indices)
        for component in components[1:]:
            if (component.tensor_indices != reference.tensor_indices or
                    component.coordinates != reference.coordinates or
                    component.output_assignments != reference.output_assignments or
                    component.tensors.shape != reference.tensors.shape):
                raise IncompatibleAmplitudeGrid(
                    'generated intermediate-state amplitudes do not share one frozen tensor/output grid')
        combined = replace(reference, tensors=sum(
            (component.tensors for component in components[1:]),
            start=reference.tensors.copy()))
        return combined.tensors,dict(source_rows=sum(c.transform.get('interaction_quadrature_nodes',0) for c in components if c.transform),
            molecular_evaluations=sum(c.transform.get('molecular_evaluations',0) for c in components if c.transform))
    frozen=tuple(None if item.amplitude_transform is None else item.amplitude_transform['integral_plan'] for item in items)
    if all(p is not None for p in frozen):
        from ..temporal import assess
        value,_,evidence,work=assess(frozen,coherent_frozen)
        combined=replace(combined,tensors=value,transform=dict(combined.transform,
            numerical_convergence=evidence.as_dict(),molecular_evaluations=sum(w['molecular_evaluations'] for w in work),
            interaction_quadrature_nodes=sum(w['source_rows'] for w in work)))
    else:coherent_frozen(frozen)
    return combined
