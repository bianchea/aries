"""Numerical time integration and selected-frequency Fourier contractions.

Bounds, signs and reference origins are inputs, never inferred from a physical
measurement. FFT implementations remain in aries.fourier. Analytic field
weights retain their optimized block contraction.
"""
from math import prod
import numpy as np
from ..fourier.quadrature import integrate_axis, fourier_axis


def apply_event_phases(values, events, coefficients, *, output_axis=None):
    """Apply exp(i e.t) to opaque samples, optionally per tensor component.

    Rows of coefficients are numerical linear forms on event times. The
    caller explicitly identifies the affected tensor axis; no output dimension
    is inferred from its position or physical interpretation.
    """
    values=np.asarray(values);events=np.asarray(events)
    coefficients=np.atleast_2d(np.asarray(coefficients))
    if not np.isreal(coefficients).all() or not np.isfinite(coefficients).all():
        raise ValueError('event-phase coefficients must be finite and real; scalar decay uses ExponentialFactor')
    coefficients=np.asarray(coefficients.real,float)
    if (events.ndim!=2 or coefficients.ndim!=2 or values.ndim<1
            or coefficients.shape[1]!=events.shape[1] or values.shape[0]!=len(events)):
        raise ValueError('event phases require one coefficient per event and matching sample rows')
    phases=np.exp(1j*events@coefficients.T)
    shape=[1]*values.ndim;shape[0]=len(events)
    if output_axis is None:
        if len(coefficients)!=1:raise ValueError('multiple phases require an explicit tensor axis')
    else:
        if not 0<output_axis<values.ndim or values.shape[output_axis]!=len(coefficients):
            raise ValueError('phase component count differs from its declared tensor axis')
        shape[output_axis]=len(coefficients)
    return values*phases.reshape(shape)



def quadrature_fourier_axis(values, times, frequencies, *, axis=0, sign=1):
    """Contract samples whose frozen integration weights are already applied."""
    if sign not in (-1, 1):
        raise ValueError('Fourier signs must be +/-1')
    phase = np.exp(1j * sign * np.outer(frequencies, times))
    moved = np.moveaxis(np.asarray(values), axis, 0)
    contracted = np.tensordot(phase, moved, axes=(1, 0))
    return np.moveaxis(contracted, 0, axis)


def analytic_field_fourier(values, weights, rows, frequencies, contraction, *, plan=None, source_axes=None):
    """Preserve the bounded vectorized analytic Gaussian/Fourier contraction."""
    rows = np.asarray(rows, float)
    values = np.asarray(values)
    source_count=values.size if source_axes is None else prod(values.shape[j] for j in source_axes)
    if rows.ndim != 2 or len(rows) != source_count or not frequencies:
        raise ValueError('optical contraction needs frozen molecular rows and physical output frequencies')
    shape = tuple(len(axis) for axis in frequencies)
    if source_axes is not None:
        # The caller names the temporal axes; trailing dimensions stay opaque.
        source_axes=tuple(source_axes)
        free=tuple(j for j in range(np.ndim(values)) if j not in source_axes)
        weighted=np.transpose(np.asarray(values)*np.asarray(weights),source_axes+free)
        tensor_shape=tuple(np.shape(values)[j] for j in free)
        samples=weighted.reshape((len(rows),*tensor_shape))
        result=np.zeros((prod(shape),*tensor_shape),complex)
        if plan is not None:
            from .integral import IntegralBlock,accumulate
            block=IntegralBlock(np.empty((len(rows),0)),np.empty((len(rows),0)),rows,np.ones(len(rows)))
            accumulate(plan,block,samples,result)
        else:
            accumulate_scalar(result,samples,np.ones(len(rows)),rows,frequencies,contraction)
        return result.reshape((*shape,*tensor_shape))
    result = np.zeros(prod(shape), complex)
    if plan is not None:
        from .integral import IntegralBlock,accumulate
        block=IntegralBlock(np.empty((len(rows),0)),np.empty((len(rows),0)),rows,np.asarray(weights).ravel())
        accumulate(plan,block,values.ravel(),result)
        return result.reshape(shape)
    accumulate_scalar(result,values.ravel(),np.asarray(weights).ravel(),rows,frequencies,contraction)
    return result.reshape(shape)


def stationary_frequency_dual(event_map):
    """Map relative-coordinate Fourier frequencies to individual event legs.

    For t = 1*t0 + A*q, solve A.T @ omega = Omega with sum(omega)=0.
    The returned matrix maps signed coordinate frequencies to event frequencies.
    This is the dual affine transformation, not a choice of optical carriers.
    """
    slopes = np.asarray(event_map.slopes, float)
    matrix = np.column_stack((np.ones(len(slopes)), slopes))
    if matrix.shape[0] != matrix.shape[1] or np.linalg.matrix_rank(matrix) != len(matrix):
        raise ValueError('stationary leg frequencies require a complete independent relative-time basis')
    return np.linalg.solve(matrix.T, np.eye(len(matrix))[:, 1:])


def partial_frequency_dual(event_map, transformed_columns, *, stationary=True):
    """Return only uniquely determined stationary event-leg frequencies.

    A missing relative transform leaves unconstrained frequency directions.
    A leg is available iff its component vanishes on that nullspace; a least
    norm solution alone must never be mistaken for a physical photon frequency.
    Coefficients multiply only the supplied signed transformed frequencies.
    """
    a=np.asarray(event_map.slopes)[:,tuple(transformed_columns)]
    matrix=np.vstack((np.ones(len(a)),a.T)) if stationary else a.T
    rhs=np.eye(len(matrix))[:,1:] if stationary else np.eye(len(matrix))
    if matrix.shape[0]==matrix.shape[1] and np.linalg.matrix_rank(matrix)==len(a):
        dual=np.linalg.solve(matrix,rhs)
        return tuple(tuple(row) for row in dual)
    from scipy.linalg import null_space
    null=null_space(matrix)
    solution=np.linalg.lstsq(matrix,rhs,rcond=None)[0]
    return tuple(None if np.linalg.norm(row)>1e-12 else tuple(value)
                 for row,value in zip(null,solution))


def accumulate(plan, block, tensors, output):
    """Contract Fourier coordinates; scatter retained coordinates exactly once.

    Output has flattened physical output dimensions followed by arbitrary opaque
    tensor dimensions. Fixed coordinates carry neither an axis nor a weight.
    """
    if plan.parameter_cases:
        if block.parameter_case is None:
            raise ValueError('retained source block lacks its frozen conditional-rule identity')
        indices,child=plan.parameter_cases[block.parameter_case]
        axes=plan.integral.output_axes
        shape=tuple(len(values) for _,values in axes)
        locations=tuple(indices[plan.parameter_axes.index(j)] if j in plan.parameter_axes else slice(None)
                        for j in range(len(axes)))
        tensor_shape=np.shape(output)[1:]
        child_shape=tuple(size for j,size in enumerate(shape) if j not in plan.parameter_axes)
        temporary=np.zeros((prod(child_shape),*tensor_shape),complex)
        from dataclasses import replace
        accumulate(child,replace(block,parameter_case=None),tensors,temporary)
        output.reshape((*shape,*tensor_shape))[locations]+=temporary.reshape((*child_shape,*tensor_shape))
        return
    kernel=plan.integral.scalar_kernel
    if kernel is not None:
        axes=tuple(values for _,values in plan.integral.output_axes)
        accumulate_scalar(output,tensors,block.weights,block.molecular_intervals,axes,kernel)
        return
    coordinates=plan.integral.problem.coordinates
    visible=[(j,c) for j,c in enumerate(coordinates) if c.role in {'retained','transformed'}]
    layout=tuple(label for label,_ in plan.integral.output_axes) if plan.integral.output_axes else tuple(c.label for _,c in visible)
    shape=tuple(len(values) for _,values in plan.integral.output_axes) if plan.integral.output_axes else tuple(len(c.values) for _,c in visible)
    weighted=np.asarray(tensors)*block.weights.reshape((-1,)+(1,)*(np.ndim(tensors)-1))
    for first in range(0,prod(shape),32):
        stop=min(first+32,prod(shape));indices=np.unravel_index(np.arange(first,stop),shape) if shape else ()
        phase=np.zeros((stop-first,len(block.weights)),complex)
        mask=np.ones(phase.shape,bool)
        frequencies=[]
        for j,c in visible:
            index=indices[layout.index(c.output_label or c.label)]
            selected=np.asarray(c.values)[index,None]
            if c.role=='transformed':
                k=sum(x.role=='transformed' for x in coordinates[:j])
                offset=plan.integral.fourier_offsets[k] if plan.integral.fourier_offsets else 0.
                argument=block.coordinates@np.asarray(plan.integral.problem.transform_slopes[k])+offset
                phase+=c.transform_sign*selected*argument
                frequencies.append(c.transform_sign*selected[:,0])
            else:mask &= selected==block.coordinates[None,:,j]
        if plan.integral.frequency_precision:
            omega=np.column_stack(frequencies)
            phase+=.5j*np.einsum('fi,ij,fj->f',omega,plan.integral.frequency_precision,omega)[:,None]
        output[first:stop]+=np.tensordot(np.exp(1j*phase)*mask,weighted,axes=(1,0))


def accumulate_scalar(output,tensors,weights,rows,axes,kernel):
    """One blocked contraction for prepared analytic scalar kernels and tensors."""
    shape=tuple(map(len,axes))
    weighted=np.asarray(tensors)*np.asarray(weights).reshape((-1,)+(1,)*(np.ndim(tensors)-1))
    for first in range(0,prod(shape),32):
        stop=min(first+32,prod(shape));indices=np.unravel_index(np.arange(first,stop),shape) if shape else ()
        frequencies=tuple(np.asarray(a)[i] for a,i in zip(axes,indices))
        for row in range(0,len(weighted),256):
            end=min(row+256,len(weighted))
            scalar=kernel.weights(rows[row:end],*frequencies)
            output[first:stop]+=np.tensordot(scalar,weighted[row:end],axes=(1,0))
