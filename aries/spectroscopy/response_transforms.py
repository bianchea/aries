"""Declared coordinate transforms and post-molecular measurement operations."""
from dataclasses import replace
import numpy as np
from ..temporal.transforms import integrate_axis
from ..core import (DataStage, Domain, LabeledTensorSet, QuantityKind,
                    ScalarType, ProvenanceNode)
from ..results import ResponseDataset
from ..response.transforms import (ApplyPhase, ChannelLinearCombination,
                                   MultiAxisFourierTransform, OneSidedFourierTransform)


def transform_response(response, definition, intervals, policy, *,
                       quadrature_weights=None, output_kind=None,
                       output_units=None, field_contraction=None, molecular_rows=None, integral_plan=None):
    """Apply interval operations; coordinate names carry no scientific meaning."""
    input_id = f'response:{definition.name}'
    if definition.axis_operations:
        time_id = f'{definition.name}_time'
        source = response.quantities[input_id]
        response = ApplyPhase(input_id, replace(source, quantity_id=time_id),
                              float(np.angle(definition.response_phase))).apply(response)
        input_id = time_id
    if field_contraction is not None and getattr(field_contraction, 'output_axes', ()):
        # External optical transforms are not molecular-interval Fourier axes.
        # The source carries only the causal molecular integration coordinates.
        from ..temporal.transforms import analytic_field_fourier
        names, frequencies = zip(*field_contraction.output_axes)
        source = response.quantities[input_id]
        values = analytic_field_fourier(response.variables[input_id], quadrature_weights,
                                       molecular_rows, frequencies, field_contraction,plan=integral_plan)
        target = replace(source, quantity_id=f'{definition.name}_spectrum', axes=names,
                         kind=QuantityKind.POLARIZATION, domain=Domain.FREQUENCY)
        graph = response.provenance.append(ProvenanceNode('AffineOpticalIntegration',
            DataStage.RESPONSE, (input_id,), (target.quantity_id,),
            {'optical_plan':field_contraction.as_dict(),
             'optical_convergence':dict(field_contraction._diagnostics)}))
        return ResponseDataset(LabeledTensorSet(
            {**response.coordinates, **dict(zip(names,map(np.asarray,frequencies)))},
            {**response.variables,target.quantity_id:values},
            {**response.quantities,target.quantity_id:target},
            {**response.tensors.metadata,'measurement_input':target.quantity_id}),graph)
    transformed = tuple(item for item in intervals if item.operation == 'fourier')
    if transformed:
        source = response.quantities[input_id]
        axes = tuple(item.coordinate for item in transformed)
        names = tuple(item.frequency_coordinate or f'omega_{item.coordinate}'
                      for item in transformed)
        output_axes = tuple(names[axes.index(axis)] if axis in axes else axis
                            for axis in source.axes)
        target = replace(source, quantity_id=f'{definition.name}_spectrum', axes=output_axes,
            domain=(Domain.FREQUENCY if all(axis in axes for axis in source.axes)
                    else Domain.MIXED))
        if field_contraction is not None:
            from ..response.transforms import QuadratureFourierTransform
            target = replace(target,axes=names,kind=QuantityKind.POLARIZATION,domain=Domain.FREQUENCY)
            response = QuadratureFourierTransform(input_id,target,axes,
                tuple(item.sign for item in transformed),names,
                tuple(item.frequency_values for item in transformed),
                tuple(float(x) for x in np.asarray(quadrature_weights).ravel()),
                field_contraction,molecular_rows,integral_plan).apply(response)
            return ResponseDataset(LabeledTensorSet(response.coordinates,response.variables,response.quantities,
                {**response.tensors.metadata,'measurement_input':target.quantity_id}),response.provenance)
        if (getattr(policy, 'order_mode', None) == 'auto' and
                all(item.frequency_values for item in transformed)):
            if quadrature_weights is None:
                raise ValueError('automatic Fourier quadrature requires frozen temporal weights')
            from ..response.transforms import QuadratureFourierTransform
            response = QuadratureFourierTransform(
                input_id, target, axes, tuple(item.sign for item in transformed),
                names, tuple(item.frequency_values for item in transformed),
                tuple(float(x) for x in np.asarray(quadrature_weights).ravel())).apply(response)
        else:
            response = MultiAxisFourierTransform(
                input_id, target, axes, tuple(item.sign for item in transformed), names,
                zero_padding=getattr(policy, 'zero_padding', None)).apply(response)
        input_id = target.quantity_id
    frequencies = getattr(policy, 'frequencies', ())
    if frequencies:
        sampled = tuple(item for item in intervals if item.operation != 'fixed')
        if len(sampled) != 1:
            raise ValueError('direct frequency values need one sampled coordinate; use explicit axis operations for multiple axes')
        source = response.quantities[input_id]
        axis = sampled[0].coordinate
        name = sampled[0].frequency_coordinate or f'omega_{axis}'
        target = replace(source, quantity_id=f'{definition.name}_spectrum',
                         axes=tuple(name if x == axis else x for x in source.axes),
                         **({'domain': Domain.FREQUENCY}
                            if output_kind is not None else {}),
                         **({'kind': output_kind} if output_kind is not None else {}),
                         **({'units': output_units} if output_units is not None else {}))
        response = OneSidedFourierTransform(input_id, target, axis, name,
                                           tuple(frequencies), prefactor=1).apply(response)
        input_id = target.quantity_id
    elif output_kind is not None:
        raise ValueError('typed polarizability output requires explicit one-sided physical frequencies')
    for item in intervals:
        if item.operation == 'integrate':
            source = response.quantities[input_id]
            values = integrate_axis(response.variables[input_id], response.coordinates[item.coordinate],
                               axis=source.axes.index(item.coordinate))
            target = replace(source, quantity_id=f'{input_id}:integrated:{item.coordinate}',
                             axes=tuple(x for x in source.axes if x != item.coordinate))
            graph = response.provenance.append(ProvenanceNode(
                "IntegrateCoordinate", DataStage.RESPONSE, (input_id,),
                (target.quantity_id,), {"coordinate": item.coordinate,
                                        "quadrature": "trapezoid"}))
            response = ResponseDataset(LabeledTensorSet(
                response.coordinates, {**response.variables, target.quantity_id: values},
                {**response.quantities, target.quantity_id: target},
                response.tensors.metadata), graph)
            input_id = target.quantity_id
    return ResponseDataset(LabeledTensorSet(
        response.coordinates, response.variables, response.quantities,
        {**response.tensors.metadata, "measurement_input": input_id}), response.provenance)


def measure_real_parts(response, declarations):
    from ..measurement.optical import RealPartMeasurement
    result = None
    for input_id, output_id in declarations:
        source = response.quantities[input_id]
        target = replace(source, quantity_id=output_id, stage=DataStage.MEASUREMENT,
                         kind=QuantityKind.SCALAR_OBSERVABLE, scalar_type=ScalarType.REAL)
        result = RealPartMeasurement(input_id, target).apply(response)
    return result


def postprocess_channels(definition, channel_results, coordinates, variables, dimensions, policy):
    """Apply explicitly declared phases, transforms, combinations, real parts."""
    quantities = {name: spec for result in channel_results.values()
                  if result.response for name, spec in result.response.quantities.items()}
    graph = next(result.response.provenance for result in channel_results.values()
                 if result.response)
    # Public aliases share the actual declared response contract.
    for name, result in channel_results.items():
        if result.response:
            quantities[f'{name}_polarization'] = replace(
                result.response.quantities[f'response:{name}'], quantity_id=f'{name}_polarization')
    response = ResponseDataset(LabeledTensorSet(
        coordinates, {key: value for key, value in variables.items() if key in quantities},
        quantities), graph)
    real_parts = []
    for declaration in definition.postprocessing:
        params = dict(declaration.parameters)
        operation = declaration.operation
        output_id = str(params['output_name'])
        if operation == 'linear_combination':
            input_ids = tuple(params['input_names'])
            target = replace(response.quantities[input_ids[0]], quantity_id=output_id,
                             kind=QuantityKind.RESPONSE_FUNCTION)
            response = ChannelLinearCombination(input_ids,
                tuple(complex(x) for x in params['coefficients']), target).apply(response)
        elif operation == 'real_part':
            real_parts.append((str(params['input_name']), output_id))
        else:
            input_id = str(params['input_name'])
            target = replace(response.quantities[input_id], quantity_id=output_id)
            if operation == 'apply_phase':
                response = ApplyPhase(input_id, target, float(params['phase'])).apply(response)
            elif operation == 'fourier':
                axes, names = tuple(params['axis_names']), tuple(params['frequency_names'])
                target = replace(target, axes=tuple(names[axes.index(x)] if x in axes else x
                                                   for x in target.axes))
                response = MultiAxisFourierTransform(
                    input_id, target, axes, tuple(params['signs']), names,
                    normalization=params.get('normalization', 'dt'),
                    shift=params.get('shift', True),
                    zero_padding=(getattr(policy, 'zero_padding', None)
                                  if getattr(policy, 'zero_padding', None) is not None
                                  else params.get('zero_padding'))).apply(response)
            else:
                raise ValueError(f'unsupported declared transform {operation!r}')
    coordinates.update(response.coordinates)
    variables.update(response.variables)
    dimensions.update({key: spec.axes for key, spec in response.quantities.items()})
    for declaration in real_parts:
        measured = measure_real_parts(response, (declaration,))
        coordinates.update(measured.coordinates)
        variables.update(measured.variables)
        dimensions.update({key: spec.axes for key, spec in measured.quantities.items()})
        from ..results import ChannelResult
        for channel_name, result in channel_results.items():
            current = result.observable
            combined = type(current)(LabeledTensorSet(
                {**current.coordinates, **measured.coordinates},
                {**current.variables, **measured.variables},
                {**current.quantities, **measured.quantities}), measured.provenance)
            channel_results[channel_name] = ChannelResult(result.response, combined)
    return coordinates, variables, dimensions
