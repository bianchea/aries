"""Small typed response fixtures for testing the production optical operators."""
from dataclasses import replace
import numpy as np
from aries.core import (DataStage, Domain, LabeledTensorSet, ProvenanceGraph,
                        QuantityKind, QuantitySpec, ScalarType)
from aries.results import ResponseDataset
from aries.measurement.optical import RealPartMeasurement
from aries.response.transforms import ApplyPhase, ChannelLinearCombination, MultiAxisFourierTransform


def response_data(values, coordinates=None, *, kind=QuantityKind.RESPONSE_FUNCTION,
                  tensor_indices=(), metadata=None):
    coordinates = coordinates or {}
    axes = tuple(coordinates)
    domain = Domain.MIXED if len(axes) > 1 else Domain.TIME if axes else Domain.DISCRETE
    specs = {key: QuantitySpec(key, kind, DataStage.RESPONSE, domain, axes,
                              tensor_indices, "au", ScalarType.COMPLEX, key)
             for key in values}
    return ResponseDataset(LabeledTensorSet(coordinates, values, specs, metadata or {}),
                           ProvenanceGraph())


def transform_axes(response, source, output, signs, frequencies, axes=("coherence", "detection")):
    spec = response.quantities[source]
    names = dict(zip(axes, frequencies, strict=True))
    target = replace(spec, quantity_id=output, axes=tuple(names.get(k, k) for k in spec.axes))
    return MultiAxisFourierTransform(source, target, axes, signs, frequencies).apply(response)


def absorptive(S_R, S_NR, phi_R=0., phi_NR=0.):
    response = response_data({"R": S_R, "NR": S_NR})
    source = response.quantities["R"]
    for key, phase in (("R", phi_R), ("NR", phi_NR)):
        response = ApplyPhase(key, replace(source, quantity_id=key+"_p"), phase).apply(response)
    response = ChannelLinearCombination(("R_p", "NR_p"), (1., 1.),
                                        replace(source, quantity_id="sum")).apply(response)
    target = replace(source, quantity_id="absorptive", stage=DataStage.MEASUREMENT,
                     kind=QuantityKind.SCALAR_OBSERVABLE, scalar_type=ScalarType.REAL)
    return RealPartMeasurement("sum", target).apply(response).variables["absorptive"]
