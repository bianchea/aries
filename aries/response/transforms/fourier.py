"""Generic labeled-axis Fourier transforms of response quantities."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ...core import DataStage, ProvenanceNode, QuantitySpec
from ...fourier import (FourierAxisSpec, Normalization, WindowKind, WindowSpec,
                        _fourier_1d)
from ._utils import digest, replace_or_add
from ...temporal.transforms import quadrature_fourier_axis, analytic_field_fourier


@dataclass(frozen=True)
class FourierTransform:
    input_id: str
    output_spec: QuantitySpec
    axis_names: tuple[str, ...]
    signs: tuple[int, ...]
    frequency_names: tuple[str, ...]
    normalization: str = "dt"
    shift: bool = True
    zero_padding: int | None = None
    window: str | None = None

    def __post_init__(self):
        if self.output_spec.stage is not DataStage.RESPONSE:
            raise ValueError("a response transform must produce a response quantity")
        if not (len(self.axis_names) == len(self.signs) == len(self.frequency_names)):
            raise ValueError("Fourier axis, sign, and frequency-name counts differ")
        if any(sign not in (-1, 1) for sign in self.signs):
            raise ValueError("Fourier signs must be +/-1")

    @property
    def identity(self):
        return digest({"type": "FourierTransform", "input": self.input_id,
                       "output": self.output_spec, "axes": self.axis_names,
                       "signs": self.signs, "frequencies": self.frequency_names,
                       "normalization": self.normalization, "shift": self.shift,
                       "zero_padding": self.zero_padding, "window": self.window})

    def apply(self, response, context=None):
        source_spec = response.quantities[self.input_id]
        values = np.asarray(response.variables[self.input_id], complex)
        dimensions = list(source_spec.axes)
        transformed = values
        coordinates = {}
        for axis_name, sign, frequency_name in zip(
                self.axis_names, self.signs, self.frequency_names):
            if axis_name not in dimensions:
                raise ValueError(f"response quantity lacks axis {axis_name!r}")
            axis_index = dimensions.index(axis_name)
            axis = np.asarray(response.coordinates[axis_name], float)
            transformed, frequency = _fourier_1d(
                transformed, axis,
                FourierAxisSpec(axis_index, sign, zero_padding=self.zero_padding,
                                normalization=Normalization(self.normalization),
                                window=(WindowSpec(kind=WindowKind(self.window.lower()))
                                        if self.window else None)),
                axis_index)
            if self.shift:
                transformed = np.fft.fftshift(transformed, axes=axis_index)
                frequency = np.fft.fftshift(frequency)
            coordinates[frequency_name] = frequency
            dimensions[axis_index] = frequency_name
        if tuple(dimensions) != tuple(self.output_spec.axes):
            raise ValueError("output QuantitySpec axes do not match Fourier result")
        graph = response.provenance.append(ProvenanceNode(
            "MultiAxisFourier" if len(self.axis_names) > 1 else "Fourier",
            DataStage.RESPONSE, (self.input_id,),
            (self.output_spec.quantity_id,),
            {"signs": self.signs, "axes": self.axis_names,
             "normalization": self.normalization, "shift": self.shift,
             "window": self.window, "identity": self.identity}))
        return replace_or_add(response, self.output_spec, transformed,
                              coordinates, graph)


MultiAxisFourierTransform = FourierTransform


@dataclass(frozen=True)
class QuadratureFourierTransform:
    """Fourier-contract frozen nonuniform temporal nodes with product weights.

    Physical frequency values are explicit output coordinates. The weights
    cover the complete source tensor once, so sequential matrix contractions
    do not require a frequency-by-time-by-time intermediate.
    """
    input_id: str
    output_spec: QuantitySpec
    axis_names: tuple[str, ...]
    signs: tuple[int, ...]
    frequency_names: tuple[str, ...]
    frequency_values: tuple[tuple[float, ...], ...]
    quadrature_weights: tuple[float, ...]
    field_contraction: object | None = None
    molecular_rows: object | None = None
    integral_plan: object | None = None

    def __post_init__(self):
        if not (len(self.axis_names) == len(self.signs) ==
                len(self.frequency_names) == len(self.frequency_values)):
            raise ValueError('quadrature Fourier axes and frequency specifications differ')
        if any(sign not in (-1, 1) for sign in self.signs):
            raise ValueError('Fourier signs must be +/-1')

    @property
    def identity(self):
        return digest({'type': 'QuadratureFourierTransform',
            'input': self.input_id, 'output': self.output_spec,
            'axes': self.axis_names, 'signs': self.signs,
            'frequency_names': self.frequency_names,
            'frequency_values': self.frequency_values,
            'quadrature_weights': self.quadrature_weights,
            **({'field_contraction':self.field_contraction.as_dict()}
               if self.field_contraction is not None else {})})

    def apply(self, response, context=None):
        source = response.quantities[self.input_id]
        dimensions = list(source.axes)
        values = np.asarray(response.variables[self.input_id], complex)
        weights = np.asarray(self.quadrature_weights, float)
        if len(set(self.axis_names)) != len(self.axis_names):
            raise ValueError('quadrature source axes must be distinct')
        if any(name not in dimensions for name in self.axis_names):
            raise ValueError('response quantity lacks a declared quadrature source axis')
        temporal_shape = tuple(values.shape[dimensions.index(name)] for name in self.axis_names)
        if weights.size == int(np.prod(temporal_shape)):
            # Names, not coincident array lengths, identify integration axes.
            weights = weights.reshape((*temporal_shape, *((1,)*(values.ndim-len(temporal_shape)))))
            weights = np.moveaxis(weights, tuple(range(len(self.axis_names))),
                                  tuple(dimensions.index(name) for name in self.axis_names))
        elif weights.size == values.size:
            # Preserve the established explicitly broadcast full-grid contract.
            weights = weights.reshape(values.shape)
        else:
            raise ValueError('quadrature weights must cover the named temporal grid or the full response grid')
        if self.field_contraction is not None:
            free=tuple(name for name in dimensions if name in self.output_spec.axes and name not in self.frequency_names)
            transformed = analytic_field_fourier(values, weights, self.molecular_rows,
                self.frequency_values, self.field_contraction,plan=self.integral_plan,
                source_axes=tuple(j for j,name in enumerate(dimensions) if name not in free) if free else None)
            produced=(*self.frequency_names,*free)
            if len(set(produced))!=len(produced) or set(self.output_spec.axes)!=set(produced):
                raise ValueError('analytic field output dimensions must retain every frequency and free tensor axis')
            transformed=np.transpose(transformed,tuple(produced.index(name) for name in self.output_spec.axes))
            graph = response.provenance.append(ProvenanceNode('AnalyticFieldFourier',DataStage.RESPONSE,
                (self.input_id,),(self.output_spec.quantity_id,),
                {'field_contraction':self.field_contraction.as_dict(),
                 'molecular_rows':len(self.molecular_rows),'frequency_pairs':int(np.prod([len(v) for v in self.frequency_values])),
                 'identity':self.identity}))
            return replace_or_add(response,self.output_spec,transformed,
                dict(zip(self.frequency_names,map(np.asarray,self.frequency_values))),graph)
        transformed = values * weights
        coordinates = {}
        for axis_name, sign, frequency_name, frequency_values in zip(
                self.axis_names, self.signs, self.frequency_names,
                self.frequency_values):
            if axis_name not in dimensions:
                raise ValueError(f'response quantity lacks axis {axis_name!r}')
            axis_index = dimensions.index(axis_name)
            times = np.asarray(response.coordinates[axis_name], float)
            frequencies = np.asarray(frequency_values, float)
            transformed = quadrature_fourier_axis(transformed, times, frequencies,
                                                  axis=axis_index, sign=sign)
            coordinates[frequency_name] = frequencies
            dimensions[axis_index] = frequency_name
        if tuple(dimensions) != tuple(self.output_spec.axes):
            raise ValueError('output QuantitySpec axes do not match quadrature Fourier result')
        graph = response.provenance.append(ProvenanceNode(
            'QuadratureMultiAxisFourier', DataStage.RESPONSE, (self.input_id,),
            (self.output_spec.quantity_id,), {'signs': self.signs,
                'axes': self.axis_names, 'weighted_source_shape': weights.shape,
                'identity': self.identity}))
        return replace_or_add(response, self.output_spec, transformed,
                              coordinates, graph)
