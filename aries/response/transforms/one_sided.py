"""One-sided response transform, including declaration-owned prefactor."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from ...temporal.transforms import fourier_axis

from ...core import DataStage, ProvenanceNode, QuantitySpec
from ._utils import digest, replace_or_add


@dataclass(frozen=True)
class OneSidedFourierTransform:
    input_id: str
    output_spec: QuantitySpec
    time_axis: str
    frequency_axis: str
    frequencies: tuple[float, ...]
    sign: int = 1
    damping: float = 0.0
    prefactor: complex = 1j

    @property
    def identity(self):
        return digest({"type": "OneSidedFourier", "input": self.input_id,
                       "output": self.output_spec, "frequencies": self.frequencies,
                       "sign": self.sign, "damping": self.damping,
                       "prefactor": self.prefactor})

    def apply(self, response, context=None):
        source = response.quantities[self.input_id]
        axis_index = source.axes.index(self.time_axis)
        times = np.asarray(response.coordinates[self.time_axis], float)
        frequencies = np.asarray(self.frequencies, float)
        transformed = fourier_axis(response.variables[self.input_id], times, frequencies,
            axis=axis_index, sign=self.sign, damping=self.damping, prefactor=self.prefactor)
        graph = response.provenance.append(ProvenanceNode(
            "OneSidedFourier", DataStage.RESPONSE, (self.input_id,),
            (self.output_spec.quantity_id,),
            {"prefactor": self.prefactor, "sign": self.sign,
             "damping": self.damping,
             "identity": self.identity}))
        return replace_or_add(response, self.output_spec, transformed,
                              {self.frequency_axis: frequencies}, graph)
