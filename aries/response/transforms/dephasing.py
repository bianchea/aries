"""Physical molecular dephasing: response physics, not display broadening."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ...core import DataStage, ProvenanceNode, QuantitySpec
from ._utils import digest, replace_or_add


@dataclass(frozen=True)
class PhysicalDephasing:
    input_id: str
    output_spec: QuantitySpec
    time_axis: str
    gamma: float

    @property
    def identity(self):
        return digest({"type": "PhysicalDephasing", "input": self.input_id,
                       "output": self.output_spec, "axis": self.time_axis,
                       "gamma": self.gamma})

    def apply(self, response, context=None):
        spec = response.quantities[self.input_id]
        index = spec.axes.index(self.time_axis)
        time = np.asarray(response.coordinates[self.time_axis], float)
        shape = [1] * np.asarray(response.variables[self.input_id]).ndim
        shape[index] = len(time)
        values = response.variables[self.input_id] * np.exp(
            -self.gamma * time).reshape(shape)
        graph = response.provenance.append(ProvenanceNode(
            "PhysicalDephasing", DataStage.RESPONSE, (self.input_id,),
            (self.output_spec.quantity_id,), {"gamma": self.gamma,
                                             "identity": self.identity}))
        return replace_or_add(response, self.output_spec, values, provenance=graph)
