"""Generic optical-field and detector measurement operators."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ..core import DataStage, ProvenanceNode, QuantitySpec
from .contracts import measurement_operation
from ._utils import digest, observable


@dataclass(frozen=True)
@measurement_operation
class RealPartMeasurement:
    """Real part of a declared quantity, independent of experiment semantics."""
    input_id: str
    output_spec: QuantitySpec

    @property
    def identity(self):
        return digest({"type": "RealPart", "input": self.input_id,
                       "output": self.output_spec})

    def apply(self, response, context=None):
        values = np.real(response.variables[self.input_id])
        graph = response.provenance.append(ProvenanceNode(
            "RealPart", DataStage.MEASUREMENT, (self.input_id,),
            (self.output_spec.quantity_id,), {"identity": self.identity}))
        return observable(response, (self.output_spec,),
                          {self.output_spec.quantity_id: values}, graph)
