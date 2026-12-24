"""Rotational invariants of a Cartesian rank-two tensor."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ..core import DataStage, ProvenanceNode, QuantityKind, QuantitySpec
from ._utils import digest, observable
from .contracts import measurement_operation


@dataclass(frozen=True)
@measurement_operation
class CartesianTensorInvariantsMeasurement:
    input_id: str
    output_specs: tuple[QuantitySpec, QuantitySpec, QuantitySpec]

    def __post_init__(self):
        roles = {spec.semantic_role for spec in self.output_specs}
        if roles != {"isotropic", "symmetric_anisotropy", "antisymmetric_anisotropy"}:
            raise ValueError("Cartesian invariant specs require three semantic roles")

    @property
    def identity(self):
        return digest({"type": "CartesianTensorInvariants", "input": self.input_id,
                       "outputs": self.output_specs})

    def apply(self, response, context=None):
        source = response.quantities[self.input_id]
        if source.kind not in {QuantityKind.TENSOR, QuantityKind.POLARIZABILITY}:
            raise ValueError("Cartesian invariants require a tensor or polarizability")
        from ..tensors.optical import rank2_quadratic_invariants
        by_role = rank2_quadratic_invariants(response.variables[self.input_id])
        values = {spec.quantity_id: by_role[spec.semantic_role]
                  for spec in self.output_specs}
        specs = self.output_specs
        graph = response.provenance.append(ProvenanceNode(
            "CartesianTensorInvariants", DataStage.MEASUREMENT, (self.input_id,),
            tuple(values), {"identity": self.identity}))
        return observable(response, specs, values, graph)
