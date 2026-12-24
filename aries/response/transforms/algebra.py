"""Linear response-domain convention and channel transforms."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ...core import DataStage, ProvenanceNode, QuantitySpec
from ._utils import digest, replace_or_add


@dataclass(frozen=True)
class ApplyPhase:
    input_id: str
    output_spec: QuantitySpec
    phase: float

    @property
    def identity(self):
        return digest({"type": "ApplyPhase", "input": self.input_id,
                       "output": self.output_spec, "phase": self.phase})

    def apply(self, response, context=None):
        values = np.exp(1j * self.phase) * response.variables[self.input_id]
        graph = response.provenance.append(ProvenanceNode(
            "ApplyPhase", DataStage.RESPONSE, (self.input_id,),
            (self.output_spec.quantity_id,), {"phase": self.phase,
                                             "identity": self.identity}))
        return replace_or_add(response, self.output_spec, values, provenance=graph)


@dataclass(frozen=True)
class ChannelLinearCombination:
    input_ids: tuple[str, ...]
    coefficients: tuple[complex, ...]
    output_spec: QuantitySpec

    @property
    def identity(self):
        return digest({"type": "ChannelLinearCombination", "inputs": self.input_ids,
                       "coefficients": self.coefficients, "output": self.output_spec})

    def apply(self, response, context=None):
        if len(self.input_ids) != len(self.coefficients):
            raise ValueError("channel/coefficients count mismatch")
        arrays = [np.asarray(response.variables[item], complex)
                  for item in self.input_ids]
        if len({array.shape for array in arrays}) != 1:
            raise ValueError("combined response channels must have matching shapes")
        values = sum(coefficient * array for coefficient, array in
                     zip(self.coefficients, arrays))
        graph = response.provenance.append(ProvenanceNode(
            "ChannelLinearCombination", DataStage.RESPONSE, self.input_ids,
            (self.output_spec.quantity_id,),
            {"coefficients": self.coefficients, "identity": self.identity}))
        return replace_or_add(response, self.output_spec, values, provenance=graph)


@dataclass(frozen=True)
class AxisAlignment:
    """Exact coordinate relabel/alignment; interpolation is intentionally absent."""

    input_id: str
    output_spec: QuantitySpec

    @property
    def identity(self):
        return digest({"type": "AxisAlignment", "input": self.input_id,
                       "output": self.output_spec})

    def apply(self, response, context=None):
        source = response.quantities[self.input_id]
        if len(source.axes) != len(self.output_spec.axes):
            raise ValueError("aligned response rank changed")
        coordinates = {}
        for old, new in zip(source.axes, self.output_spec.axes):
            coordinates[new] = response.coordinates[old]
        graph = response.provenance.append(ProvenanceNode(
            "AxisAlignment", DataStage.RESPONSE, (self.input_id,),
            (self.output_spec.quantity_id,), {"identity": self.identity}))
        return replace_or_add(response, self.output_spec,
                              response.variables[self.input_id], coordinates, graph)
