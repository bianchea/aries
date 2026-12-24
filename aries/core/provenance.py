"""Stage-aware immutable provenance graph."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from types import MappingProxyType
from typing import Mapping

from .quantities import DataStage


def _digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class ProvenanceNode:
    operation: str
    stage: DataStage
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    parameters: Mapping[str, object] = field(default_factory=dict)
    fused_at: str | None = None
    node_id: str = ""

    def __post_init__(self):
        object.__setattr__(self, "stage", DataStage(self.stage))
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))
        if not self.node_id:
            object.__setattr__(self, "node_id", _digest({
                "operation": self.operation, "stage": self.stage.value,
                "inputs": self.inputs, "outputs": self.outputs,
                "parameters": dict(self.parameters), "fused_at": self.fused_at}))


@dataclass(frozen=True)
class ProvenanceGraph:
    nodes: tuple[ProvenanceNode, ...] = ()

    def append(self, node: ProvenanceNode):
        known = {item.node_id for item in self.nodes}
        if node.node_id in known:
            return self
        return ProvenanceGraph(self.nodes + (node,))

    @property
    def identity(self):
        return _digest([node.node_id for node in self.nodes])

    def to_dict(self):
        return {"identity": self.identity, "nodes": [{
            **asdict(node), "stage": node.stage.value,
            "parameters": dict(node.parameters)} for node in self.nodes]}
