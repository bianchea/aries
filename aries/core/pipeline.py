"""Minimal mechanics shared by response-pipeline operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol


@dataclass(frozen=True)
class OperationContext:
    parameters: Mapping[str, object] = field(default_factory=dict)


class PipelineOperation(Protocol):
    """The single shallow contract for dataset-to-dataset operations."""

    @property
    def identity(self) -> str: ...

    def apply(self, data, context: OperationContext | None = None): ...
