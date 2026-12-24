"""Final immutable response-pipeline result contracts."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from ..core import ProvenanceGraph
from .datasets import ObservableDataset, PresentationDataset, ResponseDataset


@dataclass(frozen=True)
class DatasetView:
    """Display aliases sharing numerical arrays with the native typed result."""

    coordinates: Mapping[str, object]
    variables: Mapping[str, object]
    metadata: Mapping[str, object] | None = None

    def __post_init__(self):
        object.__setattr__(self, "coordinates", MappingProxyType(dict(self.coordinates)))
        object.__setattr__(self, "variables", MappingProxyType(dict(self.variables)))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata or {})))


@dataclass(frozen=True)
class ChannelResult:
    response: ResponseDataset | None
    observable: ObservableDataset | None
    presentation: PresentationDataset | None = None


@dataclass(frozen=True)
class ExecutionResult:
    channels: Mapping[str, ChannelResult]
    diagnostics: Mapping[str, object]
    provenance: ProvenanceGraph
    compilation: Mapping[str, object]
    performance: Mapping[str, object]

    def __post_init__(self):
        for name in ("channels", "diagnostics", "compilation", "performance"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
