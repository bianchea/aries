"""Contracts at the molecular-kernel boundary.

This module intentionally depends only on ``aries.core`` and standard/numpy
types.  It knows nothing about fields, quadrature, detectors, transforms,
presentation, or serialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping
import numpy as np

from ..core import DataStage, LabeledTensorSet, ProvenanceGraph


@dataclass(frozen=True)
class MolecularHistoryPlan:
    history_id: str
    state_sequence: tuple[tuple[str, str], ...]
    operator_insertions: tuple[str, ...] = ()


@dataclass(frozen=True)
class CoordinateBatch:
    values: np.ndarray
    axis_names: tuple[str, ...]

    def __post_init__(self):
        array = np.asarray(self.values, float)
        if array.ndim != 2 or array.shape[1] != len(self.axis_names):
            raise ValueError("CoordinateBatch must have shape (batch, axes)")
        object.__setattr__(self, "values", array)
        object.__setattr__(self, "axis_names", tuple(self.axis_names))


@dataclass(frozen=True)
class ContractionPlan:
    requested_components: tuple[str, ...]
    requested_covariance_blocks: tuple[str, ...] = ()


@dataclass(frozen=True)
class MolecularKernelRequest:
    history: MolecularHistoryPlan
    coordinates: CoordinateBatch
    contractions: ContractionPlan


@dataclass(frozen=True)
class GaussianDiagnostics:
    closures: int = 0
    g4: int = 0
    g0_structural: int = 0
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "details", MappingProxyType(dict(self.details)))


@dataclass(frozen=True)
class KernelBatch:
    tensors: LabeledTensorSet
    history_ids: tuple[str, ...]
    component_layout: tuple[str, ...]
    tensor_layout: tuple[str, ...]
    diagnostics: GaussianDiagnostics
    provenance: ProvenanceGraph

    def __post_init__(self):
        if any(spec.stage is not DataStage.KERNEL
               for spec in self.tensors.quantities.values()):
            raise ValueError("KernelBatch may contain only molecular-kernel quantities")
        object.__setattr__(self, "history_ids", tuple(self.history_ids))
        object.__setattr__(self, "component_layout", tuple(self.component_layout))
        object.__setattr__(self, "tensor_layout", tuple(self.tensor_layout))
