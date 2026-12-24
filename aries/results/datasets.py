"""One no-copy dataset implementation with explicit semantic stage tags."""

from __future__ import annotations

import numpy as np
from ..core import Domain, ScalarType
from dataclasses import dataclass
from typing import ClassVar, Generic, TypeVar

from ..core import (DataStage, LabeledTensorSet, ProvenanceGraph,
                    ProvenanceNode, QuantitySpec)


StageT = TypeVar("StageT")


@dataclass(frozen=True)
class Dataset(Generic[StageT]):
    """Shared immutable storage for a dataset at one semantic stage."""

    tensors: LabeledTensorSet
    provenance: ProvenanceGraph
    expected_stage: ClassVar[DataStage | None] = None

    def __post_init__(self):
        stage = self.expected_stage
        if stage is None:
            raise TypeError("Dataset must be instantiated through a stage type")
        invalid = [spec.quantity_id for spec in self.tensors.quantities.values()
                   if spec.stage is not stage]
        if invalid:
            raise ValueError(
                f"{stage.value} dataset contains quantities from another stage: {invalid}")

    @property
    def stage(self):
        return self.expected_stage

    @property
    def coordinates(self):
        return self.tensors.coordinates

    @property
    def variables(self):
        return self.tensors.variables

    @property
    def quantities(self):
        return self.tensors.quantities


class ResponseDataset(Dataset[DataStage]):
    expected_stage = DataStage.RESPONSE


class ObservableDataset(Dataset[DataStage]):
    expected_stage = DataStage.MEASUREMENT


class PresentationDataset(Dataset[DataStage]):
    expected_stage = DataStage.PRESENTATION


def measured_response(response, spec: QuantitySpec, values, operation: str,
                      details: dict | None = None) -> ObservableDataset:
    """Build a typed observable container after its physics is evaluated."""
    graph = response.provenance.append(ProvenanceNode(
        operation, DataStage.MEASUREMENT, (), (spec.quantity_id,), details or {}))
    coordinates = {axis: response.coordinates[axis] for axis in spec.axes
                   if axis in response.coordinates}
    return ObservableDataset(LabeledTensorSet(
        coordinates, {spec.quantity_id: values},
        {spec.quantity_id: spec}, response.tensors.metadata), graph)


def quantity_spec(identifier, kind, stage, *, axes=(), tensor_indices=(),
              units="au", semantic_role=None, values=None):
    values = np.asarray(0 if values is None else values)
    if axes and all(str(axis).lower().startswith(("omega", "frequency"))
                    for axis in axes):
        domain = Domain.FREQUENCY
    elif axes:
        domain = Domain.MIXED if len(axes) > 1 else Domain.TIME
    else:
        domain = Domain.DISCRETE
    return QuantitySpec(
        identifier, kind, stage, domain, tuple(axes), tuple(tensor_indices),
        units, ScalarType.COMPLEX if np.iscomplexobj(values) else ScalarType.REAL,
        identifier, semantic_role)
