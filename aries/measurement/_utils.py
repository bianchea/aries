from __future__ import annotations

import hashlib
import json

from ..core import LabeledTensorSet
from ..results import ObservableDataset


def digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def observable(response, specs, variables, graph, coordinates=None):
    return ObservableDataset(LabeledTensorSet(
        coordinates or response.coordinates, variables,
        {spec.quantity_id: spec for spec in specs},
        response.tensors.metadata), graph)
