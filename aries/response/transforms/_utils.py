from __future__ import annotations

import hashlib
import json

from ...core import LabeledTensorSet
from ...results import ResponseDataset


def digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def replace_or_add(response, output_spec, values, coordinates=None, provenance=None):
    variables = dict(response.variables)
    variables[output_spec.quantity_id] = values
    quantities = dict(response.quantities)
    quantities[output_spec.quantity_id] = output_spec
    coords = dict(response.coordinates)
    coords.update(coordinates or {})
    return ResponseDataset(
        LabeledTensorSet(coords, variables, quantities,
                         response.tensors.metadata),
        provenance or response.provenance)
