"""Immutable shared tensor storage used by semantic stage wrappers."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping
import numpy as np

from .quantities import QuantitySpec


def _readonly(value):
    array = np.asarray(value)
    view = array.view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True)
class LabeledTensorSet:
    coordinates: Mapping[str, np.ndarray]
    variables: Mapping[str, np.ndarray]
    quantities: Mapping[str, QuantitySpec]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        coordinates = {str(key): _readonly(value)
                       for key, value in self.coordinates.items()}
        variables = {str(key): _readonly(value)
                     for key, value in self.variables.items()}
        quantities = dict(self.quantities)
        if set(variables) != set(quantities):
            raise ValueError("every tensor variable requires exactly one QuantitySpec")
        for key, spec in quantities.items():
            if spec.quantity_id != key:
                raise ValueError(
                    f"quantity key {key!r} does not match id {spec.quantity_id!r}")
            missing = set(spec.axes) - set(coordinates)
            if missing:
                raise ValueError(
                    f"quantity {key!r} references missing axes {sorted(missing)}")
        object.__setattr__(self, "coordinates", MappingProxyType(coordinates))
        object.__setattr__(self, "variables", MappingProxyType(variables))
        object.__setattr__(self, "quantities", MappingProxyType(quantities))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def renamed(self, quantity_id: str, display_name: str):
        """Change a display label without changing scientific identity or arrays."""
        from dataclasses import replace
        specs = dict(self.quantities)
        specs[quantity_id] = replace(specs[quantity_id], display_name=display_name)
        return LabeledTensorSet(self.coordinates, self.variables, specs, self.metadata)
