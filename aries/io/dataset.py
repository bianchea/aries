"""Dependency-light xarray-like observable dataset and NPZ serialization."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from types import MappingProxyType
import numpy as np


@dataclass(frozen=True)
class ObservableDataset:
    coordinates: dict
    variables: dict
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "coordinates", MappingProxyType(
            {str(k): np.asarray(v) for k, v in self.coordinates.items()}))
        object.__setattr__(self, "variables", MappingProxyType(
            {str(k): np.asarray(v) for k, v in self.variables.items()}))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def save_npz(self, path):
        arrays = {"coordinate/%s" % k: v for k, v in self.coordinates.items()}
        arrays.update({"variable/%s" % k: v for k, v in self.variables.items()})
        arrays["metadata/json"] = np.asarray(json.dumps(dict(self.metadata), sort_keys=True))
        np.savez(Path(path), **arrays)

    @classmethod
    def load_npz(cls, path):
        with np.load(path, allow_pickle=False) as data:
            coordinates = {k.split("/", 1)[1]: data[k] for k in data.files if k.startswith("coordinate/")}
            variables = {k.split("/", 1)[1]: data[k] for k in data.files if k.startswith("variable/")}
            metadata = json.loads(str(data["metadata/json"]))
        return cls(coordinates, variables, metadata)
