"""Stable, spectroscopy-neutral response contracts.

This module deliberately depends only on the standard library and NumPy.  It
is the boundary between spectroscopy compilation and numerical integration;
concrete spectroscopy and integration implementations must depend on it, not
the reverse.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from hashlib import sha256
import json
from types import MappingProxyType
from typing import Any, Mapping, Protocol, runtime_checkable
from pathlib import Path

import numpy as np


class ResponseContractError(Exception):
    """Base class for architecture-contract violations."""


class CoordinateDimensionError(ResponseContractError):
    pass


class OracleOutputShapeError(ResponseContractError):
    pass


def _canonical(value: Any) -> Any:
    """Return a deterministic JSON value, including exact array content."""
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {
            "__ndarray__": True,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "data_sha256": sha256(array.view(np.uint8)).hexdigest(),
        }
    if is_dataclass(value):
        return {"__dataclass__": type(value).__qualname__,
                "fields": {item.name:_canonical(getattr(value,item.name))
                           for item in fields(value)}}
    if isinstance(value, Enum):
        return {"__enum__": type(value).__qualname__, "value": _canonical(value.value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, complex):
        return {"__complex__": [float(value.real), float(value.imag)]}
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in sorted(value.items(), key=lambda x: str(x[0]))}
    if isinstance(value, (tuple, list)):
        return [_canonical(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"__type__": type(value).__qualname__, "repr": repr(value)}


def stable_digest(value: Any) -> str:
    payload = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def immutable_metadata(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(value or {}))


@dataclass(frozen=True)
class ResponseIdentity:
    schema_version: int
    family: str
    model_digest: str
    compiler_digest: str
    coordinate_plan_digest: str
    output_map_digest: str = "unassigned"

    def __post_init__(self) -> None:
        if self.schema_version < 1:
            raise ResponseContractError("response identity schema_version must be positive")
        for name in ("family", "model_digest", "compiler_digest", "coordinate_plan_digest", "output_map_digest"):
            if not str(getattr(self, name)):
                raise ResponseContractError(f"response identity {name} cannot be empty")

    @property
    def digest(self) -> str:
        return stable_digest({
            "schema_version": self.schema_version,
            "family": self.family,
            "model_digest": self.model_digest,
            "compiler_digest": self.compiler_digest,
            "coordinate_plan_digest": self.coordinate_plan_digest,
            "output_map_digest": self.output_map_digest,
        })

    def as_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "digest": self.digest}


@dataclass(frozen=True)
class MappedHistoryBatch:
    coordinates: np.ndarray
    event_times: np.ndarray
    intervals: np.ndarray
    observations: np.ndarray | None = None
    valid: np.ndarray | None = None
    auxiliary: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        coordinates = np.asarray(self.coordinates, dtype=float)
        event_times = np.asarray(self.event_times, dtype=float)
        intervals = np.asarray(self.intervals, dtype=float)
        if coordinates.ndim != 2:
            raise CoordinateDimensionError("mapped coordinates must have shape (batch, dimension)")
        if event_times.ndim != 2 or intervals.ndim != 2:
            raise CoordinateDimensionError("event_times and intervals must be rank-2 arrays")
        if event_times.shape[0] != coordinates.shape[0] or intervals.shape[0] != coordinates.shape[0]:
            raise CoordinateDimensionError("all mapped-history arrays must share a batch dimension")
        observations = None if self.observations is None else np.asarray(self.observations, dtype=float)
        if observations is not None and observations.shape[0] != coordinates.shape[0]:
            raise CoordinateDimensionError("observations must share the mapped batch dimension")
        valid = np.ones(coordinates.shape[0], bool) if self.valid is None else np.asarray(self.valid, bool)
        if valid.shape != (coordinates.shape[0],):
            raise CoordinateDimensionError("valid must have shape (batch,)")
        for array in (coordinates, event_times, intervals):
            if not np.all(np.isfinite(array)):
                raise CoordinateDimensionError("mapped history contains nonfinite values")
            array.setflags(write=False)
        if observations is not None:
            if not np.all(np.isfinite(observations)):
                raise CoordinateDimensionError("observations contain nonfinite values")
            observations.setflags(write=False)
        valid.setflags(write=False)
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "event_times", event_times)
        object.__setattr__(self, "intervals", intervals)
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "valid", valid)
        object.__setattr__(self, "auxiliary", immutable_metadata(self.auxiliary))


@runtime_checkable
class CoordinatePlan(Protocol):
    @property
    def dimension(self) -> int: ...
    @property
    def axis_names(self) -> tuple[str, ...]: ...
    @property
    def identity(self) -> str: ...
    def map_batch(self, coordinates: np.ndarray) -> MappedHistoryBatch: ...


@dataclass(frozen=True)
class DirectCoordinatePlan:
    """Identity map for arbitrary-dimensional numerical coordinates."""
    axis_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.axis_names or len(set(self.axis_names)) != len(self.axis_names):
            raise CoordinateDimensionError("coordinate axis names must be nonempty and unique")

    @property
    def dimension(self) -> int:
        return len(self.axis_names)

    @property
    def identity(self) -> str:
        return stable_digest({"kind": "direct", "axis_names": self.axis_names})

    def map_batch(self, coordinates: np.ndarray) -> MappedHistoryBatch:
        values = _validate_coordinates(coordinates, self.dimension)
        return MappedHistoryBatch(values, values.copy(), values.copy())


@dataclass(frozen=True)
class DirectIntervalCoordinatePlan:
    """Interpret arbitrary coordinates as nonnegative propagation intervals."""
    axis_names: tuple[str, ...]

    @property
    def dimension(self) -> int:
        return len(self.axis_names)

    @property
    def identity(self) -> str:
        return stable_digest({"kind": "direct_intervals", "axis_names": self.axis_names})

    def map_batch(self, coordinates: np.ndarray) -> MappedHistoryBatch:
        intervals = _validate_coordinates(coordinates, self.dimension)
        valid = (intervals >= 0).all(axis=1)
        event_times = np.cumsum(intervals, axis=1)
        return MappedHistoryBatch(intervals, event_times, intervals.copy(), valid=valid)


@dataclass(frozen=True)
class ObservedIntervalCoordinatePlan:
    """Map an arbitrary interval chain to absolute events at fixed observation."""
    axis_names: tuple[str, ...]
    observation: float

    def __post_init__(self) -> None:
        if not self.axis_names or not np.isfinite(float(self.observation)):
            raise CoordinateDimensionError("observed interval plan requires axes and finite observation")

    @property
    def dimension(self) -> int:
        return len(self.axis_names)

    @property
    def identity(self) -> str:
        return stable_digest({"kind":"observed_intervals","axis_names":self.axis_names,
                              "observation":float(self.observation)})

    def map_batch(self, coordinates: np.ndarray) -> MappedHistoryBatch:
        intervals=_validate_coordinates(coordinates,self.dimension)
        event_times=float(self.observation)-np.cumsum(intervals[:,::-1],axis=1)[:,::-1]
        observations=np.full((len(intervals),1),float(self.observation))
        return MappedHistoryBatch(intervals,event_times,intervals.copy(),observations,
                                  (intervals>=0).all(axis=1))


def _validate_coordinates(coordinates: np.ndarray, dimension: int) -> np.ndarray:
    values = np.asarray(coordinates, dtype=float)
    if values.ndim != 2:
        raise CoordinateDimensionError("coordinates must have shape (batch, dimension)")
    if values.shape[1] != dimension:
        raise CoordinateDimensionError(f"coordinate dimension {values.shape[1]} does not match plan dimension {dimension}")
    if not np.all(np.isfinite(values)):
        raise CoordinateDimensionError("coordinates must be finite")
    return np.ascontiguousarray(values)


@dataclass(frozen=True)
class OutputComponent:
    name: str
    index: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or self.index < 0:
            raise ResponseContractError("output component requires a name and nonnegative index")
        object.__setattr__(self, "metadata", immutable_metadata(self.metadata))


@dataclass(frozen=True)
class OutputLayout:
    components: tuple[OutputComponent, ...]

    def __post_init__(self) -> None:
        if not self.components:
            raise ResponseContractError("output layout cannot be empty")
        if tuple(x.index for x in self.components) != tuple(range(len(self.components))):
            raise ResponseContractError("output component indices must be contiguous and ordered")
        if len({x.name for x in self.components}) != len(self.components):
            raise ResponseContractError("output component names must be unique")

    @property
    def identity(self) -> str:
        return stable_digest([{"name": x.name, "index": x.index, "metadata": x.metadata}
                              for x in self.components])

    @property
    def size(self) -> int:
        return len(self.components)


@runtime_checkable
class VectorHistoryOracle(Protocol):
    @property
    def coordinate_dimension(self) -> int: ...
    @property
    def output_size(self) -> int: ...
    @property
    def identity(self) -> ResponseIdentity: ...
    @property
    def output_layout(self) -> OutputLayout: ...
    def evaluate_batch(self, coordinates: np.ndarray) -> np.ndarray: ...


def validate_oracle_batch(oracle: VectorHistoryOracle, coordinates: np.ndarray) -> np.ndarray:
    coordinates = _validate_coordinates(coordinates, oracle.coordinate_dimension)
    result = np.asarray(oracle.evaluate_batch(coordinates))
    if result.ndim != 2 or result.shape != (len(coordinates), oracle.output_size):
        raise OracleOutputShapeError(
            f"oracle returned {result.shape}; expected ({len(coordinates)}, {oracle.output_size})")
    if result.dtype.kind not in "fc" or not np.all(np.isfinite(result)):
        raise OracleOutputShapeError("oracle output must be finite real or complex values")
    return np.ascontiguousarray(result)
