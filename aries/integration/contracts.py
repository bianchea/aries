"""Backend-neutral integration and per-history linear response contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

import numpy as np

from ..response.contracts import (CoordinatePlan, OutputLayout,
                                  VectorHistoryOracle,
                                  immutable_metadata, stable_digest)


class IntegrationContractError(Exception):
    pass


class HistoryResponseMapDimensionError(IntegrationContractError):
    pass


class BackendUnsupportedError(IntegrationContractError):
    pass


class IntegrationBackend(str, Enum):
    AUTO = "auto"
    DENSE_STREAMING = "dense_streaming"


class SupportLevel(str, Enum):
    SUPPORTED = "supported"
    SUPPORTED_WITH_CONSTRAINTS = "supported_with_constraints"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class SupportDecision:
    level: SupportLevel
    reason: str

    @property
    def supported(self) -> bool:
        return self.level is not SupportLevel.UNSUPPORTED


@runtime_checkable
class HistoryResponseMap(Protocol):
    """Pure per-history linear projection applied before quadrature."""
    @property
    def input_size(self) -> int: ...
    @property
    def output_size(self) -> int: ...
    @property
    def identity(self) -> str: ...
    @property
    def is_constant_linear(self) -> bool: ...
    def evaluate_batch(self, coordinates: np.ndarray, vector_values: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class IdentityHistoryResponseMap:
    input_size: int

    def __post_init__(self) -> None:
        if self.input_size < 1:
            raise HistoryResponseMapDimensionError("identity response map requires positive input_size")

    @property
    def output_size(self) -> int:
        return self.input_size

    @property
    def identity(self) -> str:
        return stable_digest({"kind": "identity", "input_size": self.input_size})

    @property
    def is_constant_linear(self) -> bool:
        return True

    @property
    def matrix(self) -> np.ndarray:
        return np.eye(self.input_size, dtype=complex)

    def evaluate_batch(self, coordinates: np.ndarray, vector_values: np.ndarray) -> np.ndarray:
        return _validate_values(coordinates, vector_values, self.input_size).copy()


@dataclass(frozen=True)
class ConstantLinearHistoryResponseMap:
    matrix: np.ndarray
    names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        matrix = np.ascontiguousarray(np.asarray(self.matrix, dtype=complex))
        if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1]:
            raise HistoryResponseMapDimensionError("projection matrix must have shape (outputs, inputs)")
        if matrix.dtype.kind not in "fc" or not np.all(np.isfinite(matrix)):
            raise HistoryResponseMapDimensionError("projection matrix must contain finite real or complex values")
        if self.names and len(self.names) != matrix.shape[0]:
            raise HistoryResponseMapDimensionError("projection names must match output count")
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)

    @property
    def input_size(self) -> int:
        return int(self.matrix.shape[1])

    @property
    def output_size(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def identity(self) -> str:
        return stable_digest({"kind": "constant_linear", "matrix": self.matrix, "names": self.names})

    @property
    def is_constant_linear(self) -> bool:
        return True

    def evaluate_batch(self, coordinates: np.ndarray, vector_values: np.ndarray) -> np.ndarray:
        values = _validate_values(coordinates, vector_values, self.input_size)
        return np.ascontiguousarray(values @ self.matrix.T)


@dataclass(frozen=True)
class CallableHistoryResponseMap:
    input_size: int
    output_size: int
    callback: Callable[[np.ndarray, np.ndarray], np.ndarray] = field(compare=False, repr=False)
    digest: str = ""

    def __post_init__(self) -> None:
        if self.input_size < 1 or self.output_size < 1:
            raise HistoryResponseMapDimensionError("callable response-map sizes must be positive")
        if not callable(self.callback):
            raise HistoryResponseMapDimensionError("callable response map requires a callback")
        if not self.digest:
            raise HistoryResponseMapDimensionError(
                "callable output map requires a caller-supplied deterministic digest")

    @property
    def identity(self) -> str:
        return self.digest

    @property
    def is_constant_linear(self) -> bool:
        return False

    def evaluate_batch(self, coordinates: np.ndarray, vector_values: np.ndarray) -> np.ndarray:
        values = _validate_values(coordinates, vector_values, self.input_size)
        result = np.asarray(self.callback(np.asarray(coordinates, float), values))
        if result.ndim == 1 and self.output_size == 1:
            result = result[:, None]
        if result.shape != (len(values), self.output_size):
            raise HistoryResponseMapDimensionError(
                f"callable output map returned {result.shape}; expected ({len(values)}, {self.output_size})")
        if result.dtype.kind not in "fc" or not np.all(np.isfinite(result)):
            raise HistoryResponseMapDimensionError("callable response map returned invalid values")
        return np.ascontiguousarray(result)


def _validate_values(coordinates: np.ndarray, values: np.ndarray, input_size: int) -> np.ndarray:
    coordinates = np.asarray(coordinates)
    values = np.asarray(values)
    if coordinates.ndim != 2:
        raise HistoryResponseMapDimensionError("response-map coordinates must be rank 2")
    if values.ndim != 2 or values.shape != (len(coordinates), input_size):
        raise HistoryResponseMapDimensionError(
            f"output-map values have shape {values.shape}; expected ({len(coordinates)}, {input_size})")
    return values


@dataclass(frozen=True)
class IntegrationRequest:
    oracle: VectorHistoryOracle
    coordinate_plan: CoordinatePlan
    axes: tuple[np.ndarray, ...]
    weights: tuple[np.ndarray, ...]
    output_map: HistoryResponseMap
    tolerance: float
    backend: IntegrationBackend = IntegrationBackend.AUTO
    retain_axes: tuple[int, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        try:
            backend = IntegrationBackend(self.backend)
        except Exception as exc:
            raise IntegrationContractError(f"unknown integration backend {self.backend!r}") from exc
        axes = tuple(np.ascontiguousarray(np.asarray(x, float)) for x in self.axes)
        weights = tuple(np.ascontiguousarray(np.asarray(x)) for x in self.weights)
        dimension = self.coordinate_plan.dimension
        if len(axes) != dimension or len(weights) != dimension:
            raise IntegrationContractError("axes and weights must match coordinate-plan dimension")
        if self.oracle.coordinate_dimension != dimension:
            raise IntegrationContractError("oracle and coordinate-plan dimensions differ")
        if self.output_map.input_size != self.oracle.output_size:
            raise HistoryResponseMapDimensionError("response-map input size does not match oracle output size")
        for index, (axis, weight) in enumerate(zip(axes, weights)):
            if axis.ndim != 1 or not len(axis) or not np.all(np.isfinite(axis)):
                raise IntegrationContractError(f"axis {index} must be a nonempty finite 1D array")
            if weight.ndim != 1 or weight.shape != axis.shape or not np.all(np.isfinite(weight)):
                raise IntegrationContractError(f"weight {index} must be finite and match its axis")
        tolerance = float(self.tolerance)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise IntegrationContractError("tolerance must be finite and positive")
        retain = tuple(int(x) for x in self.retain_axes)
        if len(set(retain)) != len(retain) or any(x < 0 or x >= dimension for x in retain):
            raise IntegrationContractError("retained-axis indices are invalid")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "tolerance", tolerance)
        object.__setattr__(self, "retain_axes", retain)
        object.__setattr__(self, "metadata", immutable_metadata(self.metadata))

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(x) for x in self.axes)

    @property
    def identity(self) -> str:
        return stable_digest({
            "schema_version": 1,
            "response": self.oracle.identity.as_dict(),
            "coordinate_plan": self.coordinate_plan.identity,
            "axes": self.axes,
            "weights": self.weights,
            "output_map": self.output_map.identity,
            "tolerance": self.tolerance,
            "backend": self.backend.value,
            "retain_axes": self.retain_axes,
        })


@dataclass(frozen=True)
class IntegrationResult:
    values: np.ndarray
    error_estimates: np.ndarray | None
    backend_requested: IntegrationBackend
    backend_used: IntegrationBackend
    output_layout: OutputLayout
    retained_axes: tuple[np.ndarray, ...] = ()
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = np.asarray(self.values)
        if values.dtype.kind not in "fc" or not np.all(np.isfinite(values)):
            raise IntegrationContractError("integration values must be finite real or complex values")
        errors = None if self.error_estimates is None else np.asarray(self.error_estimates, float)
        if errors is not None and (errors.shape != values.shape or np.any(errors < 0) or not np.all(np.isfinite(errors))):
            raise IntegrationContractError("error estimates must be finite, nonnegative, and match values")
        if values.size != self.output_layout.size and not self.retained_axes:
            raise IntegrationContractError("fully contracted result size must match output layout")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "error_estimates", errors)
        object.__setattr__(self, "backend_requested", IntegrationBackend(self.backend_requested))
        object.__setattr__(self, "backend_used", IntegrationBackend(self.backend_used))
        object.__setattr__(self, "retained_axes", tuple(np.asarray(x) for x in self.retained_axes))
        object.__setattr__(self, "diagnostics", immutable_metadata(self.diagnostics))
        object.__setattr__(self, "provenance", immutable_metadata(self.provenance))

    def serializable(self) -> dict[str, Any]:
        return {
            "values": [[float(x.real), float(x.imag)] for x in np.asarray(self.values, complex).reshape(-1)],
            "shape": list(self.values.shape),
            "error_estimates": None if self.error_estimates is None else self.error_estimates.tolist(),
            "backend_requested": self.backend_requested.value,
            "backend_used": self.backend_used.value,
            "output_layout_identity": self.output_layout.identity,
            "diagnostics": dict(self.diagnostics),
            "provenance": dict(self.provenance),
        }


@runtime_checkable
class IntegrationExecutor(Protocol):
    def supports(self, request: IntegrationRequest) -> SupportDecision: ...
    def integrate(self, request: IntegrationRequest) -> IntegrationResult: ...
