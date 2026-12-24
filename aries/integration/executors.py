"""Stream Cartesian integration grids in bounded batches."""
from __future__ import annotations

import time

import numpy as np

from .contracts import (BackendUnsupportedError, IntegrationBackend,
                        IntegrationExecutor, IntegrationRequest,
                        IntegrationResult, HistoryResponseMap, SupportDecision,
                        SupportLevel)
from ..response.contracts import (OutputComponent, OutputLayout,
                                  validate_oracle_batch)


def _mapped_layout(output_map: HistoryResponseMap) -> OutputLayout:
    names = tuple(getattr(output_map, "names", ()))
    return OutputLayout(tuple(OutputComponent(
        names[index] if names else f"output_{index}", index)
        for index in range(output_map.output_size)))


def _evaluate_request_batch(request: IntegrationRequest, coordinates: np.ndarray) -> np.ndarray:
    mapped = request.coordinate_plan.map_batch(coordinates)
    result = np.zeros((len(coordinates), request.output_map.output_size), dtype=complex)
    valid = np.asarray(mapped.valid, bool)
    if np.any(valid):
        vectors = validate_oracle_batch(request.oracle, coordinates[valid])
        result[valid] = request.output_map.evaluate_batch(coordinates[valid], vectors)
    return result


class DenseStreamingExecutor:
    """Arbitrary-dimensional tensor-product quadrature without a dense tensor."""
    def __init__(self, *, batch_size: int = 2048):
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("dense batch_size must be positive")

    def supports(self, request: IntegrationRequest) -> SupportDecision:
        return SupportDecision(SupportLevel.SUPPORTED,
                               "Cartesian axes and separable weights are supported for arbitrary dimension")

    def integrate(self, request: IntegrationRequest) -> IntegrationResult:
        decision = self.supports(request)
        if not decision.supported:
            raise BackendUnsupportedError(decision.reason)
        started = time.perf_counter()
        shape = request.shape
        retained = request.retain_axes
        retained_shape = tuple(shape[k] for k in retained)
        values = np.zeros(retained_shape + (request.output_map.output_size,), complex)
        count = 0
        for start in range(0, int(np.prod(shape)), self.batch_size):
            ids = np.arange(start, min(start+self.batch_size, int(np.prod(shape))), dtype=np.int64)
            indices = np.column_stack(np.unravel_index(ids, shape))
            coordinates = np.column_stack([request.axes[k][indices[:, k]] for k in range(len(shape))])
            mapped_values = _evaluate_request_batch(request, coordinates)
            coefficient = np.ones(len(indices), complex)
            for axis in range(len(shape)):
                if axis not in retained:
                    coefficient *= request.weights[axis][indices[:, axis]]
            weighted = mapped_values * coefficient[:, None]
            if retained:
                retained_indices = tuple(indices[:, axis] for axis in retained)
                for output in range(request.output_map.output_size):
                    np.add.at(values[..., output], retained_indices, weighted[:, output])
            else:
                values += weighted.sum(axis=0)
            count += len(indices)
        elapsed = time.perf_counter()-started
        return IntegrationResult(
            values=np.asarray(values), error_estimates=np.zeros_like(values, dtype=float),
            backend_requested=request.backend,
            backend_used=IntegrationBackend.DENSE_STREAMING,
            output_layout=_mapped_layout(request.output_map),
            retained_axes=tuple(request.axes[k] for k in retained),
            diagnostics={"dense_streaming": {"evaluations": count, "wall_time": elapsed,
                                              "batch_size": self.batch_size,
                                              "error_kind": "exact_at_fixed_grid"}},
            provenance={"request_identity": request.identity,
                        "response_identity": request.oracle.identity.digest,
                        "coordinate_plan_identity": request.coordinate_plan.identity,
                        "output_map_identity": request.output_map.identity})


def execute_integration(request: IntegrationRequest, *, dense=None) -> IntegrationResult:
    """AUTO and DENSE_STREAMING both use exact fixed-grid quadrature."""
    executor: IntegrationExecutor = dense if dense is not None else DenseStreamingExecutor()
    decision = executor.supports(request)
    if not decision.supported:
        raise BackendUnsupportedError(decision.reason)
    return executor.integrate(request)
