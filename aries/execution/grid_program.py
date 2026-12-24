"""Generic grid-evaluation program for retained-axis Cartesian evaluation.

A ``GridEvaluationProgram`` represents "evaluate an oracle on a Cartesian
product of coordinate axes, streaming in batches, with no integration
weights."  Every axis is retained; there are zero contracted (integrated)
axes.  This is distinct from ``HistoryIntegralProgram`` which contracts
(coordinate axis, weight) pairs into scalar values.

The program evaluates declared graphs and coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from ..integration.contracts import (IntegrationBackend, IntegrationRequest,
                                      HistoryResponseMap)
from ..response.contracts import (CoordinatePlan, OutputLayout,
                                  ResponseIdentity, VectorHistoryOracle,
                                  immutable_metadata)


class GridEvaluationError(Exception):
    pass


@dataclass(frozen=True)
class GridEvaluationProgram:
    """Evaluate an oracle on a retained Cartesian grid, no integration.

    All axes are retained.  The result has shape ``(g0, g1, ..., output_size)``
    where ``gi`` are the axis lengths.  No quadrature weights are applied.

    Attributes
    ----------
    identity : ResponseIdentity
        Stable hash-based identity.
    coordinate_plan : CoordinatePlan
        Maps grid coordinates to physical (interval/event-time) coordinates.
    oracle : VectorHistoryOracle
        Evaluated at every grid point.  Must have ``coordinate_dimension == len(axes)``.
    axes : tuple of np.ndarray
        Retained coordinate axes forming the Cartesian-product grid.
    output_layout : OutputLayout
        Describes oracle output indices.
    output_map : HistoryResponseMap
        Applied batchwise: ``mapped = oracle(coords) @ output_map.matrix.T``.
    response_program_identities : tuple of str
        Provenance: identities of source ``ResponseProgram`` objects.
    metadata : Mapping
        Extra provenance (action count, etc.).
    """

    identity: ResponseIdentity
    coordinate_plan: CoordinatePlan
    oracle: VectorHistoryOracle
    axes: tuple[np.ndarray, ...]
    output_layout: OutputLayout
    output_map: HistoryResponseMap
    response_program_identities: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.axes) == 0:
            raise GridEvaluationError("GridEvaluationProgram requires at least one axis")
        if self.oracle.coordinate_dimension != len(self.axes):
            raise GridEvaluationError(
                f"oracle dimension {self.oracle.coordinate_dimension} "
                f"does not match axis count {len(self.axes)}")
        if self.oracle.output_layout.identity != self.output_layout.identity:
            raise GridEvaluationError("oracle and program output layouts differ")
        if self.oracle.identity.digest != self.identity.digest:
            raise GridEvaluationError("oracle identity differs from program identity")
        if self.output_map.input_size != self.output_layout.size:
            raise GridEvaluationError(
                f"output map input {self.output_map.input_size} "
                f"does not match layout size {self.output_layout.size}")
        axes = tuple(np.asarray(a) for a in self.axes)
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "metadata", immutable_metadata(self.metadata))

    @property
    def execution_form(self) -> "ExecutionForm":
        from .contracts import ExecutionForm
        return ExecutionForm.GRID_EVALUATION

    @property
    def dimension(self) -> int:
        return len(self.axes)

    def grid_request(self, *, tolerance: float = 1e-5,
                     backend: IntegrationBackend = IntegrationBackend.DENSE_STREAMING,
                     batch_size: int = 2048) -> IntegrationRequest:
        """Build an IntegrationRequest with all axes retained.

        Uses unit weights (no integration).  The DenseStreamingExecutor
        streams coordinates in batches and accumulates into the retained-
        axis accumulator via ``np.add.at``.
        """
        # Unit weights: no axis is integrated
        weights = tuple(np.ones_like(ax) for ax in self.axes)
        retain = tuple(range(self.dimension))

        return IntegrationRequest(
            self.oracle, self.coordinate_plan, self.axes, weights,
            self.output_map, tolerance, backend, retain,
            {"program_identity": self.identity.digest,
             "grid_evaluation": True,
             "batch_size": batch_size,
             **dict(self.metadata)})


def execute_grid_program(
    program: GridEvaluationProgram, *,
    tolerance: float = 1e-5,
    batch_size: int = 2048,
    dense_executor=None,
) -> "NumericalResponseResult":
    """Execute a GridEvaluationProgram via the dense streaming executor.

    Builds an ``IntegrationRequest`` with all axes retained, then delegates
    to the dense streaming executor.
    """
    from .contracts import ExecutionForm, NumericalResponseResult
    from ..integration.executors import DenseStreamingExecutor, execute_integration

    request = program.grid_request(tolerance=tolerance, batch_size=batch_size)
    executor = dense_executor or DenseStreamingExecutor(batch_size=batch_size)
    result = execute_integration(request, dense=executor)

    numerical = NumericalResponseResult(
        result.values, result.error_estimates, result.output_layout,
        ExecutionForm.GRID_EVALUATION,
        result.backend_used.value,
        result.diagnostics,
        {**dict(result.provenance),
         "program_identity": program.identity.digest,
         "action_programs": program.response_program_identities})

    return numerical
