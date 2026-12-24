"""Numerical execution forms and capability-based public executor."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np

from ..integration.contracts import (IntegrationBackend,
                                     IntegrationRequest,
                                     HistoryResponseMap)
from ..integration.executors import execute_integration
from ..response.contracts import (CoordinatePlan, OutputComponent, OutputLayout,
                                  ResponseIdentity, VectorHistoryOracle,
                                  immutable_metadata)
from .contracts import ExecutionForm, NumericalResponseResult, ProgramExecutionError
from .grid_program import GridEvaluationProgram, execute_grid_program


class UnsupportedExecutionFormError(ProgramExecutionError):
    pass


class DirectEvaluationError(ProgramExecutionError):
    pass


@runtime_checkable
class DirectEvaluator(Protocol):
    @property
    def identity(self) -> ResponseIdentity: ...
    @property
    def output_size(self) -> int: ...
    def evaluate(self) -> np.ndarray: ...


@dataclass(frozen=True)
class HistoryIntegralProgram:
    identity: ResponseIdentity
    coordinate_plan: CoordinatePlan
    oracle: VectorHistoryOracle
    output_layout: OutputLayout
    output_map: HistoryResponseMap
    axes: tuple[np.ndarray, ...]
    weights: tuple[np.ndarray, ...]
    response_program_identities: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.oracle.identity.digest != self.identity.digest:
            raise ProgramExecutionError("history program and oracle identities differ")
        if self.oracle.output_layout.identity != self.output_layout.identity:
            raise ProgramExecutionError("history program and oracle output layouts differ")
        object.__setattr__(self, "metadata", immutable_metadata(self.metadata))

    @property
    def execution_form(self) -> ExecutionForm:
        return ExecutionForm.HISTORY_INTEGRAL

    def integration_request(self, *, tolerance: float = 1e-5,
                            backend: IntegrationBackend = IntegrationBackend.AUTO,
                            retain_axes: tuple[int, ...] = ()) -> IntegrationRequest:
        return IntegrationRequest(
            self.oracle, self.coordinate_plan, self.axes, self.weights,
            self.output_map, tolerance, backend, retain_axes,
            {"program_identity": self.identity.digest, **dict(self.metadata)})


@dataclass(frozen=True)
class DirectEvaluationProgram:
    identity: ResponseIdentity
    evaluator: DirectEvaluator
    output_layout: OutputLayout
    output_map: HistoryResponseMap
    response_program_identities: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.evaluator.identity.digest != self.identity.digest:
            raise ProgramExecutionError("direct program and evaluator identities differ")
        if self.evaluator.output_size != self.output_layout.size:
            raise ProgramExecutionError("direct evaluator size does not match output layout")
        if self.output_map.input_size != self.output_layout.size:
            raise ProgramExecutionError("direct output map input does not match layout")
        object.__setattr__(self, "metadata", immutable_metadata(self.metadata))

    @property
    def execution_form(self) -> ExecutionForm:
        return ExecutionForm.DIRECT


CompiledNumericalProgram = HistoryIntegralProgram | DirectEvaluationProgram | GridEvaluationProgram


def _mapped_layout(output_map: HistoryResponseMap) -> OutputLayout:
    names = tuple(getattr(output_map, "names", ()))
    return OutputLayout(tuple(OutputComponent(
        names[index] if names else f"output_{index}", index)
        for index in range(output_map.output_size)))


def execute_numerical_program(program: CompiledNumericalProgram, *,
                              backend: IntegrationBackend = IntegrationBackend.AUTO,
                              tolerance: float = 1e-5, dense_executor=None) -> NumericalResponseResult:
    """Dispatch solely by numerical program form and backend capabilities."""
    backend = IntegrationBackend(backend)
    if isinstance(program, HistoryIntegralProgram):
        result = execute_integration(
            program.integration_request(tolerance=tolerance, backend=backend),
            dense=dense_executor)
        numerical = NumericalResponseResult(
            result.values, result.error_estimates, result.output_layout,
            ExecutionForm.HISTORY_INTEGRAL, result.backend_used.value,
            result.diagnostics,
            {**dict(result.provenance), "program_identity": program.identity.digest,
             "action_programs": program.response_program_identities})
    elif isinstance(program, DirectEvaluationProgram):
        raw = np.asarray(program.evaluator.evaluate())
        if raw.ndim == 1:
            raw = raw[None, :]
        if raw.shape != (1, program.output_layout.size) or raw.dtype.kind not in "fc" \
                or not np.all(np.isfinite(raw)):
            raise DirectEvaluationError(
                f"direct evaluator returned {raw.shape}; expected (output_size,) or (1, output_size)")
        mapped = program.output_map.evaluate_batch(np.empty((1, 0)), raw)[0]
        layout = _mapped_layout(program.output_map)
        numerical = NumericalResponseResult(
            mapped, np.zeros(mapped.shape, float), layout, ExecutionForm.DIRECT,
            ExecutionForm.DIRECT.value,
            {"direct": {"evaluations": 1, "error_kind": "exact_direct_evaluation"}},
            {"program_identity": program.identity.digest,
             "response_identity": program.identity.digest,
             "output_map_identity": program.output_map.identity,
             "action_programs": program.response_program_identities})
    elif isinstance(program, GridEvaluationProgram):
        numerical = execute_grid_program(
            program, tolerance=tolerance, dense_executor=dense_executor)
    else:
        raise UnsupportedExecutionFormError(
            f"unsupported compiled numerical program type {type(program).__name__}")
    return numerical
