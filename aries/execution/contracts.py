"""Result types shared by grid and direct numerical programs."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

import numpy as np

from ..response.contracts import OutputLayout, immutable_metadata


class ProgramExecutionError(Exception):
    pass


class ExecutionForm(str, Enum):
    HISTORY_INTEGRAL = "history_integral"
    DIRECT = "direct"
    GRID_EVALUATION = "grid_evaluation"


@dataclass(frozen=True)
class NumericalResponseResult:
    values: np.ndarray
    error_estimates: np.ndarray | None
    output_layout: OutputLayout
    execution_form: ExecutionForm
    numerical_backend: str
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        values = np.asarray(self.values)
        if values.dtype.kind not in "fc" or not np.all(np.isfinite(values)):
            raise ProgramExecutionError("numerical response contains invalid values")
        errors = None if self.error_estimates is None else np.asarray(self.error_estimates, float)
        if errors is not None and errors.shape != values.shape:
            raise ProgramExecutionError("numerical error estimates must match response values")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "error_estimates", errors)
        object.__setattr__(self, "execution_form", ExecutionForm(self.execution_form))
        object.__setattr__(self, "diagnostics", immutable_metadata(self.diagnostics))
        object.__setattr__(self, "provenance", immutable_metadata(self.provenance))
