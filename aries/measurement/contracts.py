from __future__ import annotations

from ..core import OperationContext, PipelineOperation


MeasurementContext = OperationContext
MeasurementOperator = PipelineOperation


def measurement_operation(cls):
    """Add old method spellings without a forwarding base-class hierarchy."""

    cls.measure = cls.apply
    cls.measure_observable = cls.apply
    return cls
