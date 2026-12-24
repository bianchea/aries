"""Stable response-program contracts and lazily loaded implementations."""
from importlib import import_module

from .contracts import (
    CoordinateDimensionError, CoordinatePlan, DirectCoordinatePlan,
    DirectIntervalCoordinatePlan, ObservedIntervalCoordinatePlan, MappedHistoryBatch, OracleOutputShapeError,
    OutputComponent, OutputLayout, ResponseContractError, ResponseIdentity,
    VectorHistoryOracle, stable_digest,
    validate_oracle_batch,
)
from .program import (
    ActionConstraint, BoundarySpec, CoordinatePlanFactory, CouplingLaw,
    DirectAmplitudeReadout, FieldBinding, InteractionAction, InteractionSide,
    LocalTraceReadout, LoweredProgramStructure, NumericalCoordinateSpec,
    ObservationSpec, OperatorSpec, PropertySpec, PureProductBoundary, ReadoutSpec,
    ResponseProgram, StateProjectionReadout, ThermalBoundary, TransitionSpec,
    lower_program_structure,
)
from .properties import PropertyBlock

_LAZY = {
    "CompiledExperiment": (".experiment", "CompiledExperiment"),
    "CompiledPathway": (".ensemble", "CompiledPathway"),
    "CompiledPathwayEnsemble": (".ensemble", "CompiledPathwayEnsemble"),
    "DetectionBatchRequest": (".batched_observation", "DetectionBatchRequest"),
    "DetectionBatchResult": (".batched_observation", "DetectionBatchResult"),
    "PreparedJointGaussianGraph": (".batched_observation", "PreparedJointGaussianGraph"),
    "PreparedVibronicNode": (".batched_observation", "PreparedVibronicNode"),
}


def __getattr__(name):
    try:
        module, attribute = _LAZY[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value


__all__ = [
    "CoordinateDimensionError", "CoordinatePlan", "DirectCoordinatePlan",
    "DirectIntervalCoordinatePlan", "ObservedIntervalCoordinatePlan", "MappedHistoryBatch", "OracleOutputShapeError",
    "OutputComponent", "OutputLayout", "ResponseContractError", "ResponseIdentity",
    "VectorHistoryOracle", "stable_digest",
    "validate_oracle_batch", *_LAZY,
    "ActionConstraint", "BoundarySpec", "CoordinatePlanFactory", "CouplingLaw",
    "DirectAmplitudeReadout", "FieldBinding", "InteractionAction",
    "InteractionSide", "LocalTraceReadout", "LoweredProgramStructure",
    "NumericalCoordinateSpec", "ObservationSpec", "OperatorSpec", "PropertySpec",
    "PureProductBoundary", "ReadoutSpec", "ResponseProgram", "ThermalBoundary",
    "StateProjectionReadout", "TransitionSpec", "lower_program_structure",
    "PropertyBlock",
]
