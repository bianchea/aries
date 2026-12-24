"""Generic preparation and batched final-observation evaluation."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
from typing import Any, Mapping, Tuple

import numpy as np


def _hash_value(value):
    def encode(item):
        if isinstance(item, np.ndarray):
            return {
                "shape": item.shape, "dtype": str(item.dtype),
                "sha256": sha256(np.ascontiguousarray(item).tobytes()
                                 ).hexdigest()}
        if isinstance(item, complex):
            return [item.real, item.imag]
        if hasattr(item, "value"):
            return item.value
        return str(item)
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=encode)
    return sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class PreparedVibronicNode:
    schema_version: str
    pathway_identity: str
    execution_plan_hash: str
    physical_experiment_hash: str
    interaction_times: Tuple[float, ...]
    interaction_intervals: Tuple[float, ...]
    last_interaction_time: float
    ket_surface: str
    bra_surface: str
    ket_lineage_hash: str
    bra_lineage_hash: str
    coherence_sector: str
    polynomial_operator_state: Mapping[str, Any]
    normalization_branch_metadata: Mapping[str, Any]
    field_independent_pathway_prefactors: complex
    numerical_uncertainty_metadata: Mapping[str, Any]
    prepared_object_hash: str
    backend_kind: str
    _backend_payload: Any = field(repr=False, compare=False)

    def metadata_dict(self):
        """Return the serializable identity/provenance portion."""
        return {
            key: getattr(self, key)
            for key in self.__dataclass_fields__
            if key != "_backend_payload"}


@dataclass(frozen=True)
class DetectionBatchRequest:
    observation_times_lab: np.ndarray
    observation_time_block_id: str = "block-0"
    response_object_type: str = "RAW_MOLECULAR_POLARIZATION"
    time_coordinate_type: str = "LAB_TIME"
    requested_readout: str = "emitted_dipole"
    damping_model: Any = None
    output_tensor_components: Tuple[str, ...] = ()

    def __post_init__(self):
        values = np.array(
            self.observation_times_lab, dtype=float, copy=True)
        if values.ndim != 1:
            raise ValueError("observation times must be one-dimensional")
        values.setflags(write=False)
        object.__setattr__(self, "observation_times_lab", values)
        object.__setattr__(
            self, "output_tensor_components",
            tuple(self.output_tensor_components))


@dataclass(frozen=True)
class DetectionBatchResult:
    observation_times_lab: np.ndarray
    valid_causal_mask: np.ndarray
    response: np.ndarray
    propagation_modes: Tuple[str, ...]
    numerical_uncertainty: np.ndarray
    prepared_object_hash: str
    response_semantics: Mapping[str, Any]

    def __post_init__(self):
        times = np.array(self.observation_times_lab, dtype=float, copy=True)
        mask = np.array(self.valid_causal_mask, dtype=bool, copy=True)
        response = np.array(self.response, dtype=complex, copy=True)
        uncertainty = np.array(
            self.numerical_uncertainty, dtype=float, copy=True)
        if response.shape[0] != times.size or mask.shape != times.shape:
            raise ValueError("batch result axes are inconsistent")
        if uncertainty.shape != times.shape:
            raise ValueError("uncertainty must have one value per time")
        for array in (times, mask, response, uncertainty):
            array.setflags(write=False)
        object.__setattr__(self, "observation_times_lab", times)
        object.__setattr__(self, "valid_causal_mask", mask)
        object.__setattr__(self, "response", response)
        object.__setattr__(self, "numerical_uncertainty", uncertainty)
        object.__setattr__(
            self, "propagation_modes", tuple(self.propagation_modes))


@dataclass(frozen=True)
class PreparedJointGaussianGraph:
    static_factors: Tuple[Any, ...]
    final_edges: Tuple[Any, ...]
    interval_label: str
    compiled_kernel: Any = field(repr=False, compare=False)
    runtime_context: Any = field(repr=False, compare=False)


def damping_values(model, sector, intervals):
    intervals = np.asarray(intervals, dtype=float)
    if model is None:
        return np.ones(intervals.shape, dtype=complex)
    if callable(model):
        values = np.asarray(model(sector, intervals), dtype=complex)
    elif isinstance(model, Mapping):
        if sector not in model:
            raise ValueError(
                "unresolved vibronic damping sector %r" % sector)
        values = np.exp(-complex(model[sector])*intervals)
    else:
        values = np.exp(-complex(model)*intervals)
    return np.broadcast_to(values, intervals.shape)


def prepared_hash_payload(
        pathway_identity, execution_plan_hash, physical_experiment_hash,
        interaction_times, interaction_intervals, backend_factors):
    factor_identity = [
        {
            "variables": tuple(factor.variables),
            "A": np.asarray(factor.A),
            "b": np.asarray(factor.b),
            "c": complex(factor.c),
        }
        for factor in backend_factors]
    return _hash_value({
        "pathway_identity": pathway_identity,
        "execution_plan_hash": execution_plan_hash,
        "physical_experiment_hash": physical_experiment_hash,
        "interaction_times": tuple(interaction_times),
        "interaction_intervals": tuple(interaction_intervals),
        "static_factors": factor_identity,
    })


__all__ = [
    "DetectionBatchRequest", "DetectionBatchResult",
    "PreparedJointGaussianGraph", "PreparedVibronicNode",
    "damping_values", "prepared_hash_payload",
]
