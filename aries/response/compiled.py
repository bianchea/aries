"""Variable-dimensional history oracles and optical contractions."""
from __future__ import annotations

import numpy as np

from .contracts import (OutputComponent,
                        OutputLayout, ResponseIdentity, stable_digest)
from ..convolution.direct import contract_interaction_polarizations


def _optical_bindings(experiment):
    custom = getattr(experiment, "optical_field_bindings", None)
    if custom is not None:
        return tuple(custom)
    return tuple((binding, index) for _label, binding, index
                 in experiment.interaction_bindings)


def contract_pathway_tensor(tensor, experiment):
    """Apply frozen optical geometry before the scalar history boundary.

    Scalar-property kernels retain their original contraction. Cartesian
    kernels carry a preparation-validated readout and orientation contract.
    Field envelopes and pathway coefficients remain separate operations.
    """
    contraction = getattr(experiment, "response_optical_contraction", None)
    if contraction is not None:
        return contraction.apply(tensor)
    return contract_interaction_polarizations(
        tensor, _optical_bindings(experiment), experiment.fields,
        experiment.output_indices)[0]


def event_times_to_intervals(event_times: np.ndarray, observation: float) -> np.ndarray:
    """Convert an arbitrary-length causal event-time batch to propagation intervals."""
    events = np.asarray(event_times, float)
    if events.ndim != 2:
        raise ValueError("event_times must have shape (batch, d)")
    if not np.all(np.isfinite(events)) or np.any(np.diff(events, axis=1) < 0):
        raise ValueError("event times must be finite and nondecreasing")
    observation = float(observation)
    if events.shape[1] and np.any(events[:, -1] > observation):
        raise ValueError("event times must not exceed the observation context")
    following = np.column_stack((events[:, 1:], np.full(len(events), observation)))
    return following-events


class PathwayKernelOracle:
    """Generic ``(batch,d)`` interval oracle for one compiled pathway kernel."""
    def __init__(self, experiment, observation: float, *, include_fields: bool = False,
                 bare: bool = False):
        from ..kernel_semantics import KernelSemantic, require_semantic
        self.experiment = (getattr(experiment, "_bare_overlap_experiment", None)
                           if bare else experiment)
        if self.experiment is None:
            raise ValueError("a prefactor-free kernel was not compiled")
        required = (KernelSemantic.BARE_UNITARY_OVERLAP if bare else
                    KernelSemantic.PREFACTORED_PATHWAY_KERNEL)
        require_semantic(getattr(self.experiment, "kernel_semantic", None), required)
        self.observation = float(observation)
        self.include_fields = bool(include_fields)
        self.labels = tuple(item[0] for item in self.experiment.interaction_bindings)
        self._layout = OutputLayout((OutputComponent("kernel", 0),))
        contraction = getattr(self.experiment, "response_optical_contraction", None)
        if contraction is not None and contraction.output_indices:
            raise ValueError("scalar history oracle requires an analysed Cartesian readout")
        identity = {"kernel": getattr(self.experiment, "kernel_semantic_hash", None),
                    "observation": self.observation, "fields": self.include_fields}
        if contraction is not None:
            identity["optical_contraction"] = contraction
        self._identity = ResponseIdentity(
            2, "pathway_kernel", stable_digest(identity),
            stable_digest({"compiler": "pathway_kernel_oracle/v2"}),
            stable_digest({"coordinates": self.labels, "observation": self.observation}),
            self._layout.identity)

    @property
    def coordinate_dimension(self): return len(self.labels)
    @property
    def output_size(self): return 1
    @property
    def identity(self): return self._identity
    @property
    def output_layout(self): return self._layout

    def evaluate_batch(self, coordinates: np.ndarray) -> np.ndarray:
        intervals = np.asarray(coordinates, float)
        if intervals.ndim != 2 or intervals.shape[1] != self.coordinate_dimension:
            raise ValueError(f"coordinate batch must have shape (N,{self.coordinate_dimension})")
        if not np.all(np.isfinite(intervals)) or np.any(intervals < 0):
            raise ValueError("propagation intervals must be finite and nonnegative")
        delays = [dict(zip(self.labels, row)) for row in intervals]
        batch = self.experiment.molecular_kernel.evaluate_batch(delays)[
            self.experiment.molecular_response.output_id]
        contraction = getattr(self.experiment, "response_optical_contraction", None)
        if contraction is not None:
            values = np.asarray(contraction.apply(np.asarray(batch)), complex)
        else:
            values = np.asarray([complex(np.asarray(contract_pathway_tensor(item, self.experiment)))
                                 for item in batch], complex)
        if self.include_fields and len(intervals):
            cumulative = np.cumsum(intervals[:, ::-1], axis=1)[:, ::-1]
            event_times = self.observation-cumulative
            values *= pathway_field_products(
                self.experiment, event_times, observation=self.observation)
        return values[:, None]


def pathway_field_products(experiment, event_times, *, observation=None):
    """Evaluate each vertex-local field monomial with the existing fields.

    The number of event-time columns is the number of molecular vertices,
    independent of how many fields each vertex consumes.  Optional readout
    fields are evaluated at the observation time and do not create a
    Hamiltonian commutator or propagation interval.
    """
    events = np.asarray(event_times, float)
    if events.ndim == 1:
        events = events[None, :]
    if events.ndim != 2 or events.shape[1] != len(experiment.interaction_bindings):
        raise ValueError("event_times must have shape (batch, coordinate_dimension)")
    result = np.ones(len(events), complex)
    monomials = getattr(experiment, "field_monomials", None)
    if monomials is None:
        monomials = tuple(((binding.field_id, binding.component),)
                          for _label, binding, _index
                          in experiment.interaction_bindings)
    if len(monomials) != events.shape[1]:
        raise ValueError("field monomial count must equal molecular vertex count")
    for axis, factors in enumerate(monomials):
        prefactors = getattr(experiment, "vertex_coupling_prefactors", ())
        if prefactors:
            result *= complex(prefactors[axis])
        for field_id, component in factors:
            result *= np.asarray(experiment.fields[field_id].evaluate(
                events[:, axis], component), complex)
    readout_factors = getattr(experiment, "readout_field_factors", ())
    if readout_factors:
        if observation is None:
            raise ValueError("field-dependent readout requires observation time")
        for field_id, component in readout_factors:
            result *= np.asarray(experiment.fields[field_id].evaluate(
                observation, component), complex)
    result *= complex(getattr(experiment, "readout_coupling_prefactor", 1 + 0j))
    return result
