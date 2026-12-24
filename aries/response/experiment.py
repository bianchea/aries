from dataclasses import dataclass, field
from typing import Mapping, Optional, Tuple

import numpy as np

from ..kernel_semantics import (
    KernelSemantic,
    KernelSemanticError,
)

from ..convolution import (
    FinitePulseBatchResult,
    build_finite_pulse_rule,
    direct_causal_convolution,
    direct_causal_convolution_observation_separated,
    direct_causal_convolution_piecewise,
    evaluate_observation_separated_inner_marginal,
    iter_finite_pulse_nodes,
    pulse_domain_signature,
    U3MarginalEvaluation,
    dress_impulsive,
)
from ..detection import DetectionSpec, detect
from ..fields import FieldComponent, InteractionFieldBinding
from .compiled import contract_pathway_tensor
from .batched_observation import (
    DetectionBatchRequest,
    DetectionBatchResult,
    PreparedJointGaussianGraph,
    PreparedVibronicNode,
    damping_values,
    prepared_hash_payload,
)


@dataclass(frozen=True)
class MolecularResponseSpec:
    output_id: str
    keep_pathways: bool = True
    pathway_sum: str = "coherent"
    keep_readout_cartesian_index: bool = True
    keep_interaction_cartesian_indices: bool = True


@dataclass(frozen=True)
class FieldConvolutionSpec:
    output_id: str
    source_response_id: str
    observation_grid_ref: Optional[str] = None
    integration_method: str = "trapezoidal"
    execution_mode: str = "impulsive"


@dataclass
class CompiledExperiment:
    molecular_kernel: object
    fields: Mapping[str, object]
    interaction_bindings: Tuple[Tuple[str, InteractionFieldBinding, Optional[str]], ...]
    molecular_response: MolecularResponseSpec
    polarization_spec: Optional[FieldConvolutionSpec] = None
    detections: Mapping[str, DetectionSpec] = field(default_factory=dict)

    def _assert_external_prefactor_is_identity(self, value):
        if (getattr(self, "kernel_semantic", None)
                is KernelSemantic.PREFACTORED_PATHWAY_KERNEL
                and complex(value) != 1+0j):
            raise KernelSemanticError(
                "compiled pathway kernel already embeds Liouville "
                "prefactors; an external pathway prefactor is forbidden")

    def evaluate_molecular(self, times=None):
        return self.molecular_kernel.evaluate(times)[self.molecular_response.output_id]

    @property
    def output_indices(self):
        return self.molecular_kernel.compiled_kernel.path.output.indices

    def evaluate_impulsive(self, times=None):
        bindings = tuple((binding, index) for _time, binding, index in self.interaction_bindings)
        if getattr(self, "response_optical_contraction", None) is not None:
            value = contract_pathway_tensor(self.evaluate_molecular(times), self)
            scalar_bindings = tuple((binding, None) for binding, _label in
                                    self.optical_field_bindings)
            return dress_impulsive(value, scalar_bindings, self.fields, ())
        return dress_impulsive(
            self.evaluate_molecular(times), bindings, self.fields, self.output_indices
        )

    def convolve(self, time_grids, observation_grid, *, trace=None, pathway_id="pathway", pathway_prefactor=1.0 + 0.0j):
        self._assert_external_prefactor_is_identity(pathway_prefactor)

        def response(delays):
            if trace is None:
                value = self.evaluate_molecular(delays)
            else:
                from ..gaussian_runtime_trace import GaussianRuntimeTrace
                gaussian_trace = GaussianRuntimeTrace(pathway_id, {"delays": dict(delays)})
                raw = self.molecular_kernel.evaluate_with_trace(gaussian_trace, delays)
                value = raw[self.molecular_response.output_id]
            contracted = contract_pathway_tensor(value, self)
            if trace is not None:
                trace.record_molecular(delays, contracted, gaussian_trace)
            return contracted

        timing_bindings = tuple(
            (time_label, binding) for time_label, binding, _index in self.interaction_bindings
        )
        return direct_causal_convolution(
            response, time_grids, observation_grid, timing_bindings, self.fields,
            trace=trace, pathway_id=pathway_id, pathway_prefactor=pathway_prefactor
        )

    def convolve_observation_separated(
            self, observation_grid, *, quadrature_orders=(16, 16, 16),
            support_sigma=10.0, trace=None, pathway_id="pathway",
            pathway_prefactor=1.0+0.0j):
        """Field-dress the molecular response without integrating observation."""
        self._assert_external_prefactor_is_identity(pathway_prefactor)

        def response(delays):
            value = self.evaluate_molecular(delays)
            return contract_pathway_tensor(value, self)

        timing_bindings = tuple(
            (time_label, binding) for time_label, binding, _index
            in self.interaction_bindings)
        return direct_causal_convolution_observation_separated(
            response, observation_grid, timing_bindings, self.fields,
            quadrature_orders=quadrature_orders,
            support_sigma=support_sigma, trace=trace,
            pathway_id=pathway_id, pathway_prefactor=pathway_prefactor)

    def convolve_observation_separated_piecewise(
            self, observation_grid, *, quadrature_orders=(16, 16, 16),
            support_sigma=10.0, pathway_prefactor=1.0+0.0j):
        """Field-dress using the support-switch-split validation reference."""
        self._assert_external_prefactor_is_identity(pathway_prefactor)

        def response(delays):
            value = self.evaluate_molecular(delays)
            return contract_pathway_tensor(value, self)

        timing_bindings = tuple(
            (time_label, binding) for time_label, binding, _index
            in self.interaction_bindings)
        return direct_causal_convolution_piecewise(
            response, observation_grid, timing_bindings, self.fields,
            quadrature_orders=quadrature_orders,
            support_sigma=support_sigma,
            pathway_prefactor=pathway_prefactor)

    def observation_separated_inner_marginal(
            self, u3, observation, *, quadrature_orders=(24, 20),
            support_sigma=10.0, pathway_prefactor=1.0+0.0j,
            contribution_trace=None, gaussian_diagnostic_accumulator=None):
        """Return the fixed-``u3`` conditional molecular-field marginal."""
        self._assert_external_prefactor_is_identity(pathway_prefactor)

        def response(delays):
            value = self.evaluate_molecular(delays)
            return contract_pathway_tensor(value, self)

        timing_bindings = tuple(
            (time_label, binding) for time_label, binding, _index
            in self.interaction_bindings)
        return evaluate_observation_separated_inner_marginal(
            response, u3, observation, timing_bindings, self.fields,
            quadrature_orders=quadrature_orders,
            support_sigma=support_sigma,
            pathway_prefactor=pathway_prefactor,
            contribution_trace=contribution_trace,
            gaussian_diagnostic_accumulator=gaussian_diagnostic_accumulator)

    def evaluate_u3_marginal(
            self, observation, u3, *, quadrature_orders=(72, 64),
            epsilon_absolute=2.0424073282e-15,
            epsilon_relative=1e-9, support_sigma=10.0,
            pathway_prefactor=1.0+0.0j, diagnostics=False,
            diagnostic_retain_per_category=8):
        """Evaluate the frozen marginal and attach its audited uncertainty."""
        self._assert_external_prefactor_is_identity(pathway_prefactor)
        observation = float(observation)
        u3 = float(u3)
        if u3 > observation:
            raise ValueError("u3 must not exceed the observation time")
        accumulator = None
        runtime = self.molecular_kernel.runtime_context
        previous_observer = getattr(
            runtime, "gaussian_diagnostic_observer", None)
        if diagnostics:
            from ..gaussian_diagnostics import GaussianDiagnosticAccumulator
            accumulator = GaussianDiagnosticAccumulator({
                "observation_time": observation, "u3": u3},
                retain_per_category=diagnostic_retain_per_category)
            runtime.gaussian_diagnostic_observer = accumulator
        try:
            result = self.observation_separated_inner_marginal(
                u3, observation, quadrature_orders=quadrature_orders,
                support_sigma=support_sigma,
                pathway_prefactor=pathway_prefactor,
                gaussian_diagnostic_accumulator=accumulator)
        finally:
            runtime.gaussian_diagnostic_observer = previous_observer
        digest = accumulator.finalize() if accumulator is not None else None
        absolute = float(
            epsilon_absolute+epsilon_relative*abs(result.value))
        return U3MarginalEvaluation(
            result.value, absolute,
            absolute/max(abs(result.value), 1e-300),
            result.evaluation_count, result.cancellation_ratio,
            result.maximum_contribution,
            "chronological-pulse-support-intersection/v1", digest,
            "IDENTITY" if u3 == observation else "HARMONIC",
            observation-u3)

    def history_oracle(self, observation, *, include_fields=False, bare=False):
        """Bind numerical observation context and return a ``(batch,d)`` oracle."""
        from .compiled import PathwayKernelOracle
        return PathwayKernelOracle(self, observation, include_fields=include_fields, bare=bare)

    def supports_batched_observation(self):
        kernel = self.molecular_kernel.compiled_kernel
        return bool(getattr(kernel, "supports_batched_observation", False))

    def prepare_through_last_interaction(
            self, interaction_times, interaction_intervals=None,
            runtime_context=None, *, pathway_identity="pathway",
            execution_plan_hash="compiled-plan",
            physical_experiment_hash="physical-experiment",
            pathway_prefactor=1.0+0.0j, coherence_sector="UNSPECIFIED",
            ket_lineage_hash="", bra_lineage_hash=""):
        """Prepare all Gaussian factors before the final observation edges.

        Capability is determined only from compiled graph structure and the
        backend protocol. Spectroscopy names are not inspected.
        """
        if not self.supports_batched_observation:
            raise ValueError(
                "compiled experiment does not support batched observation")
        interaction_times = tuple(float(x) for x in interaction_times)
        if len(interaction_times) != len(self.interaction_bindings):
            raise ValueError(
                "one physical time is required for every interaction")
        if any(right < left for left, right in zip(
                interaction_times, interaction_times[1:])):
            raise ValueError("interaction times must be causal and ordered")
        derived = tuple(
            right-left for left, right in zip(
                interaction_times, interaction_times[1:]))
        if interaction_intervals is None:
            interaction_intervals = derived
        interaction_intervals = tuple(float(x)
                                      for x in interaction_intervals)
        if interaction_intervals != derived:
            raise ValueError(
                "interaction intervals disagree with physical times")
        labels = tuple(label for label, _binding, _index
                       in self.interaction_bindings)
        if len(labels) != len(interaction_times):
            raise ValueError("compiled interval/interactions are inconsistent")
        times = {
            label: interval for label, interval
            in zip(labels[:-1], interaction_intervals)}
        # The final value is irrelevant to preparation because those edges are
        # excluded, but a positive authoritative placeholder keeps providers
        # that validate their time dictionary deterministic.
        times[labels[-1]] = 1.0
        runtime = runtime_context or self.molecular_kernel.runtime_context
        kernel = self.molecular_kernel.compiled_kernel
        static_factors, final_edges = kernel.prepare_observation_factors(
            runtime, times)
        final_labels = {edge.time_label for edge in final_edges}
        if final_labels != {labels[-1]}:
            raise ValueError(
                "structural final edge does not match TO_OBSERVATION interval")
        backend = PreparedJointGaussianGraph(
            tuple(static_factors), tuple(final_edges), labels[-1],
            kernel, runtime)
        ket = next(edge.surface for edge in final_edges
                   if edge.branch == "ket")
        bra = next(edge.surface for edge in final_edges
                   if edge.branch == "bra")
        prepared_hash = prepared_hash_payload(
            pathway_identity, execution_plan_hash,
            physical_experiment_hash, interaction_times,
            interaction_intervals, static_factors)
        return PreparedVibronicNode(
            "prepared-vibronic-node/v1", str(pathway_identity),
            str(execution_plan_hash), str(physical_experiment_hash),
            interaction_times, interaction_intervals,
            interaction_times[-1], str(ket), str(bra),
            str(ket_lineage_hash), str(bra_lineage_hash),
            str(coherence_sector),
            {"maximum_polynomial_order": max(
                (sum(factor.power for factor in term.coordinate_factors)
                 for term in kernel.algebra_terms), default=0)},
            {"determinant_convention": "production",
             "final_interval_label": labels[-1]},
            complex(pathway_prefactor),
            {"absolute": 0.0, "relative": 0.0},
            prepared_hash, "PreparedJointGaussianGraph", backend)

    def evaluate_observation_batch(
            self, prepared_node, observation_times=None, *,
            request=None, readout="emitted_dipole", damping_model=None):
        """Apply final propagation/readout to one observation-time block."""
        if request is None:
            request = DetectionBatchRequest(
                observation_times, requested_readout=readout,
                damping_model=damping_model)
        if request.requested_readout != "emitted_dipole":
            raise ValueError("unsupported batched readout")
        if prepared_node.backend_kind != "PreparedJointGaussianGraph":
            raise TypeError("unsupported prepared vibronic backend")
        backend = prepared_node._backend_payload
        if backend.compiled_kernel is not \
                self.molecular_kernel.compiled_kernel:
            raise ValueError("prepared node belongs to a different pathway")
        observations = request.observation_times_lab
        intervals = observations-prepared_node.last_interaction_time
        causal = intervals >= 0.0
        modes = tuple(
            "CAUSALLY_MASKED" if tau < 0 else
            ("IDENTITY" if tau == 0 else "HARMONIC")
            for tau in intervals)
        values = [None]*observations.size
        for index, tau in enumerate(intervals):
            if tau < 0:
                continue
            times = {
                label: interval for label, interval
                in zip(
                    tuple(label for label, _binding, _index
                          in self.interaction_bindings)[:-1],
                    prepared_node.interaction_intervals)}
            times[backend.interval_label] = float(tau)
            if tau == 0:
                # Reuse the validated exact direct-readout alias path.
                raw = self.molecular_kernel.compiled_kernel.evaluate(
                    backend.runtime_context, times)
            else:
                raw = backend.compiled_kernel.evaluate_prepared_observation(
                    backend.runtime_context, backend.static_factors,
                    backend.final_edges, times)
            molecular = raw[self.molecular_response.output_id]
            values[index] = contract_pathway_tensor(molecular, self)
        template = next((np.asarray(value) for value in values
                         if value is not None), np.asarray(0j))
        response = np.stack([
            np.zeros_like(template, dtype=complex)
            if value is None else np.asarray(value, dtype=complex)
            for value in values])
        damping = damping_values(
            request.damping_model, prepared_node.coherence_sector,
            np.maximum(intervals, 0.0))
        response = response*damping.reshape(
            (damping.size,)+(1,)*(response.ndim-1))
        response = response*prepared_node.field_independent_pathway_prefactors
        uncertainty = np.full(
            observations.shape,
            float(prepared_node.numerical_uncertainty_metadata.get(
                "absolute", 0.0)))
        uncertainty[~causal] = 0.0
        semantics = {
            "object_type": request.response_object_type,
            "time_coordinate_type": request.time_coordinate_type,
            "domain": "TIME", "carrier_status": "CARRIER_NOT_APPLIED",
            "lo_status": "PRE_LO",
            "physical_experiment_hash":
                prepared_node.physical_experiment_hash,
            "pathway_identity": prepared_node.pathway_identity,
            "prepared_object_hash": prepared_node.prepared_object_hash,
            "observation_time_block_id":
                request.observation_time_block_id,
        }
        return DetectionBatchResult(
            observations, causal, response, modes, uncertainty,
            prepared_node.prepared_object_hash, semantics)

    def evaluate_prepared_observation(
            self, prepared_node, observation_time, **kwargs):
        """Scalar convenience wrapper around the generic batch protocol."""
        result = self.evaluate_observation_batch(
            prepared_node, [observation_time], **kwargs)
        return result.response[0]

    def evaluate_observation_blocks(
            self, prepared_node, observation_times, *, batch_size=16,
            readout="emitted_dipole", damping_model=None):
        """Evaluate bounded observation blocks and concatenate compact results."""
        observation_times = np.asarray(observation_times, dtype=float)
        if observation_times.ndim != 1:
            raise ValueError("observation times must be one-dimensional")
        if int(batch_size) < 1:
            raise ValueError("batch_size must be positive")
        blocks = []
        for start in range(0, observation_times.size, int(batch_size)):
            stop = min(start+int(batch_size), observation_times.size)
            request = DetectionBatchRequest(
                observation_times[start:stop],
                observation_time_block_id=f"{start}:{stop}",
                requested_readout=readout, damping_model=damping_model)
            blocks.append(self.evaluate_observation_batch(
                prepared_node, request=request))
        if not blocks:
            request = DetectionBatchRequest(
                np.asarray([], dtype=float),
                observation_time_block_id="0:0",
                requested_readout=readout, damping_model=damping_model)
            return DetectionBatchResult(
                request.observation_times_lab, np.asarray([], dtype=bool),
                np.asarray([], dtype=complex), (), np.asarray([], dtype=float),
                prepared_node.prepared_object_hash, {
                    "object_type": request.response_object_type,
                    "time_coordinate_type": request.time_coordinate_type})
        return DetectionBatchResult(
            np.concatenate([block.observation_times_lab for block in blocks]),
            np.concatenate([block.valid_causal_mask for block in blocks]),
            np.concatenate([block.response for block in blocks], axis=0),
            tuple(mode for block in blocks
                  for mode in block.propagation_modes),
            np.concatenate([block.numerical_uncertainty for block in blocks]),
            prepared_node.prepared_object_hash,
            {**blocks[0].response_semantics,
             "observation_time_block_id": "concatenated"})

    def finite_pulse_domain_signature(
            self, *, support_sigma=10., inner_orders=(72, 64)):
        return pulse_domain_signature(
            self.interaction_bindings, self.fields,
            support_sigma=support_sigma, inner_orders=inner_orders)

    def build_finite_pulse_quadrature_rule(
            self, *, outer_order, inner_orders=(72, 64),
            support_sigma=10., causal_switch_points=()):
        signature = self.finite_pulse_domain_signature(
            support_sigma=support_sigma, inner_orders=inner_orders)
        return build_finite_pulse_rule(
            signature, outer_order=outer_order,
            causal_switch_points=causal_switch_points)

    def evaluate_finite_pulse_observation_batch(
            self, quadrature_rule, observation_times, *, batch_size=16,
            pathway_identity="pathway", execution_plan_hash="compiled-plan",
            physical_experiment_hash="physical-experiment",
            pathway_prefactor=1.0+0.0j, coherence_sector="UNSPECIFIED",
            damping_model=None, trace=None):
        """Stream every pulse node once across all observation-time blocks."""
        observations = np.asarray(observation_times, dtype=float)
        if observations.ndim != 1:
            raise ValueError("observation times must be one-dimensional")
        if int(batch_size) < 1:
            raise ValueError("batch_size must be positive")
        response = np.zeros(observations.shape, dtype=complex)
        uncertainty = np.zeros(observations.shape, dtype=float)
        preparation_count = physical_count = 0
        harmonic_count = identity_count = masked_count = 0
        for node in iter_finite_pulse_nodes(
                quadrature_rule, self.interaction_bindings, self.fields):
            physical_count += 1
            prepared = self.prepare_through_last_interaction(
                (node.t1, node.t2, node.t3),
                interaction_intervals=node.interaction_intervals,
                pathway_identity=pathway_identity,
                execution_plan_hash=execution_plan_hash,
                physical_experiment_hash=physical_experiment_hash,
                pathway_prefactor=pathway_prefactor,
                coherence_sector=coherence_sector)
            preparation_count += 1
            alpha = (
                node.quadrature_weight*node.jacobian*node.field_product)
            for start in range(0, observations.size, int(batch_size)):
                stop = min(start+int(batch_size), observations.size)
                request = DetectionBatchRequest(
                    observations[start:stop],
                    observation_time_block_id=f"{start}:{stop}",
                    damping_model=damping_model)
                detected = self.evaluate_observation_batch(
                    prepared, request=request)
                response[start:stop] += alpha*detected.response
                uncertainty[start:stop] += (
                    abs(alpha)*detected.numerical_uncertainty)
                harmonic_count += sum(
                    mode == "HARMONIC"
                    for mode in detected.propagation_modes)
                identity_count += sum(
                    mode == "IDENTITY"
                    for mode in detected.propagation_modes)
                masked_count += sum(
                    mode == "CAUSALLY_MASKED"
                    for mode in detected.propagation_modes)
            if trace is not None:
                trace({
                    "node_index": node.node_index,
                    "prepared_object_hash": prepared.prepared_object_hash,
                    "quadrature_weight": node.quadrature_weight,
                    "field_product": node.field_product})
        if preparation_count != physical_count:
            raise RuntimeError(
                "prepared-node count differs from physical pulse-node count")
        semantics = {
            "object_type": "RAW_MOLECULAR_POLARIZATION",
            "time_coordinate_type": "LAB_TIME",
            "domain": "TIME", "carrier_status": "CARRIER_NOT_APPLIED",
            "lo_status": "PRE_LO",
            "physical_experiment_hash": physical_experiment_hash,
            "pathway_identity": pathway_identity,
            "pulse_domain_signature_hash":
                quadrature_rule.pulse_domain_signature.signature_hash,
            "quadrature_rule_hash": quadrature_rule.node_set_hash}
        return FinitePulseBatchResult(
            observations, response, uncertainty, semantics,
            quadrature_rule.pulse_domain_signature.signature_hash,
            quadrature_rule.node_set_hash, preparation_count,
            physical_count, harmonic_count, identity_count, masked_count,
            int(batch_size))

    def detect(self, polarization, detection_id, observation_grid=None):
        return detect(
            polarization,
            self.detections[detection_id],
            self.fields,
            observation_grid,
        )

    def debug_dump(self):
        return {
            "fields": dict(self.fields),
            "interaction_bindings": self.interaction_bindings,
            "molecular_output_indices": self.output_indices,
            "polarization_spec": self.polarization_spec,
            "detections": dict(self.detections),
        }


def _interaction_cartesian_index(interaction):
    for term in interaction.expansion_terms:
        for factor in term.coefficient_factors:
            if factor.indices:
                return factor.indices[0]
    return None
