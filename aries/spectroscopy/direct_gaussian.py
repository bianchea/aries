"""Direct Gaussian graph lowering for spectroscopy-neutral kernels.

Constructs Gaussian graph specifications (AmplitudePathSpec, LiouvillePathSpec)
directly from typed molecular models and response programs.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ..gaussian.model import (
    normalized_projection_expansion_terms,
    operator_terms,
    projection_frequencies, projection_coordinate_map,
    retarget_terms,
    typed_field_specs,
    typed_model_components,
)
from ..gaussian.runtime import (
    MolecularKernel,
    build_runtime_context,
)
from ..internal_gaussian_kernel import (
    AmplitudePathSpec,
    ApproximationSpec,
    BoundarySpec,
    Branch,
    InteractionSpec,
    LiouvilleBoundarySpec,
    LiouvilleInteractionSpec,
    LiouvilleIntervalSpec,
    LiouvillePathSpec,
    LiouvilleReadoutSpec,
    OutputSpec,
    PropagationSpec,
    compile_kernel,
)
from ..kernel_semantics import (
    InteractionPrefactorPolicy,
    KernelSemantic,
    semantic_hash,
)
from ..fields import FieldComponent, InteractionFieldBinding
from ..response.ensemble import CompiledPathway
from ..response.experiment import (
    CompiledExperiment,
    MolecularResponseSpec,
    _interaction_cartesian_index,
)
from ..response.program import canonical_vibrational_occupations


def _normalized_field_values(field):
    """Translate bound field to generic FieldSpec value dictionary."""
    raw = dict(field.values)
    result = {}
    representation = raw.get("representation", raw.get("kind", "")).lower()
    result["kind"] = {
        "gaussian_pulse": "gaussian",
        "continuous_wave": "monochromatic",
        "cw": "monochromatic",
    }.get(
        representation,
        representation
        or (
            "gaussian"
            if "width" in raw or "fwhm_fs" in raw
            else "impulsive"
        ),
    )
    aliases = {
        "carrier_frequency": "carrier_frequency",
        "frequency_unit": "frequency_unit",
        "center": "center",
        "width": "width",
        "time_unit": "time_unit",
        "phase": "phase",
        "polarization": "polarization",
        "polarization_real": "polarization_real",
        "polarization_imag": "polarization_imag",
        "outside_grid": "outside_grid",
        "time_grid": "time_grid",
        "positive_component": "positive_component",
        "negative_component": "negative_component",
    }
    for source, target in aliases.items():
        if source in raw:
            result[target] = raw[source]
    if "carrier_cm-1" in raw:
        result["carrier_frequency"] = raw["carrier_cm-1"]
        result["frequency_unit"] = "cm-1"
    if "center_fs" in raw:
        result["center"] = raw["center_fs"]
        result["time_unit"] = "fs"
    if "fwhm_fs" in raw:
        result["width"] = float(raw["fwhm_fs"]) / (2 * np.sqrt(2 * np.log(2)))
        result["time_unit"] = "fs"
    amplitude = complex(raw.get("amplitude", 1.0))
    result["amplitude_real"] = repr(float(amplitude.real))
    result["amplitude_imag"] = repr(float(amplitude.imag))
    return {key: str(value) for key, value in result.items()}


def projected_output_indices(plan, model):
    """Free optical slots in readout-to-input contraction order."""
    return tuple(dict.fromkeys(
        slot for use in reversed(plan.properties)
        for slot in model.property(use.property_name).optical_tensor_slots))


def direct_compile_projected_chain(plan, molecular_model, final_quanta=None,
                                   time_labels=None, output_indices=None):
    """Lower every declared operator and interval to a Hilbert Gaussian graph."""
    surfaces, operators, coefficients = typed_model_components(molecular_model)
    if len(plan.states) != len(plan.properties) + 1:
        raise ValueError("amplitude states must delimit every operator")
    if len(plan.intervals) != max(0, len(plan.properties) - 1):
        raise ValueError("each pair of consecutive operators needs an interval")
    nodes = tuple(f"node_{index}" for index in range(len(plan.properties)))
    labels = tuple(time_labels or (
        "tau" if len(plan.intervals) == 1 else f"tau_{index}"
        for index in range(len(plan.intervals))))
    def boundary(name, node, state, quanta, ground=False):
        qmap = (dict(quanta) if isinstance(quanta, Mapping) else
                {f"mode_{index}": int(value) for index, value in enumerate(quanta)})
        if ground and not any(qmap.values()):
            return BoundarySpec(name, node, state.surface, kind="ground")
        coordinate_map=(projection_coordinate_map(name,surfaces[state.surface],state.surface,coefficients)
                        if any(qmap.values()) else None)
        return BoundarySpec(
            name, node, state.surface, kind="projected",
            data={"quanta": qmap, "normalized": True},
            expansion_terms=normalized_projection_expansion_terms(
                name, node, state.surface, qmap,
                projection_frequencies(surfaces[state.surface], state.surface),
                coefficients,coordinate_map=coordinate_map), branch="ket", conjugate=False)
    initial = plan.states[0]
    final = plan.states[-1]
    assignments = (plan.boundaries[final.boundary] if final_quanta is None
                   else final_quanta)
    boundaries = (boundary("initial", nodes[0], initial,
                           plan.boundaries[initial.boundary], ground=True),
                  boundary("final", nodes[-1], final, assignments))
    interactions = []
    for index, (node, use) in enumerate(zip(nodes, plan.properties)):
        op = operators[use.property_name]
        order = int(op.get("expansion_order") or 0)
        # Stable local namespaces are generic graph identities. The terminal
        # namespace preserves compatibility with merged projected heads.
        name = "outgoing" if index == len(nodes) - 1 and plan.intervals else f"i{index}"
        interactions.append(InteractionSpec(
            name, node, use.property_name,
            retarget_terms(operator_terms(use.property_name, node, op, order),
                           node, node, slot_namespace=name), field_refs=()))
    propagations = tuple(PropagationSpec(
        f"edge_{index}", nodes[index], nodes[index + 1],
        interval.active_state.surface, labels[index], conjugate=False,
        data={"time_action": "keep"})
        for index, interval in enumerate(plan.intervals))
    output = OutputSpec("projected_amplitude",
                        projected_output_indices(plan, molecular_model) if output_indices is None
                        else tuple(output_indices))
    path = AmplitudePathSpec(nodes=nodes, propagations=propagations,
                             boundaries=boundaries, interactions=tuple(interactions),
                             lasers=(), output=output, approximation=ApproximationSpec())
    compiled = compile_kernel(path)
    runtime = build_runtime_context(surfaces, coefficients)
    object.__setattr__(runtime, "phase_tracking", False)
    molecular = MolecularKernel(compiled, runtime, ())
    return CompiledExperiment(molecular, {}, (), MolecularResponseSpec(output.output_id), None, {})


def direct_compile_projected_outputs(plan, molecular_model):
    """Share Gaussian algebra and moments across arbitrary final projections."""
    from ..internal_gaussian_kernel import merge_compiled_output_kernels
    assignments = plan.output_assignments or (plan.boundaries[plan.states[-1].boundary],)
    heads = tuple(direct_compile_projected_chain(plan, molecular_model, assignment)
                  for assignment in assignments)
    if len(heads) == 1:
        return heads[0]
    slot_maps = tuple({f"mode_{mode}": f"projection_{index}"
                       for index, mode in enumerate(
                           mode for mode, quanta in enumerate(assignment) if quanta)}
                      for assignment in assignments)
    merged, coefficients, diagnostics = merge_compiled_output_kernels(
        tuple(head.molecular_kernel.compiled_kernel for head in heads),
        tuple(head.molecular_kernel.runtime_context for head in heads),
        tuple(f"output_{index:03d}" for index in range(len(heads))),
        model_identity=molecular_model.semantic_hash, projection_slot_maps=slot_maps)
    molecular = heads[0].molecular_kernel
    molecular.compiled_kernel = merged
    molecular.runtime_context.coefficients = coefficients
    merged.contraction_planner.bind(coefficients,molecular.runtime_context.n_modes)
    molecular.multi_output_diagnostics = diagnostics
    heads[0].multi_output_diagnostics = diagnostics
    return heads[0]


def direct_compile_response_pathway(
    bound_program,
    bound_channel,
    symbolic_path,
    policy: InteractionPrefactorPolicy = InteractionPrefactorPolicy.EMBED_LIOUVILLE_PREFACTORS,
) -> CompiledPathway:
    """Compile one symbolic response pathway directly into a CompiledPathway."""
    policy = InteractionPrefactorPolicy(policy)
    molecule = bound_program.molecular_model
    model = getattr(molecule, "backend_model", molecule)
    if model is None:
        raise ValueError("pathway compilation requires a typed MolecularModel")

    surfaces, operators, coefficients = typed_model_components(model)
    initial_ket, initial_bra = symbolic_path.state_pair_history[0]
    initial_boundary = LiouvilleBoundarySpec(
        "initial", 0, 0, str(initial_ket), str(initial_bra), "reference", "pure_product"
    )

    intervals = []
    for i, action in enumerate(symbolic_path.actions):
        ket_after, bra_after = symbolic_path.state_pair_history[i + 1]
        intervals.append(
            LiouvilleIntervalSpec(
                f"t{i + 1}", f"t{i + 1}", str(ket_after), str(bra_after)
            )
        )

    embed = (policy is InteractionPrefactorPolicy.EMBED_LIOUVILLE_PREFACTORS)
    interactions = []
    interaction_operators = []
    for i, action in enumerate(symbolic_path.actions):
        branch = Branch(action.branch)
        op_id = action.operator_role
        # Property slots are local to each occurrence, including repeated
        # operators. Identical labels must never trace distinct optical axes.
        operator = dict(operators[op_id], output_indices=tuple(
            f"interaction_{i}_slot_{slot}" for slot in range(len(operators[op_id]["output_indices"]))))
        interaction_operators.append(operator)
        order = int(operator.get("expansion_order") or 0)
        raw_node = f"{branch.value}_n{i}"
        terms = retarget_terms(
            operator_terms(op_id, raw_node, operator, order),
            raw_node,
            raw_node,
            # An algebraic bra action rho O already consumes the ordered
            # matrix element |before_bra><after_bra|. Only a property supplied
            # in the opposite, wavefunction direction needs conjugation.
            conjugate=(branch == Branch.BRA and
                (model.property(op_id).source_surface, model.property(op_id).target_surface) ==
                (action.from_surface_role, action.to_surface_role) and
                action.from_surface_role != action.to_surface_role),
            branch=branch.value,
            slot_namespace=f"i{i}",
        )
        field_role = action.field_role
        observation = action.coupling_law == "dipole_observation"
        component = None if observation else FieldComponent(action.field_component)
        extra_prefactor = (0 + 1j) if embed and not observation else (1 + 0j)
        interactions.append(
            LiouvilleInteractionSpec(
                f"i{i}",
                i,
                i,
                branch,
                op_id,
                terms,
                action.from_surface_role,
                action.to_surface_role,
                () if observation else (field_role,),
                component,
                extra_prefactor,
            )
        )

    channel_def = bound_program.definition.channels[bound_channel.symbolic.name]
    readout_op_id = channel_def.readout_operator_role
    shared_node = "trace_signal"
    readout_operator = dict(operators[readout_op_id], output_indices=tuple(
        f"readout_slot_{slot}" for slot in range(len(operators[readout_op_id]["output_indices"]))))
    order = int(readout_operator.get("expansion_order") or 0)
    property_expansion_order = max(
        [order, *(int(operators[action.operator_role].get("expansion_order") or 0)
                  for action in symbolic_path.actions)])
    terms = retarget_terms(
        operator_terms(readout_op_id, shared_node, readout_operator, order),
        shared_node,
        shared_node,
        branch=Branch.KET.value,
        slot_namespace="readout_signal",
    )
    final_ket, final_bra = symbolic_path.state_pair_history[-1]
    n = len(symbolic_path.actions)
    readout_spec = LiouvilleReadoutSpec(
        "signal",
        n,
        n,
        readout_op_id,
        terms,
        str(final_ket),
        str(final_bra),
        "reference",
    )

    optical_indices = tuple(label for operator in (readout_operator, *interaction_operators)
                            for label in operator["output_indices"])
    output_spec = OutputSpec("molecular", tuple(optical_indices))

    backend_fields = {
        slot: _normalized_field_values(bound_channel.fields_by_slot[slot])
        for slot in bound_channel.fields_by_slot
    }
    field_specs = typed_field_specs(backend_fields)
    fields_map = {item.field_id: item for item in field_specs}

    polarization_bindings = []
    for action, operator in zip(symbolic_path.actions, interaction_operators):
        if action.coupling_law == "dipole_observation":
            continue
        labels = operator["output_indices"]
        factors = action.field_factors or ((action.field_role, action.field_component),)
        if labels and len(factors) > len(labels):
            raise ValueError(
                f"property {action.operator_role!r} has fewer optical slots than its coupling consumes"
            )
        for index, factor in enumerate(factors):
            polarization_bindings.append((
                InteractionFieldBinding(
                    factor[0],
                    FieldComponent(factor[1]),
                ),
                labels[index] if labels else None,
            ))
    readout_labels = readout_operator["output_indices"]
    readout_factors = bound_channel.symbolic.readout_field_factors
    if readout_labels and len(readout_factors) > len(readout_labels):
        raise ValueError("readout property has fewer optical slots than fields")
    selected_readout_labels = (
        readout_labels[-len(readout_factors):] if readout_factors else ()
    )
    for index, factor in enumerate(readout_factors):
        polarization_bindings.append((
            InteractionFieldBinding(
                factor[0],
                FieldComponent(factor[1]),
            ),
            selected_readout_labels[index] if selected_readout_labels else None,
        ))
    from .optical_contraction import bind_cartesian_response
    raw_correlation = bound_program.experiment.geometry.get("raw_correlation", False)
    optical_contraction = (None if raw_correlation else bind_cartesian_response(
        optical_indices, readout_labels, polarization_bindings,
        fields_map, bound_program.experiment.geometry))


    path_spec = LiouvillePathSpec(
        str(initial_ket),
        str(initial_bra),
        tuple(intervals),
        tuple(interactions),
        initial_boundary,
        (readout_spec,),
        field_specs,
        output=output_spec,
        approximation=ApproximationSpec(),
    )

    compiled_kernel = compile_kernel(path_spec)
    runtime_ctx = build_runtime_context(surfaces, coefficients)
    mol_kernel = MolecularKernel(compiled_kernel, runtime_ctx, field_specs=field_specs)

    bindings = []
    for i, action in enumerate(symbolic_path.actions):
        if action.coupling_law == "dipole_observation":
            continue
        binding = InteractionFieldBinding(
            action.field_role, FieldComponent(action.field_component)
        )
        cartesian_idx = _interaction_cartesian_index(path_spec.interactions[i])
        bindings.append((intervals[i].time_label, binding, cartesian_idx))

    pathway_sum = getattr(bound_program.definition, "pathway_sum", "coherent")
    mol_spec = MolecularResponseSpec(
        "molecular",
        keep_pathways=True,
        pathway_sum=pathway_sum,
        keep_readout_cartesian_index=True,
        keep_interaction_cartesian_indices=True,
    )
    experiment = CompiledExperiment(
        mol_kernel, fields_map, tuple(bindings), mol_spec, None, {}
    )

    semantic = (
        KernelSemantic.PREFACTORED_PATHWAY_KERNEL
        if policy is InteractionPrefactorPolicy.EMBED_LIOUVILLE_PREFACTORS
        else KernelSemantic.BARE_UNITARY_OVERLAP
    )
    experiment.kernel_semantic = semantic
    experiment.interaction_prefactor_policy = policy
    experiment.kernel_semantic_hash = semantic_hash(semantic, policy)

    experiment.field_monomials = tuple(
        tuple((factor[0], factor[1]) for factor in (action.field_factors or (() if action.coupling_law == "dipole_observation" else ((action.field_role, action.field_component),))))
        for action in symbolic_path.actions
    )
    experiment.vertex_coupling_prefactors = tuple(
        1 + 0j for _ in symbolic_path.actions
    )
    experiment.readout_field_factors = tuple(
        (factor[0], factor[1])
        for factor in bound_channel.symbolic.readout_field_factors
    )
    experiment.readout_coupling_prefactor = 1 + 0j
    experiment.pathway_prefactor = symbolic_path.liouville_prefactor

    experiment.optical_field_bindings = tuple(polarization_bindings)
    experiment.response_optical_contraction = optical_contraction
    if raw_correlation:
        experiment.correlation_indices = tuple(label
            for action, operator in zip(symbolic_path.actions, interaction_operators)
            if action.coupling_law == "dipole_observation"
            for label in operator["output_indices"]) + tuple(readout_labels)

    pathway_prefactor = (1 + 0j) if embed else symbolic_path.liouville_prefactor
    if embed:
        bare_pathway = direct_compile_response_pathway(
            bound_program,
            bound_channel,
            symbolic_path,
            policy=InteractionPrefactorPolicy.OMIT_LIOUVILLE_PREFACTORS,
        )
        experiment._bare_overlap_experiment = bare_pathway.experiment
        experiment.pathway_prefactor = symbolic_path.liouville_prefactor

    ordering = tuple(action.field_role for action in symbolic_path.actions)
    branch_identity = ",".join(action.branch for action in symbolic_path.actions)
    field_signature = tuple(
        (i, action.field_role, action.field_component)
        for i, action in enumerate(symbolic_path.actions)
        if action.coupling_law != "dipole_observation"
    )
    state_sequence = tuple((x[0], x[1]) for x in symbolic_path.state_pair_history)
    readout_sig = (readout_op_id, bound_channel.symbolic.readout_kind)

    return CompiledPathway(
        symbolic_path.pathway_id,
        experiment,
        ordering,
        pathway_prefactor,
        branch_identity,
        field_signature=field_signature,
        state_sequence=state_sequence,
        readout_signature=readout_sig,
        property_expansion_order=property_expansion_order,
    )


def liouville_branch_prefactor(branches):
    """Return the generic nested-commutator factor ``i**n (-1)**N_R``."""
    normalized = tuple(
        getattr(branch, "value", branch).lower() for branch in branches
    )
    if any(branch not in {"ket", "bra"} for branch in normalized):
        raise ValueError("Liouville branches must be ket or bra")
    return (1j ** len(normalized)) * ((-1) ** normalized.count("bra"))


__all__ = (
    "direct_compile_projected_chain",
    "direct_compile_projected_outputs",
    "direct_compile_response_pathway",
    "liouville_branch_prefactor",
)
