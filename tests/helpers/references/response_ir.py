"""Serializable common response-term IR compiled from accepted pathways."""

from dataclasses import asdict, dataclass
import json

from aries.spectroscopy.carrier_expression import parse_carrier_expression
from .vibronic_state import (PolynomialSignature, VibronicBranchState)


@dataclass(frozen=True)
class InteractionEvent:
    occurrence_id: str
    chronological_slot: int
    field_id: str
    field_role: str
    branch: str
    field_component: str
    operator_role: str
    transition_id: str
    state_before: str
    state_after: str
    field_factors: tuple = ()
    coupling_law: str = "electric_dipole_rwa"


@dataclass(frozen=True)
class ResponseTerm:
    term_id: str
    perturbative_order: int
    algebraic_prefactor: complex
    interactions: tuple
    state_history: tuple
    propagation_surfaces: tuple
    interval_symbols: tuple
    wavevector_signature: tuple
    requested_phase_matching: tuple
    carrier_frequency_signature: tuple
    output_role: str
    final_coherence: tuple
    tensor_free_indices: tuple
    provenance: tuple
    branch_state_history: tuple = ()
    applied_field_degree: int = 0
    interaction_count: int = 0

    def to_dict(self):
        data = asdict(self)
        data["algebraic_prefactor"] = [self.algebraic_prefactor.real,
                                        self.algebraic_prefactor.imag]
        return data


def response_term_from_pathway(bound, pathway):
    events = tuple(InteractionEvent(
        action.occurrence.occurrence_id, index, bound.fields[action.occurrence.field_role].object_id,
        action.occurrence.field_role, action.choice.branch.value,
        action.occurrence.component.value, action.occurrence.operator_role,
        action.transition_id, action.from_surface, action.to_surface,
        tuple((bound.fields[factor.field_role].object_id, factor.field_role,
               factor.component.value)
              for factor in action.occurrence.field_factors),
        action.occurrence.coupling_law)
        for index, action in enumerate(pathway.actions))
    wavevector = tuple(
        (1 if factor.component.value == "positive" else -1,
         bound.fields[factor.field_role].values.get(
             "wavevector_label", factor.field_role))
        for action in pathway.actions for factor in action.occurrence.field_factors)
    carrier = parse_carrier_expression(bound.channel.carrier_expression)
    history = tuple((state.ket, state.bra) for state in pathway.state_history)
    initial_id=("diagonal:%s" % history[0][0] if history[0][0] == history[0][1]
                else "offdiagonal:%s:%s" % history[0])
    ket=VibronicBranchState.initial(history[0][0],initial_id)
    bra=VibronicBranchState.initial(history[0][1],initial_id)
    branch_history=[(ket,bra)]
    for index,(action,event) in enumerate(zip(pathway.actions,events),1):
        values=bound.operators[action.occurrence.operator_role].values
        signature=_operator_polynomial_signature(
            action.occurrence.operator_role,values)
        if event.branch == "ket":
            ket = ket.apply_interaction(event, signature)
        else:
            bra = bra.apply_interaction(event, signature)
        ket=ket.propagate("t%d" % index,history[index][0])
        bra=bra.propagate("t%d" % index,history[index][1])
        branch_history.append((ket,bra))
    return ResponseTerm(
        pathway.pathway_id, len(events), pathway.prefactor, events, history,
        history[1:], tuple("t%d" % (i + 1) for i in range(len(events))),
        wavevector, (parse_carrier_expression(bound.channel.phase_matching_expression)
                     if bound.channel.phase_matching_expression else ()),
        carrier, pathway.output_role, history[-1], (),
        (("spectroscopy", bound.spectroscopy.name), ("channel", bound.channel.name),
         ("generator", "unordered_occurrence_permutations")),
        tuple(branch_history), bound.channel.applied_field_degree,
        bound.channel.interaction_count)


def response_term_from_symbolic_pathway(bound, channel, pathway):
    events = tuple(
        InteractionEvent(
            action.occurrence_id,
            index,
            bound.experiment.fields[action.field_role].name if hasattr(bound.experiment.fields.get(action.field_role), "name") else action.field_role,
            action.field_role,
            action.branch,
            action.field_component,
            action.operator_role,
            f"{action.from_surface_role}->{action.to_surface_role}",
            action.from_surface_role,
            action.to_surface_role,
            tuple(
                (bound.experiment.fields[role].name if hasattr(bound.experiment.fields.get(role), "name") else role, role, comp)
                for role, comp in action.field_factors
            ),
            action.coupling_law,
        )
        for index, action in enumerate(pathway.actions)
    )
    wavevector = tuple(
        (1 if comp == "positive" else -1, role)
        for action in pathway.actions
        for role, comp in action.field_factors
    )
    history = pathway.state_pair_history
    initial_id = (
        f"diagonal:{history[0][0]}" if history[0][0] == history[0][1]
        else f"offdiagonal:{history[0][0]}:{history[0][1]}"
    )
    ket = VibronicBranchState.initial(history[0][0], initial_id)
    bra = VibronicBranchState.initial(history[0][1], initial_id)
    branch_history = [(ket, bra)]
    for index, (action, event) in enumerate(zip(pathway.actions, events), 1):
        operator = bound.operators_by_role.get(action.operator_role)
        values = getattr(operator, "values", {}) if operator else {}
        signature = _operator_polynomial_signature(action.operator_role, values)
        if event.branch == "ket":
            ket = ket.apply_interaction(event, signature)
        else:
            bra = bra.apply_interaction(event, signature)
        ket = ket.propagate(f"t{index}", history[index][0])
        bra = bra.propagate(f"t{index}", history[index][1])
        branch_history.append((ket, bra))

    return ResponseTerm(
        pathway.pathway_id,
        len(events),
        pathway.liouville_prefactor,
        events,
        history,
        pathway.hamiltonian_sequence,
        tuple(f"t{i + 1}" for i in range(len(events))),
        wavevector,
        (),
        channel.symbolic.derived_frequency_signature,
        channel.symbolic.reference_field_role,
        history[-1],
        (),
        (("channel", channel.symbolic.name),),
        tuple(branch_history),
        channel.symbolic.applied_field_degree,
        channel.symbolic.interaction_count,
    )


def _operator_polynomial_signature(operator_role,values):
    terms=[]
    if values.get("fc") is not None:
        terms.append(("fc", 0, str(values.get("fc"))))
    if values.get("linear") is not None:
        terms.append(("linear", 1, str(values.get("linear"))))
    if values.get("quadratic") is not None:
        terms.append(("quadratic", 2, str(values.get("quadratic"))))
    if not terms:
        terms = [("declared", 0, str(operator_role))]
    degree=max(item[1] for item in terms)
    import hashlib
    import json
    digest=hashlib.sha256(json.dumps(terms,sort_keys=True).encode()).hexdigest()
    return PolynomialSignature(degree,(),(),str(operator_role),digest)


def inventory_to_json(bound, inventory, indent=2):
    data = {
        "spectroscopy": bound.spectroscopy.name,
        "channel": bound.channel.name,
        "pathway_sum": bound.spectroscopy.pathway_sum,
        "accepted": [response_term_from_pathway(bound, path).to_dict()
                     for path in inventory.accepted],
        "rejected": [{"actions": item.actions, "reason": item.reason}
                     for item in inventory.rejected],
    }
    return json.dumps(data, indent=indent) + "\n"
