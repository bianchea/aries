"""Lightweight symbolic branch-state lineage for vibronic density paths."""

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json


def _hash(value):
    payload=json.dumps(value,sort_keys=True,separators=(",",":"),
                       default=lambda x:asdict(x)).encode()
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class PolynomialSignature:
    total_degree: int
    degree_per_mode: tuple
    mode_indices: tuple
    operator_derivative_id: str
    canonical_polynomial_hash: str

    def __post_init__(self):
        if self.total_degree < 0:
            raise ValueError("polynomial degree must be nonnegative")
        if not self.operator_derivative_id or not self.canonical_polynomial_hash:
            raise ValueError("polynomial signature requires derivative id and canonical hash")

    @classmethod
    def condon(cls,operator_id):
        return cls(0,(),(),str(operator_id),_hash(("condon",str(operator_id))))


@dataclass(frozen=True)
class ProjectionSignature:
    kind: str = "unprojected"
    quantum_labels: tuple = ()


@dataclass(frozen=True)
class OperatorHistoryEntry:
    interaction_index: int
    branch: str
    operator_id: str
    field_id: str
    field_component: str
    source_surface: str
    target_surface: str
    polynomial_signature: PolynomialSignature
    tensor_component: str = ""
    adjoint: bool = False
    multiplication_side: str = "left"


@dataclass(frozen=True)
class VibronicBranchState:
    electronic_surface: str
    initial_state_id: str
    gaussian_packet_lineage: tuple
    ordered_operator_history: tuple
    polynomial_signature: PolynomialSignature
    projection_signature: ProjectionSignature
    lineage_hash: str = ""

    def __post_init__(self):
        if not self.electronic_surface or not self.initial_state_id:
            raise ValueError("branch state requires electronic surface and initial state")
        if not self.gaussian_packet_lineage:
            raise ValueError("branch state requires packet lineage")
        expected=self.calculate_hash()
        if self.lineage_hash and self.lineage_hash != expected:
            raise ValueError("mismatched vibronic lineage hash")
        object.__setattr__(self,"lineage_hash",expected)

    def calculate_hash(self):
        return _hash({
          "electronic_surface":self.electronic_surface,
          "initial_state_id":self.initial_state_id,
          "gaussian_packet_lineage":self.gaussian_packet_lineage,
          "ordered_operator_history":self.ordered_operator_history,
          "polynomial_signature":self.polynomial_signature,
          "projection_signature":self.projection_signature})

    @classmethod
    def initial(cls,surface,state_id="diagonal_initial"):
        polynomial=PolynomialSignature.condon("initial")
        return cls(str(surface),str(state_id),(("initial",str(state_id),str(surface)),),
                   (),polynomial,ProjectionSignature())

    def apply_interaction(self,event,polynomial_signature=None,tensor_component=""):
        polynomial=polynomial_signature or PolynomialSignature.condon(event.operator_role)
        entry=OperatorHistoryEntry(
          event.chronological_slot,event.branch,event.operator_role,event.field_id,
          event.field_component,event.state_before,event.state_after,polynomial,
          tensor_component,event.branch=="bra",
          "right" if event.branch=="bra" else "left")
        node=("interaction",event.chronological_slot,event.branch,event.operator_role,
              event.field_id,event.field_component,event.state_before,event.state_after,
              polynomial.canonical_polynomial_hash)
        return VibronicBranchState(
          event.state_after,self.initial_state_id,self.gaussian_packet_lineage+(node,),
          self.ordered_operator_history+(entry,),polynomial,
          self.projection_signature)

    def propagate(self,interval_id,surface,propagator_type="harmonic_gaussian"):
        node=("propagation",str(interval_id),str(surface),str(propagator_type))
        return VibronicBranchState(
          str(surface),self.initial_state_id,self.gaussian_packet_lineage+(node,),
          self.ordered_operator_history,self.polynomial_signature,
          self.projection_signature)

    def to_dict(self):
        return asdict(self)


class VibronicCoherenceSector(str,Enum):
    POPULATION_LIKE="population_like"
    ELECTRONIC_COHERENCE="electronic_coherence"
    GROUND_VIBRATIONAL_WAVEPACKET_COHERENCE="ground_vibrational_wavepacket_coherence"
    EXCITED_VIBRATIONAL_WAVEPACKET_COHERENCE="excited_vibrational_wavepacket_coherence"
    UNRESOLVED="unresolved"


def equivalence_diagnostic(left,right):
    fields={
      "same_electronic_surface":left.electronic_surface==right.electronic_surface,
      "same_initial_state":left.initial_state_id==right.initial_state_id,
      "same_gaussian_lineage":left.gaussian_packet_lineage==right.gaussian_packet_lineage,
      "same_operator_history":left.ordered_operator_history==right.ordered_operator_history,
      "same_polynomial_signature":left.polynomial_signature==right.polynomial_signature,
      "same_projection":left.projection_signature==right.projection_signature}
    fields["equivalent"]=all(fields.values())
    return fields


def is_vibronically_equivalent(left,right):
    return equivalence_diagnostic(left,right)["equivalent"]


def classify_coherence(ket_state,bra_state,ground_surface):
    if ket_state is None or bra_state is None:
        return VibronicCoherenceSector.UNRESOLVED,{"reason":"missing branch state"}
    diagnostic=equivalence_diagnostic(ket_state,bra_state)
    if ket_state.electronic_surface != bra_state.electronic_surface:
        sector=VibronicCoherenceSector.ELECTRONIC_COHERENCE
    elif diagnostic["equivalent"]:
        sector=VibronicCoherenceSector.POPULATION_LIKE
    elif ket_state.electronic_surface == ground_surface:
        sector=VibronicCoherenceSector.GROUND_VIBRATIONAL_WAVEPACKET_COHERENCE
    else:
        sector=VibronicCoherenceSector.EXCITED_VIBRATIONAL_WAVEPACKET_COHERENCE
    return sector,diagnostic
