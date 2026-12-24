"""Deterministic finite-pulse quadrature for batched observation times."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from typing import Iterator, Mapping, Tuple

import numpy as np

from .observation_separated import _field_support, _legendre_interval


def _canonical_hash(value):
    return sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        default=lambda item: (
            item.value if hasattr(item, "value") else str(item))
    ).encode()).hexdigest()


@dataclass(frozen=True)
class PulseDomainSignature:
    perturbative_order: int
    ordered_pulse_identities: Tuple[str, ...]
    field_component_sequence: Tuple[str, ...]
    pulse_support_intervals: Tuple[Tuple[float, float], ...]
    chronological_interaction_order: Tuple[str, ...]
    conditional_bound_formulas: Tuple[str, ...]
    piecewise_domain_switch_points: Tuple[float, ...]
    coordinate_definitions: Tuple[str, ...]
    jacobian_identity: str
    inner_quadrature_orders: Tuple[int, ...]
    schema_version: str = "pulse-domain-signature/v1"

    @property
    def signature_hash(self):
        return _canonical_hash(asdict(self))


@dataclass(frozen=True)
class FinitePulseQuadratureNode:
    node_index: int
    t1: float
    t2: float
    t3: float
    interaction_intervals: Tuple[float, ...]
    quadrature_weight: float
    jacobian: float
    field_values: Tuple[complex, ...]
    field_product: complex


@dataclass(frozen=True)
class FinitePulseQuadratureRule:
    pulse_domain_signature: PulseDomainSignature
    pathway_compatibility_class: str
    u3_piecewise_regions: Tuple[Tuple[float, float], ...]
    outer_order: int
    inner_orders: Tuple[int, int]
    jacobian_convention: str = "J=1"
    node_ordering: str = "region,u3,t2-subregion,t2,t1"
    source_derivation: str = "piecewise-absolute-chronological-gauss-legendre"
    schema_version: str = "finite-pulse-quadrature/v1"

    def __post_init__(self):
        if int(self.outer_order) < 1 or min(self.inner_orders) < 1:
            raise ValueError("quadrature orders must be positive")
        if self.pulse_domain_signature.inner_quadrature_orders != \
                tuple(self.inner_orders):
            raise ValueError("rule and pulse-domain inner orders disagree")

    @property
    def node_set_hash(self):
        return _canonical_hash({
            **asdict(self),
            "pulse_domain_signature":
                self.pulse_domain_signature.signature_hash})

    def to_dict(self):
        value = asdict(self)
        value["pulse_domain_signature_hash"] = \
            self.pulse_domain_signature.signature_hash
        value["node_set_hash"] = self.node_set_hash
        return value


@dataclass(frozen=True)
class FinitePulseBatchResult:
    observation_times_lab: np.ndarray
    response: np.ndarray
    numerical_uncertainty: np.ndarray
    response_semantics: Mapping
    pulse_domain_signature_hash: str
    quadrature_rule_hash: str
    preparation_count: int
    physical_node_count: int
    final_propagation_count: int
    identity_count: int
    causally_masked_count: int
    batch_size: int

    def __post_init__(self):
        times = np.array(self.observation_times_lab, dtype=float, copy=True)
        response = np.array(self.response, dtype=complex, copy=True)
        uncertainty = np.array(
            self.numerical_uncertainty, dtype=float, copy=True)
        if response.shape[0] != times.size:
            raise ValueError("response time axis mismatch")
        if uncertainty.shape != times.shape:
            raise ValueError("uncertainty time axis mismatch")
        for array in (times, response, uncertainty):
            array.setflags(write=False)
        object.__setattr__(self, "observation_times_lab", times)
        object.__setattr__(self, "response", response)
        object.__setattr__(self, "numerical_uncertainty", uncertainty)


def pulse_domain_signature(
        interaction_bindings, fields, *, support_sigma=10.,
        inner_orders=(72, 64)):
    bindings = tuple(interaction_bindings)
    supports = tuple(_field_support(
        fields[binding.field_id], support_sigma)
        for _label, binding, _index in bindings)
    switches = tuple(sorted(set(
        value for interval in supports for value in interval)))
    return PulseDomainSignature(
        len(bindings),
        tuple(binding.field_id for _label, binding, _index in bindings),
        tuple(binding.component.value
              for _label, binding, _index in bindings),
        supports,
        tuple(label for label, _binding, _index in bindings),
        (
            "t2 in [max(T2min,T1min),min(T2max,t3)]",
            "t1 in [T1min,min(T1max,t2)]",
        ),
        switches,
        ("u_m=t_m", "Delta[k+1,k]=t[k+1]-t[k]"),
        "dt1 dt2 dt3 = du3 dDelta32 dDelta21; J=1",
        tuple(map(int, inner_orders)))


def build_finite_pulse_rule(
        signature, *, outer_order, causal_switch_points=()):
    t3_lower, t3_upper = signature.pulse_support_intervals[-1]
    switches = {float(t3_lower), float(t3_upper)}
    switches.update(
        value for value in signature.piecewise_domain_switch_points
        if t3_lower < value < t3_upper)
    switches.update(
        float(value) for value in causal_switch_points
        if t3_lower < float(value) < t3_upper)
    ordered = tuple(sorted(switches))
    regions = tuple(
        (left, right) for left, right in zip(
            ordered[:-1], ordered[1:]) if right > left)
    compatibility = _canonical_hash({
        "signature": signature.signature_hash,
        "regions": regions})
    return FinitePulseQuadratureRule(
        signature, compatibility, regions, int(outer_order),
        tuple(signature.inner_quadrature_orders))


def iter_finite_pulse_nodes(
        rule, interaction_bindings, fields) -> Iterator[
            FinitePulseQuadratureNode]:
    signature = pulse_domain_signature(
        interaction_bindings, fields,
        inner_orders=rule.inner_orders)
    if signature.signature_hash != \
            rule.pulse_domain_signature.signature_hash:
        raise ValueError("pulse-domain signature mismatch")
    bindings = tuple(interaction_bindings)
    supports = signature.pulse_support_intervals
    index = 0
    for t3_lower, t3_upper in rule.u3_piecewise_regions:
        t3_nodes, t3_weights = _legendre_interval(
            rule.outer_order, t3_lower, t3_upper)
        for t3, w3 in zip(t3_nodes, t3_weights):
            t2_lower = max(supports[1][0], supports[0][0])
            t2_upper = min(supports[1][1], float(t3))
            if t2_upper <= t2_lower:
                continue
            breaks = tuple(sorted(set((
                t2_lower, min(t2_upper, supports[0][1]), t2_upper))))
            for left, right in zip(breaks[:-1], breaks[1:]):
                t2_nodes, t2_weights = _legendre_interval(
                    rule.inner_orders[0], left, right)
                for t2, w2 in zip(t2_nodes, t2_weights):
                    t1_upper = min(supports[0][1], float(t2))
                    if t1_upper <= supports[0][0]:
                        continue
                    t1_nodes, t1_weights = _legendre_interval(
                        rule.inner_orders[1], supports[0][0],
                        t1_upper)
                    for t1, w1 in zip(t1_nodes, t1_weights):
                        field_values = tuple(complex(
                            fields[binding.field_id].evaluate(
                                float(time), binding.component))
                            for (_label, binding, _index), time
                            in zip(bindings, (t1, t2, t3)))
                        yield FinitePulseQuadratureNode(
                            index, float(t1), float(t2), float(t3),
                            (float(t2-t1), float(t3-t2)),
                            float(w1*w2*w3), 1.0, field_values,
                            complex(np.prod(field_values)))
                        index += 1


__all__ = [
    "FinitePulseBatchResult", "FinitePulseQuadratureNode",
    "FinitePulseQuadratureRule", "PulseDomainSignature",
    "build_finite_pulse_rule", "iter_finite_pulse_nodes",
    "pulse_domain_signature",
]
