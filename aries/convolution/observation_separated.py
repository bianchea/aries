"""Direct causal quadrature with a deterministic observation interval."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from typing import Callable, Mapping

import numpy as np


BETWEEN_INTERACTION = "BETWEEN_INTERACTION"
TO_OBSERVATION = "TO_OBSERVATION"


@dataclass(frozen=True)
class PropagationInterval:
    label: str
    role: str
    value: float


@dataclass(frozen=True)
class ObservationSeparatedNode:
    node_id: str
    observation_index: int
    observation_time: float
    quadrature_indices: tuple
    u3: float
    delta32: float
    delta21: float
    observation_interval: float
    t1: float
    t2: float
    t3: float
    u3_bounds: tuple
    delta32_bounds: tuple
    delta21_bounds: tuple
    quadrature_weight: float
    jacobian: float
    field_values: tuple
    molecular_scalar: complex
    weighted_contribution: complex
    interval_roles: tuple


@dataclass(frozen=True)
class InnerMarginalResult:
    value: complex
    absolute_contribution_sum: float
    evaluation_count: int
    maximum_contribution: float

    @property
    def cancellation_ratio(self):
        return self.absolute_contribution_sum / max(abs(self.value), 1e-300)


@dataclass(frozen=True)
class InnerMarginalNode:
    index32: int
    index21: int
    t1: float
    t2: float
    t3: float
    delta32: float
    delta21: float
    observation_interval: float
    weight32: float
    weight21: float
    field_product: complex
    molecular_scalar: complex
    contribution: complex


@dataclass(frozen=True)
class U3MarginalEvaluation:
    value: complex
    inner_absolute_uncertainty: float
    inner_relative_uncertainty: float
    evaluation_count: int
    cancellation_ratio: float
    maximum_weighted_contribution: float
    conditional_domain_identity: str
    gaussian_diagnostic_digest: str | None
    propagation_mode: str
    observation_interval: float


@lru_cache(maxsize=None)
def _legendre_reference_rule(order):
    node, weight = np.polynomial.legendre.leggauss(int(order))
    node.setflags(write=False); weight.setflags(write=False)
    return node, weight


def _legendre_interval(order, lower, upper):
    if upper <= lower:
        return np.empty(0), np.empty(0)
    node, weight = _legendre_reference_rule(int(order))
    scale = .5*(upper-lower)
    return lower+scale*(node+1), scale*weight


def _field_support(field, support_sigma):
    metadata = getattr(field, "metadata", {})
    center = float(getattr(field, "center", metadata.get("center", 0.0)))
    width = getattr(field, "width", metadata.get("width"))
    if width is None:
        grid = getattr(field, "time_grid", None)
        if grid is None:
            raise ValueError("field support requires width or an explicit grid")
        grid = np.asarray(grid, float)
        return float(grid[0]), float(grid[-1])
    radius = float(support_sigma)*float(width)
    return center-radius, center+radius


def causal_bounds(u3, t2_support, t1_support):
    """Return conditional positive-delay bounds and reject empty domains."""
    t2_min, t2_max = map(float, t2_support)
    d32 = (max(0.0, u3-t2_max), u3-t2_min)
    if d32[1] <= d32[0]:
        return d32, None
    # Delta21 depends on the selected t2 and is returned by the caller.
    return d32, tuple(map(float, t1_support))


def domain_switch_points(supports, observation):
    """Return support-derived switch points inside the last-time domain."""
    (t1_min, t1_max), (t2_min, t2_max), (t3_min, t3_max) = supports
    upper = min(float(t3_max), float(observation))
    points = {float(t3_min), upper}
    for value in (t1_min, t1_max, t2_min, t2_max):
        if t3_min < value < upper:
            points.add(float(value))
    return tuple(sorted(points))


def piecewise_domain_inventory(supports, observation):
    """Describe a nonoverlapping chronological partition in absolute times."""
    (t1_min, t1_max), (t2_min, t2_max), _t3_support = supports
    inventory = []
    switches = domain_switch_points(supports, observation)
    for region, (t3_lower, t3_upper) in enumerate(
            zip(switches[:-1], switches[1:])):
        if t3_upper <= t3_lower:
            continue
        inventory.append({
            "region": region,
            "t3_lower": t3_lower,
            "t3_upper": t3_upper,
            "t2_support_lower": max(float(t2_min), float(t1_min)),
            "t2_support_upper": float(t2_max),
            "t2_split": float(t1_max),
        })
    return tuple(inventory)


def direct_causal_convolution_piecewise(
        response_evaluator: Callable,
        observation_grid,
        bindings,
        fields: Mapping,
        *,
        quadrature_orders=(16, 16, 16),
        support_sigma=10.0,
        pathway_prefactor=1.0+0.0j):
    """Validation reference split at every pulse-support bound switch.

    Integration uses absolute chronological times. Each nested interval has
    one affine bound expression and contains no internal ``min``/``max`` kink.
    """
    bindings = tuple(bindings)
    orders = tuple(map(int, quadrature_orders))
    supports = tuple(_field_support(
        fields[binding.field_id], support_sigma)
        for _label, binding in bindings)
    labels = tuple(label for label, _binding in bindings)
    observations = np.asarray(observation_grid, float)
    output = np.zeros(observations.shape, complex)
    for observation_index, observation in np.ndenumerate(observations):
        total = 0.0+0.0j
        for region in piecewise_domain_inventory(supports, observation):
            t3_nodes, t3_weights = _legendre_interval(
                orders[0], region["t3_lower"], region["t3_upper"])
            for t3, w3 in zip(t3_nodes, t3_weights):
                t2_lower = region["t2_support_lower"]
                t2_upper = min(region["t2_support_upper"], float(t3))
                # Splitting at t1_max fixes the analytic form of t1's upper
                # bound in each subregion.
                t2_breaks = sorted(set(
                    (t2_lower, min(t2_upper, region["t2_split"]), t2_upper)))
                for t2a, t2b in zip(t2_breaks[:-1], t2_breaks[1:]):
                    t2_nodes, t2_weights = _legendre_interval(
                        orders[1], t2a, t2b)
                    for t2, w2 in zip(t2_nodes, t2_weights):
                        t1_lower = supports[0][0]
                        t1_upper = min(supports[0][1], float(t2))
                        t1_nodes, t1_weights = _legendre_interval(
                            orders[2], t1_lower, t1_upper)
                        for t1, w1 in zip(t1_nodes, t1_weights):
                            delays = {
                                labels[0]: float(t2-t1),
                                labels[1]: float(t3-t2),
                                labels[2]: float(observation-t3),
                            }
                            molecular = complex(np.asarray(
                                response_evaluator(delays)).reshape(-1)[0])
                            field_product = np.prod((
                                fields[bindings[0][1].field_id].evaluate(
                                    float(t1), bindings[0][1].component),
                                fields[bindings[1][1].field_id].evaluate(
                                    float(t2), bindings[1][1].component),
                                fields[bindings[2][1].field_id].evaluate(
                                    float(t3), bindings[2][1].component),
                            ))
                            total += (w3*w2*w1*field_product*molecular *
                                      pathway_prefactor)
        output[observation_index] = total
    return output


def evaluate_observation_separated_inner_marginal(
        response_evaluator: Callable,
        u3,
        observation,
        bindings,
        fields: Mapping,
        *,
        quadrature_orders=(24, 20),
        support_sigma=10.0,
        pathway_prefactor=1.0+0.0j,
        contribution_trace=None,
        gaussian_diagnostic_accumulator=None):
    """Evaluate the conditional ``(t2,t1)`` marginal at fixed ``u3``."""
    bindings = tuple(bindings)
    orders = tuple(map(int, quadrature_orders))
    if len(bindings) != 3 or len(orders) != 2:
        raise ValueError("third-order bindings and two inner orders required")
    supports = tuple(_field_support(
        fields[binding.field_id], support_sigma)
        for _label, binding in bindings)
    labels = tuple(label for label, _binding in bindings)
    u3 = float(u3)
    observation = float(observation)
    if u3 > observation:
        raise ValueError("u3 must not exceed the observation time")
    if not (supports[2][0] <= u3 <= min(supports[2][1], observation)):
        return InnerMarginalResult(0j, 0.0, 0, 0.0)
    t2_lower = max(supports[1][0], supports[0][0])
    t2_upper = min(supports[1][1], u3)
    t2_breaks = sorted(set(
        (t2_lower, min(t2_upper, supports[0][1]), t2_upper)))
    total = 0j
    absolute = 0.0
    maximum = 0.0
    count = 0
    field3 = fields[bindings[2][1].field_id].evaluate(
        u3, bindings[2][1].component)
    index32 = 0
    for t2a, t2b in zip(t2_breaks[:-1], t2_breaks[1:]):
        t2_nodes, t2_weights = _legendre_interval(orders[0], t2a, t2b)
        for t2, w2 in zip(t2_nodes, t2_weights):
            t1_nodes, t1_weights = _legendre_interval(
                orders[1], supports[0][0], min(supports[0][1], float(t2)))
            field2 = fields[bindings[1][1].field_id].evaluate(
                float(t2), bindings[1][1].component)
            for index21, (t1, w1) in enumerate(zip(t1_nodes, t1_weights)):
                delays = {
                    labels[0]: float(t2-t1),
                    labels[1]: float(u3-t2),
                    labels[2]: float(observation-u3),
                }
                if gaussian_diagnostic_accumulator is not None:
                    gaussian_diagnostic_accumulator.begin_node({
                        "inner_node_id": f"{index32:04d}:{index21:04d}",
                        "observation_time": observation,
                        "u3": u3,
                        "delta32": float(u3-t2),
                        "delta21": float(t2-t1),
                        "t1": float(t1), "t2": float(t2), "t3": u3,
                        "tau_det": float(observation-u3),
                        "propagation_mode": (
                            "IDENTITY" if observation == u3
                            else "HARMONIC"),
                    })
                molecular = complex(np.asarray(
                    response_evaluator(delays)).reshape(-1)[0])
                field1 = fields[bindings[0][1].field_id].evaluate(
                    float(t1), bindings[0][1].component)
                contribution = (w2*w1*field1*field2*field3*molecular *
                                pathway_prefactor)
                if gaussian_diagnostic_accumulator is not None:
                    gaussian_diagnostic_accumulator.finish_node(
                        molecular, contribution)
                total += contribution
                magnitude = abs(contribution)
                absolute += magnitude
                maximum = max(maximum, magnitude)
                count += 1
                if contribution_trace is not None:
                    node = InnerMarginalNode(
                        index32, index21, float(t1), float(t2), u3,
                        float(u3-t2), float(t2-t1),
                        float(observation-u3), float(w2), float(w1),
                        complex(field1*field2*field3), molecular,
                        complex(contribution))
                    contribution_trace(node)
            index32 += 1
    return InnerMarginalResult(total, absolute, count, maximum)


def direct_causal_convolution_observation_separated(
        response_evaluator: Callable,
        observation_grid,
        bindings,
        fields: Mapping,
        *,
        quadrature_orders=(16, 16, 16),
        support_sigma=10.0,
        trace=None,
        pathway_id="pathway",
        pathway_prefactor=1.0+0.0j,
        interaction_prefactor=1.0+0.0j,
        additional_static_prefactors=1.0+0.0j):
    """Integrate ``(u3, Δ32, Δ21)`` and derive ``t_obs-u3``.

    Bindings must be in chronological order. The molecular callable receives
    the production delay labels with values ``(Δ21, Δ32, τdet)``.
    """
    bindings = tuple(bindings)
    if len(bindings) != 3:
        raise ValueError("observation-separated reference currently requires order 3")
    orders = tuple(map(int, quadrature_orders))
    if len(orders) != 3 or min(orders) < 1:
        raise ValueError("three positive quadrature orders are required")
    labels = tuple(label for label, _binding in bindings)
    supports = tuple(_field_support(
        fields[binding.field_id], support_sigma)
        for _label, binding in bindings)
    observations = np.asarray(observation_grid, float)
    output = np.zeros(observations.shape, complex)
    for observation_index, observation in np.ndenumerate(observations):
        u3_lower, u3_physical_upper = supports[2]
        u3_upper = min(u3_physical_upper, float(observation))
        u3_nodes, u3_weights = _legendre_interval(
            orders[0], u3_lower, u3_upper)
        accumulated = 0.0+0.0j
        for i3, (u3, wu3) in enumerate(zip(u3_nodes, u3_weights)):
            d32_bounds, t1_support = causal_bounds(
                float(u3), supports[1], supports[0])
            if t1_support is None:
                continue
            d32_nodes, d32_weights = _legendre_interval(
                orders[1], *d32_bounds)
            for i32, (delta32, w32) in enumerate(
                    zip(d32_nodes, d32_weights)):
                t2 = float(u3-delta32)
                t1_min, t1_max = t1_support
                d21_bounds = (
                    max(0.0, t2-t1_max),
                    t2-t1_min)
                d21_nodes, d21_weights = _legendre_interval(
                    orders[2], *d21_bounds)
                for i21, (delta21, w21) in enumerate(
                        zip(d21_nodes, d21_weights)):
                    t1 = float(t2-delta21)
                    tau_det = float(observation-u3)
                    if tau_det < -1e-14:
                        raise RuntimeError("negative observation interval")
                    delays = {
                        labels[0]: float(delta21),
                        labels[1]: float(delta32),
                        labels[2]: max(0.0, tau_det),
                    }
                    response = complex(np.asarray(
                        response_evaluator(delays)).reshape(-1)[0])
                    field_values = (
                        fields[bindings[0][1].field_id].evaluate(
                            t1, bindings[0][1].component),
                        fields[bindings[1][1].field_id].evaluate(
                            t2, bindings[1][1].component),
                        fields[bindings[2][1].field_id].evaluate(
                            float(u3), bindings[2][1].component),
                    )
                    static = (complex(pathway_prefactor) *
                              complex(interaction_prefactor) *
                              complex(additional_static_prefactors))
                    weight = float(wu3*w32*w21)
                    contribution = (weight*np.prod(field_values)*response *
                                    static)
                    accumulated += contribution
                    if trace is not None:
                        identity = (
                            pathway_id, int(observation_index[0]),
                            i3, i32, i21, float(observation),
                            "observation-separated/v1")
                        node = ObservationSeparatedNode(
                            sha256(repr(identity).encode()).hexdigest(),
                            int(observation_index[0]), float(observation),
                            (i3, i32, i21), float(u3), float(delta32),
                            float(delta21), max(0.0, tau_det), t1, t2,
                            float(u3), (u3_lower, u3_upper), d32_bounds,
                            d21_bounds, weight, 1.0, tuple(field_values),
                            response, contribution, (
                                PropagationInterval(
                                    labels[0], BETWEEN_INTERACTION,
                                    float(delta21)),
                                PropagationInterval(
                                    labels[1], BETWEEN_INTERACTION,
                                    float(delta32)),
                                PropagationInterval(
                                    labels[2], TO_OBSERVATION,
                                    max(0.0, tau_det))))
                        if hasattr(trace, "record_node"):
                            trace.record_node(node)
                        else:
                            trace(node)
        output[observation_index] = accumulated
    return output
