"""Polynomial operator expansions and projected boundary constructors."""

import math
from typing import Mapping
import numpy as np
from .graph import (
    AmplitudePathSpec,
    ApproximationSpec,
    BoundarySpec,
    CoefficientFactor,
    CoordinateFactor,
    InteractionSpec,
    LocalExpansionTerm,
    OutputSpec,
    PropagationSpec,
)
from .moments import (
    _constant_expansion_term,
    _merge_orders,
)


def hermite_projection_expansion_terms(
    node,
    slot,
    order,
    coordinate_scale=1.0,
    order_label="projection_order",
):
    """Return normalized physicists-Hermite projection polynomial terms.

    The returned terms represent

        H_order(coordinate_scale * Q(node, slot)) / sqrt(2**order * order!).

    The Gaussian factor associated with the boundary is still supplied by the
    boundary Gaussian provider; this helper only builds the polynomial part.
    """

    order = int(order)
    if order < 0:
        raise ValueError("Hermite projection order must be non-negative")
    coeffs = np.polynomial.hermite.herm2poly(
        [0 if index != order else 1 for index in range(order + 1)]
    )
    norm = np.sqrt((2.0 ** order) * float(math.factorial(order)))
    labels = {order_label: order}
    terms = []
    for degree, coeff in enumerate(coeffs):
        if coeff == 0:
            continue
        scale = complex(coeff) * (complex(coordinate_scale) ** degree) / norm
        coordinates = () if degree == 0 else (CoordinateFactor(node, slot, degree),)
        terms.append(LocalExpansionTerm((), coordinates, labels, scale))
    return tuple(terms)


def fc_expansion(array_ref, indices=(), name=None, order_label="ht_order"):
    """Convenience constructor for an FC/local constant operator term."""

    coefficient = CoefficientFactor(name or array_ref, tuple(indices), array_ref)
    return LocalExpansionTerm((coefficient,), (), {order_label: 0})


def coefficient_expansion(
    array_ref,
    indices=(),
    name=None,
    order_labels=None,
    scale=1.0 + 0.0j,
):
    """Generic constant coefficient expansion term."""

    coefficient = CoefficientFactor(name or array_ref, tuple(indices), array_ref)
    return LocalExpansionTerm((coefficient,), (), order_labels or {}, scale)


def coordinate_expansion(
    array_ref,
    node,
    slot,
    indices,
    name=None,
    order_labels=None,
    power=1,
    scale=1.0 + 0.0j,
):
    """Generic coefficient times one coordinate factor."""

    coefficient = CoefficientFactor(name or array_ref, tuple(indices), array_ref)
    coordinate = CoordinateFactor(node, slot, power)
    return LocalExpansionTerm((coefficient,), (coordinate,), order_labels or {}, scale)


def quadratic_coordinate_expansion(
    array_ref,
    left_node,
    left_slot,
    right_node,
    right_slot,
    indices,
    name=None,
    order_labels=None,
    scale=1.0 + 0.0j,
):
    """Generic coefficient times two coordinate factors."""

    coefficient = CoefficientFactor(name or array_ref, tuple(indices), array_ref)
    coordinates = (
        CoordinateFactor(left_node, left_slot),
        CoordinateFactor(right_node, right_slot),
    )
    return LocalExpansionTerm((coefficient,), coordinates, order_labels or {}, scale)


def gaussian_derivative_expansion_terms(
    dc_ref=None,
    db_terms=(),
    dA_terms=(),
    order_label="perturbation_order",
):
    """Build derivative-backend insertion terms for dK/dlambda.

    The generated polynomial is

        dc + db_i X_i - 1/2 dA_ij X_i X_j.

    ``db_terms`` entries are
    ``(array_ref, node, slot, coefficient_indices)``.

    ``dA_terms`` entries are
    ``(array_ref, left_node, left_slot, right_node, right_slot, coefficient_indices)``.
    """

    order_labels = {order_label: 1}
    terms = []
    if dc_ref is not None:
        terms.append(coefficient_expansion(dc_ref, (), order_labels=order_labels))
    for array_ref, node, slot, indices in db_terms:
        terms.append(
            coordinate_expansion(
                array_ref,
                node,
                slot,
                tuple(indices),
                order_labels=order_labels,
            )
        )
    for array_ref, left_node, left_slot, right_node, right_slot, indices in dA_terms:
        terms.append(
            quadratic_coordinate_expansion(
                array_ref,
                left_node,
                left_slot,
                right_node,
                right_slot,
                tuple(indices),
                order_labels=order_labels,
                scale=-0.5,
            )
        )
    return tuple(terms)


def ht_linear_expansion(array_ref, node, slot, indices, name=None, order_label="ht_order"):
    """Convenience constructor for a linear HT operator term."""

    coefficient = CoefficientFactor(name or array_ref, tuple(indices), array_ref)
    coordinate = CoordinateFactor(node, slot)
    return LocalExpansionTerm((coefficient,), (coordinate,), {order_label: 1})


def ht_quadratic_expansion(
    array_ref,
    node,
    left_slot,
    right_slot,
    indices,
    name=None,
    order_label="ht_order",
):
    """Convenience constructor for a quadratic HT operator term."""

    coefficient = CoefficientFactor(name or array_ref, tuple(indices), array_ref)
    coordinates = (
        CoordinateFactor(node, left_slot),
        CoordinateFactor(node, right_slot),
    )
    return LocalExpansionTerm((coefficient,), coordinates, {order_label: 2})


def ground_boundary(boundary_id, node, surface, branch="ket", conjugate=False):
    """Build a ground-state boundary spec."""

    return BoundarySpec(
        boundary_id,
        node,
        surface,
        kind="ground",
        branch=branch,
        conjugate=conjugate,
    )


def _multiply_expansion_groups(left_terms, right_terms):
    products = []
    for left in left_terms:
        for right in right_terms:
            products.append(
                LocalExpansionTerm(
                    left.coefficient_factors + right.coefficient_factors,
                    left.coordinate_factors + right.coordinate_factors,
                    _merge_orders(left.order_labels, right.order_labels),
                    left.scale * right.scale,
                )
            )
    return tuple(products)


def _normalize_quanta(quanta):
    if isinstance(quanta, Mapping):
        return tuple((str(slot), int(order)) for slot, order in quanta.items())
    if isinstance(quanta, int):
        return (("h", int(quanta)),)
    return tuple((str(slot), int(order)) for slot, order in quanta)


def projected_boundary(
    boundary_id,
    node,
    surface,
    quanta,
    coordinate_scale=1.0,
    branch="bra",
    conjugate=False,
):
    """Build a projected vibrational boundary spec.

    ``quanta`` can be an integer, a mapping `{slot: order}`, or a sequence of
    `(slot, order)` pairs.  Multiple slot projections are multiplied into one
    local expansion group.
    """

    expansion_terms = (_constant_expansion_term(),)
    for slot, order in _normalize_quanta(quanta):
        expansion_terms = _multiply_expansion_groups(
            expansion_terms,
            hermite_projection_expansion_terms(node, slot, order, coordinate_scale),
        )
    return BoundarySpec(
        boundary_id,
        node,
        surface,
        kind="projected",
        data={"quanta": quanta},
        expansion_terms=expansion_terms,
        branch=branch,
        conjugate=conjugate,
    )


def operator_interaction(
    interaction_id,
    node,
    operator_ref,
    output_indices=(),
    fc_ref=None,
    linear_ref=None,
    quadratic_ref=None,
    linear_slot="h",
    quadratic_slots=("h", "p"),
    field_refs=(),
    field_action=None,
    surface_transition=None,
    branch="ket",
    conjugate=False,
):
    """Build an FC/HT interaction from coefficient array references."""

    output_indices = tuple(output_indices)
    terms = []
    if fc_ref is not None:
        terms.append(fc_expansion(fc_ref, output_indices))
    if linear_ref is not None:
        terms.append(
            ht_linear_expansion(
                linear_ref,
                node,
                linear_slot,
                output_indices + (linear_slot,),
            )
        )
    if quadratic_ref is not None:
        left_slot, right_slot = tuple(quadratic_slots)
        terms.append(
            ht_quadratic_expansion(
                quadratic_ref,
                node,
                left_slot,
                right_slot,
                output_indices + (left_slot, right_slot),
            )
        )
    if not terms:
        raise ValueError("operator_interaction requires at least one coefficient ref")
    return InteractionSpec(
        interaction_id,
        node,
        operator_ref,
        tuple(terms),
        surface_transition=surface_transition,
        field_refs=tuple(field_refs),
        field_action=field_action,
        branch=branch,
        conjugate=conjugate,
    )


def propagation(edge_id, start_node, end_node, surface, time_model, **kwargs):
    """Build a propagation spec."""

    return PropagationSpec(edge_id, start_node, end_node, surface, time_model, **kwargs)


def ordered_amplitude_path(
    surfaces,
    time_models,
    boundaries=(),
    interactions=(),
    nodes=None,
    lasers=(),
    output_id="kernel",
    output_indices=(),
    approximation=None,
    integration=None,
):
    """Build an amplitude path from ordered edge surfaces and time models."""

    surfaces = tuple(surfaces)
    time_models = tuple(time_models)
    if len(surfaces) != len(time_models):
        raise ValueError("surfaces and time_models must have the same length")
    if nodes is None:
        nodes = tuple("node_%d" % index for index in range(len(surfaces) + 1))
    else:
        nodes = tuple(nodes)
    if len(nodes) != len(surfaces) + 1:
        raise ValueError("nodes must contain one more entry than surfaces")
    propagations = tuple(
        PropagationSpec(
            "edge_%d" % index,
            nodes[index],
            nodes[index + 1],
            surfaces[index],
            time_models[index],
        )
        for index in range(len(surfaces))
    )
    return AmplitudePathSpec(
        nodes,
        propagations=propagations,
        boundaries=tuple(boundaries),
        interactions=tuple(interactions),
        lasers=tuple(lasers),
        output=OutputSpec(output_id, tuple(output_indices)),
        approximation=approximation or ApproximationSpec(),
        integration=integration,
    )
