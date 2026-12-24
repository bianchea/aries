"""Typed coupling-law resolution for public property uses.

The molecular property and its use in a field interaction are deliberately
separate concepts.  Resolution therefore uses an explicit metadata override
first and an exact property-kind registry second; it never guesses from a
property name such as ``alpha_gg`` or ``Lambda_eg``.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from .schema import SchemaError


@dataclass(frozen=True)
class CouplingLaw:
    name: str
    field_degree: int | None
    frequency_relation: str = "unconstrained"

    def accepts(self, signs):
        signs = tuple(signs)
        if self.field_degree is not None and len(signs) != self.field_degree:
            return False
        if self.frequency_relation == "opposite":
            return len(signs) == 2 and signs[0] != signs[1]
        if self.frequency_relation == "same":
            return len(signs) == 2 and signs[0] == signs[1]
        return True


_LAWS = MappingProxyType({
    "dipole_linear": CouplingLaw("dipole_linear", 1),
    "polarizability_difference_frequency": CouplingLaw(
        "polarizability_difference_frequency", 2, "opposite"),
    "two_photon_sum_frequency": CouplingLaw(
        "two_photon_sum_frequency", 2, "same"),
    "hyperpolarizability": CouplingLaw("hyperpolarizability", None),
})

_PROPERTY_DEFAULTS = MappingProxyType({
    ("polarizability", 2): "polarizability_difference_frequency",
    ("two_photon_transition", 2): "two_photon_sum_frequency",
    ("first_hyperpolarizability", 3): "hyperpolarizability",
    ("hyperpolarizability", 3): "hyperpolarizability",
})


def coupling_law(name):
    try:
        return _LAWS[str(name)]
    except KeyError as exc:
        raise SchemaError(f"unknown coupling law {name!r}") from exc


def resolve_coupling_law(property_block, field_count):
    """Resolve one property *use* to a coupling law.

    A ``coupling_law`` entry in convention metadata is authoritative.  A
    one-field Hamiltonian use defaults to the generic linear coupling.  Uses
    with more fields require an exact registered property kind, except for
    degree greater than two where the generic hyperpolarizability law is the
    current declared primitive.
    """
    if field_count < 1:
        raise SchemaError("a Hamiltonian vertex must consume at least one field")
    metadata = dict(property_block.convention_metadata or {})
    explicit = metadata.get("coupling_law")
    if explicit is not None:
        law = coupling_law(explicit)
        if law.field_degree is not None and law.field_degree != field_count:
            raise SchemaError(
                f"coupling law {law.name!r} consumes {law.field_degree} field(s), "
                f"not {field_count}")
        return law
    if field_count == 1:
        return _LAWS["dipole_linear"]
    key = (str(property_block.property_kind).strip().lower(), field_count)
    name = _PROPERTY_DEFAULTS.get(key)
    if name is not None:
        return _LAWS[name]
    if field_count > 2:
        return _LAWS["hyperpolarizability"]
    raise SchemaError(
        f"property kind {property_block.property_kind!r} has no registered "
        f"{field_count}-field coupling; declare convention_metadata.coupling_law")


__all__ = ("CouplingLaw", "coupling_law", "resolve_coupling_law")
