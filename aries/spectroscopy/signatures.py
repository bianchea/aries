"""Canonical symbolic signed-field signatures used by response compilation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from .schema import FieldComponent, SchemaError


def parse_channel_expression(text: str) -> dict[str, int]:
    """Parse signed symbolic field combinations into integer counts."""
    compact = re.sub(r"\s+", "", text or "")
    if not compact:
        return {}
    position, result = 0, Counter()
    token_pattern = re.compile(r"([+-]?)(\d*)([A-Za-z_][A-Za-z0-9_]*)")
    for match in token_pattern.finditer(compact):
        if match.start() != position:
            raise SchemaError(
                f"invalid symbolic channel near {compact[position:]!r}")
        sign = -1 if match.group(1) == "-" else 1
        result[match.group(3)] += sign * int(match.group(2) or "1")
        position = match.end()
    if position != len(compact):
        raise SchemaError(
            f"invalid symbolic channel near {compact[position:]!r}")
    return {name: val for name, val in result.items() if val}


@dataclass(frozen=True)
class SignedFieldSignature:
    """Reduced integer coefficients ordered by first field occurrence."""

    terms: tuple[tuple[int, str], ...]

    @classmethod
    def from_occurrences(cls, occurrences):
        order = []
        coefficients = {}
        for occurrence in occurrences:
            factors = getattr(occurrence, "field_factors", (occurrence,))
            for factor in factors:
                role = factor.field_role
                if role not in coefficients:
                    order.append(role)
                    coefficients[role] = 0
                component = FieldComponent.parse(factor.component)
                coefficients[role] += (1 if component is FieldComponent.POSITIVE
                                       else -1)
        return cls(tuple((coefficients[role], role) for role in order
                         if coefficients[role]))

    @classmethod
    def parse(cls, expression):
        from .carrier_expression import parse_carrier_expression
        coefficients = {}
        order = []
        for coefficient, role in parse_carrier_expression(expression):
            if role not in coefficients:
                order.append(role)
                coefficients[role] = 0
            coefficients[role] += coefficient
        return cls(tuple((coefficients[role], role) for role in order
                         if coefficients[role]))

    @property
    def canonical(self):
        if not self.terms:
            return "0"
        pieces = []
        for coefficient, role in self.terms:
            sign = "+" if coefficient > 0 else "-"
            magnitude = abs(coefficient)
            pieces.append(f"{sign}{'' if magnitude == 1 else magnitude}{role}")
        return " ".join(pieces)

    def assert_matches(self, expression):
        asserted = type(self).parse(expression)
        if asserted != self:
            raise SchemaError(
                f"expected_output_signature {asserted.canonical!r} does not match "
                f"compiler-derived signature {self.canonical!r}")

    def evaluate_carrier(self, fields):
        value = 0.0
        from ..conventions.units import convert_energy
        from .schema import RoleBindingError
        for coefficient, role in self.terms:
            try:
                field = fields[role]
            except KeyError as exc:
                raise RoleBindingError(
                    f"derived signature references unbound field slot {role!r}") from exc
            raw = field.values.get("carrier_frequency")
            if raw is None:
                return None
            unit = field.values.get("frequency_unit", "au").lower()
            value += coefficient * convert_energy(float(raw), unit, "hartree")
        return value
