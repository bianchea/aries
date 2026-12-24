"""Parser/evaluator for signed field-role carrier expressions."""

import re

from .schema import SchemaError, RoleBindingError
from ..conventions.units import convert_energy


_TERM = re.compile(r"([+-])\s*([A-Za-z_][A-Za-z0-9_-]*)")


def parse_carrier_expression(expression):
    text = str(expression or "").strip()
    if not text:
        raise SchemaError("polarization readout requires carrier_expression")
    if text == "0":
        return ()
    terms = []
    position = 0
    for match in _TERM.finditer(text):
        if text[position:match.start()].strip():
            raise SchemaError("malformed carrier_expression %r" % text)
        terms.append((1 if match.group(1) == "+" else -1, match.group(2)))
        position = match.end()
    if not terms or text[position:].strip():
        raise SchemaError("malformed carrier_expression %r" % text)
    return tuple(terms)


def evaluate_carrier_expression(expression, fields):
    value = 0.0
    for sign, role in parse_carrier_expression(expression):
        if role not in fields:
            raise RoleBindingError("carrier_expression references unknown field role %r" % role)
        raw = fields[role].values.get("carrier_frequency")
        if raw is None:
            # Impulsive fields have no unique carrier; the output frame remains unresolved.
            return None
        try:
            unit = fields[role].values.get("frequency_unit", "au").lower()
            value += sign * convert_energy(float(raw), unit, "hartree")
        except ValueError as exc:
            raise RoleBindingError("field role %r carrier_frequency must be numeric" % role) from exc
    return value
