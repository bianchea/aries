"""Physical unit parsing and polarization geometry primitives."""
from __future__ import annotations

import re

from .optical_polarization import (
    OpticalSpecificationError, PolarizationState, direction_vector,
    polarization_state, transverse_basis, transverse_projector,
)


def parse_carrier(text):
    text = str(text).strip()
    if not text:
        return None, ""
    match = re.fullmatch(
        r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)\s*(nm|cm-1|cm\^-1|au)?",
        text, re.I)
    if not match:
        raise OpticalSpecificationError(
            f"invalid carrier {text!r}; use nm, cm-1, or au")
    value, unit = float(match.group(1)), (match.group(2) or "au").lower()
    if value <= 0:
        raise OpticalSpecificationError("carrier must be positive")
    if unit == "nm":
        return 45.5633525316 / value, "hartree"
    if unit in {"cm-1", "cm^-1"}:
        return value / 219474.6313705, "hartree"
    return value, "au"


__all__ = (
    "OpticalSpecificationError", "PolarizationState", "parse_carrier",
    "direction_vector", "transverse_basis", "transverse_projector",
    "polarization_state",
)
