"""Deterministic identity for small, non-array scientific values."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
import hashlib
import json
import math
from numbers import Integral, Real
from typing import Mapping

import numpy as np


def semantic_value(value):
    """Convert supported semantic values to a stable JSON value.

    Large scientific arrays are intentionally not accepted here; callers hash
    their dtype, shape and bytes through the molecular-model identity path.
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Enum):
        return semantic_value(value.value)
    if isinstance(value, np.generic):
        return semantic_value(value.item())
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("semantic identity does not accept non-finite numbers")
        return number
    if isinstance(value, complex):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError("semantic identity does not accept non-finite complex values")
        return {"real": float(value.real), "imag": float(value.imag)}
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: semantic_value(getattr(value, item.name))
                for item in fields(value) if item.metadata.get("scientific_identity", True)}
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("semantic mapping keys must be strings")
        return {key: semantic_value(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [semantic_value(item) for item in value]
    raise TypeError(
        f"unsupported semantic identity value {type(value).__name__}; "
        "serialize arrays through the molecular-model identity")


def semantic_digest(value) -> str:
    """Hash an explicitly supported semantic value without ``default=str``."""
    encoded = json.dumps(
        semantic_value(value), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = ("semantic_digest", "semantic_value")
