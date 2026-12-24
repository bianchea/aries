"""Small deterministic hashing helpers for public execution provenance."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _canonical(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {
            "__ndarray__": True,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "data_sha256": sha256(array.view(np.uint8)).hexdigest(),
        }
    if is_dataclass(value):
        return {
            "__dataclass__": type(value).__qualname__,
            "fields": {
                item.name: _canonical(getattr(value, item.name))
                for item in fields(value)
            },
        }
    if isinstance(value, Enum):
        return {"__enum__": type(value).__qualname__, "value": _canonical(value.value)}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, complex):
        return {"__complex__": [float(value.real), float(value.imag)]}
    if isinstance(value, Mapping):
        return {
            str(k): _canonical(v)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_canonical(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"__type__": type(value).__qualname__, "repr": repr(value)}


def stable_digest(value: Any) -> str:
    payload = json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(payload.encode("utf-8")).hexdigest()


__all__ = ("stable_digest",)
