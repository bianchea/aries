"""Unambiguous extraction of molecular tensors from backend results."""

from __future__ import annotations

import numpy as np

from .schema import SpectroscopyError


def extract_kernel_tensor(values, expected_shape=None):
    """Extract the single scientifically identified tensor from ``values``.

    Named aggregate outputs are preferred.  Ambiguous mappings fail closed;
    execution must never depend on dictionary insertion order or array size.
    """
    tensor = None
    if not isinstance(values, dict):
        tensor = np.asarray(values)
    else:
        preferred = [name for name in ("projected_amplitude", "property", "amplitude", "tensor", "response")
                     if name in values]
        if len(preferred) == 1:
            tensor = np.asarray(values[preferred[0]])
        elif len(values) == 1:
            tensor = np.asarray(next(iter(values.values())))
        else:
            arrays = [(name, np.asarray(value)) for name, value in values.items()
                      if np.asarray(value).shape]
            if expected_shape is not None:
                matching = [(name, array) for name, array in arrays
                            if array.shape[-len(expected_shape):]
                            == tuple(expected_shape)]
                if len(matching) == 1:
                    tensor = matching[0][1]
                elif len(matching) > 1:
                    names = ", ".join(name for name, _ in matching)
                    raise SpectroscopyError(
                        "kernel returned multiple tensors with the expected "
                        "shape: " + names)
            if tensor is None:
                if len(arrays) != 1:
                    names = ", ".join(name for name, _ in arrays) or "none"
                    raise SpectroscopyError(
                        "kernel tensor output is ambiguous; named outputs: " + names)
                tensor = arrays[0][1]
    if (expected_shape is not None
            and tensor.shape[-len(expected_shape):] != tuple(expected_shape)):
        raise SpectroscopyError(
            f"kernel returned shape {tensor.shape}; expected trailing shape "
            f"{tuple(expected_shape)}")
    return tensor


__all__ = ("extract_kernel_tensor",)
