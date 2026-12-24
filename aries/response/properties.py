"""Spectroscopy-neutral molecular-property data contracts.

Optical tensor slots and nuclear polynomial slots are intentionally separate.
The Gaussian layer consumes the polynomial terms only; optical contraction is
performed outside the nuclear integral.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class PropertyBlock:
    """One electronic block ``|target> O(Q) <source|`` of a property.

    ``polynomial_coefficients[d]`` is the complete coefficient of the ordered
    monomial Q[i1]...Q[id], with optical axes first. No implicit factorial or
    symmetrization is applied here. Raw derivative input is divided by d! at
    its physical input boundary.
    """

    property_kind: str
    source_surface: str
    target_surface: str
    optical_tensor_slots: tuple[str, ...] = ()
    polynomial_coefficients: Mapping[int, Any] | None = None
    coordinate_reference: str = ""
    optical_frequency_arguments: tuple[str, ...] = ()
    units: str = ""
    convention_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.property_kind:
            raise ValueError("property_kind cannot be empty")
        if not self.source_surface or not self.target_surface:
            raise ValueError("property block requires source and target surfaces")
        coefficients = self.polynomial_coefficients
        if coefficients is not None:
            parsed = {}
            for degree, value in coefficients.items():
                try:
                    integer = int(degree)
                    valid = integer >= 0 and float(degree) == integer
                except (TypeError, ValueError, OverflowError):
                    valid = False
                if not valid:
                    raise ValueError("nuclear polynomial degree must be a nonnegative integer")
                parsed[integer] = value
            coefficients = parsed
            coefficients = MappingProxyType(coefficients)
        object.__setattr__(self, "optical_tensor_slots",
                          tuple(self.optical_tensor_slots))
        object.__setattr__(self, "polynomial_coefficients", coefficients)
        object.__setattr__(self, "optical_frequency_arguments",
                          tuple(self.optical_frequency_arguments))
        object.__setattr__(self, "convention_metadata",
                          MappingProxyType(dict(self.convention_metadata)))

    @property
    def data_is_missing(self) -> bool:
        """Missing data is distinct from an explicitly zero coefficient map."""
        return self.polynomial_coefficients is None

    @property
    def is_identically_zero(self) -> bool:
        """Exact polynomial zero, distinct from missing data or a zero Condon term."""
        return (not self.data_is_missing and not any(
            np.any(np.asarray(value) != 0)
            for value in self.polynomial_coefficients.values()))

    @property
    def maximum_polynomial_degree(self) -> int | None:
        if self.polynomial_coefficients is None:
            return None
        return max(self.polynomial_coefficients, default=0)

    def gaussian_polynomial_terms(self):
        """Return only nuclear polynomial data for Gaussian lowering."""
        if self.polynomial_coefficients is None:
            raise ValueError("property polynomial data is missing")
        return tuple(sorted(self.polynomial_coefficients.items()))


__all__ = ("PropertyBlock",)
