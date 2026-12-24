"""Syntax and typed values for the public acquisition language.

The acquisition string owns:
- Typed amplitude, polarization, emitted-field, absorption, quadratic and
  heterodyne operations (A, |A|2, P, E, Abs, |E|2, I[field]).
- The requested signal channel and reference where needed.
- Optical configuration changes relative to the base experiment.
- A real weighted combination of complete measurements.
- Optional (t)/(omega) representation of the existing observation event.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from .._semantic_identity import semantic_digest
from .schema import SchemaError


class AcquisitionSyntaxError(SchemaError):
    pass


_VALID_POLARIZATIONS = frozenset({"X", "Y", "Z", "R", "L", "U", "PERP", "PLANE", "MAGIC"})
_VALID_DIRECTIONS = frozenset({"+X", "-X", "+Y", "-Y", "+Z", "-Z"})
_RESERVED_KEYS = frozenset({"D", "angle", "azimuth", "beam"})


@dataclass(frozen=True)
class Measurement:
    """Atomic measurement functional declaration."""

    kind: str
    channel: Mapping[str, int] = field(default_factory=dict)
    reference: str | None = None
    detector_mode: str | None = None
    physical_contract: str | None = None
    representation: str | None = None

    def __post_init__(self):
        if self.kind not in {"A", "|A|2", "P", "E", "|E|2", "Abs", "I", "dI", "C"}:
            raise AcquisitionSyntaxError(f"unsupported measurement functional {self.kind!r}")
        if self.physical_contract not in {None, "radiative_e1_e1"}:
            raise AcquisitionSyntaxError("unsupported physical measurement contract")
        if self.physical_contract and self.kind != "|A|2":
            raise AcquisitionSyntaxError("radiative_e1_e1 requires a quadratic amplitude measurement")
        object.__setattr__(self, "channel", MappingProxyType(dict(self.channel)))
        if self.representation not in {None, 'time', 'frequency'}:
            raise AcquisitionSyntaxError('representation must be time or frequency')

    def as_dict(self):
        result = {
            "kind": self.kind,
            "channel": dict(self.channel),
            "reference": self.reference,
            "detector_mode": self.detector_mode,
            "physical_contract": self.physical_contract,
        }
        if self.representation is not None:
            result['representation'] = self.representation
        return result


@dataclass(frozen=True)
class MeasurementPatch:
    """Optical configuration changes for one complete measurement."""

    field_polarizations: Mapping[str, str] = field(default_factory=dict)
    detector_polarization: str | None = None
    detector_angle: float | None = None
    detector_reference_azimuth: float | None = None
    beam: str | None = None
    field_directions: Mapping[str, tuple[float, float, float] | str] = field(default_factory=dict)
    detector_direction: tuple[float, float, float] | str | None = None
    incident_direction: tuple[float, float, float] | str | None = None

    def __post_init__(self):
        norm_pols = {str(k): str(v).upper() for k, v in self.field_polarizations.items()}
        object.__setattr__(self, "field_polarizations", MappingProxyType(norm_pols))
        if self.detector_polarization is not None:
            object.__setattr__(self, "detector_polarization", str(self.detector_polarization).upper())
        for name in ("detector_angle", "detector_reference_azimuth"):
            val = getattr(self, name)
            if val is not None:
                object.__setattr__(self, name, float(val))
        if self.beam is not None:
            object.__setattr__(self, "beam", str(self.beam))
        norm_dirs = {}
        for k, v in self.field_directions.items():
            if isinstance(v, (tuple, list)):
                norm_dirs[str(k)] = tuple(float(x) for x in v)
            else:
                norm_dirs[str(k)] = str(v).upper()
        object.__setattr__(self, "field_directions", MappingProxyType(norm_dirs))
        if self.detector_direction is not None:
            if isinstance(self.detector_direction, (tuple, list)):
                object.__setattr__(self, "detector_direction", tuple(float(x) for x in self.detector_direction))
            else:
                object.__setattr__(self, "detector_direction", str(self.detector_direction).upper())
        if self.incident_direction is not None:
            if isinstance(self.incident_direction, (tuple, list)):
                object.__setattr__(self, "incident_direction", tuple(float(x) for x in self.incident_direction))
            else:
                object.__setattr__(self, "incident_direction", str(self.incident_direction).upper())

    @property
    def is_empty(self):
        return (not self.field_polarizations and
                self.detector_polarization is None and
                self.detector_angle is None and
                self.detector_reference_azimuth is None and
                self.beam is None and
                not self.field_directions and
                self.detector_direction is None and
                self.incident_direction is None)

    def as_dict(self):
        return {
            "field_polarizations": dict(self.field_polarizations),
            "detector_polarization": self.detector_polarization,
            "detector_angle_deg": self.detector_angle,
            "detector_reference_azimuth_deg": self.detector_reference_azimuth,
            "beam": self.beam,
            "field_directions": dict(self.field_directions),
            "detector_direction": self.detector_direction,
            "incident_direction": self.incident_direction,
        }


@dataclass(frozen=True)
class WeightedMeasurementTerm:
    """One complete measurement term with coefficient and optical patch."""

    coefficient: float
    patch: MeasurementPatch

    def __post_init__(self):
        if not isinstance(self.patch, MeasurementPatch):
            raise TypeError("measurement term requires a MeasurementPatch")
        if not isinstance(self.coefficient, (int, float)):
            raise TypeError("measurement coefficient must be a real number")
        coeff = float(self.coefficient)
        if not (-float("inf") < coeff < float("inf")):
            raise AcquisitionSyntaxError(f"measurement coefficient must be finite real; got {coeff}")
        object.__setattr__(self, "coefficient", coeff)

    def as_dict(self):
        return {
            "coefficient": self.coefficient,
            "patch": self.patch.as_dict(),
        }


@dataclass(frozen=True)
class AcquisitionSpec:
    """Complete acquisition specification parsed from the acquisition string."""

    base: Measurement
    terms: tuple[WeightedMeasurementTerm, ...]
    source: str = ""

    def __post_init__(self):
        terms = tuple(self.terms)
        if not terms:
            raise AcquisitionSyntaxError("acquisition requires at least one term")
        if any(not isinstance(t, WeightedMeasurementTerm) for t in terms):
            raise TypeError("all terms must be WeightedMeasurementTerm instances")
        object.__setattr__(self, "terms", terms)

    @property
    def kind(self):
        return self.base.kind

    @property
    def channel(self):
        return self.base.channel

    @property
    def reference(self):
        return self.base.reference

    @property
    def detector_mode(self):
        return self.base.detector_mode

    @property
    def semantic_hash(self):
        payload = {
            "base": self.base.as_dict(),
            "terms": [t.as_dict() for t in self.terms],
        }
        return semantic_digest(payload)

    def as_dict(self):
        return {
            "base": self.base.as_dict(),
            "terms": [t.as_dict() for t in self.terms],
            "source": self.source,
            "semantic_hash": self.semantic_hash,
        }


__all__ = (
    "AcquisitionSyntaxError",
    "Measurement",
    "MeasurementPatch",
    "WeightedMeasurementTerm",
    "AcquisitionSpec",
)
