"""Public field, experiment, and detector specifications."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .binding import ExperimentDefinition, PhysicalField, ScanCoordinate
from .optical_polarization import PolarizationState
from .._semantic_identity import semantic_digest


def _identity_value(value):
    """Serialize small experiment arrays at this semantic boundary."""
    if isinstance(value, np.ndarray):
        return _identity_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _identity_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_identity_value(item) for item in value)
    return value


def _polarization_identity(state):
    if state is None:
        return None
    return {
        "symbol": state.symbol,
        "direction": _identity_value(state.direction),
        "vector": _identity_value(state.vector),
        "projector": _identity_value(state.projector),
        "mixture": _identity_value(state.mixture),
    }


@dataclass(frozen=True)
class Field:
    carrier_frequency: float = 0.0
    envelope: object = None
    center: float | None = None
    polarization: PolarizationState | None = None
    wavevector: object = None
    phase: float = 0.0
    amplitude: complex = 1.0
    frequency_unit: str = "au"
    time_unit: str = "au"
    metadata: Mapping[str, object] = field(default_factory=dict)
    profile: str = "impulsive"
    width: float | None = None

    def __post_init__(self):
        carrier = float(self.carrier_frequency)
        if not np.isfinite(carrier):
            raise ValueError("field carrier_frequency must be finite")
        object.__setattr__(self, "carrier_frequency", carrier)
        if self.polarization is not None and not isinstance(
                self.polarization, PolarizationState):
            raise TypeError("Field.polarization must be a resolved PolarizationState")
        if self.width is not None:
            width = float(self.width)
            if not np.isfinite(width) or width <= 0:
                raise ValueError("field width must be finite and positive")
            object.__setattr__(self, "width", width)
        if not self.profile:
            raise ValueError("field profile must be a non-empty name")

    def as_physical_field(self, name):
        values = dict(self.metadata)
        values.update({
            "carrier_frequency": self.carrier_frequency,
            "frequency_unit": self.frequency_unit,
            "phase": self.phase, "amplitude": self.amplitude,
            "kind": self.profile,
        })
        if self.center is not None:
            values.update({"center": self.center, "time_unit": self.time_unit})
        if self.envelope is not None:
            values["envelope"] = self.envelope
        if self.width is not None:
            values.update({"width": self.width, "time_unit": "au"})
        if self.polarization is not None:
            vector = np.asarray(self.polarization.vector, complex)
            values["polarization_real"] = ",".join(
                repr(float(value)) for value in vector.real)
            values["polarization_imag"] = ",".join(
                repr(float(value)) for value in vector.imag)
        if self.wavevector is not None:
            values["wavevector"] = self.wavevector
        return PhysicalField(name, values)


@dataclass(frozen=True)
class Detector:
    polarization: PolarizationState | None = None
    wavevector: object = None
    mode: str = "reduced"
    local_oscillator: str | None = None
    geometry: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Experiment:
    fields: Mapping[str, Field]
    bindings: Mapping[str, str] = field(default_factory=dict)
    detector: Detector = field(default_factory=Detector)
    orientation_distribution: object = None
    name: str = "experiment"
    response_weighting: str | None = None
    field_fourier_contraction: object | None = None
    temporal_integral: object | None = field(default=None,compare=False,repr=False)

    def __post_init__(self):
        if self.response_weighting not in {None, "bare", "applied_fields"}:
            raise ValueError("response_weighting must be bare or applied_fields")
        fields = dict(self.fields)
        bindings = dict(self.bindings) or {name: name for name in fields}
        unknown = set(bindings.values()) - set(fields)
        if unknown:
            raise ValueError("bindings reference unknown fields: " +
                             ", ".join(sorted(unknown)))
        object.__setattr__(self, "fields", MappingProxyType(fields))
        object.__setattr__(self, "bindings", MappingProxyType(bindings))

    @property
    def semantic_hash(self):
        fields = {}
        for name, item in self.fields.items():
            metadata = {key: value for key, value in item.metadata.items()
                        if key != "carrier_text"}
            fields[name] = {
                "carrier_au": item.carrier_frequency,
                "envelope": _identity_value(item.envelope),
                "center_au": item.center,
                "polarization": _polarization_identity(item.polarization),
                "direction": _identity_value(item.wavevector),
                "phase": item.phase,
                "amplitude": item.amplitude,
                "profile": item.profile,
                "width_au": item.width,
                "metadata": _identity_value(metadata),
            }
        detector = {
            "polarization": _polarization_identity(self.detector.polarization),
            "direction": _identity_value(self.detector.wavevector),
            "mode": self.detector.mode,
            "local_oscillator": self.detector.local_oscillator,
            "geometry": _identity_value(self.detector.geometry),
        }
        return semantic_digest({
            "fields": fields,
            "response_weighting": self.response_weighting,
            **({"field_fourier_contraction": self.field_fourier_contraction.as_dict()}
               if self.field_fourier_contraction is not None else {}),
            "bindings": dict(self.bindings),
            "detector": detector,
            "orientation_distribution": _identity_value(
                self.orientation_distribution),
        })

    def as_definition(self, compiled, *, observation_time=0.0,
                      response_scans=(), interaction_order=()):
        spectroscopy = compiled.definition.name
        physical = {name: value.as_physical_field(name)
                    for name, value in self.fields.items()}
        geometry = dict(self.detector.geometry)
        geometry.update({
            "detector_mode": self.detector.mode,
            "detector_polarization": (
                None if self.detector.polarization is None else
                self.detector.polarization.vector),
            "detector_wavevector": self.detector.wavevector,
            "orientation_distribution": self.orientation_distribution,
        })
        digest = semantic_digest({
            "experiment": self.semantic_hash,
            "spectroscopy": spectroscopy,
            "observation_time_au": float(observation_time),
            "scans": [item.as_dict() for item in response_scans],
            "interaction_order": tuple(interaction_order),
        })
        scans = tuple(ScanCoordinate(
            item.label, item.label, item.interval - 1, item.values,
            operation=item.operation)
            for item in response_scans)
        return ExperimentDefinition(
            1, self.name, spectroscopy, ("main",), self.bindings, physical,
            float(observation_time), geometry,
            {"response_weighting": self.response_weighting}, scans,
            tuple(interaction_order), digest, digest,
            chronology_kind="causal_integration")


__all__ = ("Field", "Detector", "Experiment")
