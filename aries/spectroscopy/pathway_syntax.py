"""Immutable syntax tree for the public spectroscopy pathway language.

The pathway string owns molecular topology only:
- Hilbert versus Liouville closure.
- Electronic state history.
- Molecular property insertions.
- Signed symbolic interaction-field occurrences.
- Explicit K/B constraints.
- Symbolic initial/final vibrational labels.
- Molecular readout.

It does NOT own measurement functionals, analyzer polarizations, detector
geometry, acquisition coefficients, or numerical settings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from .._semantic_identity import semantic_digest
from .schema import SchemaError


class PathwaySyntaxError(SchemaError):
    pass


class PathwayAmbiguityError(SchemaError):
    pass


@dataclass(frozen=True)
class FieldUse:
    name: str
    sign: int | None = None

    @property
    def component(self):
        from .schema import FieldComponent
        if self.sign is None:
            return None
        return FieldComponent.POSITIVE if self.sign > 0 else FieldComponent.NEGATIVE


@dataclass(frozen=True)
class PropertyUse:
    property_name: str
    fields: tuple[FieldUse, ...] = ()
    side: str | None = None
    observation: FieldUse | None = None


@dataclass(frozen=True)
class ResponseStep:
    before: tuple[str, str]
    use: PropertyUse
    after: tuple[str, str]


@dataclass(frozen=True)
class AmplitudeState:
    surface: str
    boundary: str | None = None


@dataclass(frozen=True)
class AmplitudeInterval:
    """Propagated state relative to its incoming stationary reference."""

    active_state: AmplitudeState
    reference_state: AmplitudeState


@dataclass(frozen=True)
class AmplitudeStep:
    before: AmplitudeState
    use: PropertyUse
    after: AmplitudeState


@dataclass(frozen=True)
class ProjectedAmplitudePlan:
    states: tuple[AmplitudeState, ...]
    properties: tuple[PropertyUse, ...]
    intervals: tuple[AmplitudeInterval, ...]
    boundaries: Mapping[str, tuple[int, ...]]
    output_assignments: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "boundaries",
                          MappingProxyType(dict(self.boundaries)))
        object.__setattr__(self, "output_assignments", tuple(
            tuple(int(value) for value in assignment)
            for assignment in self.output_assignments))


@dataclass(frozen=True)
class PathwaySpec:
    closure: str
    mode: str
    steps: tuple[ResponseStep | AmplitudeStep, ...]
    readout: PropertyUse | None = None
    source: str = ""

    @property
    def has_observations(self):
        return any(step.use.observation is not None for step in self.steps) or (
            self.readout is not None and self.readout.observation is not None)

    @property
    def semantic_hash(self):
        """Hash only reusable molecular pathway topology, never acquisition or bundle."""
        if self.closure == "response":
            states = [self.steps[0].before] + [step.after for step in self.steps]
        else:
            states = [{"surface": self.steps[0].before.surface,
                       "boundary": self.steps[0].before.boundary}] + [
                {"surface": step.after.surface, "boundary": step.after.boundary}
                for step in self.steps]
        payload = {
            "closure": self.closure,
            "mode": self.mode,
            "states": states,
            "uses": [{"property": step.use.property_name,
                      "fields": [(item.name, item.sign)
                                 for item in step.use.fields],
                      "side": step.use.side} for step in self.steps],
            "readout": (None if self.readout is None else {
                "property": self.readout.property_name,
                "fields": [(item.name, item.sign)
                           for item in self.readout.fields]}),
        }
        if self.has_observations:
            payload['observations'] = [
                None if use is None or use.observation is None else
                (use.observation.name, use.observation.sign)
                for use in [step.use for step in self.steps] + [self.readout]]
        return semantic_digest(payload)

    @classmethod
    def parse(cls, source):
        from .pathway_parser import parse_pathway
        return parse_pathway(source)

    def compile(self, model, experiment=None, request=None, *, boundaries=None,
                channel=None, signal_kind="P", reference=None):
        """Compile molecular semantics with an explicit response signal contract."""
        from .pathway_compiler import compile_pathway
        return compile_pathway(
            self, model, experiment, request, boundaries=boundaries,
            channel=channel, signal_kind=signal_kind, reference=reference)


__all__ = (
    "PathwaySyntaxError", "PathwayAmbiguityError", "FieldUse", "PropertyUse",
    "ResponseStep", "AmplitudeState", "AmplitudeInterval", "AmplitudeStep",
    "ProjectedAmplitudePlan", "PathwaySpec",
)
