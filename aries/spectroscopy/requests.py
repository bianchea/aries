"""Explicit public execution requests and coordinate namespaces.

Requests describe representation changes only.  They deliberately do not
select a spectroscopy, a detector, or a molecular backend.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .._semantic_identity import semantic_digest


class RequestError(ValueError):
    pass


class CoordinateExpression:
    """Typed public coordinate expression."""

    def as_dict(self):
        raise NotImplementedError


@dataclass(frozen=True)
class FieldTime(CoordinateExpression):
    field: str

    def as_dict(self):
        return {"kind": "field_time", "field": self.field}


@dataclass(frozen=True)
class EventTime(CoordinateExpression):
    """A field-free event's symbolic time, never a pulse-envelope center."""
    event: str

    def as_dict(self):
        return {"kind": "event_time", "event": self.event}


@dataclass(frozen=True)
class FieldFrequency(CoordinateExpression):
    field: str

    def as_dict(self):
        return {"kind": "field_frequency", "field": self.field}


@dataclass(frozen=True)
class ObservationTime(CoordinateExpression):
    def as_dict(self):
        return {"kind": "observation_time"}


@dataclass(frozen=True)
class MolecularInterval(CoordinateExpression):
    index: int

    def as_dict(self):
        return {"kind": "molecular_interval", "index": self.index}


@dataclass(frozen=True)
class DifferenceCoordinate(CoordinateExpression):
    left: CoordinateExpression
    right: CoordinateExpression

    def as_dict(self):
        return {"kind": "difference", "left": self.left.as_dict(),
                "right": self.right.as_dict()}


@dataclass(frozen=True)
class FrequencyCoordinate(CoordinateExpression):
    """Request a representation conjugate to ``source``.

    For response interval transforms, ``values`` are samples of
    the source-domain coordinate used to build the transform.  Output-frequency
    points are determined by the transform convention and source grid; they
    are not supplied through ``values``. For projected amplitude closure,
    interval-frequency values are resolvent evaluation points; source-time
    quadrature is supplied by ``numerics.projected_transform``. An observation
    transform instead takes output-frequency points and uses the separately
    declared finite observation window and Gauss-Legendre order.
    """

    source: CoordinateExpression

    def as_dict(self):
        return {"kind": "frequency", "coordinate": self.source.as_dict()}


@dataclass(frozen=True)
class AxisRequest:
    """One requested coordinate and its retain/fix/scan disposition.

    Response Fourier requests carry source-time samples. Projected resolvent
    requests carry output-frequency values and use separate quadrature.
    """

    coordinate: CoordinateExpression
    disposition: str = "retain"
    values: object = None
    units: str = "atomic"
    label: str | None = None
    sign: int | None = None
    source_label: str | None = None
    # Additional acquisition window, (kind, spectral HWHM in Hartree).
    # Independent of values/units, which describe the requested output samples.
    lineshape: tuple[str, float] | None = None

    def __post_init__(self):
        if self.lineshape is not None:
            value = self.lineshape
            if isinstance(value, dict):
                if set(value) != {'kind', 'hwhm'}:
                    raise RequestError('a coordinate line shape contains kind and hwhm')
                value = (value['kind'], value['hwhm'])
            kind, width = value
            if (not isinstance(self.coordinate, FrequencyCoordinate)
                    or self.disposition != 'transform'):
                raise RequestError('a coordinate line shape requires an explicit Fourier transform')
            if kind not in {'lorentzian', 'gaussian'} or not np.isfinite(width) or width <= 0:
                raise RequestError('a coordinate line shape requires a known kind and positive finite HWHM')
            object.__setattr__(self, 'lineshape', (kind, float(width)))
        if self.sign is not None and self.sign not in {-1, 1}:
            raise RequestError("Fourier sign must be +1 or -1")
        values = self.values
        if isinstance(values, np.ndarray):
            values = values.tolist()
        if isinstance(values, list):
            values = tuple(values)
        object.__setattr__(self, "values", values)
        if self.disposition not in {"retain", "fixed", "scan", "integrate", "transform"}:
            raise RequestError(
                "coordinate disposition must be retain/fixed/scan/integrate/transform")
        if isinstance(self.coordinate, FrequencyCoordinate) and self.disposition == "fixed":
            raise RequestError("a frequency representation cannot be a fixed time coordinate")

    def as_dict(self):
        result = {"coordinate": self.coordinate.as_dict(),
                  "disposition": self.disposition, "values": self.values,
                  "units": self.units}
        if self.label is not None:
            result["label"] = self.label
        if self.sign is not None:
            result["sign"] = self.sign
        if self.source_label is not None:
            result["source_label"] = self.source_label
        if self.lineshape is not None:
            result['lineshape'] = {'kind': self.lineshape[0], 'hwhm': self.lineshape[1]}
        return result


def parse_coordinate_expression(value, *, fields=()):
    """Parse a structured manifest coordinate into an immutable expression."""
    if isinstance(value, CoordinateExpression):
        return value
    if isinstance(value, str):
        if value == "tobs" or value == "t_obs":
            return ObservationTime()
        if value.startswith("t_") and value[2:] in set(fields):
            return FieldTime(value[2:])
        if value.startswith("omega_") and value[6:] in set(fields):
            return FieldFrequency(value[6:])
        if value.startswith("t") and value[1:].isdigit():
            return MolecularInterval(int(value[1:]))
        raise RequestError(f"unknown coordinate expression {value!r}")
    if not isinstance(value, Mapping):
        raise RequestError("coordinate expressions must be strings or objects")
    kind = value.get("kind")
    if kind == "field_time":
        name = str(value.get("field", ""))
        if name not in set(fields):
            raise RequestError(f"coordinate references unknown field {name!r}")
        return FieldTime(name)
    if kind == "field_frequency":
        name = str(value.get("field", ""))
        if name not in set(fields):
            raise RequestError(f"coordinate references unknown field {name!r}")
        return FieldFrequency(name)
    if kind == "observation_time":
        return ObservationTime()
    if kind == "event_time":
        name=value.get("event")
        if not isinstance(name,str) or not name:
            raise RequestError('event_time requires a named physical event')
        # Graph membership is checked by physical time binding, alongside
        # all other observation/field coordinate constraints.
        return EventTime(name)
    if kind == "molecular_interval":
        return MolecularInterval(int(value["index"]))
    if kind == "difference":
        return DifferenceCoordinate(
            parse_coordinate_expression(value["left"], fields=fields),
            parse_coordinate_expression(value["right"], fields=fields))
    if kind == "frequency":
        return FrequencyCoordinate(parse_coordinate_expression(
            value["coordinate"], fields=fields))
    raise RequestError(f"unknown coordinate-expression kind {kind!r}")


def _frozen(mapping):
    return MappingProxyType(dict(mapping or {}))


@dataclass(frozen=True)
class Request:
    """The one canonical description of requested coordinates and boundaries."""

    boundaries: Mapping[str, object] = field(default_factory=dict)
    axes: tuple[AxisRequest, ...] = ()
    channels: tuple[str, ...] = ()
    provenance: str = "bundle"

    def __post_init__(self):
        axes = tuple(self.axes)
        if any(not isinstance(axis, AxisRequest) for axis in axes):
            raise RequestError("request axes must be AxisRequest values")
        coordinates = [semantic_digest(axis.coordinate.as_dict())
                       for axis in axes]
        if len(coordinates) != len(set(coordinates)):
            raise RequestError("a request coordinate may be specified only once")
        object.__setattr__(self, "boundaries", _frozen(self.boundaries))
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "channels", tuple(self.channels))

    def as_dict(self):
        return {
            "boundaries": dict(self.boundaries),
            "axes": [axis.as_dict() for axis in self.axes],
            "channels": list(self.channels),
            "source": self.provenance,
        }

    @property
    def semantic_hash(self):
        return semantic_digest({
            "boundaries": dict(self.boundaries),
            "axes": [axis.as_dict() for axis in self.axes],
            "channels": list(self.channels),
        })

@dataclass(frozen=True)
class ResponseScanAxis:
    """Resolved source coordinate lowered to one existing response scan axis."""

    source: CoordinateExpression
    interval: int
    label: str
    values: tuple[float, ...]
    operation: str = "sample"

    def __post_init__(self):
        values = tuple(float(value) for value in self.values)
        if (self.interval < 1 or not values or
                any(not np.isfinite(value) for value in values) or
                any(right <= left for left, right in zip(values, values[1:]))):
            raise RequestError("response scan axes need finite ordered values")
        object.__setattr__(self, "values", values)

    @property
    def backend_axis(self):
        return self.label

    def as_dict(self):
        return {"source": self.source.as_dict(),
                "backend_axis": self.backend_axis,
                "label": self.label, "values_au": list(self.values),
                "operation": self.operation}


@dataclass(frozen=True)
class FrequencyAxisPlan:
    source: CoordinateExpression
    interval: int
    sign: int
    coordinate: str | None = None
    frequency_coordinate: str | None = None
    values: tuple[float, ...] = ()

    def __post_init__(self):
        if self.interval < 1 or self.sign not in {-1, 1}:
            raise RequestError("frequency axes require a valid interval and sign")
        values = tuple(float(value) for value in self.values)
        if values and (not np.isfinite(values).all() or
                       any(b <= a for a, b in zip(values, values[1:]))):
            raise RequestError("physical frequency values must be finite and increasing")
        object.__setattr__(self, "values", values)

    @property
    def backend_axis(self):
        return self.coordinate or f"interval_{self.interval - 1}"

    def as_dict(self):
        result = {"source": self.source.as_dict(),
                  "backend_axis": self.backend_axis, "fourier_sign": self.sign}
        if self.values:
            result["frequency_values"] = list(self.values)
        return result


@dataclass(frozen=True)
class FieldCenterRealization:
    centers: Mapping[str, float]
    coordinates: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "centers", _frozen(self.centers))
        object.__setattr__(self, "coordinates", _frozen(self.coordinates))


@dataclass(frozen=True)
class AmplitudeCoordinatePlan:
    interval: int
    coordinate: str
    operation: str
    values: tuple[float, ...]
    frequency_coordinate: str | None = None
    sign: int = 1


@dataclass(frozen=True)
class RequestPlan:
    """Resolved coordinates consumed by a specific prepared calculation."""

    observation_time: float = 0.0
    projected_frequencies: tuple[float, ...] = ()
    amplitude_coordinates: tuple[AmplitudeCoordinatePlan, ...] = ()
    response_scans: tuple[ResponseScanAxis, ...] = ()
    frequency_axes: tuple[FrequencyAxisPlan, ...] = ()
    field_realizations: tuple[FieldCenterRealization, ...] = ()
    interaction_order: tuple[str, ...] = ()
    consumed_axes: tuple[str, ...] = ()
    observation_times: tuple[float, ...] = ()
    observation_frequencies: tuple[float, ...] = ()
    observation_frequency_coordinate: str = 'frequency'
    observation_transform_sign: int = 1

    def __post_init__(self):
        frequencies = tuple(float(value) for value in self.projected_frequencies)
        if any(not np.isfinite(value) for value in frequencies):
            raise RequestError("planned frequencies must be finite")
        object.__setattr__(self, "projected_frequencies", frequencies)
        scans = tuple(self.response_scans)
        if any(not isinstance(item, ResponseScanAxis) for item in scans):
            raise RequestError("response scans must be typed scan-axis plans")
        object.__setattr__(self, "response_scans", scans)
        frequencies = tuple(self.frequency_axes)
        if any(not isinstance(item, FrequencyAxisPlan) for item in frequencies):
            raise RequestError("frequency axes must be typed transform plans")
        object.__setattr__(self, "frequency_axes", frequencies)
        realizations = tuple(self.field_realizations)
        if any(not isinstance(item, FieldCenterRealization)
               for item in realizations):
            raise RequestError("field realizations must be resolved center values")
        object.__setattr__(self, "field_realizations", realizations)
        object.__setattr__(self, "interaction_order", tuple(self.interaction_order))
        object.__setattr__(self, "consumed_axes", tuple(self.consumed_axes))

    def as_dict(self):
        return {
            "observation_time_au": float(self.observation_time),
            "projected_frequencies_au": list(self.projected_frequencies),
            "amplitude_coordinates": [vars(item) for item in self.amplitude_coordinates],
            "response_scans": [item.as_dict() for item in self.response_scans],
            "frequency_axes": [item.as_dict() for item in self.frequency_axes],
            "field_realizations": [{
                "centers_au": dict(item.centers),
                "coordinates_au": dict(item.coordinates),
            } for item in self.field_realizations],
            "interaction_order": list(self.interaction_order),
            "consumed_axes": list(self.consumed_axes),
            "observation_times_au": list(self.observation_times),
            "observation_frequencies_au": list(self.observation_frequencies),
            "observation_frequency_coordinate": self.observation_frequency_coordinate,
            "observation_transform_sign": self.observation_transform_sign,
        }


__all__ = (
    "Request", "AxisRequest", "RequestError",
    "RequestPlan", "ResponseScanAxis", "FrequencyAxisPlan",
    "FieldCenterRealization",
    "CoordinateExpression", "FieldTime", "FieldFrequency",
    "ObservationTime", "MolecularInterval", "DifferenceCoordinate",
    "FrequencyCoordinate",
    "parse_coordinate_expression",
)
