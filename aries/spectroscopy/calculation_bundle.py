"""Safe NPZ-backed binding of model, dynamics, experiment, request and numerics."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .experiment_spec import Detector, Experiment, Field
from .molecular_model import (
    MolecularModel, MolecularModelError, _array, _manifest_text,
)
from .optical_geometry import parse_carrier
from .optical_polarization import direction_vector, polarization_state
from .._semantic_identity import semantic_digest
from .requests import (
    AxisRequest, Request, parse_coordinate_expression,
)


class CalculationBundleError(ValueError):
    pass


_TIME_TO_AU = {"au": 1.0, "fs": 41.341373336561364}
_FORBIDDEN_NUMERICAL_KEYS = {
    "dephasing", "temperature", "carrier", "carrier_frequency",
    "pulse_duration", "duration", "pulse_center", "center",
}
_DEPHASING_UNITS = {"cm-1", "cm^-1", "hartree", "au"}


def _complex(value, context):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return complex(value)
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(item, (int, float)) for item in value)):
        return complex(value[0], value[1])
    raise CalculationBundleError(
        f"{context} must be a number or [real, imaginary]")


def _quantity(value, default_unit, scales, context, *, allow_negative=False):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number, unit = float(value), default_unit
    elif isinstance(value, Mapping):
        unknown = set(value) - {"value", "units"}
        if unknown or "value" not in value:
            raise CalculationBundleError(
                f"{context} must contain value and optional units")
        number = float(value["value"])
        unit = str(value.get("units", default_unit)).lower()
    else:
        raise CalculationBundleError(f"{context} must be a numeric quantity")
    if unit not in scales:
        raise CalculationBundleError(
            f"{context} has unsupported units {unit!r}")
    if not allow_negative and number < 0:
        raise CalculationBundleError(f"{context} must be non-negative")
    return number * scales[unit]


def _carrier(value, context):
    if isinstance(value, str):
        result, _ = parse_carrier(value)
        return result
    if isinstance(value, Mapping):
        number = value.get("value")
        units = value.get("units", "au")
        result, _ = parse_carrier(f"{number}{units}")
        return result
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    raise CalculationBundleError(f"{context} needs a carrier frequency")


def _array_value(archive, value):
    if isinstance(value, str) and value in archive:
        array = np.asarray(archive[value])
        if array.dtype.kind == "O":
            raise CalculationBundleError(
                f"request array {value!r} has object dtype")
        return array.tolist()
    return value


@dataclass(frozen=True)
class PropagationDephasing:
    ket: str
    bra: str
    value: float | None
    units: str = "hartree"
    symmetric: bool = False
    reference: str | None = None

    @property
    def declared(self):
        return self.value is not None

    def matches(self, ket, bra):
        return ((self.ket, self.bra) == (ket, bra) or
                (self.symmetric and (self.bra, self.ket) == (ket, bra)))

    def as_dict(self):
        return {"ket": self.ket, "bra": self.bra, "value_au": self.value,
                "units": self.units, "symmetric": self.symmetric,
                "reference": self.reference}


@dataclass(frozen=True)
class DynamicsSpec:
    propagations: tuple[PropagationDephasing, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.metadata.get('depends_on_absolute_time', False), bool):
            raise CalculationBundleError('depends_on_absolute_time must be a boolean')
        object.__setattr__(self, "propagations", tuple(self.propagations))
        object.__setattr__(self, "metadata",
                           MappingProxyType(dict(self.metadata)))

    @property
    def depends_on_absolute_time(self):
        """Ordinary harmonic surfaces and constant pair damping are stationary.

        Explicit time-dependent dynamics cannot use the translation quotient.
        This capability concerns the Hamiltonian, never the external fields.
        """
        return self.metadata.get('depends_on_absolute_time', False)

    def as_dict(self):
        return {"propagation": [item.as_dict() for item in self.propagations],
                "metadata": dict(self.metadata)}

    def decay_rate(self, ket, bra, *, require_coherence=False):
        """Declared scalar survival/coherence rate, applied once by execution.

        Diagonal entries attenuate a population without feeding another state.
        Off-diagonal entries are total coherence rates, independent of them.
        """
        declared = self.propagation(ket, bra)
        if declared is not None and declared.declared:
            return float(declared.value)
        if require_coherence and ket != bra:
            raise CalculationBundleError(
                f"propagation {ket}/{bra} needs a dephasing rate: "
                "set dephasing in the corresponding transition section")
        return 0.0

    def propagation(self, ket, bra):
        matches = [item for item in self.propagations if item.matches(ket, bra)]
        if len(matches) > 1:
            raise CalculationBundleError(
                f"propagation {ket}/{bra} is declared more than once")
        return matches[0] if matches else None

    @property
    def semantic_hash(self):
        # Zero population decay leaves the physical dynamics unchanged.
        data = self.as_dict()
        data["propagation"] = [
            p for p in data["propagation"]
            if p["ket"] != p["bra"] or p["value_au"] != 0
        ]
        return semantic_digest(data)


@dataclass(frozen=True)
class NumericsSpec:
    values: Mapping[str, object] = field(default_factory=dict)
    provenance: str = "bundle"

    def __post_init__(self):
        values = dict(self.values)
        temporal = values.get("temporal", {})
        projected = values.get("projected_transform", {})
        retired = {"convergence", "max_rounds", "refinements", "adaptive",
                   "initial_points", "max_points", "tmax_factor", "min_tmax", "max_tmax"}
        if any(isinstance(section, Mapping) and retired.intersection(section)
               for section in (values, temporal, projected)):
            raise CalculationBundleError(
                "Runtime-adaptive temporal convergence is no longer supported. "
                "Specify an explicit temporal rule or supported automatic "
                "a priori temporal resolution.")
        forbidden = set(values) & _FORBIDDEN_NUMERICAL_KEYS
        projected_transform = values.get("projected_transform", {})
        if isinstance(projected_transform, Mapping):
            forbidden.update(
                set(projected_transform) & {"gamma", "omega", "isotropic"})
        if forbidden:
            raise CalculationBundleError(
                "physical parameter(s) do not belong in numerics: "
                + ", ".join(sorted(forbidden)))
        object.__setattr__(self, "values", MappingProxyType(values))

    def as_dict(self):
        return {"values": dict(self.values), "source": self.provenance}

    @property
    def semantic_hash(self):
        return semantic_digest(dict(self.values))

@dataclass(frozen=True)
class CalculationBundle:
    model: MolecularModel
    dynamics: DynamicsSpec
    experiment: Experiment
    request: Request
    numerics: NumericsSpec
    source_path: Path
    semantic_hash: str

    def with_model(self, model):
        """Replace molecular data and recompute the concrete scientific identity."""
        if not isinstance(model, MolecularModel):
            raise CalculationBundleError('with_model requires a MolecularModel')
        digest = _bundle_identity(model, self.dynamics, self.experiment, self.request, self.numerics)
        return replace(self, model=model, semantic_hash=digest)

    @property
    def field_coordinates(self):
        return {name: {"time": f"t_{name}", "frequency": f"omega_{name}"}
                for name in self.experiment.fields}

    @classmethod
    def from_npz(cls, path, *, manifest_key="manifest"):
        path = Path(path)
        try:
            context = np.load(path, allow_pickle=False)
        except ValueError as exc:
            raise CalculationBundleError(
                "calculation NPZ must not contain pickled objects") from exc
        with context as archive:
            if manifest_key not in archive:
                raise CalculationBundleError(
                    f"NPZ is missing manifest array {manifest_key!r}")
            try:
                manifest = json.loads(_manifest_text(archive[manifest_key]))
            except (json.JSONDecodeError, MolecularModelError) as exc:
                raise CalculationBundleError(str(exc)) from exc
            if manifest.get("schema") != "aries-calculation/1":
                raise CalculationBundleError(
                    "calculation bundle schema must be aries-calculation/1")
            unknown = set(manifest) - {
                "schema", "model", "dynamics", "experiment", "request", "numerics"}
            if unknown:
                raise CalculationBundleError(
                    "unknown calculation bundle section(s): "
                    + ", ".join(sorted(unknown)))
            required = {"model", "dynamics", "experiment", "request", "numerics"}
            missing = required - set(manifest)
            if missing:
                raise CalculationBundleError(
                    "calculation bundle is missing section(s): "
                    + ", ".join(sorted(missing)))
            experiment = _read_experiment(manifest["experiment"])
            numerics = NumericsSpec(manifest["numerics"])
            request = _read_request(
                manifest["request"],
                tuple(dict.fromkeys((*experiment.fields,
                                     *experiment.bindings))),
                archive)
            model = MolecularModel.from_archive(archive, manifest, path)
            dynamics = _read_dynamics(archive, manifest)
        # This is the concrete-calculation identity, deliberately distinct
        # from PathwaySpec.semantic_hash and MolecularModel.semantic_hash.
        # Use the resolved request so NPZ-backed grids participate by value,
        # not merely by their manifest array name.
        digest = _bundle_identity(model, dynamics, experiment, request, numerics)
        return cls(model, dynamics, experiment, request, numerics, path, digest)


def _bundle_identity(model, dynamics, experiment, request, numerics):
    return semantic_digest({"model": model.semantic_hash,
        "dynamics": dynamics.semantic_hash, "experiment": experiment.semantic_hash,
        "request": request.semantic_hash, "numerics": numerics.semantic_hash})


def _read_dynamics(archive, manifest):
    raw = manifest.get("dynamics", {}) or {}
    if not isinstance(raw, Mapping):
        raise CalculationBundleError("manifest dynamics must be an object")
    entries = raw.get("propagation", ())
    if entries is None:
        entries = ()
    if not isinstance(entries, (list, tuple)):
        raise CalculationBundleError("dynamics propagation must be a list")
    propagations = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise CalculationBundleError(
                f"propagation entry {index} must be an object")
        unknown = set(entry) - {"ket", "bra", "dephasing", "units", "symmetric"}
        if unknown:
            raise CalculationBundleError(
                "unknown propagation key(s): " + ", ".join(sorted(unknown)))
        ket, bra = entry.get("ket"), entry.get("bra")
        if not isinstance(ket, str) or not isinstance(bra, str):
            raise CalculationBundleError(
                f"propagation entry {index} requires string ket and bra")
        units = str(entry.get("units", "")).strip().lower()
        if not units:
            raise CalculationBundleError(
                f"propagation {ket}/{bra} must declare explicit units")
        if units not in _DEPHASING_UNITS:
            raise CalculationBundleError(
                f"propagation {ket}/{bra} has unsupported dephasing units "
                f"{units!r}; use cm-1 or hartree")
        symmetric = entry.get("symmetric", False)
        if not isinstance(symmetric, bool):
            raise CalculationBundleError(
                f"propagation {ket}/{bra} symmetric must be a boolean")
        reference = entry.get("dephasing")
        value = None
        if isinstance(reference, (int, float)) and not isinstance(reference, bool):
            value = float(reference)
        elif isinstance(reference, str):
            try:
                array = _array(archive, reference, f"propagation {ket}/{bra}")
            except MolecularModelError as exc:
                raise CalculationBundleError(str(exc)) from exc
            if array.size != 1 or array.dtype.kind not in "fiu":
                raise CalculationBundleError(
                    f"propagation {ket}/{bra} dephasing array must be a real scalar")
            value = float(array.reshape(-1)[0])
        elif reference is not None:
            raise CalculationBundleError(
                f"propagation {ket}/{bra} dephasing must be an array name or number")
        if value is not None and value < 0:
            raise CalculationBundleError(
                f"propagation {ket}/{bra} dephasing must be non-negative")
        if value is not None and units in {"cm-1", "cm^-1"}:
            value /= 219474.6313705
        propagations.append(PropagationDephasing(
            ket, bra, value, "hartree", symmetric,
            reference if isinstance(reference, str) else None))
    metadata = {key: value for key, value in raw.items()
                if key != "propagation"}
    return DynamicsSpec(tuple(propagations), metadata)


def _read_experiment(data):
    if not isinstance(data, Mapping):
        raise CalculationBundleError("experiment must be an object")
    unknown = set(data) - {"fields", "bindings", "detector", "sample", "name", "response_weighting"}
    if unknown:
        raise CalculationBundleError(
            "unknown experiment key(s): " + ", ".join(sorted(unknown)))
    raw_fields = data.get("fields", {})
    if not isinstance(raw_fields, Mapping):
        raise CalculationBundleError("experiment fields must be an object")
    fields = {}
    for name, item in raw_fields.items():
        if not isinstance(item, Mapping):
            raise CalculationBundleError(f"field {name!r} must be an object")
        if "carrier" not in item:
            raise CalculationBundleError(
                f"field {name!r} is missing physical carrier")
        carrier = _carrier(item["carrier"], f"field {name!r}")
        center = (None if "center" not in item else _quantity(
            item["center"], "au", _TIME_TO_AU,
            f"field {name!r} center", allow_negative=True))
        width = (None if "width" not in item else _quantity(
            item["width"], "au", _TIME_TO_AU,
            f"field {name!r} width"))
        direction = (direction_vector(item["direction"])
                     if item.get("direction") is not None else None)
        state = (polarization_state(item["polarization"], direction,
                                    role="input")
                 if item.get("polarization") is not None else None)
        metadata = {key: value for key, value in item.items()
                    if key not in {"carrier", "center", "polarization",
                                   "direction", "phase", "amplitude",
                                   "envelope", "profile", "width"}}
        fields[name] = Field(
            carrier_frequency=carrier, envelope=item.get("envelope"),
            center=center, polarization=state, wavevector=direction,
            phase=float(item.get("phase", 0.0)),
            amplitude=_complex(item.get("amplitude", 1.0),
                               f"field {name!r} amplitude"),
            frequency_unit="au", time_unit="au", metadata=metadata,
            profile=str(item.get("profile", "impulsive")), width=width)
    detector_data = data.get("detector", {}) or {}
    if not isinstance(detector_data, Mapping):
        raise CalculationBundleError("experiment detector must be an object")
    detector_direction = (direction_vector(detector_data["direction"])
                          if detector_data.get("direction") is not None else None)
    detector_state = (polarization_state(
        detector_data["polarization"], detector_direction, role="output")
        if detector_data.get("polarization") is not None else None)
    geometry = {key: value for key, value in detector_data.items()
                if key not in {"polarization", "direction", "mode",
                               "local_oscillator", "reference_field"}}
    detector = Detector(
        detector_state,
        detector_direction,
        detector_data.get("mode", "unanalysed" if detector_state and
                          detector_state.symbol == "U" else "analysed"),
        detector_data.get("local_oscillator") or
        detector_data.get("reference_field"), geometry)
    sample = data.get("sample")
    if not isinstance(sample, Mapping):
        raise CalculationBundleError(
            "experiment.sample must declare the sample orientation distribution")
    unknown_sample = set(sample) - {"orientation_distribution"}
    if unknown_sample:
        raise CalculationBundleError(
            "unknown experiment sample key(s): "
            + ", ".join(sorted(unknown_sample)))
    if "orientation_distribution" not in sample:
        raise CalculationBundleError(
            "experiment.sample.orientation_distribution is required")
    orientation = sample["orientation_distribution"]
    if orientation is None:
        raise CalculationBundleError(
            "experiment.sample.orientation_distribution cannot be null")
    return Experiment(fields, bindings=data.get("bindings", {}), detector=detector,
                      orientation_distribution=orientation,
                      response_weighting=data.get("response_weighting"),
                      name=str(data.get("name", "bundle_experiment")))


def _read_request(data, fields, archive):
    if not isinstance(data, Mapping):
        raise CalculationBundleError("request must be an object")
    unknown = set(data) - {"boundaries", "axes", "channels"}
    if unknown:
        raise CalculationBundleError(
            "unknown request key(s): " + ", ".join(sorted(unknown)))
    if "mode" in data:
        raise CalculationBundleError(
            "request.mode is no longer accepted; execution representation is "
            "inferred from spectroscopy, typed coordinates, experiment and numerics")
    coordinates = []
    for index, item in enumerate(data.get("axes", ())):
        if not isinstance(item, Mapping) or "coordinate" not in item:
            raise CalculationBundleError(
                f"request coordinate {index} must contain coordinate")
        unknown_axis = set(item) - {
            "coordinate", "disposition", "values", "units", "label", "sign", "source_label", "lineshape"}
        if unknown_axis:
            raise CalculationBundleError(
                f"request coordinate {index} has unknown key(s): "
                + ", ".join(sorted(unknown_axis)))
        expression = parse_coordinate_expression(item["coordinate"], fields=fields)
        disposition = str(item.get("disposition", "retain"))
        coordinates.append(AxisRequest(
            expression, disposition,
            _array_value(archive, item.get("values")),
            str(item.get("units", "atomic")), item.get("label"),
            item.get("sign"), item.get("source_label"), item.get("lineshape")))

    return Request(data.get("boundaries", {}), tuple(coordinates),
                   tuple(data.get("channels", ())))


__all__ = (
    "CalculationBundle", "CalculationBundleError", "DynamicsSpec",
    "NumericsSpec", "PropagationDephasing",
)
