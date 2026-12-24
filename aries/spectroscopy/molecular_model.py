"""Safe, manifest-driven molecular model loading for the public DSL."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ..response.properties import PropertyBlock
from .role_binding import CalculationInput, RoleObject, TransitionSpec


class MolecularModelError(ValueError):
    pass


def _manifest_text(value) -> str:
    array = np.asarray(value)
    if array.shape == () and array.dtype.kind in "US":
        return str(array.item())
    if array.dtype == np.uint8 and array.ndim == 1:
        return bytes(array.tolist()).decode("utf-8")
    raise MolecularModelError(
        "manifest must be a Unicode scalar or a one-dimensional uint8 UTF-8 array")


def _array(archive, key, context):
    if key not in archive:
        raise MolecularModelError(f"{context} references missing array {key!r}")
    try:
        result = np.array(archive[key], copy=True)
    except ValueError as exc:
        raise MolecularModelError(
            f"{context} array {key!r} requires pickle or is unreadable") from exc
    if result.dtype.kind == "O":
        raise MolecularModelError(f"{context} array {key!r} has object dtype")
    return result


@dataclass(frozen=True)
class SurfaceData:
    name: str
    arrays: Mapping[str, np.ndarray]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "arrays", MappingProxyType(dict(self.arrays)))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True)
class MolecularModel:
    """Numerical molecule plus authoritative property-block metadata.

    Array names are deliberately opaque.  Only the manifest maps an array to
    a semantic role, so ``Hessian``, ``force`` and user-defined names work
    without aliases in the loader.
    """

    surfaces: Mapping[str, SurfaceData]
    properties: Mapping[str, PropertyBlock]
    source_path: Path | None = None
    semantic_hash: str = ""
    backend_arrays: Mapping[str, np.ndarray] = field(default_factory=dict)

    reduction_metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "reduction_metadata", MappingProxyType(dict(self.reduction_metadata)))
        object.__setattr__(self, "surfaces", MappingProxyType(dict(self.surfaces)))
        for name, surface in self.surfaces.items():
            if "duschinsky" in surface.arrays:
                reference = surface.metadata.get("reference")
                if reference not in self.surfaces:
                    raise MolecularModelError(
                        f"Duschinsky surface {name!r} requires an explicit existing coordinate reference")
        object.__setattr__(self, "properties", MappingProxyType(dict(self.properties)))
        object.__setattr__(self, "backend_arrays",
                           MappingProxyType(dict(self.backend_arrays)))

    @property
    def scientific_provenance(self):
        """Optional molecular preparation provenance, independent of dynamics."""
        return ({'molecular_reduction': dict(self.reduction_metadata)}
                if self.reduction_metadata else {})

    def reduced(self, specification, *, reference, diagnostic_detail=False):
        """Return a new constrained-subspace model (zero-based typed selectors).

        Electronic raw-array adapters must first be normalized explicitly; they
        cannot silently recenter a nearly singular full model during reduction.
        """
        from ..molecular_model_reduction import reduce_model
        return reduce_model(self, specification, reference=reference, diagnostic_detail=diagnostic_detail)

    @classmethod
    def from_npz(cls, path, *, manifest_key="manifest"):
        path = Path(path)
        try:
            archive_context = np.load(path, allow_pickle=False)
        except ValueError as exc:
            raise MolecularModelError(
                "molecular NPZ must not contain pickled objects") from exc
        with archive_context as archive:
            if manifest_key not in archive:
                raise MolecularModelError(
                    f"NPZ is missing manifest array {manifest_key!r}")
            try:
                try:
                    raw_manifest = archive[manifest_key]
                except ValueError as exc:
                    raise MolecularModelError(
                        "manifest must not be a pickled Python object") from exc
                manifest = json.loads(_manifest_text(raw_manifest))
            except json.JSONDecodeError as exc:
                raise MolecularModelError(f"invalid manifest JSON: {exc}") from exc
            return cls.from_archive(archive, manifest, path)

    @classmethod
    def from_archive(cls, archive, manifest, source_path=None):
        """Read model-owned sections from an already-open safe NPZ archive."""
        if manifest.get("schema") != "aries-calculation/1":
            raise MolecularModelError(
                "manifest schema must be 'aries-calculation/1'")
        model_data = manifest.get("model")
        if not isinstance(model_data, dict):
            raise MolecularModelError("manifest model must be an object")
        surface_result = {}
        for name, spec in model_data.get("surfaces", {}).items():
            if not isinstance(spec, dict):
                raise MolecularModelError(f"surface {name!r} must be an object")
            arrays, metadata = {}, {}
            for semantic, ref in spec.items():
                if semantic in {"units", "coordinate_basis", "metadata", "reference"}:
                    metadata[semantic] = ref
                elif isinstance(ref, str):
                    arrays[semantic] = _array(
                        archive, ref, f"surface {name!r}/{semantic}")
                else:
                    metadata[semantic] = ref
            if "force" in arrays and "gradient" in arrays:
                if not np.allclose(arrays["force"], -arrays["gradient"],
                                   rtol=1e-12, atol=1e-13):
                    raise MolecularModelError(
                        f"surface {name!r} has inconsistent force and gradient")
            elif "force" in arrays:
                arrays["gradient"] = -arrays["force"]
            elif "gradient" in arrays:
                arrays["force"] = -arrays["gradient"]
            surface_result[name] = SurfaceData(name, arrays, metadata)
        if not surface_result:
            raise MolecularModelError("manifest must define at least one surface")

        property_result = {}
        for name, spec in model_data.get("properties", {}).items():
            if not isinstance(spec, dict):
                raise MolecularModelError(f"property {name!r} must be an object")
            source, target = spec.get("source"), spec.get("target")
            if source not in surface_result or target not in surface_result:
                raise MolecularModelError(
                    f"property {name!r} references an unknown surface")
            coefficients = {}
            if "value" in spec:
                coefficients[0] = _array(
                    archive, spec["value"], f"property {name!r}/value")
            for degree, ref in spec.get("derivatives", {}).items():
                try:
                    numeric_degree = int(degree)
                except (TypeError, ValueError) as exc:
                    raise MolecularModelError(
                        f"property {name!r} derivative degree must be an integer") from exc
                coefficients[numeric_degree] = _array(
                    archive, ref, f"property {name!r}/derivative {degree}")
            if spec.get("derivatives") and not spec.get("coordinate_basis"):
                raise MolecularModelError(
                    f"property {name!r} derivatives require coordinate_basis")
            polynomial = coefficients if (
                "value" in spec or "derivatives" in spec) else None
            convention = dict(spec.get("convention_metadata", {}))
            for key in ("tensor_convention", "field_slot_permutation_convention",
                        "hermitian", "symmetry"):
                if key in spec:
                    convention[key] = spec[key]
            property_result[name] = PropertyBlock(
                spec.get("kind", "generic_property"), source, target,
                tuple(spec.get("optical_tensor_slots", ())), polynomial,
                spec.get("coordinate_basis", ""),
                tuple(spec.get("frequency_arguments", ())),
                spec.get("units", ""), convention)

        model_manifest = {
            "surfaces": model_data.get("surfaces", {}),
            "properties": model_data.get("properties", {}),
        }
        canonical = json.dumps(model_manifest, sort_keys=True,
                               separators=(",", ":")).encode()

        def referenced_arrays(value):
            if isinstance(value, dict):
                for item in value.values():
                    yield from referenced_arrays(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    yield from referenced_arrays(item)
            elif isinstance(value, str) and value in archive:
                yield value

        model_arrays = set(referenced_arrays(model_manifest))
        model_arrays.update(
            key for key in cls._ELECTRONIC_KEYS if key in archive)
        for name in sorted(model_arrays):
            arr = np.asarray(archive[name])
            canonical += name.encode() + str(arr.dtype).encode()
            canonical += repr(arr.shape).encode() + arr.tobytes(order="C")
        backend_arrays = {
            key: _array(archive, key, "electronic model")
            for key in cls._ELECTRONIC_KEYS if key in archive
        }
        return cls(surface_result, property_result, source_path,
                   hashlib.sha256(canonical).hexdigest(), backend_arrays)

    def property(self, name: str) -> PropertyBlock:
        try:
            return self.properties[name]
        except KeyError as exc:
            raise MolecularModelError(f"unknown molecular property {name!r}") from exc

    def as_calculation_input(self) -> CalculationInput:
        """Adapt metadata to the existing typed molecule-binding boundary.

        This does not serialize or reparse a spectroscopy declaration.  The
        numerical arrays remain owned by this object/source NPZ.
        """
        surfaces = tuple(RoleObject(name, name, {
            "npz": str(self.source_path or ""), "surface": name})
            for name in self.surfaces)
        operators = []
        for name, block in self.properties.items():
            transition = TransitionSpec(
                f"{name}.block", f"role:{block.source_surface}",
                f"role:{block.target_surface}", "algebraic", name)
            operators.append(RoleObject(name, name, {
                "kind": block.property_kind,
                "output_indices": ",".join(block.optical_tensor_slots),
                "tensor_convention": block.convention_metadata.get(
                    "tensor_convention", "ordered"),
            }, (transition,)))
        return CalculationInput(
            self.source_path or Path("<memory-npz>"),
            None, surfaces, (), tuple(operators), MappingProxyType({}),
            self)

    _ELECTRONIC_KEYS = (
        "coords_initial", "L_initial", "freqs_initial",
        "coords_intermediate", "L_intermediate", "freqs_intermediate",
        "gradient", "excitation_energy", "masses",
    )

    def _electronic_route(self):
        """Describe a single electronic target encoded by model arrays."""
        if not all(key in self.backend_arrays for key in self._ELECTRONIC_KEYS):
            return None
        relationships = tuple(
            (str(surface.metadata.get("reference") or
                 (surface.metadata.get("metadata") or {}).get("reference")), name)
            for name, surface in self.surfaces.items()
            if (surface.metadata.get("reference") or
                (surface.metadata.get("metadata") or {}).get("reference"))
            and {"geometry", "hessian", "masses"} <= set(surface.arrays))
        if len(relationships) != 1:
            raise MolecularModelError(
                "electronic array adapter requires one explicitly referenced target; "
                "use harmonic surface arrays for multiple electronic relationships")
        reference, target = relationships[0]
        if reference not in self.surfaces or reference == target:
            raise MolecularModelError("electronic target has an invalid reference surface")
        metadata = self.surfaces[target].metadata.get("metadata") or {}
        mode = str(metadata.get("mode", "VH")).upper()
        if mode not in {"VG", "VH", "AS", "AH"}:
            raise MolecularModelError(
                f"surface {target!r} declares unsupported electronic mode {mode!r}")
        return reference, target, mode


__all__ = (
    "MolecularModel", "MolecularModelError", "SurfaceData",
)
