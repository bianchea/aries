"""Lower canonical molecular model components and field specs to Gaussian graphs."""

from __future__ import annotations

import math
import re
from typing import Mapping

import numpy as np

from ..electronic import electronic_model_to_arrays
from ..fields import FieldKind, FieldSpec
from .graph import CoefficientFactor, CoordinateFactor, LocalExpansionTerm
from .surfaces import DenseHarmonicSurface, DiagonalHarmonicSurface, DuschinskyHarmonicSurface
from .moments import _constant_expansion_term
from .operators import _multiply_expansion_groups
from ..conventions.units import convert_energy, convert_time


def _list(value):
    if value is None or str(value).strip() == "":
        return ()
    return tuple(part.strip() for part in str(value).split(",") if part.strip())


def _number_list(value):
    if isinstance(value, str):
        return np.asarray([float(part) for part in _list(value)], dtype=float)
    return value


def field_spec(field_id, raw):
    """Lower field dictionary to the canonical Gaussian field specification."""
    values = {str(key).lower(): value for key, value in dict(raw).items()}
    kind_text = str(values.get("kind", "impulsive")).lower()
    kind_text = {"continuous_wave": "monochromatic", "cw": "monochromatic"}.get(
        kind_text, kind_text
    )
    kind = FieldKind(kind_text)
    amplitude = complex(
        float(values.get("amplitude_real", 1.0)),
        float(values.get("amplitude_imag", 0.0)),
    )
    if "polarization_real" in values or "polarization_imag" in values:
        real = _number_list(values.get("polarization_real", "1,0,0"))
        imag = _number_list(values.get("polarization_imag", "0,0,0"))
        polarization = tuple(np.asarray(real, float) + 1j * np.asarray(imag, float))
    else:
        polarization = tuple(_number_list(values.get("polarization", "1,0,0")))
    time_unit = str(values.get("time_unit", "au")).lower()
    if time_unit == "fs":
        time_scale = convert_time(1.0, "fs")
    elif time_unit in {"au", "atomic", "atomic_unit"}:
        time_scale = 1.0
    else:
        raise ValueError(f"unsupported field time_unit {time_unit!r}")
    frequency_unit = str(values.get("frequency_unit", "au")).lower()
    if frequency_unit in {"ev", "cm-1"}:
        frequency_scale = convert_energy(1.0, frequency_unit)
    elif frequency_unit in {"au", "atomic", "atomic_unit"}:
        frequency_scale = 1.0
    else:
        raise ValueError(f"unsupported field frequency_unit {frequency_unit!r}")

    def numeric(option, scale=1.0):
        val = values.get(option)
        return None if val is None else float(val) * scale

    def array_value(option):
        val = values.get(option)
        if val is None or not isinstance(val, str):
            return val
        raise ValueError(f"sampled field {option!r} requires a numeric array")

    return FieldSpec(
        field_id,
        kind,
        amplitude,
        numeric("carrier_frequency", frequency_scale),
        float(values.get("phase", 0.0)),
        polarization,
        numeric("center", time_scale),
        numeric("width", time_scale),
        array_value("time_grid"),
        array_value("positive_component"),
        array_value("negative_component"),
        values.get("outside_grid", "zero"),
        values,
    )


def typed_field_specs(fields: Mapping[str, Mapping[str, object]]) -> tuple[FieldSpec, ...]:
    """Compile field specifications from a mapping of field IDs to value dictionaries."""
    result = tuple(field_spec(name, values) for name, values in fields.items())
    names = [item.field_id for item in result]
    if len(names) != len(set(names)):
        raise ValueError("typed backend fields contain duplicate ids")
    return result


def typed_model_components(model):
    """Construct Gaussian surfaces, operators, and coefficients from MolecularModel."""
    route = model._electronic_route()
    generated = {}
    if route is not None:
        reference, target, mode = route
        target_metadata = model.surfaces[target].metadata.get("metadata") or {}
        converted = electronic_model_to_arrays(
            model.backend_arrays,
            mode=mode,
            frequency_units=target_metadata.get("frequency_units", "cm-1"),
        )
        generated = converted.registry_arrays(reference, target)

    surfaces = {}
    for name, value in model.surfaces.items():
        if route is not None and name in route[:2]:
            reference, target, _mode = route
            if name == reference:
                surfaces[name] = DiagonalHarmonicSurface(
                    generated[f"{reference}/frequencies"],
                    generated[f"{reference}/displacement"],
                    generated[f"{reference}/energy"][0],
                )
            elif name == target:
                metadata = value.metadata.get("metadata") or {}
                surfaces[name] = DuschinskyHarmonicSurface(
                    generated[f"{target}/frequencies"],
                    generated[f"{target}/J"],
                    generated[f"{target}/K"],
                    reference,
                    generated[f"{target}/energy"][0],
                    metadata.get("coordinate_structure", "auto"),
                    metadata.get("source_precision", "unknown"),
                )
            continue

        arrays = value.arrays
        metadata = value.metadata
        energy = arrays.get("energy", 0.0)
        if np.asarray(energy).ndim:
            energy = np.asarray(energy).reshape(-1)[0]
        displacement = arrays.get("displacement", 0.0)
        if "omega_matrix" in arrays:
            surfaces[name] = DenseHarmonicSurface(
                arrays["omega_matrix"], displacement, energy
            )
        elif "frequencies" in arrays:
            if "duschinsky" in arrays:
                surfaces[name] = DuschinskyHarmonicSurface(
                    arrays["frequencies"],
                    arrays["duschinsky"],
                    displacement,
                    metadata.get("reference"),
                    energy,
                    metadata.get("coordinate_structure", "auto"),
                    metadata.get("source_precision", "unknown"),
                )
            else:
                surfaces[name] = DiagonalHarmonicSurface(
                    arrays["frequencies"], displacement, energy
                )
        else:
            raise ValueError(f"surface {name!r} has no typed harmonic frequency data")

    operators, coefficients = {}, {}
    for name, block in model.properties.items():
        values = block.polynomial_coefficients
        special_transition = (
            route is not None
            and block.source_surface in route[:2]
            and block.target_surface in route[:2]
            and block.source_surface != block.target_surface
            and "dipole" in block.property_kind.lower()
        )
        if values is None and not special_transition:
            values = {}
        if special_transition and values is None:
            values = {
                0: generated["transition_dipole/fc"],
                1: generated["transition_dipole/grad"],
            }
        refs = {}
        optical_shape = None
        surface = next(iter(surfaces.values()))
        n_modes = (np.shape(surface.omega_matrix)[0] if isinstance(surface, DenseHarmonicSurface)
                   else np.size(surface.frequencies))
        for degree, coefficient in values.items():
            if int(degree) != degree or degree < 0:
                raise ValueError("nuclear polynomial degree must be a nonnegative integer")
            degree = int(degree)
            array = np.asarray(coefficient)
            rank = len(block.optical_tensor_slots)
            if array.ndim != rank + degree or array.shape[rank:] != (n_modes,) * degree:
                raise ValueError(f"property {name!r} degree {degree} requires {rank} optical "
                                 f"axes followed by {degree} nuclear axes of size {n_modes}")
            if optical_shape is not None and array.shape[:rank] != optical_shape:
                raise ValueError(f"property {name!r} has inconsistent optical tensor dimensions")
            optical_shape = array.shape[:rank]
            reference = f"{name}/degree_{degree}"
            refs[degree] = reference
            coefficients[reference] = array
        coordinate_map = None
        declared_frame = block.coordinate_reference
        reference = declared_frame.removeprefix("normal:")
        for surface_id, data in model.surfaces.items():
            if data.metadata.get("coordinate_basis") == declared_frame:
                reference = surface_id
                break
        native = surfaces.get(reference)
        # Input Cartesian derivatives are already mapped to the common root.
        # A typed property may instead declare native displaced/rotated modes.
        if isinstance(native, DuschinskyHarmonicSurface):
            _, matrix, shift, _, _ = native.arrays(n_modes)
            coordinate_map = (f"{name}/frame_matrix", f"{name}/frame_shift")
            coefficients[coordinate_map[0]] = matrix
            coefficients[coordinate_map[1]] = -shift
        elif isinstance(native, DiagonalHarmonicSurface) and reference:
            _, shift, _ = native.arrays(n_modes)
            if np.any(shift != 0):
                coordinate_map = (f"{name}/frame_matrix", f"{name}/frame_shift")
                coefficients[coordinate_map[0]] = np.eye(n_modes)
                coefficients[coordinate_map[1]] = -shift
        elif reference and reference not in surfaces and reference != "reference":
            raise ValueError(f"property {name!r} has unknown coordinate reference {reference!r}")
        operators[name] = {
            "coordinate_map": coordinate_map,
            "output_indices": tuple(block.optical_tensor_slots),
            "polynomial": refs,
            "expansion_order": max(refs, default=0),
        }
    return surfaces, operators, coefficients


def operator_terms(operator_id: str, node: str, operator_def: Mapping[str, object], expansion_order: int):
    """Lower one operator polynomial into Gaussian expansion terms."""
    output_indices = tuple(operator_def["output_indices"])
    terms = []
    for degree, reference in sorted(operator_def["polynomial"].items()):
        if degree > expansion_order:
            continue
        # Nuclear indices are independent, even at a common insertion node.
        prefix = "__q"
        while any(f"{prefix}{k}" in output_indices for k in range(degree)):
            prefix += "_"
        slots = tuple(f"{prefix}{k}" for k in range(degree))
        terms.append(LocalExpansionTerm(
            (CoefficientFactor(reference, output_indices + slots, reference),),
            tuple(CoordinateFactor(node, slot, coordinate_map=operator_def.get("coordinate_map")) for slot in slots),
            order_labels={"ht_order": degree}))
    if not terms:
        raise ValueError(f"operator {operator_id!r} produced no expansion terms")
    return tuple(terms)


def retarget_terms(
    terms,
    old_node: str,
    new_node: str,
    scale: complex = 1.0 + 0.0j,
    conjugate: bool = False,
    branch: str | None = None,
    slot_namespace: str | None = None,
):
    """Move coordinates and optionally namespace insertion-local dummy slots."""
    result = []
    for term in terms:
        local_slots = {factor.slot for factor in term.coordinate_factors}
        rename = (
            {slot: f"{slot}__{slot_namespace}" for slot in local_slots}
            if slot_namespace is not None
            else {}
        )
        coefficients = tuple(
            CoefficientFactor(
                factor.name,
                tuple(rename.get(index, index) for index in factor.indices),
                factor.array_ref,
                factor.conjugate ^ bool(conjugate),
            )
            for factor in term.coefficient_factors
        )
        coordinates = tuple(
            CoordinateFactor(
                new_node if factor.node == old_node else factor.node,
                rename.get(factor.slot, factor.slot),
                factor.power,
                branch if branch is not None else factor.branch,
                factor.coordinate_map,
            )
            for factor in term.coordinate_factors
        )
        result.append(
            LocalExpansionTerm(
                coefficients, coordinates, term.order_labels, term.scale * scale
            )
        )
    return tuple(result)


def projection_frequencies(surface, surface_id: str):
    """Extract vibrational frequencies for projected boundary normal coordinates."""
    if isinstance(surface, (DiagonalHarmonicSurface, DuschinskyHarmonicSurface)):
        frequencies = np.asarray(surface.frequencies, dtype=complex).reshape(-1)
        if frequencies.size == 0:
            raise ValueError(f"projected boundary surface {surface_id!r} has no frequencies")
        return frequencies
    raise ValueError(
        f"normalized projected boundary on surface {surface_id!r} requires diagonal or Duschinsky frequencies; "
        "set normalized = false for raw polynomial projection"
    )


def projection_coordinate_map(boundary_id, surface, surface_id, coefficients):
    """Native normal coordinates of a normalized pure-state projection."""
    n_modes=np.size(projection_frequencies(surface,surface_id))
    if isinstance(surface,DuschinskyHarmonicSurface):
        _,matrix,shift,_,_=surface.arrays(n_modes)
    else:
        _,shift,_=surface.arrays(n_modes);matrix=np.eye(n_modes)
    if not np.any(shift) and np.array_equal(matrix,np.eye(n_modes)):
        return None
    references=(f"__projection__/{boundary_id}/frame_matrix",
                f"__projection__/{boundary_id}/frame_shift")
    coefficients[references[0]]=matrix;coefficients[references[1]]=-shift
    return references


def normalized_projection_expansion_terms(
    boundary_id: str,
    node: str,
    surface_id: str,
    quanta: Mapping[str, int],
    frequencies: np.ndarray,
    coefficients: dict[str, np.ndarray],
    coordinate_map=None,
):
    """Construct Hermite polynomial expansion terms for a projected boundary."""
    expansion_terms = (_constant_expansion_term(),)
    sqrt_frequencies = np.sqrt(np.asarray(frequencies, dtype=complex).reshape(-1))
    for slot, order in quanta.items():
        order = int(order)
        if order < 0:
            raise ValueError("Hermite projection order must be non-negative")
        if order == 0:
            continue
        labels = {"projection_order": order}
        norm = math.sqrt((2.0 ** order) * float(math.factorial(order)))
        slot_terms = []
        coeffs = np.polynomial.hermite.herm2poly(
            [0 if index != order else 1 for index in range(order + 1)]
        )
        mode_match = re.fullmatch(r"mode_(\d+)", str(slot))
        mode_index = int(mode_match.group(1)) if mode_match else None
        if mode_index is not None and mode_index >= sqrt_frequencies.size:
            raise ValueError(
                f"projected occupation references mode {mode_index}, but "
                f"surface {surface_id!r} has {sqrt_frequencies.size} modes"
            )
        for degree, coeff in enumerate(coeffs):
            if coeff == 0:
                continue
            coeff_ref = f"__projection__/{boundary_id}/{slot}/{degree}"
            coefficient_values = sqrt_frequencies ** degree
            if mode_index is not None:
                selector = np.zeros(sqrt_frequencies.size, dtype=complex)
                selector[mode_index] = coefficient_values[mode_index]
                coefficient_values = selector
            coefficients[coeff_ref] = coefficient_values
            coefficient = CoefficientFactor(coeff_ref, (slot,), coeff_ref)
            coordinates = () if degree == 0 else (CoordinateFactor(node, slot, degree, coordinate_map=coordinate_map),)
            slot_terms.append(
                LocalExpansionTerm(
                    (coefficient,),
                    coordinates,
                    labels,
                    complex(coeff) / norm,
                )
            )
        expansion_terms = _multiply_expansion_groups(expansion_terms, tuple(slot_terms))
    return expansion_terms


__all__ = (
    "field_spec",
    "normalized_projection_expansion_terms",
    "operator_terms",
    "projection_frequencies",
    "projection_coordinate_map",
    "retarget_terms",
    "typed_field_specs",
    "typed_model_components",
)
