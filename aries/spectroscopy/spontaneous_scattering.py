"""Measurement configurations, direct rotational averaging and cross sections.

This module owns the generic measurement layer of the spontaneous-scattering
observable:

* :class:`MeasurementPatch` - partial optical changes for one acquisition;
* :class:`MeasurementCombination` - a weighted sum of *complete* measurements;
* :func:`quadratic_scattering_strength` - the direct SO(3) rank-four
  contraction of a projected rank-two amplitude;
* :func:`differential_cross_section` - the E1/E1 radiative conversion.

The rotational contraction is the production route: for one final state the
molecular kernel supplies the complex scattering tensor ``A`` in the molecular
frame and the strength is ``< |e_out^dag R A R^T e_in|^2 >_SO(3)``.
"""

from __future__ import annotations

from math import cos, pi, radians, sin
import numpy as np

from ..tensors.optical import isotropic_scattering_strength
from .optical_polarization import (
    OpticalSpecificationError, PolarizationState,
    direction_vector, polarization_state, transverse_basis, _unit_direction,
)
from .acquisition_syntax import AcquisitionSpec
from ..optical_math import differential_raman_cross_section as differential_cross_section

#: Deterministic canonical laboratory frame: the incident beam propagates
#: along +Z and the scattering plane is the YZ plane, so the in-plane normal
#: ``e_perp`` is +X.  Absolute frames cannot affect an isotropically averaged
#: result.
CANONICAL_INCIDENT_DIRECTION = (0.0, 0.0, 1.0)

#: Analyzer polarization symbols relative to the scattering plane.
_RELATIVE_SYMBOLS = ("PERP", "PLANE", "MAGIC")

#: Jones/mixture symbols shared with the rest of the optical layer.
_ABSOLUTE_SYMBOLS = ("X", "Y", "Z", "R", "L", "U")

MAGIC_ANGLE_DEGREES = 54.735610317245346  # cos^2(theta) = 1/3

#: Conversion constants for the physical cross section.
BOHR_IN_CM = 5.29177210903e-9
AVOGADRO = 6.02214076e23


class MeasurementConfigurationError(OpticalSpecificationError):
    """Raised for malformed or geometrically undefined measurement settings."""


def scattering_frame(incident_direction=None, angle_degrees=0.0,
                     reference_azimuth=None, *, incident_polarization=None):
    """Build the deterministic laboratory frame for one measurement.

    ``k_in`` is +Z unless the configuration declares otherwise, ``k_out`` lies
    in the YZ plane at the requested scattering angle, and ``e_perp`` is the
    normal of the scattering plane (+X for the canonical frame).
    """
    if not np.isfinite(angle_degrees) or angle_degrees < 0.0 or angle_degrees > 180.0:
        raise MeasurementConfigurationError(
            f"scattering angle must be in [0, 180] degrees, got {angle_degrees}")
    if reference_azimuth is not None and not np.isfinite(reference_azimuth):
        raise MeasurementConfigurationError("reference azimuth must be finite")
    k_in = _unit_direction(incident_direction if incident_direction is not None
                           else CANONICAL_INCIDENT_DIRECTION)
    angle = radians(angle_degrees)
    if incident_direction is None:
        k_out = np.array([0.0, sin(angle), cos(angle)])
    else:
        e1, e2 = transverse_basis(k_in)
        k_out = cos(angle) * k_in + sin(angle) * e2
    k_out = _unit_direction(k_out)
    normal = np.cross(k_out, k_in)
    if np.linalg.norm(normal) < 1e-9:
        e_perp = None
        if reference_azimuth is not None:
            azimuth = radians(reference_azimuth)
            reference = cos(azimuth) * transverse_basis(k_in)[0] + \
                sin(azimuth) * transverse_basis(k_in)[1]
            e_perp = np.cross(k_in, reference)
            e_perp = e_perp / np.linalg.norm(e_perp)
    else:
        e_perp = normal / np.linalg.norm(normal)
    return k_in, k_out, e_perp


def resolve_polarization(symbol, beam_direction, *, e_perp=None, role="input",
                         collinear=False):
    """Resolve a polarization symbol against a beam direction."""
    text = str(symbol).strip().upper()
    if text in _ABSOLUTE_SYMBOLS:
        return polarization_state(text, beam_direction, role=role)
    if text in _RELATIVE_SYMBOLS:
        if e_perp is None:
            raise MeasurementConfigurationError(
                f"polarization {text.lower()} needs a reference scattering "
                "plane; it is undefined in a collinear geometry")
        k = np.asarray(beam_direction, float)
        k = k / np.linalg.norm(k)
        e_plane = np.cross(e_perp, k)
        e_plane = e_plane / np.linalg.norm(e_plane)
        if text == "PERP":
            vector = e_perp.astype(complex)
        elif text == "PLANE":
            vector = e_plane.astype(complex)
        else:
            # Deterministic magic-angle analyzer: the in-plane component is
            # positive and cos^2(theta_magic) = 1/3.
            vector = (cos(radians(MAGIC_ANGLE_DEGREES)) * e_plane
                      + sin(radians(MAGIC_ANGLE_DEGREES)) * e_perp).astype(complex)
        return PolarizationState(text, k, vector)
    raise MeasurementConfigurationError(f"unknown polarization symbol {symbol!r}")


def configuration_states(patch, *, detector=None, experiment=None):
    """Resolve one typed measurement patch into polarization states.

    Returns ``(incident, detected, geometry)`` where ``geometry`` records the
    frame actually used so diagnostics can echo it.
    """
    angle = patch.detector_angle
    if angle is not None:
        if not np.isfinite(angle) or angle < 0.0 or angle > 180.0:
            raise MeasurementConfigurationError(
                f"scattering angle must be in [0, 180] degrees, got {angle}")
    reference = patch.detector_reference_azimuth
    if reference is not None and not np.isfinite(reference):
        raise MeasurementConfigurationError("reference azimuth must be finite")

    relative_needed = (
        patch.detector_angle is not None
        or patch.detector_reference_azimuth is not None
        or (patch.detector_polarization is not None and patch.detector_polarization.upper() in _RELATIVE_SYMBOLS)
        or any(sym.upper() in _RELATIVE_SYMBOLS for sym in patch.field_polarizations.values())
    )

    beam_role = patch.beam
    if beam_role is not None:
        if experiment is not None:
            fields_dict = getattr(experiment, "fields", {})
            bindings_dict = getattr(experiment, "bindings", {})
            if beam_role not in fields_dict and beam_role not in bindings_dict:
                raise MeasurementConfigurationError(f"beam={beam_role!r} names an unknown experiment field")
    elif experiment is not None:
        fields_dict = getattr(experiment, "fields", {})
        if len(fields_dict) == 1:
            beam_role = next(iter(fields_dict))
        elif len(patch.field_polarizations) == 1:
            beam_role = next(iter(patch.field_polarizations))
        elif relative_needed and len(fields_dict) > 1:
            raise MeasurementConfigurationError("scattering geometry is ambiguous: specify beam=<role>")
        else:
            beam_role = None
    else:
        if len(patch.field_polarizations) <= 1:
            beam_role = next(iter(patch.field_polarizations)) if patch.field_polarizations else None
        elif relative_needed:
            raise MeasurementConfigurationError("scattering geometry is ambiguous: specify beam=<role>")

    beam_name = beam_role
    if experiment is not None:
        beam_name = experiment.bindings.get(beam_role, beam_role)
        if beam_name is not None and beam_name not in experiment.fields:
            raise MeasurementConfigurationError(
                f"beam={beam_role!r} resolves to unknown field {beam_name!r}")
    incident_direction = None
    if beam_role is not None and beam_role in patch.field_directions:
        incident_direction = patch.field_directions[beam_role]
    elif patch.incident_direction is not None:
        incident_direction = patch.incident_direction
    elif beam_role is not None and experiment is not None and beam_name in experiment.fields:
        incident_direction = getattr(experiment.fields[beam_name], "wavevector", None)
    if incident_direction is None:
        incident_direction = CANONICAL_INCIDENT_DIRECTION

    if isinstance(incident_direction, str):
        k_in = direction_vector(incident_direction)
    else:
        k_in = _unit_direction(incident_direction)


    if patch.detector_direction is not None:
        if isinstance(patch.detector_direction, str):
            explicit_k = direction_vector(patch.detector_direction)
        else:
            explicit_k = _unit_direction(patch.detector_direction)

        actual_angle = float(np.degrees(np.arccos(
            np.clip(np.dot(k_in, explicit_k), -1.0, 1.0))))
        if angle is not None:
            if not np.isclose(actual_angle, angle, atol=1e-3):
                raise OpticalSpecificationError(
                    f"conflicting explicit detector direction {patch.detector_direction} "
                    f"and detector angle {patch.detector_angle}° in acquisition patch")
        else:
            angle = actual_angle
        k_out = explicit_k
    elif angle is not None:
        ang_rad = radians(angle)
        if np.allclose(k_in, CANONICAL_INCIDENT_DIRECTION):
            k_out = np.array([0.0, sin(ang_rad), cos(ang_rad)])
        else:
            e1, e2 = transverse_basis(k_in)
            k_out = cos(ang_rad) * k_in + sin(ang_rad) * e2
        k_out = _unit_direction(k_out)
    elif detector is not None and getattr(detector, "wavevector", None) is not None:
        k_out = _unit_direction(detector.wavevector)
        angle = float(np.degrees(np.arccos(
            np.clip(np.dot(k_in, k_out), -1.0, 1.0))))
    else:
        angle = 0.0
        ang_rad = radians(angle)
        if np.allclose(k_in, CANONICAL_INCIDENT_DIRECTION):
            k_out = np.array([0.0, sin(ang_rad), cos(ang_rad)])
        else:
            e1, e2 = transverse_basis(k_in)
            k_out = cos(ang_rad) * k_in + sin(ang_rad) * e2
        k_out = _unit_direction(k_out)


    normal = np.cross(k_out, k_in)
    if np.linalg.norm(normal) < 1e-9:
        e_perp = None
        if reference is not None:
            azimuth = radians(reference)
            e1, e2 = transverse_basis(k_in)
            ref_vec = cos(azimuth) * e1 + sin(azimuth) * e2
            e_perp = np.cross(k_in, ref_vec)
            e_perp = e_perp / np.linalg.norm(e_perp)
    else:
        e_perp = normal / np.linalg.norm(normal)
    collinear = (e_perp is None)

    incident = None
    for name, symbol in patch.field_polarizations.items():
        f_dir = patch.field_directions.get(name)
        field_name = name if experiment is None else experiment.bindings.get(name, name)
        if f_dir is None and experiment is not None and field_name in experiment.fields:
            f_dir = getattr(experiment.fields[field_name], "wavevector", None)
        if f_dir is None:
            f_k = k_in
        elif isinstance(f_dir, str):
            f_k = direction_vector(f_dir)
        else:
            f_k = _unit_direction(f_dir)
        inc_state = resolve_polarization(symbol, f_k, e_perp=e_perp, role="input",
                                         collinear=collinear)
        if incident is None or name == beam_role:
            incident = inc_state

    if incident is None and beam_role is not None and experiment is not None:
        field_obj = experiment.fields.get(beam_name)
        if field_obj is not None and getattr(field_obj, "polarization", None) is not None:
            base_sym = getattr(field_obj.polarization, "symbol", None)
            if base_sym is not None:
                incident = resolve_polarization(base_sym, k_in, e_perp=e_perp, role="input",
                                                collinear=collinear)

    detector_polarization = patch.detector_polarization
    if detector_polarization is None and detector is not None and getattr(detector, "polarization", None) is not None:
        detector_polarization = detector.polarization.symbol

    if detector_polarization is None:
        detected = None
    else:
        detected = resolve_polarization(detector_polarization, k_out, e_perp=e_perp,
                                        role="output", collinear=collinear)

    geometry = {
        "incident_direction": k_in.tolist(),
        "scattered_direction": k_out.tolist(),
        "scattering_angle_deg": angle,
        "plane_normal": None if e_perp is None else e_perp.tolist(),
    }
    return incident, detected, geometry


def _tensor(value):
    value = np.asarray(value, complex)
    if value.shape[-2:] != (3, 3):
        raise MeasurementConfigurationError(
            "scattering tensor must end in (output,input)=(3,3)")
    return value


def quadratic_scattering_strength(tensor, incident, detected):
    """Rotational average of the quadratic scattering strength in atomic units.

    Incoherent input mixtures are averaged (weights sum to one); an unanalyzed
    detector sums over its transverse channels.
    """
    tensor = _tensor(tensor)
    if incident is None or detected is None:
        raise MeasurementConfigurationError(
            "quadratic scattering requires an incident and a detected "
            "polarization")
    if tensor.ndim != 2:
        raise MeasurementConfigurationError(
            "quadratic scattering strength requires a single 3x3 tensor")
    return isotropic_scattering_strength(tensor, incident, detected)


def measurement_field_names(combination):
    """Every named field mentioned by a measurement combination."""
    names = set()
    for term in combination.terms:
        names.update(term.patch.field_polarizations)
    return names


def validate_measurement_fields(combination, declared_fields):
    """Reject configurations that name fields the calculation does not declare."""
    unknown = measurement_field_names(combination) - set(declared_fields)
    if unknown:
        raise MeasurementConfigurationError(
            "measurement configuration names undeclared field(s): "
            + ", ".join(sorted(unknown)))


__all__ = (
    "CANONICAL_INCIDENT_DIRECTION", "AcquisitionSpec",
    "MeasurementConfigurationError", "configuration_states",
    "differential_cross_section", "measurement_field_names",
    "quadratic_scattering_strength",
    "resolve_polarization", "scattering_frame",
    "validate_measurement_fields",
)
