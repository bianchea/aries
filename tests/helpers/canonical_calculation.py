"""Small builders that exercise the public NPZ calculation contract."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from aries.spectroscopy import CalculationBundle


def write_bundle(
        directory, *, arrays, surfaces, properties, fields, bindings=None,
        request=None, dynamics=None, numerics=None, detector=None,
        orientation="isotropic", name="calculation"):
    """Write and load one ``aries-calculation/1`` bundle for a test.

    The helper only assembles ordinary manifest data. All validation and
    semantic construction are performed by ``CalculationBundle.from_npz``.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "aries-calculation/1",
        "model": {"surfaces": surfaces, "properties": properties},
        "dynamics": dynamics or {},
        "experiment": {
            "fields": fields,
            "bindings": bindings or {},
            "detector": detector or {
                "polarization": "U", "direction": "-Z"},
            "sample": {"orientation_distribution": orientation},
        },
        "request": request or {},
        "numerics": numerics or {},
    }
    path = directory / f"{name}.npz"
    np.savez(path, manifest=json.dumps(manifest), **{
        key: np.asarray(value) for key, value in arrays.items()})
    return CalculationBundle.from_npz(path)


def harmonic_surface(frequencies, *, displacement=None, energy=0.0,
                     prefix="g", units=None):
    """Return archive arrays and a normal-coordinate harmonic surface block."""
    frequencies = np.asarray(frequencies, dtype=float)
    displacement = (np.zeros_like(frequencies) if displacement is None
                    else np.asarray(displacement, dtype=float))
    meta = {
        "frequencies": f"{prefix}_frequencies",
        "displacement": f"{prefix}_displacement",
        "energy": f"{prefix}_energy",
        "coordinate_basis": f"normal:{prefix}",
    }
    if units is not None:
        meta["units"] = units
    return {
        f"{prefix}_frequencies": frequencies,
        f"{prefix}_displacement": displacement,
        f"{prefix}_energy": np.asarray(energy),
    }, meta


def monochromatic_field(carrier=1.0, *, polarization="X", direction="+Z",
                        amplitude=1.0, center=0.0):
    """Return a normalized field manifest for simple projected tests."""
    return {
        "carrier": {"value": float(carrier), "units": "au"},
        "polarization": polarization,
        "direction": direction,
        "amplitude": amplitude,
        "phase": 0.0,
        "center": {"value": float(center), "units": "au"},
    }


_THIRD_ORDER_HISTORIES = (
    (("K", "pump", "u"), ("K", "stokes", "d"), ("K", "probe", "u")),
    (("K", "probe", "u"), ("K", "stokes", "d"), ("K", "pump", "u")),
    (("K", "pump", "u"), ("B", "stokes", "u"), ("B", "probe", "d")),
    (("B", "stokes", "u"), ("K", "pump", "u"), ("B", "probe", "d")),
    (("B", "stokes", "u"), ("B", "probe", "d"), ("K", "pump", "u")),
    (("K", "probe", "u"), ("B", "stokes", "u"), ("B", "pump", "d")),
    (("B", "stokes", "u"), ("K", "probe", "u"), ("B", "pump", "d")),
    (("B", "stokes", "u"), ("B", "pump", "d"), ("K", "probe", "u")),
)


def third_order_pathway_text(history):
    """Spell one explicit three-interaction density-matrix history."""
    ket, bra = "g", "g"
    states = [f"|{ket}><{bra}|"]
    for side, field, direction in history:
        target = "e" if direction == "u" else "g"
        operator = (
            ("mu_eg" if direction == "u" else "mu_ge")
            if side == "K" else
            ("mu_ge" if direction == "u" else "mu_eg"))
        positive = ((side == "K" and direction == "u") or
                    (side == "B" and direction == "d"))
        sign = "+" if positive else "-"
        if side == "K":
            ket = target
        else:
            bra = target
        states.append(
            f"-- {side} {operator}[{field}{sign}] --> "
            f"|{ket}><{bra}|")
    if (ket, bra) != ("e", "g"):
        raise ValueError("the three-interaction history must end in |e><g|")
    return " ".join(states) + " => mu_ge"


def canonical_third_order_ensemble(directory, *, name="third_order",
                                  profile="gaussian",
                                  field_centers=(0.0, 0.0, 0.2),
                                  ground_frequency=1.0,
                                  excited_frequency=1.1,
                                  displacement=0.45, energy=4.0,
                                  histories=None, mode_count=1,
                                  duschinsky=None, ht_gradient=None,
                                  dynamics=None):
    """Build a finite-pulse pathway set through the canonical public inputs.

    Each explicit history is parsed and prepared independently. The backend
    pathways are collected only after canonical preparation, which makes this
    useful for low-level Gaussian/finite-pulse tests without reviving a
    spectroscopy declaration frontend.
    """
    from aries.response.ensemble import CompiledPathwayEnsemble
    from aries.spectroscopy import parse_pathway, parse_acquisition, prepare
    from tests.helpers.references.response_ir import response_term_from_symbolic_pathway

    frequencies_g = np.broadcast_to(
        np.asarray(ground_frequency, dtype=float), (int(mode_count),)).copy()
    frequencies_e = np.broadcast_to(
        np.asarray(excited_frequency, dtype=float), (int(mode_count),)).copy()
    displacement = np.broadcast_to(
        np.asarray(displacement, dtype=float), (int(mode_count),)).copy()
    arrays, ground = harmonic_surface(
        frequencies_g, prefix=f"{name}_g")
    excited_arrays, excited = harmonic_surface(
        frequencies_e, displacement=displacement, energy=energy,
        prefix=f"{name}_e")
    if duschinsky is not None:
        excited_arrays[f"{name}_e_duschinsky"] = np.asarray(duschinsky, float)
        excited["duschinsky"] = f"{name}_e_duschinsky"
        excited["reference"] = "g"
    arrays.update(excited_arrays)
    arrays[f"{name}_mu"] = np.asarray([1.0, 0.3, 0.2])
    if ht_gradient is not None:
        gradient = np.asarray(ht_gradient, complex)
        if gradient.shape != (3, int(mode_count)):
            raise ValueError("ht_gradient must have shape (3, mode_count)")
        arrays[f"{name}_mu_gradient"] = gradient
    surfaces = {"g": ground, "e": excited}
    properties = {
        "mu_eg": {
            "kind": "electric_dipole", "source": "g", "target": "e",
            "value": f"{name}_mu", "optical_tensor_slots": ["i"],
        },
        "mu_ge": {
            "kind": "electric_dipole", "source": "e", "target": "g",
            "value": f"{name}_mu", "optical_tensor_slots": ["i"],
        },
    }
    if ht_gradient is not None:
        for property_spec in properties.values():
            property_spec.update({
                "coordinate_basis": f"normal:{name}_g",
                "derivatives": {"1": f"{name}_mu_gradient"},
            })
    fields = {
        "pump": {**monochromatic_field(4.0, center=field_centers[0]),
                 "profile": profile},
        "stokes": {**monochromatic_field(3.0, center=field_centers[1]),
                   "profile": profile},
        "probe": {**monochromatic_field(3.2, center=field_centers[2]),
                  "profile": profile},
    }
    if profile == "gaussian":
        for field in fields.values():
            field["width"] = 0.35
    if profile == "impulsive":
        request = {"axes": [{
            "coordinate": {"kind": "molecular_interval", "index": index},
            "disposition": "scan", "values": [0.05, 0.1],
            "units": "au", "label": f"t{index}",
        } for index in range(1, 4)]}
        temporal = {"kind": "multi_axis_scan"}
    else:
        request = {"axes": [{
            "coordinate": {"kind": "observation_time"},
            "disposition": "fixed", "values": 0.4, "units": "au",
        }]}
        temporal = {"kind": "nested_gauss", "orders": [2, 2, 2]}
    bundle = write_bundle(
        directory, name=f"{name}_bundle", arrays=arrays, surfaces=surfaces,
        properties=properties, fields=fields,
        bindings={field: field for field in fields},
        request=request,
        dynamics=dynamics,
        numerics={"temporal": temporal,
                  **({} if profile == "impulsive" else
                     {"gaussian_backend": "dense"})},
        detector={"polarization": "X", "direction": "-Z"},
        orientation="oriented")

    paths, terms = [], []
    for history in (_THIRD_ORDER_HISTORIES if histories is None else histories):
        prepared = prepare(parse_pathway(third_order_pathway_text(history)),
                           parse_acquisition("P[pump+probe-stokes]"),
                           bundle)
        plan = prepared.execution_plan.entries[0].plan
        bound = plan.bound_program
        for ch in plan.lowered_executable.channels:
            paths.extend(ch.pathways)
            channel_bound = bound.channels[0]
            for p in channel_bound.symbolic.pathways:
                terms.append(response_term_from_symbolic_pathway(bound, channel_bound, p))
    return CompiledPathwayEnsemble(paths, pathway_sum="coherent"), tuple(terms)
