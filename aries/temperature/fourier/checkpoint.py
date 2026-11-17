"""Self-contained, pickle-free caches of unnormalized Fourier correlations.

Samples are indexed by physical Raman delay, not by their position in an old
FFT. A shard contains whole electronic-pair sums at selected delays. Shards
are assembled, never summed; normalization and windowing belong to finalization.
The identity includes the prepared model, actual electronic quadrature and eta,
but deliberately excludes FFT sampling, workers and spectral postprocessing.
"""

from dataclasses import asdict
import hashlib
import json
from itertools import chain
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from ...constants import cm_1_to_au
from ...rroa_correlation import RROA_CHANNELS
from .core import TauCorrelationBundle, build_tau_grid_plan
from .dense.thermal_markers import thermal_partition_function


PREFIX = "fourier_cache_"
HEADER = PREFIX + "json"
_STATE_KEYS = (
    "omega_initial", "omega_target", "J", "K", "dip", "dip_c", "ddip", "ddip_c",
    "mdip", "mdip_c", "dmdip", "dmdip_c", "quad", "quad_c", "dquad", "dquad_c",
    "model E00", "energy_diff", "energy_diff_base", "gamma", "incident_frequency_au",
    "phase", "sqrt_omega_s0", "boltzmann_weights",
)


def manifest(payload):
    return json.loads(str(payload[HEADER]))


def _identity(payload, physics):
    digest = hashlib.sha256(json.dumps(physics, sort_keys=True).encode())
    keys = sorted(key for key in payload if key.startswith(
        (PREFIX + "state_", PREFIX + "quadrature_", PREFIX + "effective_")
    ) or key == PREFIX + "partition_function")
    for key in keys:
        value = np.ascontiguousarray(payload[key])
        dtype = value.dtype.newbyteorder("<")
        value = value.astype(dtype, copy=False)
        digest.update(json.dumps([key, value.shape, dtype.str]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def make_checkpoint(rr, options, model, eta, quadratures, plan, calculation_states):
    """Capture small scientific inputs; no Gaussian intermediates are retained."""
    incidents = np.asarray(rr._active_incident_frequencies(), dtype=float)
    blocks = [None if state.get("j_blocks") is None else
              [np.asarray(block, dtype=int).tolist() for block in state["j_blocks"]]
              for state in rr.all_input_data]
    physics = {
        "temperature_K": float(rr.temperature_kelvin), "eta_au": float(eta),
        "backend": model, "ht": bool(rr.HT), "rroa": bool(rr.do_optical_rotation),
        "incident_frequencies_au": incidents.tolist(),
        "gamma_values_cm": rr.gamma_values.tolist(),
        "pair_weight_cutoff": float(options.pair_weight_cutoff),
        "effective_independent_modes": bool(options.use_effective_independent_mode_frequencies),
        "allow_independent_mode_approximation": bool(options.allow_independent_mode_approximation),
        "j_block_threshold": rr.j_block_threshold, "setup": "SCP(180)",
        "state_blocks": blocks,
        "raw_convention": "unnormalized thermal trace; C(tau)=sum A exp(-i Omega tau)",
    }
    payload = {}
    if len(quadratures) != len(rr.all_input_data):
        raise ValueError("each checkpoint state requires one electronic quadrature")
    state_keys = []
    for index, (state, (times, weights)) in enumerate(zip(rr.all_input_data, quadratures)):
        times, weights = np.asarray(times), np.asarray(weights)
        if times.ndim != 1 or not times.size or times.shape != weights.shape:
            raise ValueError("electronic quadrature requires matching nonempty time/weight vectors")
        if not np.all(np.isfinite(times)) or not np.all(np.isfinite(weights)):
            raise ValueError("electronic quadrature nodes and weights must be finite")
        keys = [key for key in _STATE_KEYS if key in state]
        state_keys.append(keys)
        for key in keys:
            payload[f"{PREFIX}state_{index}__{key}"] = np.asarray(state[key])
        payload[f"{PREFIX}quadrature_{index}__times_au"] = np.asarray(times)
        payload[f"{PREFIX}quadrature_{index}__weights"] = np.asarray(weights)
    if options.use_effective_independent_mode_frequencies and model == "factorized":
        for key in ("omega_target", "J", "K"):
            payload[PREFIX + "effective__" + key] = np.asarray(calculation_states[0][key])
    beta = np.inf if rr.temperature == 0 else 1.0 / rr.temperature
    partition = thermal_partition_function(rr.all_input_data[0]["omega_initial"], beta)
    payload[PREFIX + "partition_function"] = np.asarray(partition)
    payload[PREFIX + "diagnostics"] = np.asarray([
        list(asdict(item).values()) for item in rr.harmonic_diagnostics
    ], dtype=float)
    report = {
        "n_iter": int(rr.n_iter), "integration_type": rr.integration_type,
        "integration_density": rr.integration_density, "integration_eps": rr.integration_eps,
        "initial_state": "-".join(map(str, rr.initial_state)),
        "final_state": "-".join(map(str, rr.final_state)),
        "source_input": rr.source_input,
        "state_sources": [str(item.get("source", "unknown")) for item in rr.state_metadata],
        "state_blocks": blocks,
        "incident_was_explicit": rr._incident_frequency_was_explicit,
        "warnings": rr._warnings,
    }
    saved_options = asdict(options)
    saved_options.update(backend=model, part=None, refine_from=None)
    try:
        package_version = version("aries")
    except PackageNotFoundError:
        package_version = "development"
    meta = {
        "version": 1, "aries_version": package_version, "numpy_version": np.__version__, "physics": physics,
        "state_keys": state_keys, "report": report,
        "options": saved_options, "generation": 0, "partial": False,
        "target": {"points": int(plan.full_grid.size), "step_fs": options.fourier_step_fs,
                   "mode": plan.mode},
        "units": {"tau": "atomic time", "electronic_time": "atomic time",
                  "frequency": "atomic angular frequency", "correlation": "raw thermal trace"},
    }
    meta["identity"] = _identity(payload, physics)
    count = len(incidents) * rr.gamma_values.size
    payload[PREFIX + "tau_au"] = np.empty(0, dtype=float)
    payload[PREFIX + "raw"] = np.empty((count, 0), dtype=np.complex128)
    meta["components"] = list(RROA_CHANNELS) if rr.do_optical_rotation else []
    for name in meta["components"]:
        payload[PREFIX + "component__" + name] = np.empty((count, 0), dtype=np.complex128)
    payload[HEADER] = np.asarray(json.dumps(meta, sort_keys=True))
    return payload


def with_samples(payload, tau, bundle, **metadata):
    payload = dict(payload)
    meta = manifest(payload)
    if not np.isclose(bundle.partition_function, payload[PREFIX + "partition_function"],
                      rtol=1e-13, atol=0.0):
        raise ValueError("Fourier checkpoint partition function differs from the numerical backend")
    if set(bundle.components) != set(meta["components"]):
        raise ValueError("Fourier checkpoint response channels differ from the numerical backend")
    payload[PREFIX + "tau_au"] = np.asarray(tau, dtype=float)
    payload[PREFIX + "raw"] = np.atleast_2d(bundle.raw_correlation)
    for name, values in bundle.components.items():
        payload[PREFIX + "component__" + name] = np.atleast_2d(values)
    meta.update(metadata)
    payload[HEADER] = np.asarray(json.dumps(meta, sort_keys=True))
    return payload


def read_checkpoint(path):
    with np.load(path, allow_pickle=False) as archive:
        if HEADER not in archive:
            raise ValueError(
                f"{path}: no verified Fourier checkpoint metadata. Older spectrum archives "
                "cannot be safely reused automatically; regenerate an archive with this version."
            )
        payload = {key: archive[key] for key in archive.files if key.startswith(PREFIX)}
    meta = manifest(payload)
    if meta.get("version") != 1:
        raise ValueError(f"{path}: unsupported Fourier checkpoint version")
    if _identity(payload, meta["physics"]) != meta["identity"]:
        raise ValueError(f"{path}: Fourier checkpoint identity is corrupt or incomplete")
    tau = payload[PREFIX + "tau_au"]
    if tau.ndim != 1 or not np.all(np.isfinite(tau)) or np.any(np.diff(tau) <= 0.0):
        raise ValueError(f"{path}: checkpoint delays must be finite, distinct and increasing")
    target = meta["target"]
    plan = build_tau_grid_plan(target["points"], target["step_fs"], target["mode"])
    _, included = match_delays(tau, plan)
    if included.size != tau.size:
        raise ValueError(f"{path}: saved delays do not belong to their declared Fourier grid")
    count = len(meta["physics"]["incident_frequencies_au"]) * len(meta["physics"]["gamma_values_cm"])
    for key in [PREFIX + "raw"] + [PREFIX + "component__" + name for name in meta["components"]]:
        values = payload[key]
        if values.shape != (count, tau.size) or values.dtype.kind != "c" or not np.all(np.isfinite(values)):
            raise ValueError(f"{path}: invalid complex checkpoint sample array {key}")
    return payload


def match_delays(tau, plan):
    """Match only coincident physical delays; never interpolate or extrapolate."""
    target = plan.evaluated_grid
    step = plan.full_grid[1] - plan.full_grid[0]
    offset = target[0]
    positions = np.rint((tau - offset) / step).astype(np.int64)
    inside = (positions >= 0) & (positions < target.size)
    clipped = np.clip(positions, 0, target.size - 1)
    tolerance = 32 * np.finfo(float).eps * np.maximum(np.abs(tau), abs(step))
    inside &= np.abs(tau - target[clipped]) <= tolerance
    return positions[inside], np.flatnonzero(inside)


def assemble_samples(checkpoints, plan):
    """Place disjoint cached samples on a target grid, returning a coverage mask."""
    checkpoints = iter(checkpoints)
    first = next(checkpoints)
    meta = manifest(first)
    shape = (first[PREFIX + "raw"].shape[0], plan.evaluated_grid.size)
    raw = np.zeros(shape, dtype=np.complex128)
    components = {name: np.zeros(shape, dtype=np.complex128) for name in meta["components"]}
    present = np.zeros(shape[-1], dtype=bool)
    for cache in chain((first,), checkpoints):
        if manifest(cache)["identity"] != meta["identity"]:
            raise ValueError("incompatible Fourier checkpoints: model, electronic quadrature, eta or scan channels differ")
        target, source = match_delays(cache[PREFIX + "tau_au"], plan)
        if np.any(present[target]):
            raise ValueError("duplicate Raman delays in merge inputs; include each sample only once")
        raw[:, target] = cache[PREFIX + "raw"][:, source]
        for name in components:
            components[name][:, target] = cache[PREFIX + "component__" + name][:, source]
        present[target] = True
    single = shape[0] == 1
    return TauCorrelationBundle(
        raw[0] if single else raw, float(first[PREFIX + "partition_function"]),
        {name: value[0] if single else value for name, value in components.items()},
    ), present


def merge_checkpoints(paths):
    if not paths:
        raise ValueError("at least one Fourier checkpoint is required")
    if len({Path(path).resolve() for path in paths}) != len(paths):
        raise ValueError("a checkpoint file was supplied more than once")
    newest = None
    targets = set()
    for path in paths:
        cache = read_checkpoint(path)
        meta = manifest(cache)
        if newest is None or meta["generation"] > manifest(newest)["generation"]:
            newest = cache
            targets = {json.dumps(meta["target"], sort_keys=True)}
        elif meta["generation"] == manifest(newest)["generation"]:
            targets.add(json.dumps(meta["target"], sort_keys=True))
            if (meta.get("part") or [0])[0] < (manifest(newest).get("part") or [0])[0]:
                newest = cache
    if len(targets) != 1:
        raise ValueError("merge inputs disagree on the newest target Fourier grid")
    meta = manifest(newest)
    target, generation = meta["target"], meta["generation"]
    plan = build_tau_grid_plan(target["points"], target["step_fs"], target["mode"])
    # Read one archive at a time, independent of the number of cluster jobs.
    bundle, present = assemble_samples((read_checkpoint(path) for path in paths), plan)
    if not np.all(present):
        raise ValueError(
            f"incomplete Fourier coverage: {np.count_nonzero(~present)} missing delays; "
            "include every part and the original --refine-from archive"
        )
    payload = with_samples(newest, plan.evaluated_grid, bundle, partial=False,
                           generation=generation, merged_parts=len(paths),
                           computed_samples=0, reused_samples=int(present.size), part=None)
    return payload, bundle, plan


def restore_calculation(payload, report_path, workers=1):
    """Restore prepared arrays directly, without transforming HT derivatives twice."""
    from ...resonance_raman import ResonanceRaman
    from ...vibrational.state import HarmonicDiagnostics
    from ..runner import TemperatureOptions

    meta = manifest(payload)
    physics, report = meta["physics"], meta["report"]
    rr = ResonanceRaman(
        do_optical_rotation=physics["rroa"], HT=physics["ht"],
        gamma=physics["gamma_values_cm"], temperature=physics["temperature_K"],
        temperature_order=None, temperature_min_percentage=None, vibrational_progression=None,
        incident_frequency=np.asarray(physics["incident_frequencies_au"]) / cm_1_to_au,
        print_tensors=False, out_filename=str(report_path), workers=workers,
        n_iter=report["n_iter"], integration_type=report["integration_type"],
        integration_density=report["integration_density"], integration_eps=report["integration_eps"],
        initial_state=report["initial_state"], final_state=report["final_state"],
        source_input=report["source_input"], j_block_threshold=physics["j_block_threshold"],
    )
    # Preserve exact atomic-unit laser values (the cm^-1 round trip is not exact).
    rr._incident_frequency_scan_au = np.asarray(physics["incident_frequencies_au"])
    rr._incident_frequency_au = float(rr._incident_frequency_scan_au[0])
    rr._incident_frequency_was_explicit = report["incident_was_explicit"]
    rr.all_input_data = []
    for index, keys in enumerate(meta["state_keys"]):
        state = {key: payload[f"{PREFIX}state_{index}__{key}"] for key in keys}
        state["j_blocks"] = report["state_blocks"][index]
        rr.all_input_data.append(state)
    rr.state_metadata = [{"source": source} for source in report["state_sources"]]
    names = tuple(HarmonicDiagnostics.__dataclass_fields__)
    rr.harmonic_diagnostics = [HarmonicDiagnostics(**dict(zip(names, row)))
                               for row in payload[PREFIX + "diagnostics"]]
    rr._warnings = dict(report["warnings"])
    rr._resolved_integration_points = max(
        payload[f"{PREFIX}quadrature_{index}__times_au"].size
        for index in range(len(rr.all_input_data))
    )
    return rr, TemperatureOptions(**dict(meta["options"], workers=workers))
