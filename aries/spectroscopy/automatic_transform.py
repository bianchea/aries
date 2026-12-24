"""Bind declared projected transforms and stationary reference energies.

Temporal rules are frozen by the common engine during preparation. Projected
closure and reference-energy conventions remain response physics. Automatic
damped half-lines use cheap Gaussian spectral metadata in the neutral planner;
its surrogate defects are not a complete molecular-tensor error certificate.
"""

from __future__ import annotations

import numpy as np
from ..temporal.phase import exponential_frequency_shift


class TransformError(ValueError):
    """Raised when a declared transform lacks valid scientific inputs."""


def dephasing_from_dynamics(dynamics, ket, bra, *, require_coherence=True):
    """Report the common interval rate for a projected transform."""
    from .calculation_bundle import CalculationBundleError, DynamicsSpec

    if dynamics is None:
        dynamics = DynamicsSpec()
    try:
        gamma = dynamics.decay_rate(ket, bra, require_coherence=require_coherence)
    except CalculationBundleError as exc:
        raise TransformError(str(exc)) from exc
    declared = dynamics.propagation(ket, bra)
    return gamma, {
        "interval": f"{ket}/{bra}",
        "value_au": gamma,
        "value_cm-1": gamma * 219474.6313705,
        "source": "declared" if declared and declared.declared else "default",
        "symmetric": bool(declared.symmetric) if declared else False,
        "reference": declared.reference if declared else None,
    }


def _reference_surface_data(model, surface_name):
    """Return the exact harmonic frequencies/energy used by the Gaussian IR."""
    surface = model.surfaces.get(surface_name)
    if surface is None:
        raise TransformError(
            f"reference state names unknown molecular surface {surface_name!r}")
    route = model._electronic_route()
    if route is not None and surface_name in route[:2]:
        from ..electronic import electronic_model_to_arrays
        reference, target, mode = route
        metadata = model.surfaces[target].metadata.get("metadata") or {}
        converted = electronic_model_to_arrays(
            model.backend_arrays, mode=mode,
            frequency_units=metadata.get("frequency_units", "cm-1"))
        generated = converted.registry_arrays(reference, target)
        frequencies = np.asarray(
            generated[f"{surface_name}/frequencies"], float).reshape(-1)
        energy = generated[f"{surface_name}/energy"]
    else:
        arrays = surface.arrays
        if "frequencies" not in arrays:
            raise TransformError(
                f"reference surface {surface_name!r} has no harmonic frequencies")
        frequencies = np.asarray(arrays["frequencies"], float).reshape(-1)
        energy = arrays.get("energy", 0.0)
    energy = np.asarray(energy).reshape(-1)
    energy = 0.0 if energy.size == 0 else energy[0]
    energy = complex(energy)
    if abs(energy.imag) > 1e-13:
        raise TransformError(
            f"reference surface {surface_name!r} must have a real energy")
    return frequencies, float(energy.real)


def stationary_reference_energy(model, reference_state, boundaries):
    """Resolve the stationary reference eigenenergy in atomic units.

    Harmonic surface energy is an additive global energy-origin anchor. The
    canonical ground surface normally has zero energy; retaining the anchor
    makes a common shift of all surface energies cancel against the active
    propagator. The Gaussian propagator includes the active harmonic
    zero-point phase, so the reference eigenenergy must also include its
    zero-point energy as well as the vibrational excitation quanta.
    """
    label = reference_state.boundary
    if label is None or label not in boundaries:
        raise TransformError("propagated amplitude needs a resolved reference boundary")
    occupations = np.asarray(boundaries[label], dtype=int).reshape(-1)
    if np.any(occupations < 0):
        raise TransformError("reference-state occupations must be non-negative")
    frequencies, surface_energy = _reference_surface_data(
        model, reference_state.surface)
    if frequencies.shape != occupations.shape:
        raise TransformError(
            f"reference boundary {label!r} has {occupations.size} occupations, "
            f"but surface {reference_state.surface!r} has "
            f"{frequencies.size} frequencies")
    if (not np.all(np.isfinite(frequencies)) or
            np.any(frequencies <= 0.0)):
        raise TransformError(
            f"reference surface {reference_state.surface!r} frequencies "
            "must be finite and positive")
    return float(surface_energy + np.dot(occupations + 0.5, frequencies))


def _amplitude_timing(spectroscopy, experiment, axes):
    """Distinguish a stationary source from an explicit physical event clock."""
    from .requests import DifferenceCoordinate, FrequencyCoordinate, ObservationTime

    coordinates = (axis.coordinate for axis in axes)
    physical_time = any(isinstance(
        c.source if isinstance(c, FrequencyCoordinate) else c,
        (DifferenceCoordinate, ObservationTime)) for c in coordinates)
    driven = [step for step in spectroscopy.steps if step.use.fields]
    finite = any(experiment.fields[experiment.bindings.get(f.name, f.name)].profile
                 in {"gaussian", "impulsive"} for step in driven for f in step.use.fields)
    # A single spectral incident field can still specify a stationary transform.
    finite_chain = finite and (len(driven) > 1 or len(spectroscopy.steps) == 1 or physical_time)
    stationary = not finite_chain and (bool(driven) or not physical_time)
    return stationary, physical_time or finite_chain


def _boundary_phases(plan, model):
    """One initial and one final phase per projected vibrational output."""
    initial = stationary_reference_energy(model, plan.states[0], plan.boundaries)
    final = plan.states[-1]
    assignments = plan.output_assignments or (plan.boundaries[final.boundary],)
    energies = tuple(stationary_reference_energy(
        model, final, {**plan.boundaries, final.boundary: assignment})
        for assignment in assignments)
    last = len(plan.properties) - 1
    phases = tuple(tuple((energy if j == last else 0.) - (initial if j == 0 else 0.)
                         for j in range(last + 1)) for energy in energies)
    return initial, phases


def projected_amplitude_context(spectroscopy, experiment, compiled, *,
                                dynamics=None, request_plan=None,
                                numerics=None, model=None, axes=()):
    """Bind the physical rates and boundary phases once for every amplitude."""
    from .pathway_compiler import CompiledAmplitude
    if not isinstance(compiled, CompiledAmplitude):
        raise TransformError("projected propagation requires a compiled amplitude")
    plan = compiled.amplitude_plan
    stationary, physical = _amplitude_timing(spectroscopy, experiment, axes)
    if not plan.intervals and not physical:
        return None  # Local matrix element with no propagation.
    if model is None:
        raise TransformError("projected amplitude preparation needs the molecular model")

    operations = getattr(request_plan, "amplitude_coordinates", ())
    requested = {op.interval: op for op in operations}
    rates = []
    reports = []
    for index, interval in enumerate(plan.intervals):
        op = requested.get(index)
        rate, report = dephasing_from_dynamics(
            dynamics, interval.active_state.surface, interval.reference_state.surface,
            require_coherence=stationary and (op is None or op.operation == "fourier"))
        rates.append(rate)
        reports.append(report)

    initial, phases = _boundary_phases(plan, model)
    # Projection energies bound the sideband range for all requested heads.
    # Their physical phases are bound separately by the amplitude executor.
    context = dict(scalar_interval_rates=tuple(rates), boundary_phase_coefficients=phases)
    if plan.intervals:
        freq, energy = _reference_surface_data(model, plan.states[-1].surface)
        vacuum = energy + .5 * freq.sum()
        context['projection_width'] = max(abs(row[-1] - vacuum) for row in phases)
    if stationary and plan.intervals:
        context.update(_stationary_transform(
            spectroscopy, experiment, plan, numerics, requested, initial, rates, reports))
    if physical:
        context.update(physical_event_binding=True, interval_operations=operations,
                       stationary_coefficient=stationary and bool(plan.intervals),
                       boundary_phases_bound=all(row == phases[0] for row in phases))
    elif all(item["operation"] not in {"fourier", "integrate"} or
             item["quadrature"] is not None for item in context["contexts"]):
        from ..temporal.inference import resolve_interval_contexts
        context["resolved_temporal_plan"] = resolve_interval_contexts(
            context["contexts"], materialize=False)
    return context


def _stationary_transform(spectroscopy, experiment, plan, numerics, requested,
                          reference_energy, rates, reports):
    """Attach carrier frequencies and one-sided quadrature to bound intervals."""
    occurrences = [field for step in spectroscopy.steps for field in step.use.fields]
    incident_name = occurrences[0].name if occurrences else None
    physical_name = experiment.bindings.get(incident_name, incident_name)
    carrier = experiment.fields[physical_name].carrier_frequency if incident_name else None
    values = {} if numerics is None else numerics.values
    grid_values = dict(values.get("projected_transform", {}))
    tmax, npoints = grid_values.get("tmax"), grid_values.get("npoints")
    if (tmax is None) != (npoints is None):
        raise TransformError(
            "explicit projected-transform quadrature needs both tmax and npoints")
    grid = None
    if tmax is not None:
        tmax, npoints = float(tmax), int(npoints)
        t0 = float(grid_values.get("t0", 0.01))
        if npoints < 2 or tmax <= t0:
            raise TransformError("transform grid needs npoints >= 2 and tmax > t0")
        grid = {"tmax": tmax, "npoints": npoints, "t0": t0}
    contexts = []
    signed_carrier = 0.0
    for index, interval in enumerate(plan.intervals):
        use = plan.properties[index]
        for field in use.fields:
            bound = experiment.fields[experiment.bindings.get(field.name, field.name)]
            if bound.carrier_frequency is None and index not in requested:
                raise TransformError("an implicit amplitude transform needs a field carrier; declare an interval operation")
            if bound.carrier_frequency is not None:
                signed_carrier += (field.sign or 1) * bound.carrier_frequency
        operation = requested.get(index)
        reference = interval.reference_state
        active, incoming = interval.active_state.surface, reference.surface
        kind = operation.operation if operation else "fourier"
        gamma, report = rates[index], reports[index]
        interval_grid=grid
        if kind=='integrate' and operation is not None and len(operation.values)>=2:
            interval_grid={'times':tuple(operation.values),'t0':operation.values[0],
                           'tmax':operation.values[-1],'npoints':len(operation.values)}
        frequencies = (operation.values if operation and kind == "fourier"
                       else (signed_carrier,) if kind == "fourier" else ())
        contexts.append({
            "interval_id": f"interval_{index}",
            "kernel_coordinate": "tau" if len(plan.intervals) == 1 else f"tau_{index}",
            "coordinate": operation.coordinate if operation else f"interval_{index}",
            "operation": kind,
            "sign": operation.sign if operation else 1,
            "values": operation.values if operation and kind != "fourier" else (),
            "frequency_coordinate": operation.frequency_coordinate if operation else f"omega_interval_{index}",
            "physical_frequencies": tuple(frequencies),
            # Presentation only. Execution binds the reference phase as an
            # exponential; it does not substitute this shifted frequency grid.
            "effective_transform_frequencies": exponential_frequency_shift(
                frequencies,-1j*reference_energy,operation.sign if operation else 1),
            "reference_state": {"surface": reference.surface, "boundary": reference.boundary},
            "reference_energy_au": reference_energy,
            "interval": (active, incoming), "gamma": gamma, "dephasing": report,
            "quadrature": interval_grid})
    # Single-axis presentation remains compatible; all numerical operations
    # are owned by the interval contexts, including the stationary reference.
    output_order = tuple(item.frequency_coordinate if item.operation == "fourier" else item.coordinate
                         for item in requested.values()
                         if item.operation in {"fourier", "sample", "keep"})
    return {**contexts[0], "output_coordinate_order": output_order, "incident_name": incident_name,
            "carrier": float(carrier) if carrier is not None else None,
            "contexts": tuple(contexts)}


def transform_explanation(context):
    """Human/JSON description of the resolved transform instruction."""
    if "contexts" not in context:
        return {"transform": "finite driven amplitude",
                "temporal_plan": context["integral_plan"].identity}
    grid = context["quadrature"]
    explanation = {
        "transform": "one-sided projected-amplitude transform",
        "inferred": grid is None,
        "physical_frequency_au": list(context["physical_frequencies"]),
        "reference_state": dict(context["reference_state"]),
        "reference_energy_au": context["reference_energy_au"],
        "transform_sign": context.get("sign",1),
        "effective_transform_frequency_au": list(
            context["effective_transform_frequencies"]),
        "dephasing": context["dephasing"],
        "quadrature": ("automatic temporal quadrature" if context.get("operation") in {"fourier","integrate"}
                       else "declared coordinate values") if grid is None else "explicit numerical grid",
    }
    if grid is not None:
        explanation["grid"] = {key: value for key, value in grid.items()
                               if key != "times"}
    explanation["interval_contexts"] = [{
        key: item[key] for key in ("interval_id", "coordinate", "operation",
                                  "physical_frequencies", "reference_state",
                                  "reference_energy_au", "effective_transform_frequencies",
                                  "sign", "gamma", "dephasing")}
        for item in context["contexts"]]
    return explanation


__all__ = (
    "TransformError", "dephasing_from_dynamics", "projected_amplitude_context",
    "stationary_reference_energy", "transform_explanation",
)
