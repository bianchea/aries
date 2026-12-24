"""Same-surface harmonic transition energies for declared boundaries."""
from collections.abc import Mapping
import numpy as np
_HARTREE_TO_WAVENUMBER = 219474.6313705

def _surface_frequencies_cm(kernel, surface_name, model=None):
    units = None
    if model is not None and hasattr(model, "surfaces") and surface_name in model.surfaces:
        surf = model.surfaces[surface_name]
        meta = surf.metadata
        units = meta.get("frequency_units") or meta.get("units")
        if units is None and "metadata" in meta and isinstance(meta["metadata"], Mapping):
            units = meta["metadata"].get("frequency_units") or meta["metadata"].get("units")
    runtime = getattr(kernel.molecular_kernel, "runtime_context", None)
    surfaces = getattr(runtime, "surfaces", None) or {}
    surface = surfaces.get(surface_name)
    frequencies = getattr(surface, "frequencies", None)
    if frequencies is None:
        return None
    values = np.abs(np.asarray(frequencies, float).reshape(-1))
    if units is not None and str(units).lower() in {"cm-1", "wavenumber"}:
        return values
    return values * _HARTREE_TO_WAVENUMBER


def _transition_energy_cm(prepared, kernel, final_assignment=None):
    plan = prepared.program.amplitude_plan
    if plan.states[0].surface != plan.states[-1].surface:
        from .automatic_transform import stationary_reference_energy
        boundaries = dict(plan.boundaries)
        if final_assignment is not None:
            boundaries[plan.states[-1].boundary] = final_assignment
        return _HARTREE_TO_WAVENUMBER * (
            stationary_reference_energy(prepared.model, plan.states[-1], boundaries)
            - stationary_reference_energy(prepared.model, plan.states[0], boundaries))
    initial_label = plan.states[0].boundary
    final_label = plan.states[-1].boundary
    initial = plan.boundaries.get(initial_label)
    final = (plan.boundaries.get(final_label) if final_assignment is None
             else final_assignment)
    frequencies = _surface_frequencies_cm(kernel, plan.states[0].surface, model=prepared.bundle.model)
    if initial is None or final is None or frequencies is None:
        return None
    if len(initial) != len(frequencies) or len(final) != len(frequencies):
        return None
    return float(np.dot(np.asarray(final) - np.asarray(initial), frequencies))
