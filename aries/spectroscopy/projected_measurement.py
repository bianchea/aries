"""Measurement contracts for projected molecular tensors.

Spontaneous E1/E1 conversion is an optical measurement contract. It cannot
select molecular graphs, intervals, quadrature, or tensor output layouts.
"""
import numpy as np
from dataclasses import dataclass, replace
from .optical_contraction import (apply_measurement_patch,
    evaluate_measurement_combination)
from .molecular_energies import _transition_energy_cm
_HARTREE_TO_WAVENUMBER = 219474.6313705


@dataclass(frozen=True)
class _ProjectedOptics:
    incident_states: tuple
    detector: object
    isotropic: bool
    tensor_indices: tuple
    slot_vectors: tuple
    radiative_e1_e1: bool = False
    outgoing_wavenumber_cm: float | None = None


def prepare_projected_optics(prepared):
    """Resolve complete polarization configurations before molecular execution."""
    spectroscopy = prepared.spectroscopy
    experiment = prepared.bundle.experiment
    measurement = prepared.acquisition
    radiative = measurement.base.physical_contract == 'radiative_e1_e1'
    if radiative:
        _validate_radiative_e1_e1(prepared)
    indices = tuple(prepared.molecular_kernel.molecular_kernel.compiled_kernel.path.output.indices)
    property_slots = {use.property_name: prepared.model.property(use.property_name).optical_tensor_slots
                      for use in prepared.program.amplitude_plan.properties}
    def frozen_state(state):
        if state is None:
            return None
        def readonly(value):
            if value is None:
                return None
            value = np.array(value, copy=True)
            value.setflags(write=False)
            return value
        return replace(state, direction=readonly(state.direction),
            vector=readonly(state.vector), projector=readonly(state.projector),
            mixture=tuple((weight, readonly(vector)) for weight, vector in state.mixture))
    def bind(experiment):
        states, slots = [], []
        for step in spectroscopy.steps:
            labels = property_slots.get(step.use.property_name, ())
            for j, field in enumerate(step.use.fields):
                state = frozen_state(experiment.fields[experiment.bindings.get(field.name, field.name)].polarization)
                if field.sign == -1:
                    state=replace(state,vector=None if state.vector is None else state.vector.conj(),
                        mixture=tuple((w,v.conj()) for w,v in state.mixture))
                states.append(state)
                if j < len(labels):
                    slots.append((labels[j], state))
        # Named observation analyzers are bound to their actual quantum slots,
        # independently of whether an absolute terminal time was requested.
        from .optical_polarization import PolarizationState
        analyzers=experiment.detector.geometry.get('observation_polarizations',{})
        for step in spectroscopy.steps:
            observation=step.use.observation
            if observation is not None and observation.name in analyzers:
                labels=property_slots.get(step.use.property_name,())
                if len(labels)!=1:raise ValueError('electric-dipole observation requires one Cartesian slot')
                slots.append((labels[0],frozen_state(PolarizationState(observation.name,vector=np.asarray(analyzers[observation.name],complex).conj()))))
        from .requests import ObservationTime,FrequencyCoordinate
        if any(isinstance(axis.coordinate,ObservationTime) or isinstance(axis.coordinate,FrequencyCoordinate) and isinstance(axis.coordinate.source,ObservationTime) for axis in prepared.bundle.request.axes):
            final=spectroscopy.steps[-1].use
            labels=property_slots.get(final.property_name,())
            if not final.fields and len(labels)==1 and experiment.detector.polarization.symbol!='free' and not any(label==labels[0] for label,_ in slots):
                detector=frozen_state(experiment.detector.polarization)
                slots.append((labels[0],replace(detector,
                    vector=None if detector.vector is None else detector.vector.conj(),
                    mixture=tuple((w,v.conj()) for w,v in detector.mixture))))
        return _ProjectedOptics(tuple(states), frozen_state(experiment.detector.polarization),
                                _is_isotropic(experiment), indices, tuple(slots), radiative_e1_e1=radiative)
    measurement = prepared.acquisition
    contexts = tuple(bind(apply_measurement_patch(experiment, term.patch))
                     for term in measurement.terms)
    return contexts or (bind(experiment),)


def _validate_radiative_e1_e1(prepared):
    """Validate an explicitly selected electric-dipole radiation contract."""
    plan = prepared.program.amplitude_plan
    if len(plan.properties) != 2:
        raise ValueError("radiative_e1_e1 requires one incoming and one radiative operator")
    incoming, outgoing = plan.properties
    if len(incoming.fields) != 1 or outgoing.fields:
        raise ValueError("radiative_e1_e1 requires one incoming field and a free outgoing operator")
    blocks = tuple(prepared.model.property(use.property_name) for use in plan.properties)
    if any(block.property_kind != "electric_dipole" or len(block.optical_tensor_slots) != 1
           for block in blocks):
        raise ValueError("radiative_e1_e1 requires electric-dipole operators with Cartesian slots")
    context = prepared.amplitude_transform
    if not context or len(context.get("contexts",())) != 1 or context["operation"] != "fourier":
        raise ValueError("radiative_e1_e1 requires a defined incoming transform frequency")


def _complex_tree(value):
    array = np.asarray(value, dtype=complex)
    if array.ndim == 0:
        return [float(array.real), float(array.imag)]
    return [_complex_tree(item) for item in array]


def _is_isotropic(experiment):
    val = str(experiment.orientation_distribution).strip().lower()
    if val not in {"isotropic", "oriented"}:
        raise ValueError(
            f"unsupported orientation_distribution {experiment.orientation_distribution!r}; expected 'isotropic' or 'oriented'")
    return val == "isotropic"


def measure_projected_amplitude(prepared, amplitude):
    """Apply optical contraction and the requested measurement after transform."""
    spectroscopy = prepared.spectroscopy
    experiment = prepared.bundle.experiment
    measurement = getattr(prepared, "acquisition", getattr(spectroscopy, "measurement", None))
    from ..acquisition import resolve_acquisition
    physical_acquisition = resolve_acquisition(measurement.kind)
    optical_context = prepared._projected_optics[0]
    contract = measurement.base.physical_contract if hasattr(measurement, "base") else measurement.physical_contract
    radiative = optical_context.radiative_e1_e1
    context = prepared.amplitude_transform
    entries = []
    assignments = amplitude.output_assignments or ((),)
    multi_output = len(assignments) > 1
    coordinate_axes = (amplitude.transform or {}).get("coordinate_axes", ())
    shape = tuple(len(amplitude.coordinates[name]) for name in coordinate_axes)
    evaluated = []
    for point in np.ndindex(shape):
        value = amplitude.tensors[point] if point else amplitude.tensors[0]
        for output_index in range(len(assignments)):
            evaluated.append((output_index, point, value[output_index] if multi_output else value))
    for output_index, index, tensor in evaluated:
        frequency = (amplitude.coordinates[coordinate_axes[0]][index[0]]
                     if radiative and len(coordinate_axes) == 1 else None)
        entry = {"amplitude_tensor": _complex_tree(tensor),
                 "coordinates": {name: amplitude.coordinates[name][index[position]]
                                 for position, name in enumerate(coordinate_axes)}}
        outgoing_cm = None
        if radiative:
            transition_energy = _transition_energy_cm(
                prepared, prepared.molecular_kernel, assignments[output_index])
            incident_cm = (context["carrier"] if frequency is None else frequency) * _HARTREE_TO_WAVENUMBER
            if transition_energy is None:
                raise ValueError("radiative measurement requires a defined boundary transition energy")
            outgoing_cm = incident_cm - transition_energy
            entry.update({"incident_frequency_au": frequency,
                          "incident_frequency_cm-1": incident_cm,
                          "transition_energy_cm-1": transition_energy,
                          "outgoing_frequency_cm-1": outgoing_cm})
        entry_optics = replace(optical_context,
            radiative_e1_e1=radiative,
            outgoing_wavenumber_cm=outgoing_cm)
        if multi_output:
            entry["final_occupations"] = list(assignments[output_index])
            entry["output_id"] = f"output_{output_index:03d}"
        if hasattr(measurement, "terms"):
            configurations = iter(prepared._projected_optics)
            def evaluate_patch(patch):
                context = replace(next(configurations), radiative_e1_e1=radiative,
                                  outgoing_wavenumber_cm=outgoing_cm)
                return physical_acquisition.evaluate(tensor, (), context)

            measured, terms = evaluate_measurement_combination(
                measurement, evaluate_patch)
            entry["terms"] = [{
                "coefficient": coefficient,
                "patch": patch.as_dict(),
                "measurement": (value.get("quadratic_strength_au")
                    if isinstance(value, dict) else _complex_tree(value)),
            } for coefficient, patch, value in terms]
            if measurement.base.kind == "A":
                entry["amplitude"] = _complex_tree(measured)
            elif measurement.base.kind == "|A|2":
                strength = (measured["quadratic_strength_au"]
                            if isinstance(measured, dict) else np.real(measured))
                entry["quadratic_strength_au"] = (float(strength) if np.ndim(strength) == 0
                                                   else np.asarray(strength).tolist())
                if radiative and outgoing_cm is not None:
                    entry["differential_cross_section"] = float(sum(
                        coefficient * value["differential_cross_section"]
                        for coefficient, _patch, value in terms))
                    for term, (_coefficient, _patch, value) in zip(entry["terms"], terms):
                        term["differential_cross_section"] = value["differential_cross_section"]
            else:
                raise ValueError(
                    "projected measurement combinations support A and |A|2")
        elif measurement.kind == "A":
            value = physical_acquisition.evaluate(tensor, (), entry_optics)
            entry["amplitude"] = _complex_tree(value)
        elif measurement.kind == "|A|2":
            measured = physical_acquisition.evaluate(tensor, (), entry_optics)
            strength = (measured["quadratic_strength_au"]
                        if isinstance(measured, dict) else np.real(measured))
            entry["quadratic_strength_au"] = float(strength) if np.ndim(strength) == 0 else np.asarray(strength).tolist()
            if radiative and outgoing_cm is not None:
                entry["differential_cross_section"] = measured[
                    "differential_cross_section"]
        else:
            raise ValueError(
                f"projected amplitudes do not support @{measurement.kind}")
        entries.append(entry)

    coordinates = dict(amplitude.coordinates)
    result = {
        "measurement": measurement.kind,
        "amplitude_quantity": "projected_amplitude",
        "tensor_indices": list(amplitude.tensor_indices),
        "coordinates": coordinates,
        "amplitude_tensor": _complex_tree(
            amplitude.tensors[0] if len(amplitude.tensors) == 1
            and not coordinate_axes else amplitude.tensors),
        "transform": amplitude.transform,
        "radiative_coupling": "E1/E1" if radiative else None,
        "results": entries,
        "provenance": {"prepared_plan": prepared.plan_identity,
                       "measurement_contract": contract or measurement.kind,
                       "contract_source": "explicit acquisition"},
    }
    if multi_output:
        result["output_assignments"] = [list(item) for item in assignments]
    strengths = [item["quadratic_strength_au"] for item in entries
                 if "quadratic_strength_au" in item]
    if strengths:
        result["quadratic_strength_au"] = strengths[0] if len(strengths) == 1 else strengths
    cross_sections = [item["differential_cross_section"] for item in entries
                      if "differential_cross_section" in item]
    if cross_sections:
        result["differential_cross_section"] = (
            cross_sections[0] if len(cross_sections) == 1 else cross_sections)
        result["cross_section_units"] = "cm2/(sr mol)"
    return result
