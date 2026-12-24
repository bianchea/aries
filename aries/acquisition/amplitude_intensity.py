"""Squared projected transition strengths."""

import numpy as np

from .base import Acquisition
from ..optical_math import differential_raman_cross_section
from ..tensors.optical import projected_strength


class AmplitudeIntensity(Acquisition):
    def evaluate(self, pathways, fields, optics):
        value = np.asarray(pathways, complex)
        occurrences = optics.incident_states
        if value.ndim == 0 or (not occurrences and not optics.slot_vectors):
            strength = np.abs(value) ** 2
            return self._radiative_result(strength, optics)
        if optics.tensor_indices and (len(optics.tensor_indices) != 2 or len(occurrences) != 1):
            from itertools import product
            from ..so3_isotropic import SO3Projector,contract_oriented
            slots=dict(optics.slot_vectors)
            if set(slots)!=set(optics.tensor_indices):
                raise ValueError("projected intensity requires all optical tensor axes to be contracted")
            states=tuple(slots[label] for label in optics.tensor_indices)
            ensembles=[((1.,state.vector),) if state.coherent else state.mixture for state in states]
            projector=SO3Projector(2*len(states)) if optics.isotropic else None
            outer=np.multiply.outer(value,value.conj()) if projector is not None else None
            strength=0.
            for realization in product(*ensembles):
                weight=np.prod([item[0] for item in realization]);vectors=tuple(item[1] for item in realization)
                term=(projector.average(outer,(*vectors,*(v.conj() for v in vectors)))
                      if projector is not None else abs(contract_oriented(value,vectors))**2)
                strength+=weight*np.real(term)
            return self._radiative_result(strength,optics)
        if len(occurrences) != 1 or optics.detector is None:
            raise ValueError("rank-two projected intensity requires one incident field and a detector")
        incident = occurrences[0]
        strength = np.real(projected_strength(value, incident,
            optics.detector, optics.isotropic))
        return self._radiative_result(strength, optics)

    @staticmethod
    def _radiative_result(strength, optics):
        if not getattr(optics, "radiative_e1_e1", False):
            return strength
        cross_section = differential_raman_cross_section(
            float(np.real(strength)), optics.outgoing_wavenumber_cm)
        return {"quadratic_strength_au": float(np.real(strength)),
                "differential_cross_section": cross_section}
