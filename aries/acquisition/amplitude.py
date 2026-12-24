"""Complex projected transition amplitudes."""

import numpy as np

from .base import Acquisition
from ..tensors.optical import projected_amplitude, reduce_explicit_slots


class Amplitude(Acquisition):
    def evaluate(self, pathways, fields, optics):
        value = np.asarray(pathways, complex)
        occurrences = optics.incident_states
        if value.ndim == 0 or (not occurrences and not optics.slot_vectors):
            return value
        if optics.detector is not None and optics.detector.symbol == 'free':
            if optics.isotropic:
                from ..so3_isotropic import SO3Projector
                value=SO3Projector(len(optics.tensor_indices)).average_tensor(value)
            return reduce_explicit_slots(value,optics.tensor_indices,optics.slot_vectors)
        if optics.tensor_indices and (len(optics.tensor_indices) != 2 or len(occurrences) != 1):
            if optics.isotropic:
                from ..so3_isotropic import SO3Projector
                value=SO3Projector(len(optics.tensor_indices)).average_tensor(value)
            return reduce_explicit_slots(value, optics.tensor_indices, optics.slot_vectors)
        if len(occurrences) != 1 or optics.detector is None:
            raise ValueError("rank-two projected amplitude requires one incident field and a detector")
        incident = occurrences[0]
        return projected_amplitude(value, incident,
                                   optics.detector,
                                   optics.isotropic)
