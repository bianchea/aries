"""Homodyne intensity of the coherently assembled emitted field."""

import numpy as np

from .base import Acquisition
from ._common import response_values, emitted_field, observable


class EmittedIntensity(Acquisition):
    def evaluate(self, pathways, fields, optics):
        polarization = response_values(pathways, optics)
        field = emitted_field(polarization, optics.frequency,
                              getattr(optics, "positive_propagation_constant", 1.0))
        values = np.abs(field) ** 2
        return observable(pathways, optics.output_spec, values, "EmittedIntensity",
                          details={"coherent_before_intensity": True})
