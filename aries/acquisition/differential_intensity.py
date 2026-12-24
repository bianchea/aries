"""Reference-subtracted heterodyne intensity change."""

import numpy as np

from .base import Acquisition
from ._common import (response_values, emitted_field, heterodyne,
                      observable)


class DifferentialIntensity(Acquisition):
    n_fields = 1

    def evaluate(self, pathways, fields, optics):
        (reference,) = fields
        local_oscillator = getattr(optics, "local_oscillator", None)
        if local_oscillator is None:
            raise ValueError("reference field was not resolved during preparation")
        signal = emitted_field(response_values(pathways, optics), optics.frequency,
                               getattr(optics, "positive_propagation_constant", 1.0))
        return observable(pathways, optics.output_spec,
                          heterodyne(local_oscillator, signal),
                          "DifferentialIntensity",
                          details={"formula": "2*Re(conj(E_ref)*E_signal)"})
