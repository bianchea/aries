"""Reference-field intensity readout."""

from .base import Acquisition

from ._common import (response_values, emitted_field, heterodyne,
                      observable)


class PolarizationIntensity(Acquisition):
    """Internal implementation for the existing unreferenced ``I`` form."""

    def evaluate(self, pathways, fields, optics):
        if fields:
            raise ValueError("unreferenced I does not accept field arguments")
        values = abs(response_values(pathways, optics)) ** 2
        return observable(pathways, optics.output_spec, values,
                          "PolarizationIntensity", details={"formula": "abs(P)**2"})


class ReferenceIntensity(Acquisition):
    n_fields = 1

    def evaluate(self, pathways, fields, optics):
        if len(fields) != self.n_fields:
            raise ValueError(f"I[field] requires exactly {self.n_fields} field argument")
        polarization = response_values(pathways, optics)
        (reference,) = fields
        local_oscillator = getattr(optics, "local_oscillator", None)
        if local_oscillator is None:
            raise ValueError("reference field was not resolved during preparation")
        signal = emitted_field(polarization, optics.frequency,
                               getattr(optics, "positive_propagation_constant", 1.0))
        values = heterodyne(local_oscillator, signal)
        return observable(pathways, optics.output_spec, values, "ReferenceIntensity",
                          details={"formula": "2*Re(conj(E_ref)*E_signal)"})
