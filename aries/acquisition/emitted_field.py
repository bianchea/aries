"""Forward emitted-field readout."""

from .base import Acquisition
from ._common import response_values, emitted_field, observable


class EmittedField(Acquisition):
    def evaluate(self, pathways, fields, optics):
        values = emitted_field(response_values(pathways, optics), optics.frequency,
                               getattr(optics, "positive_propagation_constant", 1.0))
        return observable(pathways, optics.output_spec, values, "EmittedField",
                          details={"convention": "+i*C*omega*P"})
