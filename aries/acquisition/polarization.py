"""Complex polarization readout."""

from .base import Acquisition
from ._common import response_values, observable


class Polarization(Acquisition):
    def evaluate(self, pathways, fields, optics):
        values = response_values(pathways, optics)
        return observable(pathways, optics.output_spec, values,
                          "ComplexPolarization", details={"coherent": True})
