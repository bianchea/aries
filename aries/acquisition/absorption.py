"""Physical intrinsic absorption cross section."""

import numpy as np

from .base import Acquisition
from ._common import (absorption_cross_section, response_values,
                      observable)
from ..core import Domain, QuantityKind


class Absorption(Acquisition):
    @staticmethod
    def from_polarization(polarization, frequency, reference):
        """Normalize a linear polarization by its finite driving spectrum."""
        reference = np.asarray(reference, complex)
        if not np.isfinite(reference).all() or np.any(reference == 0):
            raise ValueError('absorption requires a finite nonzero driving-field spectrum')
        return absorption_cross_section(np.asarray(polarization, complex)/reference, frequency)

    def evaluate(self, pathways, fields, optics):
        source = pathways.quantities[optics.input_id]
        if (source.kind is not QuantityKind.POLARIZABILITY or
                source.domain is not Domain.FREQUENCY or
                source.units != "au_polarizability" or len(source.axes) != 1):
            raise ValueError(
                "Abs requires a typed polarizability in the frequency domain, "
                "with one axis and atomic-unit values")
        if (optics.output_spec.kind is not QuantityKind.ABSORPTION_CROSS_SECTION or
                optics.output_spec.units != "m^2"):
            raise ValueError("Abs output must be a physical cross section in m^2")
        axis = source.axes[0]
        frequency = np.asarray(pathways.coordinates[axis], float)
        values = np.asarray(response_values(pathways, optics), complex)
        shape = [1] * values.ndim
        shape[source.axes.index(axis)] = frequency.size
        result = absorption_cross_section(values, frequency.reshape(shape))
        return observable(pathways, optics.output_spec, result, "Absorption",
                          details={"formula": "4*pi*alpha_fs*a0^2*omega*Im(alpha)",
                                   "units": "m^2"})
