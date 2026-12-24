"""Physical Acquisition implementations for the generic spectroscopy engine."""

from .correlation import Correlation
from .absorption import Absorption
from .amplitude import Amplitude
from .amplitude_intensity import AmplitudeIntensity
from .base import Acquisition
from .differential_intensity import DifferentialIntensity
from .emitted_field import EmittedField
from .emitted_intensity import EmittedIntensity
from .polarization import Polarization
from .reference_intensity import PolarizationIntensity, ReferenceIntensity

ACQUISITIONS = {
    "C": Correlation,
    "A": Amplitude,
    "|A|2": AmplitudeIntensity,
    "P": Polarization,
    "E": EmittedField,
    "|E|2": EmittedIntensity,
    "I": ReferenceIntensity,
    "dI": DifferentialIntensity,
    "Abs": Absorption,
}


def resolve_acquisition(name, *, field_count=None):
    if name == "I" and field_count == 0:
        return PolarizationIntensity()
    try:
        return ACQUISITIONS[name]()
    except KeyError as error:
        raise ValueError(f"unsupported acquisition {name!r}") from error


__all__ = ("Acquisition", "ACQUISITIONS", "resolve_acquisition",
           "Amplitude", "AmplitudeIntensity", "Polarization", "EmittedField",
           "EmittedIntensity", "ReferenceIntensity", "DifferentialIntensity",
           "Absorption")
