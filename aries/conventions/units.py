"""Small, explicit boundary conversion layer; the engine uses atomic units."""

from dataclasses import dataclass

HARTREE_PER_EV = 1.0 / 27.211386245988
HARTREE_PER_WAVENUMBER = 1.0 / 219474.63136320
ATOMIC_TIME_PER_FS = 1.0 / 0.024188843265857


@dataclass(frozen=True)
class Energy:
    value: float
    unit: str = "hartree"
    @property
    def atomic_units(self):
        return convert_energy(self.value, self.unit, "hartree")


@dataclass(frozen=True)
class Wavenumber:
    value: float
    unit: str = "cm-1"
    @property
    def atomic_units(self):
        return convert_energy(self.value, self.unit, "hartree")


@dataclass(frozen=True)
class Time:
    value: float
    unit: str = "au"
    @property
    def atomic_units(self):
        return convert_time(self.value, self.unit, "au")


def convert_energy(value, source, target="hartree"):
    factors = {"hartree": 1.0, "au": 1.0, "atomic": 1.0, "atomic_unit": 1.0, "ev": HARTREE_PER_EV,
               "cm-1": HARTREE_PER_WAVENUMBER}
    source = source.strip().lower(); target = target.strip().lower()
    if source not in factors or target not in factors:
        raise ValueError("unsupported energy unit conversion %s -> %s" % (source, target))
    return float(value) * factors[source] / factors[target]


def convert_time(value, source, target="au"):
    factors = {"au": 1.0, "atomic_time": 1.0, "fs": ATOMIC_TIME_PER_FS}
    source = source.strip().lower(); target = target.strip().lower()
    if source not in factors or target not in factors:
        raise ValueError("unsupported time unit conversion %s -> %s" % (source, target))
    return float(value) * factors[source] / factors[target]
