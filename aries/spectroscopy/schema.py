"""Schema primitives and errors for reusable spectroscopy declarations."""

from dataclasses import dataclass
from enum import Enum


from ..errors import SpectroscopyError


class SchemaError(SpectroscopyError):
    pass


class RoleBindingError(SpectroscopyError):
    pass


class AmbiguousFieldChangeOutput(SchemaError):
    """A field-change channel does not reduce to one +1 field slot."""


class FieldComponent(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        value = str(value).strip().lower()
        aliases = {"+": "positive", "plus": "positive", "-": "negative",
                   "minus": "negative", "conjugate": "negative"}
        try:
            return cls(aliases.get(value, value))
        except ValueError as exc:
            raise SchemaError("field component must be positive or negative") from exc


class Branch(str, Enum):
    KET = "ket"
    BRA = "bra"


class Direction(str, Enum):
    RAISING = "raising"
    LOWERING = "lowering"


class InitialStateKind(str, Enum):
    PURE_PRODUCT = "pure_product"


class ReadoutKind(str, Enum):
    POLARIZATION = "polarization"
    TRACE = "trace"
    POPULATION = "population"
    PROJECTED_TRANSITION_AMPLITUDE = "projected_transition_amplitude"


class SignalKind(str, Enum):
    POLARIZATION = "polarization"
    FIELD_CHANGE = "field_change"
    PROJECTED_AMPLITUDE = "projected_amplitude"


@dataclass(frozen=True)
class SignalContract:
    """Typed, spectroscopy-neutral contract for a requested output channel."""

    kind: SignalKind
    required_readout: ReadoutKind
    reference_field_role: str | None = None
    emitted_field_conversion: str | None = None

    @classmethod
    def build(cls, kind, readout, reduced_signature=()):
        kind = SignalKind(kind)
        readout = ReadoutKind(readout)
        required = {
            SignalKind.POLARIZATION: ReadoutKind.POLARIZATION,
            SignalKind.FIELD_CHANGE: ReadoutKind.POLARIZATION,
            SignalKind.PROJECTED_AMPLITUDE:
                ReadoutKind.PROJECTED_TRANSITION_AMPLITUDE,
        }[kind]
        if readout is not required:
            raise SchemaError(
                f"signal {kind.value!r} requires readout {required.value!r}, "
                f"not {readout.value!r}")
        if kind is SignalKind.FIELD_CHANGE:
            if len(reduced_signature) != 1 or reduced_signature[0][0] != 1:
                raise AmbiguousFieldChangeOutput(
                    "field_change signature must reduce to +1 times exactly one field slot")
            return cls(kind, required, reduced_signature[0][1],
                       "forward:+i*omega*polarization")
        return cls(kind, required)
