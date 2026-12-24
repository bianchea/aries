"""Quantity contracts for acquisition operations, before numerical lowering."""
from dataclasses import dataclass
from ..core import QuantityKind as K
from .schema import SpectroscopyError


class AcquisitionTypeError(SpectroscopyError):
    pass


@dataclass(frozen=True)
class AcquisitionOperation:
    name: str
    accepted: tuple[K, ...]
    output: K
    field: str | None = None


def acquisition_operations(measurement):
    polarization = AcquisitionOperation('P', (K.RESPONSE_FUNCTION, K.POLARIZATION), K.POLARIZATION)
    emitted = AcquisitionOperation('E', (K.POLARIZATION,), K.EMITTED_FIELD)
    kind = measurement.kind
    if kind in {'A', '|A|2'}:
        return (AcquisitionOperation(kind, (K.PROJECTED_AMPLITUDE,),
                K.PROJECTED_AMPLITUDE if kind == 'A' else K.SCALAR_OBSERVABLE),)
    if kind == 'P':
        return (polarization,)
    if kind == 'Abs':
        return (AcquisitionOperation('CausalPolarizability', (K.RESPONSE_FUNCTION,), K.POLARIZABILITY),
                AcquisitionOperation('Abs', (K.POLARIZABILITY,), K.ABSORPTION_CROSS_SECTION))
    if kind == 'E':
        return polarization, emitted
    if kind == '|E|2':
        return polarization, emitted, AcquisitionOperation(kind, (K.EMITTED_FIELD,), K.SCALAR_OBSERVABLE)
    if kind in {'I', 'dI'} and measurement.reference:
        return polarization, emitted, AcquisitionOperation('I', (K.EMITTED_FIELD,),
                                                          K.SCALAR_OBSERVABLE, measurement.reference)
    # Historical unqualified I is a quadratic polarization measurement, not
    # emitted intensity. Its explicit operation is retained in the contract.
    if kind == 'I':
        return polarization, AcquisitionOperation('|P|2', (K.POLARIZATION,), K.SCALAR_OBSERVABLE)
    raise AcquisitionTypeError(f'unsupported acquisition {kind!r}')


def validate_acquisition(native_kind, measurement):
    kind = native_kind
    operations = acquisition_operations(measurement)
    for operation in operations:
        if kind not in operation.accepted:
            def label(item):
                return 'AMPLITUDE' if item is K.PROJECTED_AMPLITUDE else item.name
            raise AcquisitionTypeError(
                f'pathway produces {label(kind)}; {operation.name} requires '
                + '/'.join(label(item) for item in operation.accepted))
        kind = operation.output
    return operations
