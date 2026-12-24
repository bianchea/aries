"""Typed signal syntax: one quantum result, followed by scalar operations.

Parsing never executes Python. A tuple denotes ordered operators in a single
expectation; it is not a collection of output requests.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import Enum


class Operator(Enum):
    P = 'P'
    E = 'E'


@dataclass(frozen=True)
class Expectation:
    operators: tuple[Operator, ...]


@dataclass(frozen=True)
class TransitionAmplitude:
    pass


@dataclass(frozen=True)
class SignalTransform:
    operation: str
    result: Expectation | TransitionAmplitude
    reference: str | None = None

    def output_metadata(self, quantity: str, units: str) -> tuple[str, str]:
        """Return the quantity and units after applying this measurement."""
        if self.operation == 'absorption':
            return 'absorption_cross_section', 'm^2'
        if self.operation in {'real', 'imag', 'negative_imaginary'}:
            return f'{self.operation}_{quantity}', units
        return 'quadratic_correlation', f'({units})^2'


def parse_signal(text, observations=1):
    """Normalize shorthand to a typed, completed quantum result.

    Only P/E may occur inside an operator tuple. A is a projected amplitude,
    and scalar measurement operations follow the completed quantum result.
    """
    if observations < 1:
        raise ValueError('a quantum expectation requires at least one observation')

    def quantum(node):
        if isinstance(node, ast.Name):
            if node.id == 'A':
                return TransitionAmplitude()
            if node.id in ('P', 'E'):
                return Expectation((Operator(node.id),) * observations)
        if isinstance(node, ast.Tuple) and node.elts:
            if len(node.elts) != observations:
                raise ValueError(f'operator tuple requires {observations} observation legs')
            if any(not isinstance(n, ast.Name) or n.id not in ('P', 'E') for n in node.elts):
                raise ValueError('operator tuples contain only P and E; post-expectation operations belong outside the tuple')
            return Expectation(tuple(Operator(n.id) for n in node.elts))
        raise ValueError('expected P, E, A, or an ordered tuple of P/E operators')

    try:
        node = ast.parse(text.strip(), mode='eval').body
    except (SyntaxError, ValueError) as exc:
        raise ValueError('invalid signal expression') from exc
    negative_imaginary = isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
    if negative_imaginary:
        node = node.operand
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'imag'):
            raise ValueError('a leading minus is supported only for -imag(result)')
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError('signal calls require a supported named operation without keyword arguments')
        if node.func.id == 'abs2' and len(node.args) == 1:
            return SignalTransform('abs2', quantum(node.args[0]))
        if node.func.id in {'real', 'imag', 'absorption'} and len(node.args) == 1:
            result = quantum(node.args[0])
            if not isinstance(result, Expectation):
                raise ValueError('spectral components and absorption operate on expectations, not projected A')
            if observations > 1 and not isinstance(node.args[0], ast.Tuple):
                raise ValueError('multiple observations require an explicit ordered operator tuple')
            if node.func.id == 'absorption' and result.operators != (Operator.P,):
                raise ValueError('absorption requires a single linear polarization P')
            return SignalTransform('negative_imaginary' if negative_imaginary else node.func.id, result)
        if (node.func.id == 'dI' and len(node.args) == 2 and
                isinstance(node.args[1], ast.Name)):
            result = quantum(node.args[0])
            if not isinstance(result, Expectation) or result.operators != (Operator.E,):
                raise ValueError('dI requires a single emitted-field expectation and one reference field')
            return SignalTransform('dI', result, node.args[1].id)
        raise ValueError('supported operations are abs2, real, imag, -imag, absorption(P), and dI(E, field)')
    return quantum(node)


def quantum_result(expression):
    return expression.result if isinstance(expression, SignalTransform) else expression


def signal_text(expression):
    if isinstance(expression, SignalTransform):
        args = signal_text(expression.result)
        if expression.operation == 'negative_imaginary':return f'-imag({args})'
        if expression.reference is not None:
            args += ', ' + expression.reference
        return f'{expression.operation}({args})'
    if isinstance(expression, TransitionAmplitude):
        return 'A'
    return '(' + ', '.join(op.value for op in expression.operators) + (',)' if len(expression.operators) == 1 else ')')


def transform_expectation(values, expectation, leg_frequencies):
    """Apply each E conversion to its own frequency-domain observation leg.

    Each frequency is already shaped for broadcasting on that leg. None means
    time-domain/unknown representation, for which +i*omega is not defined.
    """
    from ..optical_math import emitted_field
    if len(leg_frequencies) != len(expectation.operators):
        raise ValueError('one frequency representation is required per observation leg')
    for operator, frequency in zip(expectation.operators, leg_frequencies):
        if operator is Operator.E:
            if frequency is None:
                raise ValueError('E requires a frequency-domain representation for its own observation leg; time-domain emitted-field correlations are not implemented')
            values = emitted_field(values, frequency)
    return values


def transform_signal(values, expression, *, leg_frequencies, reference=None):
    """Operate on a completed, coherently assembled expectation."""
    import numpy as np
    from ..optical_math import heterodyne
    result = quantum_result(expression)
    if not isinstance(result, Expectation):
        raise ValueError('projected amplitudes use the existing Raman measurement route')
    values = transform_expectation(values, result, leg_frequencies)
    if isinstance(expression, SignalTransform):
        if expression.operation == 'abs2':
            return np.abs(values)**2
        if expression.operation == 'real':return np.real(values)
        if expression.operation == 'imag':return np.imag(values)
        if expression.operation == 'negative_imaginary':return -np.imag(values)
        if expression.operation == 'absorption':
            from .absorption import Absorption
            if reference is None or leg_frequencies[0] is None:
                raise ValueError('absorption needs a resolved frequency and driving-field normalization')
            return Absorption.from_polarization(values, leg_frequencies[0], reference)
        if reference is None:
            raise ValueError('reference field spectrum was not resolved during preparation')
        return heterodyne(reference, values)
    return values
