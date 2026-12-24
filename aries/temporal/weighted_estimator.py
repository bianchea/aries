"""A priori one-coordinate calibration of explicitly approximate scalar models.

The callback is a cheap supplied surrogate, never the opaque response kernel.
No full tensor-product response or production convergence run is performed.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre


class EstimationLimit(ArithmeticError):
    """Bounded surrogate calibration could not establish a useful initial rule."""


@lru_cache(maxsize=128)
def _rule(order):
    return roots_legendre(order)


@dataclass(frozen=True)
class WeightedOrderEstimate:
    order: int
    calibrated_order: int
    reference_order: int
    defect: float
    reference_defect: float
    surrogate_rows: int


def estimate_order(bounds, contexts, coordinate, evaluate, tolerance, *, safety=1.125,
                   maximum_order=6144, row_budget=1_200_000):
    """Choose an ordinary GL order using independent high-order scalar probes.

    Columns are contexts/output probes. Complex moments use their shared peak
    scale, while the positive envelope is checked separately. Thus physical
    phase cancellation cannot make the complex error budget too permissive.
    Vanishing individual columns do not demand relative precision. The returned
    order includes a modest resolution safety margin.
    This calibrates only the supplied model, not the true molecular tensor.
    """
    lo, hi = map(float, bounds)
    contexts = np.atleast_2d(np.asarray(contexts, float))
    if not np.isfinite((lo, hi, tolerance, safety)).all() or hi <= lo or not 0 < tolerance < 1 or safety < 1:
        raise ValueError('finite increasing bounds, positive tolerance and safety >=1 required')
    if not 0 <= coordinate < contexts.shape[1]:
        raise ValueError('surrogate coordinate outside context rows')
    if contexts.ndim != 2 or not len(contexts) or not np.isfinite(contexts).all():
        raise ValueError('finite nonempty surrogate context rows are required')
    if maximum_order < 192:
        raise EstimationLimit('weighted scalar reference needs an order budget of at least 192')
    cache = {}; used = 0

    def moments(n, samples):
        nonlocal used
        if used + n * len(samples) > row_budget:
            raise EstimationLimit('weighted surrogate row budget exhausted')
        x, w = _rule(n)
        times = lo + (hi - lo) * (x + 1) / 2
        rows = np.repeat(samples, n, axis=0)
        rows[:, coordinate] = np.tile(times, len(samples))
        values = np.asarray(evaluate(rows), complex)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or len(values) != len(rows) or not np.isfinite(values).all():
            raise EstimationLimit('nonfinite or incorrectly shaped surrogate values')
        values = values.reshape(len(samples), n, -1)
        result = np.einsum('cnf,n->cf', values, w) * (hi - lo) / 2
        envelope = np.einsum('cnf,n->cf', abs(values), w) * (hi - lo) / 2
        used += len(rows)
        return result, envelope

    def integrate(n):
        if n not in cache:
            cache[n] = moments(n, contexts)
        return cache[n]

    previous, previous_envelope = integrate(128)
    reference_defect = np.inf
    def scales(moment, envelope, previous=None, previous_envelope=None):
        amplitude = float(np.max(abs(moment)))
        mass = float(np.max(envelope))
        if previous is not None:
            amplitude = max(amplitude, float(np.max(abs(previous))))
            mass = max(mass, float(np.max(previous_envelope)))
        if mass <= 0:
            raise EstimationLimit('all-zero scalar probes do not establish resolution')
        if amplitude <= 64 * np.finfo(float).eps * mass:
            raise EstimationLimit('cancelled scalar moments do not establish relative resolution')
        return amplitude, mass
    for reference_order in (192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144):
        if reference_order > maximum_order:
            break
        reference, envelope = integrate(reference_order)
        amplitude, mass = scales(reference, envelope, previous, previous_envelope)
        reference_defect = max(float(np.max(abs(reference - previous))) / amplitude,
                               float(np.max(abs(envelope - previous_envelope))) / mass)
        if reference_defect <= tolerance / 8:
            break
        previous, previous_envelope = reference, envelope
    else:
        raise EstimationLimit('weighted scalar reference order exhausted')
    if reference_defect > tolerance / 8:
        raise EstimationLimit('weighted scalar reference not resolved')
    amplitude, mass = scales(reference, envelope)
    # The worst error over any subset is a lower bound on the full
    # maximum. Reject poor candidates at the strongest context first.
    # Accepted orders always cover every context and frequency.
    lead = int(np.argmax(np.max(envelope, axis=1)))
    first = slice(lead, lead + 1)
    def error(order):
        if len(contexts) >= 4 and order not in cache:
            sample, magnitude = moments(order, contexts[first])
            lower = max(float(np.max(abs(sample - reference[first]))) / amplitude,
                        float(np.max(abs(magnitude - envelope[first]))) / mass)
            if lower > tolerance / 2:
                return lower
        actual, actual_envelope = integrate(order)
        return max(float(np.max(abs(actual - reference))) / amplitude,
                   float(np.max(abs(actual_envelope - envelope))) / mass)

    # Keep the short-order ladder for cheap grids. Above it, the reference
    # search already supplies a passing upper bound. Bisect on multiples of
    # eight, retaining a measured pass even if the defects are nonmonotone.
    def candidate(n):
        defect = error(n)
        if defect > tolerance / 2:
            return None
        selected = int(2 * np.ceil(safety * n / 2))
        if selected > maximum_order or error(selected) > tolerance / 2:
            return None
        return WeightedOrderEstimate(selected, n, reference_order, defect, reference_defect, used)

    short_limit = min(192, reference_order)
    for n in range(8, short_limit + 1, 8):
        result = candidate(n)
        if result is not None:
            return result
    low = short_limit
    high = min(reference_order, 8 * int(maximum_order / safety / 8))
    if high <= low:
        raise EstimationLimit("weighted order safety margin exceeds the order budget")
    # Reuse cached intermediate references to tighten the bracket.
    for n in sorted(cache):
        if low < n < high:
            if error(n) <= tolerance / 2:
                high = n
                break
            low = n
    while high - low > 8:
        mid = ((low + high) // 16) * 8
        if error(mid) <= tolerance / 2:
            high = mid
        else:
            low = mid
    # A pass at n does not imply a pass at the safety-padded order.
    # Check the exact selected rule and advance if it fails.
    for n in range(high, reference_order + 1, 8):
        result = candidate(n)
        if result is not None:
            return result
    raise EstimationLimit('weighted scalar order ladder exhausted')
