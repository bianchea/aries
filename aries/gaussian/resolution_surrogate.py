"""Cheap independent-mode FC histories used only for quadrature estimation.

No transition tensor, HT polynomial, Duschinsky rotation, or production
Gaussian propagator is evaluated here. The actual response is unchanged.
"""
from dataclasses import dataclass
from hashlib import sha256
from functools import lru_cache
from scipy.interpolate import CubicSpline
import numpy as np


@dataclass(frozen=True)
class GaussianBandwidthInputs:
    """Molecular data needed for the independent-mode FC estimate."""
    source_path: object
    surfaces: object
    n_modes: int


class SurrogateUnavailable(ValueError):
    """The approximation does not describe this boundary or history."""


def _correlation(frequencies, coefficients, times):
    """Evaluate sum c_k (exp(-i omega_k t) - 1) with bounded temporary arrays."""
    out = np.empty(len(times), complex)
    chunk = max(1, 65536 // len(frequencies))
    for start in range(0, len(times), chunk):
        part = slice(start, start + chunk)
        out[part] = np.expm1(-1j * times[part, None] * frequencies) @ coefficients
    return out


@lru_cache(maxsize=16)
def _table(frequencies, coefficients, size):
    """Cache only used surface pairs. Limit each spline to 32768 segments."""
    omega = np.asarray(frequencies)
    step = .125 / omega.max()
    grid = step * np.arange(size + 1)
    # Build uniform samples by recurrence, avoiding a time x modes allocation.
    base = np.exp(-1j * step * omega)
    power = base ** np.arange(128)[:, None]
    advance = base ** 128
    amplitudes = np.asarray(coefficients, complex)
    values = np.empty(len(grid), complex)
    for start in range(0, len(grid), 128):
        part = slice(start, start + 128)
        values[part] = power[:len(values[part])] @ amplitudes
        amplitudes *= advance
    return CubicSpline(grid, values - sum(coefficients), extrapolate=False)


class IndependentFCHistory:
    """Common-curvature displaced oscillator estimate on a signed time contour.

    Each surface change displaces the reference vacuum. For jumps u and v
    separated by signed time t, the log overlap contains
    -sum(u*v*(exp(-i*omega*t)-1)). Constant boundary overlap is retained
    when the initial ket and bra are different. No HT polynomial is sampled.
    """
    assumptions = ('independent modes; common initial frequencies for multitime histories; '
                   'HT, mode mixing and vibrational occupations omitted in planning')

    def __init__(self, inputs):
        source = inputs.source_path
        if hasattr(source, 'initial_boundary'):
            if source.initial_boundary.kind != 'pure_product':
                raise SurrogateUnavailable('a pure-product history is required')
            initial, final = source.initial_ket_surface, source.initial_bra_surface
            self.ket = tuple(i.ket_surface for i in source.intervals)
            self.bra = tuple(i.bra_surface for i in source.intervals)
        elif hasattr(source, 'states') and hasattr(source, 'intervals'):
            # Projected amplitudes propagate one ket. The stationary reference
            # and final-state phases are separate factors in the time integral.
            initial, final = source.states[0].surface, source.states[-1].surface
            self.ket = tuple(i.active_state.surface for i in source.intervals)
            self.bra = ()
        else:
            raise SurrogateUnavailable('expected a response history or a projected chain')
        energies, shifts, frequencies = {}, {}, {}
        digest = sha256()
        for name in dict.fromkeys((initial, final, *self.ket, *self.bra)):
            arrays = inputs.surfaces[name].arrays(inputs.n_modes)
            freq, shift, energy = arrays[0], arrays[-3] if len(arrays) == 5 else arrays[1], arrays[-1]
            freq, shift = np.asarray(freq).real, np.asarray(shift).real
            if (freq.shape != (inputs.n_modes,) or shift.shape != freq.shape
                    or not np.isfinite(freq).all() or not np.isfinite(shift).all()
                    or not np.isfinite(energy) or np.any(freq <= 0)):
                raise SurrogateUnavailable('positive harmonic frequencies and finite shifts required')
            frequencies[name] = freq
            if name == initial:
                self.omega = freq
            # Preserve the physical 0--0 gap even when curvature changes are omitted.
            energies[name] = float(np.real(energy)) + .5 * freq.sum()
            shifts[name] = shift * np.sqrt(.5 * self.omega)
            digest.update(repr(name).encode())
            for value in (freq, shift, energy):
                digest.update(np.asarray(value).tobytes())
        digest.update(repr((initial, final, self.ket, self.bra)).encode())
        self.identity = digest.hexdigest()
        self.carrier = np.array([energies[k] for k in self.ket])
        if self.bra:
            self.carrier -= np.array([energies[b] for b in self.bra])
        self.offset = -.5 * np.sum((shifts[initial] - shifts[final])**2)
        n = len(self.ket)
        self._single = None
        if n == 1 and initial == final and initial in (*self.ket, *self.bra):
            # A single excursion from the vacuum has a closed generating
            # function even when the two harmonic curvatures differ.
            for branch, sign in ((self.ket, 1), (self.bra, -1)):
                if not branch or branch[0] == initial:
                    continue
                other = branch[0]
                w = frequencies[other]
                if not np.array_equal(w, self.omega):
                    ratio = (w - self.omega)/(w + self.omega)
                    strength = (shifts[other] - shifts[initial])**2 * (1 - ratio**2)
                    self._single = sign * w, ratio, strength
        position = np.zeros(n)
        previous = initial
        jumps = []
        for j, name in enumerate((*self.ket, *reversed(self.bra), final)):
            if name != previous:
                jumps.append((position.copy(), shifts[name] - shifts[previous]))
            previous = name
            if j < n + len(self.bra):
                position[j if j < n else 2*n-1-j] += 1 if j < n else -1
        self.terms = []
        for j, (end, right) in enumerate(jumps):
            for start, left in jumps[:j]:
                coeff = -left * right
                if np.any(coeff) and np.any(end != start):
                    self.terms.append((end - start, coeff))
        self._frequencies = tuple(self.omega)
        self._step = .125 / self.omega.max() if inputs.n_modes else 1.

    def phase_band(self, direction):
        """Approximate phase spread along an affine combination of durations.

        Use the first two moments of displaced oscillator sidebands. Absolute
        pair weights retain a spread when different contour jumps cancel.
        """
        mean = variance = 0.
        for vector, coeff in self.terms:
            scale = abs(vector @ direction)
            if scale:
                weight = abs(coeff)
                mean += scale * (weight @ self.omega)
                variance += scale**2 * (weight @ self.omega**2)
        return -float(self.carrier @ direction), float(mean + 4*np.sqrt(variance))

    def __call__(self, rows):
        rows = np.asarray(rows, float)
        if rows.ndim != 2 or rows.shape[1] != len(self.ket):
            raise ValueError('one chronological duration per FC interval is required')
        log = self.offset - 1j * (rows @ self.carrier)
        if self._single is not None:
            # Mehler sum in the excited basis. The zero-point gap is already
            # in carrier. Both factors become unity at zero propagation time.
            w, ratio, strength = self._single
            chunk = max(1, 65536 // len(w))
            for start in range(0, len(rows), chunk):
                part = slice(start, start + chunk)
                z = np.exp(-1j * rows[part] * w)
                norm = .5 * (np.log1p(-ratio**2) - np.log1p(-(ratio*z)**2))
                shift = strength * (z - 1) / ((1 - ratio*z) * (1 - ratio))
                log[part] += (norm + shift).sum(axis=1)
            return np.exp(log)
        for direction, coefficients in self.terms:
            times = rows @ direction
            if len(times) and np.all(times == times[0]):
                times = times[:1]
            count = int(np.ceil(np.max(abs(times), initial=0.) / self._step))
            if np.count_nonzero(coefficients) < 16 or len(times) < 8 or count > 32768:
                log += _correlation(self.omega, coefficients, times)
            else:
                size = max(1024, 1 << (count - 1).bit_length())
                spline = _table(self._frequencies, tuple(coefficients), size)
                values = spline(np.minimum(abs(times), spline.x[-1]))
                log += np.where(times < 0, values.conj(), values)
        # Interpolation can overshoot unit modulus by roundoff near a revival.
        return np.exp(np.minimum(log.real, 0.) + 1j * log.imag)
