"""Direct numerical Gaussian-moment evaluator for assigned transitions.

This module avoids symbolic expression construction for a fixed assigned
transition.  It supports dense ``C_inv`` / ``D_inv`` covariance tensors and is
intended as a numerical replacement/comparison path for the full symbolic
builder on modest active transition sizes.
"""

import math
import os
from itertools import product

import numpy as np

from .transition_states import normalize_transition_states


_MOMENT_METHODS = {"recursive", "dp", "generating", "derivative"}


def _default_moment_method():
    method = os.environ.get("ARIES_DIRECT_MOMENT_METHOD", "recursive")
    if method not in _MOMENT_METHODS:
        raise ValueError(
            "ARIES_DIRECT_MOMENT_METHOD must be one of "
            + ", ".join(sorted(_MOMENT_METHODS))
        )
    return method


def _clean(poly):
    return {key: value for key, value in poly.items() if np.any(value != 0)}


def _add(left, right, scale=1.0):
    result = dict(left)
    for key, value in right.items():
        if key in result:
            result[key] = result[key] + scale * value
        else:
            result[key] = scale * value
    return _clean(result)


def _mul(left, right):
    result = {}
    for left_key, left_value in left.items():
        for right_key, right_value in right.items():
            key = tuple(sorted(left_key + right_key))
            value = left_value * right_value
            if key in result:
                result[key] = result[key] + value
            else:
                result[key] = value
    return _clean(result)


def _scale(poly, scale):
    return _clean({key: value * scale for key, value in poly.items()})


def _pow(poly, power, n_time):
    result = {(): np.ones(n_time, dtype=complex)}
    for _ in range(power):
        result = _mul(result, poly)
    return result


def _pow_response(poly, dpoly, power, n_time):
    result = {(): np.ones(n_time, dtype=complex)}
    dresult = {(): np.zeros(n_time, dtype=complex)}
    for _ in range(power):
        dresult = _add(_mul(dresult, poly), _mul(result, dpoly))
        result = _mul(result, poly)
    return result, dresult


def _mul_response(left, dleft, right, dright):
    value = _mul(left, right)
    deriv = _add(_mul(dleft, right), _mul(left, dright))
    return value, deriv


def _batch_clean(poly):
    return {key: value for key, value in poly.items() if np.any(value != 0)}


def _batch_add(left, right, scale=1.0):
    result = dict(left)
    for key, value in right.items():
        if key in result:
            result[key] = result[key] + scale * value
        else:
            result[key] = scale * value
    return _batch_clean(result)


def _batch_mul(left, right):
    result = {}
    for left_key, left_value in left.items():
        for right_key, right_value in right.items():
            key = tuple(sorted(left_key + right_key))
            value = left_value * right_value
            if key in result:
                result[key] = result[key] + value
            else:
                result[key] = value
    return _batch_clean(result)


def _batch_scale(poly, scale):
    return _batch_clean({key: value * scale for key, value in poly.items()})


def _batch_pow(poly, power, n_assign, n_time):
    result = {(): np.ones((n_assign, n_time), dtype=complex)}
    for _ in range(power):
        result = _batch_mul(result, poly)
    return result


def _time_vector(value, n_time):
    arr = np.asarray(value, dtype=complex)
    if arr.ndim == 0:
        return np.full(n_time, arr, dtype=complex)
    return arr.reshape(-1)


def _mode_time(data, name, n_modes, n_time, default=0.0):
    arr = np.asarray(data.get(name, default), dtype=complex)
    if arr.ndim == 0:
        return np.full((n_modes, n_time), arr, dtype=complex)
    if arr.ndim == 1:
        return np.repeat(arr[:, np.newaxis], n_time, axis=1)
    return arr.reshape(arr.shape[0], -1)


def _dense_time(data, name, diag_name, n_modes, n_time):
    if name in data:
        arr = np.asarray(data[name], dtype=complex)
        if arr.ndim == 2:
            return np.repeat(arr[:, :, np.newaxis], n_time, axis=2)
        return arr.reshape(arr.shape[0], arr.shape[1], -1)
    diag = _mode_time(data, diag_name, n_modes, n_time)
    result = np.zeros((n_modes, n_modes, n_time), dtype=complex)
    idx = np.arange(n_modes)
    result[idx, idx, :] = diag
    return result


def _linear_q(mode, eta, n_time):
    return {
        (): -0.5 * eta[mode],
        (("w", mode),): np.ones(n_time, dtype=complex),
        (("u", mode),): np.ones(n_time, dtype=complex),
    }


def _linear_p(mode, eta, n_time):
    return {
        (): -0.5 * eta[mode],
        (("w", mode),): np.ones(n_time, dtype=complex),
        (("u", mode),): -np.ones(n_time, dtype=complex),
    }


def _linear_q_response(mode, deta, n_time):
    return {
        (): -0.5 * deta[mode],
        (("w", mode),): np.zeros(n_time, dtype=complex),
        (("u", mode),): np.zeros(n_time, dtype=complex),
    }


def _linear_p_response(mode, deta, n_time):
    return {
        (): -0.5 * deta[mode],
        (("w", mode),): np.zeros(n_time, dtype=complex),
        (("u", mode),): np.zeros(n_time, dtype=complex),
    }


def _hermite_state_poly(order, linear_poly, identity, sqrt_omega, exp_omega, n_time, *, initial):
    coeffs = np.polynomial.hermite.herm2poly(
        [0 if idx != order else 1 for idx in range(order + 1)]
    )
    norm = math.sqrt(2.0 ** order * math.factorial(order))
    result = {}
    for degree, coeff in enumerate(coeffs):
        if coeff == 0.0:
            continue
        scale = coeff / norm
        if degree == 0:
            term = {(): np.full(n_time, scale * identity, dtype=complex)}
        else:
            term = _scale(_pow(linear_poly, degree, n_time), scale * sqrt_omega ** degree)
        result = _add(result, term)
    if initial and order:
        result = _scale(result, exp_omega ** order)
    return result


def _hermite_state_poly_response(
    order,
    linear_poly,
    dlinear_poly,
    identity,
    sqrt_omega,
    exp_omega,
    n_time,
    *,
    initial,
):
    coeffs = np.polynomial.hermite.herm2poly(
        [0 if idx != order else 1 for idx in range(order + 1)]
    )
    norm = math.sqrt(2.0 ** order * math.factorial(order))
    result = {}
    deriv = {}
    zero = np.zeros(n_time, dtype=complex)
    for degree, coeff in enumerate(coeffs):
        if coeff == 0.0:
            continue
        scale = coeff / norm
        if degree == 0:
            term = {(): np.full(n_time, scale * identity, dtype=complex)}
            dterm = {(): zero.copy()}
        else:
            power, dpower = _pow_response(linear_poly, dlinear_poly, degree, n_time)
            factor = scale * sqrt_omega ** degree
            term = _scale(power, factor)
            dterm = _scale(dpower, factor)
        result = _add(result, term)
        deriv = _add(deriv, dterm)
    if initial and order:
        result = _scale(result, exp_omega ** order)
        deriv = _scale(deriv, exp_omega ** order)
    return result, deriv


def _batch_hermite_state_poly(order, linear_poly, identity, sqrt_omega, exp_omega, n_assign, n_time, *, initial):
    coeffs = np.polynomial.hermite.herm2poly(
        [0 if idx != order else 1 for idx in range(order + 1)]
    )
    norm = math.sqrt(2.0 ** order * math.factorial(order))
    result = {}
    for degree, coeff in enumerate(coeffs):
        if coeff == 0.0:
            continue
        scale = coeff / norm
        if degree == 0:
            term = {(): scale * identity[:, np.newaxis] * np.ones((n_assign, n_time), dtype=complex)}
        else:
            term = _batch_scale(
                _batch_pow(linear_poly, degree, n_assign, n_time),
                scale * sqrt_omega[:, np.newaxis] ** degree,
            )
        result = _batch_add(result, term)
    if initial and order:
        result = _batch_scale(result, exp_omega ** order)
    return result


def _bounded_power_layer_metadata(max_powers):
    max_powers = tuple(max(0, int(power)) for power in max_powers)
    n_factors = len(max_powers)
    max_degree = sum(max_powers)
    ways = [[0] * (max_degree + 1) for _ in range(n_factors + 1)]
    ways[n_factors][0] = 1
    suffix_max = [0] * (n_factors + 1)

    for index in range(n_factors - 1, -1, -1):
        suffix_max[index] = suffix_max[index + 1] + max_powers[index]
        for degree in range(max_degree + 1):
            ways[index][degree] = sum(
                ways[index + 1][degree - value]
                for value in range(min(max_powers[index], degree) + 1)
            )

    return max_powers, ways, suffix_max


def _bounded_power_vectors(max_powers, total_degree, suffix_max):
    current = [0] * len(max_powers)

    def visit(index, remaining):
        if index == len(max_powers):
            if remaining == 0:
                yield tuple(current)
            return

        lower = max(0, remaining - suffix_max[index + 1])
        upper = min(max_powers[index], remaining)
        for value in range(lower, upper + 1):
            current[index] = value
            yield from visit(index + 1, remaining - value)

    yield from visit(0, total_degree)


def _bounded_power_rank(powers, total_degree, max_powers, ways, suffix_max):
    rank = 0
    remaining = total_degree
    for index, value in enumerate(powers):
        lower = max(0, remaining - suffix_max[index + 1])
        for candidate in range(lower, value):
            rank += ways[index + 1][remaining - candidate]
        remaining -= value
    return rank


def estimate_rolling_gaussian_moment_entries(max_powers):
    """Largest three-degree moment frontier for the bounded power lattice."""
    max_powers, ways, _ = _bounded_power_layer_metadata(max_powers)
    max_degree = sum(max_powers)
    return max(
        sum(ways[0][max(0, degree - 2):degree + 1])
        for degree in range(max_degree + 1)
    )


class DenseMomentEvaluator:
    """Evaluate assigned FC/HT tensors by dense numerical Gaussian moments."""

    def __init__(self, data):
        self.data = data
        self.prefactor = np.asarray(data.get("prefactor", 1.0), dtype=complex)
        self.has_time = self.prefactor.ndim >= 1
        self.n_time = self.prefactor.shape[0] if self.has_time else 1
        self.dip = np.asarray(data["dip"], dtype=complex)
        if "ddip" in data:
            self.ddip = np.asarray(data["ddip"], dtype=complex)
            self.n_modes = self.ddip.shape[1]
        else:
            self.n_modes = np.asarray(data["K"]).shape[0]
            self.ddip = np.zeros((self.dip.shape[0], self.n_modes), dtype=complex)
        self.eta = _mode_time(data, "eta", self.n_modes, self.n_time)
        self.K = np.asarray(data["K"], dtype=complex)
        self.identity = np.asarray(data["identity"], dtype=complex)
        self.sqrt_omega = np.asarray(data["sqrt_omega_s0"], dtype=complex)
        self.exp_omega = _mode_time(data, "exp_omega", self.n_modes, self.n_time, default=1.0)
        self.diagonal_covariance = "D_inv" not in data and "D_inv_diag" in data
        if self.diagonal_covariance:
            self.D_diag = _mode_time(data, "D_inv_diag", self.n_modes, self.n_time)
            self.C_diag = _mode_time(data, "C_inv_diag", self.n_modes, self.n_time)
            self.D = None
            self.C = None
        else:
            self.D = _dense_time(data, "D_inv", "D_inv_diag", self.n_modes, self.n_time)
            self.C = _dense_time(data, "C_inv", "C_inv_diag", self.n_modes, self.n_time)
            idx = np.arange(self.n_modes)
            self.D_diag = self.D[idx, idx, :]
            self.C_diag = self.C[idx, idx, :]
        self._moment_cache = {}
        self._state_factor_cache = {}
        self._transition_poly_cache = {}
        self._q_linear_cache = {}
        self._p_linear_cache = {}
        self._deriv_cov_cache = {}

    def _gaussian_moment_one_kind(self, kind, indices):
        indices = tuple(sorted(indices))
        key = (kind, indices)
        if key in self._moment_cache:
            return self._moment_cache[key]
        if len(indices) % 2:
            result = np.zeros(self.n_time, dtype=complex)
        elif not indices:
            result = np.ones(self.n_time, dtype=complex)
        else:
            cov = self.D if kind == "w" else self.C
            first = indices[0]
            rest = indices[1:]
            result = np.zeros(self.n_time, dtype=complex)
            for pos, partner in enumerate(rest):
                remaining = rest[:pos] + rest[pos + 1:]
                result = result + 0.5 * cov[first, partner, :] * self._gaussian_moment_one_kind(kind, remaining)
        self._moment_cache[key] = result
        return result

    def _gaussian_moment_one_kind_response(self, kind, indices, delta_cov, cache):
        indices = tuple(sorted(indices))
        key = (kind, indices)
        if key in cache:
            return cache[key]
        if len(indices) % 2 or not indices:
            result = np.zeros(self.n_time, dtype=complex)
        else:
            cov = self.D if kind == "w" else self.C
            first = indices[0]
            rest = indices[1:]
            result = np.zeros(self.n_time, dtype=complex)
            for pos, partner in enumerate(rest):
                remaining = rest[:pos] + rest[pos + 1:]
                base_remaining = self._gaussian_moment_one_kind(kind, remaining)
                deriv_remaining = self._gaussian_moment_one_kind_response(
                    kind,
                    remaining,
                    delta_cov,
                    cache,
                )
                result = result + 0.5 * (
                    delta_cov[first, partner, :] * base_remaining
                    + cov[first, partner, :] * deriv_remaining
                )
        cache[key] = result
        return result

    def _moment_one_kind_vector(self, kind, indices):
        return np.stack(
            [
                self._gaussian_moment_one_kind(kind, tuple(indices) + (mode,))
                for mode in range(self.n_modes)
            ],
            axis=0,
        )

    def _moment_one_kind_matrix(self, kind, indices):
        result = np.zeros((self.n_modes, self.n_modes, self.n_time), dtype=complex)
        base = tuple(indices)
        for left in range(self.n_modes):
            for right in range(self.n_modes):
                result[left, right] = self._gaussian_moment_one_kind(
                    kind,
                    base + (left, right),
                )
        return result

    def moment(self, term_key):
        w_indices = []
        u_indices = []
        for kind, mode in term_key:
            if kind == "w":
                w_indices.append(mode)
            elif kind == "u":
                u_indices.append(mode)
            else:
                raise ValueError(f"Unknown Gaussian variable kind {kind!r}")
        return (
            self._gaussian_moment_one_kind("w", tuple(w_indices))
            * self._gaussian_moment_one_kind("u", tuple(u_indices))
        )

    def moment_response(self, term_key, delta_D, delta_C, cache):
        w_indices = []
        u_indices = []
        for kind, mode in term_key:
            if kind == "w":
                w_indices.append(mode)
            elif kind == "u":
                u_indices.append(mode)
            else:
                raise ValueError(f"Unknown Gaussian variable kind {kind!r}")
        w_indices = tuple(w_indices)
        u_indices = tuple(u_indices)
        mw = self._gaussian_moment_one_kind("w", w_indices)
        mu = self._gaussian_moment_one_kind("u", u_indices)
        dmw = self._gaussian_moment_one_kind_response(
            "w",
            w_indices,
            delta_D,
            cache,
        )
        dmu = self._gaussian_moment_one_kind_response(
            "u",
            u_indices,
            delta_C,
            cache,
        )
        return dmw * mu + mw * dmu

    def expect(self, poly):
        result = np.zeros(self.n_time, dtype=complex)
        for term_key, coeff in poly.items():
            result = result + coeff * self.moment(term_key)
        return result

    def expect_response(self, poly, dpoly, delta_D, delta_C, cache):
        result = np.zeros(self.n_time, dtype=complex)
        keys = set(poly) | set(dpoly)
        for term_key in keys:
            coeff = poly.get(term_key)
            dcoeff = dpoly.get(term_key)
            if dcoeff is not None:
                result = result + dcoeff * self.moment(term_key)
            if coeff is not None:
                result = result + coeff * self.moment_response(
                    term_key,
                    delta_D,
                    delta_C,
                    cache,
                )
        return result

    def expect_raw_ht(self, base):
        F = np.zeros(self.n_time, dtype=complex)
        Q = np.zeros((self.n_modes, self.n_time), dtype=complex)
        P = np.zeros((self.n_modes, self.n_time), dtype=complex)
        QP = np.zeros((self.n_modes, self.n_modes, self.n_time), dtype=complex)
        q_const = -0.5 * self.eta
        p_const = -0.5 * self.eta

        for term_key, coeff in base.items():
            w_indices = tuple(mode for kind, mode in term_key if kind == "w")
            u_indices = tuple(mode for kind, mode in term_key if kind == "u")
            mw = self._gaussian_moment_one_kind("w", w_indices)
            mu = self._gaussian_moment_one_kind("u", u_indices)
            moment = mw * mu

            w1 = self._moment_one_kind_vector("w", w_indices) * mu[np.newaxis, :]
            u1 = mw[np.newaxis, :] * self._moment_one_kind_vector("u", u_indices)
            w2 = self._moment_one_kind_matrix("w", w_indices) * mu[np.newaxis, np.newaxis, :]
            u2 = mw[np.newaxis, np.newaxis, :] * self._moment_one_kind_matrix("u", u_indices)
            wu = (
                self._moment_one_kind_vector("w", w_indices)[:, np.newaxis, :]
                * self._moment_one_kind_vector("u", u_indices)[np.newaxis, :, :]
            )
            uw = (
                self._moment_one_kind_vector("u", u_indices)[:, np.newaxis, :]
                * self._moment_one_kind_vector("w", w_indices)[np.newaxis, :, :]
            )

            F = F + coeff * moment
            Q = Q + coeff[np.newaxis, :] * (q_const * moment[np.newaxis, :] + w1 + u1)
            P = P + coeff[np.newaxis, :] * (p_const * moment[np.newaxis, :] + w1 - u1)
            QP = QP + coeff[np.newaxis, np.newaxis, :] * (
                q_const[:, np.newaxis, :] * p_const[np.newaxis, :, :] * moment[np.newaxis, np.newaxis, :]
                + p_const[np.newaxis, :, :] * (w1[:, np.newaxis, :] + u1[:, np.newaxis, :])
                + q_const[:, np.newaxis, :] * (w1[np.newaxis, :, :] - u1[np.newaxis, :, :])
                + w2
                - wu
                + uw
                - u2
            )

        return F, Q, P, QP

    def _linear_q_cached(self, mode):
        if mode not in self._q_linear_cache:
            self._q_linear_cache[mode] = tuple(_linear_q(mode, self.eta, self.n_time).items())
        return self._q_linear_cache[mode]

    def _linear_p_cached(self, mode):
        if mode not in self._p_linear_cache:
            self._p_linear_cache[mode] = tuple(_linear_p(mode, self.eta, self.n_time).items())
        return self._p_linear_cache[mode]

    def expect_with_one_linear(self, base, linear_terms):
        result = np.zeros(self.n_time, dtype=complex)
        for base_key, base_coeff in base.items():
            for linear_key, linear_coeff in linear_terms:
                term_key = tuple(sorted(base_key + linear_key))
                result = result + base_coeff * linear_coeff * self.moment(term_key)
        return result

    def expect_with_two_linears(self, base, left_terms, right_terms):
        result = np.zeros(self.n_time, dtype=complex)
        for base_key, base_coeff in base.items():
            for left_key, left_coeff in left_terms:
                partial_key = base_key + left_key
                partial_coeff = base_coeff * left_coeff
                for right_key, right_coeff in right_terms:
                    term_key = tuple(sorted(partial_key + right_key))
                    result = result + partial_coeff * right_coeff * self.moment(term_key)
        return result

    def state_factor(self, order, mode, *, initial):
        cache_key = (int(order), int(mode), bool(initial))
        if cache_key in self._state_factor_cache:
            return self._state_factor_cache[cache_key]
        base = _linear_p(mode, self.eta, self.n_time) if initial else _linear_q(mode, self.eta, self.n_time)
        shifted = _add(base, {(): np.full(self.n_time, self.K[mode], dtype=complex)})
        result = _hermite_state_poly(
            order,
            shifted,
            self.identity[mode],
            self.sqrt_omega[mode],
            self.exp_omega[mode],
            self.n_time,
            initial=initial,
        )
        self._state_factor_cache[cache_key] = result
        return result

    def state_factor_response(self, order, mode, deta, *, initial):
        base = _linear_p(mode, self.eta, self.n_time) if initial else _linear_q(mode, self.eta, self.n_time)
        dbase = _linear_p_response(mode, deta, self.n_time) if initial else _linear_q_response(mode, deta, self.n_time)
        shifted = _add(base, {(): np.full(self.n_time, self.K[mode], dtype=complex)})
        return _hermite_state_poly_response(
            order,
            shifted,
            dbase,
            self.identity[mode],
            self.sqrt_omega[mode],
            self.exp_omega[mode],
            self.n_time,
            initial=initial,
        )

    def transition_polynomial(self, initial_state, final_state, mode_indices):
        initial_state, final_state = normalize_transition_states(initial_state, final_state)
        if len(initial_state) != len(final_state):
            initial_state = initial_state + (0,) * (len(final_state) - len(initial_state))
        if len(mode_indices) != len(final_state):
            raise ValueError("mode_indices must have one entry per final-state position")
        cache_key = (tuple(initial_state), tuple(final_state), tuple(mode_indices))
        if cache_key in self._transition_poly_cache:
            return self._transition_poly_cache[cache_key]

        poly = {(): np.ones(self.n_time, dtype=complex)}
        for initial_order, final_order, mode in zip(initial_state, final_state, mode_indices):
            poly = _mul(poly, self.state_factor(initial_order, mode, initial=True))
            poly = _mul(poly, self.state_factor(final_order, mode, initial=False))
        self._transition_poly_cache[cache_key] = poly
        return poly

    def transition_polynomial_response(self, initial_state, final_state, mode_indices, deta):
        initial_state, final_state = normalize_transition_states(initial_state, final_state)
        if len(initial_state) != len(final_state):
            initial_state = initial_state + (0,) * (len(final_state) - len(initial_state))
        if len(mode_indices) != len(final_state):
            raise ValueError("mode_indices must have one entry per final-state position")

        poly = {(): np.ones(self.n_time, dtype=complex)}
        dpoly = {(): np.zeros(self.n_time, dtype=complex)}
        for initial_order, final_order, mode in zip(initial_state, final_state, mode_indices):
            factor, dfactor = self.state_factor_response(
                initial_order,
                mode,
                deta,
                initial=True,
            )
            poly, dpoly = _mul_response(poly, dpoly, factor, dfactor)
            factor, dfactor = self.state_factor_response(
                final_order,
                mode,
                deta,
                initial=False,
            )
            poly, dpoly = _mul_response(poly, dpoly, factor, dfactor)
        return poly, dpoly

    def evaluate_property_response(self, initial_state, final_state, mode_indices, delta_data, *, do_HT=True):
        delta_prefactor = _time_vector(delta_data.get("prefactor", 0.0), self.n_time)
        delta_eta = _mode_time(delta_data, "eta", self.n_modes, self.n_time)
        delta_D = _dense_time(
            delta_data, "D_inv", "D_inv_diag", self.n_modes, self.n_time
        )
        delta_C = _dense_time(
            delta_data, "C_inv", "C_inv_diag", self.n_modes, self.n_time
        )
        base, dbase = self.transition_polynomial_response(
            initial_state,
            final_state,
            tuple(mode_indices),
            delta_eta,
        )
        cache = {}
        F = self.expect(base)
        dF = self.expect_response(base, dbase, delta_D, delta_C, cache)
        alpha_unscaled = (
            self.dip[:, np.newaxis, np.newaxis]
            * self.dip[np.newaxis, :, np.newaxis]
            * F[np.newaxis, np.newaxis, :]
        )
        dalpha_unscaled = (
            self.dip[:, np.newaxis, np.newaxis]
            * self.dip[np.newaxis, :, np.newaxis]
            * dF[np.newaxis, np.newaxis, :]
        )

        if do_HT:
            Q = np.zeros((self.n_modes, self.n_time), dtype=complex)
            P = np.zeros((self.n_modes, self.n_time), dtype=complex)
            QP = np.zeros((self.n_modes, self.n_modes, self.n_time), dtype=complex)
            dQ = np.zeros_like(Q)
            dP = np.zeros_like(P)
            dQP = np.zeros_like(QP)
            for h in range(self.n_modes):
                q = _linear_q(h, self.eta, self.n_time)
                dq = _linear_q_response(h, delta_eta, self.n_time)
                prod, dprod = _mul_response(base, dbase, q, dq)
                Q[h] = self.expect(prod)
                dQ[h] = self.expect_response(prod, dprod, delta_D, delta_C, cache)

                p = _linear_p(h, self.eta, self.n_time)
                dp = _linear_p_response(h, delta_eta, self.n_time)
                prod, dprod = _mul_response(base, dbase, p, dp)
                P[h] = self.expect(prod)
                dP[h] = self.expect_response(prod, dprod, delta_D, delta_C, cache)

                for t in range(self.n_modes):
                    p2 = _linear_p(t, self.eta, self.n_time)
                    dp2 = _linear_p_response(t, delta_eta, self.n_time)
                    prod_q, dprod_q = _mul_response(base, dbase, q, dq)
                    prod_qp, dprod_qp = _mul_response(prod_q, dprod_q, p2, dp2)
                    QP[h, t] = self.expect(prod_qp)
                    dQP[h, t] = self.expect_response(
                        prod_qp,
                        dprod_qp,
                        delta_D,
                        delta_C,
                        cache,
                    )

            alpha_unscaled += np.einsum("xh,ht,y->xyt", self.ddip, Q, self.dip, optimize=True)
            alpha_unscaled += np.einsum("x,yh,ht->xyt", self.dip, self.ddip, P, optimize=True)
            alpha_unscaled += np.einsum("xh,yt,htu->xyu", self.ddip, self.ddip, QP, optimize=True)
            dalpha_unscaled += np.einsum("xh,ht,y->xyt", self.ddip, dQ, self.dip, optimize=True)
            dalpha_unscaled += np.einsum("x,yh,ht->xyt", self.dip, self.ddip, dP, optimize=True)
            dalpha_unscaled += np.einsum("xh,yt,htu->xyu", self.ddip, self.ddip, dQP, optimize=True)

        prefactor = _time_vector(self.prefactor, self.n_time)
        response = (
            dalpha_unscaled * prefactor[np.newaxis, np.newaxis, :]
            + alpha_unscaled * delta_prefactor[np.newaxis, np.newaxis, :]
        )
        if self.has_time:
            return response
        return response[:, :, 0]

    def evaluate_property(self, initial_state, final_state, mode_indices, *, do_HT=True):
        base = self.transition_polynomial(initial_state, final_state, tuple(mode_indices))
        if do_HT:
            F, Q, P, QP = self.expect_raw_ht(base)
        else:
            F = self.expect(base)
        alpha = (
            self.dip[:, np.newaxis, np.newaxis]
            * self.dip[np.newaxis, :, np.newaxis]
            * F[np.newaxis, np.newaxis, :]
        )

        if do_HT:
            alpha += np.einsum("xh,ht,y->xyt", self.ddip, Q, self.dip, optimize=True)
            alpha += np.einsum("x,yh,ht->xyt", self.dip, self.ddip, P, optimize=True)
            alpha += np.einsum("xh,yt,htu->xyu", self.ddip, self.ddip, QP, optimize=True)

        prefactor = _time_vector(self.prefactor, self.n_time)
        alpha = alpha * prefactor[np.newaxis, np.newaxis, :]
        if self.has_time:
            return alpha
        return alpha[:, :, 0]

    def _batch_covariance(self, kind, left, right, assignments):
        cov = self.D if kind == "w" else self.C
        if isinstance(left, int) and isinstance(right, int):
            return cov[assignments[:, left], assignments[:, right], :]
        if isinstance(left, int) and left >= 0:
            arr = cov[assignments[:, left], :, :]
            return arr[:, :, np.newaxis, :] if right == "e0" else arr[:, np.newaxis, :, :]
        if isinstance(right, int) and right >= 0:
            arr = cov[assignments[:, right], :, :]
            return arr[:, :, np.newaxis, :] if left == "e0" else arr[:, np.newaxis, :, :]
        if left == right:
            diag = np.diagonal(cov, axis1=0, axis2=1).T
            if left == "e0":
                return np.broadcast_to(
                    diag[np.newaxis, :, np.newaxis, :],
                    (assignments.shape[0], self.n_modes, 1, self.n_time),
                )
            return np.broadcast_to(
                diag[np.newaxis, np.newaxis, :, :],
                (assignments.shape[0], 1, self.n_modes, self.n_time),
            )
        matrix = np.moveaxis(cov, 2, 0)  # (T,N,N)
        matrix = np.moveaxis(matrix, 0, 2)  # (N,N,T)
        return np.broadcast_to(matrix[np.newaxis, :, :, :], (assignments.shape[0], self.n_modes, self.n_modes, self.n_time))

    def _batch_external_shape(self, n_assign, labels):
        has_e0 = "e0" in labels
        has_e1 = "e1" in labels
        if has_e0 or has_e1:
            return (
                n_assign,
                self.n_modes if has_e0 else 1,
                self.n_modes if has_e1 else 1,
                self.n_time,
            )
        return (n_assign, self.n_time)

    def _align_batch_moment(self, value, labels):
        if "e0" in labels or "e1" in labels:
            if value.ndim == 2:
                return value[:, np.newaxis, np.newaxis, :]
            return value
        return value

    def _batch_moment_one_kind(self, kind, labels, assignments, cache):
        labels = tuple(sorted(labels, key=repr))
        key = (kind, labels)
        cacheable = not any(isinstance(label, str) for label in labels)
        if cacheable and key in cache:
            return cache[key]

        n_assign = assignments.shape[0]
        n_ext = sum(1 for label in labels if isinstance(label, str))
        if len(labels) % 2:
            shape = self._batch_external_shape(n_assign, labels)
            result = np.zeros(shape, dtype=complex)
        elif not labels:
            result = np.ones((n_assign, self.n_time), dtype=complex)
        else:
            first = labels[0]
            rest = labels[1:]
            result = None
            for pos, partner in enumerate(rest):
                remaining = rest[:pos] + rest[pos + 1:]
                cov = 0.5 * self._batch_covariance(kind, first, partner, assignments)
                sub = self._batch_moment_one_kind(kind, remaining, assignments, cache)
                term = cov * self._align_batch_moment(sub, (first, partner) + remaining)
                result = term if result is None else result + term
            if result is None:
                shape = self._batch_external_shape(n_assign, labels)
                result = np.zeros(shape, dtype=complex)

        if cacheable:
            cache[key] = result
        return result

    def _batch_internal_covariance(self, kind, left, right, assignments):
        cov = self.D if kind == "w" else self.C
        return 0.5 * cov[assignments[:, left], assignments[:, right], :]

    def _batch_internal_covariance_cached(self, kind, left, right, assignments, cache):
        key = (kind, "internal_covariance", left, right)
        if key not in cache:
            cache[key] = self._batch_internal_covariance(kind, left, right, assignments)
        return cache[key]

    def _batch_derivative_covariance(self, kind, label, assignments):
        cov = self.D if kind == "w" else self.C
        rows = cov[assignments[:, label], :, :]
        return 0.5 * np.einsum("aht,xh->axt", rows, self.ddip, optimize=True)

    def _batch_derivative_covariance_cached(self, kind, label, assignments, cache):
        key = (kind, "derivative_covariance", label)
        if key not in cache:
            cache[key] = self._batch_derivative_covariance(kind, label, assignments)
        return cache[key]

    def _derivative_covariance_matrix(self, kind):
        if kind not in self._deriv_cov_cache:
            cov = self.D if kind == "w" else self.C
            self._deriv_cov_cache[kind] = 0.5 * np.einsum(
                "xh,yl,hlt->xyt",
                self.ddip,
                self.ddip,
                cov,
                optimize=True,
            )
        return self._deriv_cov_cache[kind]

    def _linear_derivative_covariance_matrix(self, kind):
        key = (kind, "linear")
        if key not in self._deriv_cov_cache:
            cov = self.D if kind == "w" else self.C
            self._deriv_cov_cache[key] = 0.5 * np.einsum(
                "xh,hit->xit",
                self.ddip,
                cov,
                optimize=True,
            )
        return self._deriv_cov_cache[key]

    def _batch_linear_derivative_moment_one_kind(self, kind, labels, assignments, cache):
        labels = tuple(sorted(labels, key=repr))
        key = (kind, "linear_derivative", labels)
        if key in cache:
            return cache[key]

        n_assign = assignments.shape[0]
        if len(labels) % 2 == 0:
            result = np.zeros((n_assign, 3, self.n_time), dtype=complex)
        else:
            first = labels[0]
            rest = labels[1:]
            scalar_rest = self._batch_moment_one_kind(kind, rest, assignments, cache)
            result = (
                self._batch_derivative_covariance_cached(kind, first, assignments, cache)
                * scalar_rest[:, np.newaxis, :]
            )
            for pos, partner in enumerate(rest):
                remaining = rest[:pos] + rest[pos + 1:]
                cov = self._batch_internal_covariance_cached(
                    kind,
                    first,
                    partner,
                    assignments,
                    cache,
                )
                sub = self._batch_linear_derivative_moment_one_kind(
                    kind,
                    remaining,
                    assignments,
                    cache,
                )
                result = result + cov[:, np.newaxis, :] * sub

        cache[key] = result
        return result

    def _batch_bilinear_derivative_moment_one_kind(self, kind, labels, assignments, cache):
        labels = tuple(sorted(labels, key=repr))
        key = (kind, "bilinear_derivative", labels)
        if key in cache:
            return cache[key]

        n_assign = assignments.shape[0]
        if len(labels) % 2:
            result = np.zeros((n_assign, 3, 3, self.n_time), dtype=complex)
        elif not labels:
            deriv_cov = self._derivative_covariance_matrix(kind)
            result = np.broadcast_to(
                deriv_cov[np.newaxis, :, :, :],
                (n_assign, 3, 3, self.n_time),
            )
        else:
            first = labels[0]
            rest = labels[1:]
            deriv_cov = self._batch_derivative_covariance_cached(
                kind,
                first,
                assignments,
                cache,
            )
            linear_rest = self._batch_linear_derivative_moment_one_kind(
                kind,
                rest,
                assignments,
                cache,
            )
            result = (
                deriv_cov[:, :, np.newaxis, :] * linear_rest[:, np.newaxis, :, :]
                + linear_rest[:, :, np.newaxis, :] * deriv_cov[:, np.newaxis, :, :]
            )
            for pos, partner in enumerate(rest):
                remaining = rest[:pos] + rest[pos + 1:]
                cov = self._batch_internal_covariance_cached(
                    kind,
                    first,
                    partner,
                    assignments,
                    cache,
                )
                sub = self._batch_bilinear_derivative_moment_one_kind(
                    kind,
                    remaining,
                    assignments,
                    cache,
                )
                result = result + cov[:, np.newaxis, np.newaxis, :] * sub

        cache[key] = result
        return result

    def _batch_evaluate_contracted_property(self, base, assignments):
        n_assign = assignments.shape[0]
        alpha = np.zeros((3, 3, n_assign, self.n_time), dtype=complex)
        q_deriv = np.einsum("xh,ht->xt", self.ddip, -0.5 * self.eta, optimize=True)
        p_deriv = q_deriv
        cache = {}

        for term_key, coeff in base.items():
            w_labels = tuple(label[1] for label in term_key if label[0] == "w")
            u_labels = tuple(label[1] for label in term_key if label[0] == "u")
            mw = self._batch_moment_one_kind("w", w_labels, assignments, cache)
            mu = self._batch_moment_one_kind("u", u_labels, assignments, cache)
            moment = mw * mu

            w_linear = self._batch_linear_derivative_moment_one_kind(
                "w",
                w_labels,
                assignments,
                cache,
            )
            u_linear = self._batch_linear_derivative_moment_one_kind(
                "u",
                u_labels,
                assignments,
                cache,
            )
            w_bilinear = self._batch_bilinear_derivative_moment_one_kind(
                "w",
                w_labels,
                assignments,
                cache,
            )
            u_bilinear = self._batch_bilinear_derivative_moment_one_kind(
                "u",
                u_labels,
                assignments,
                cache,
            )

            w_part = w_linear * mu[:, np.newaxis, :]
            u_part = mw[:, np.newaxis, :] * u_linear
            q_vec = q_deriv[np.newaxis, :, :] * moment[:, np.newaxis, :] + w_part + u_part
            p_vec = p_deriv[np.newaxis, :, :] * moment[:, np.newaxis, :] + w_part - u_part

            qp = (
                moment[:, np.newaxis, np.newaxis, :]
                * q_deriv[np.newaxis, :, np.newaxis, :]
                * p_deriv[np.newaxis, np.newaxis, :, :]
                + (w_part + u_part)[:, :, np.newaxis, :]
                * p_deriv[np.newaxis, np.newaxis, :, :]
                + q_deriv[np.newaxis, :, np.newaxis, :]
                * (w_part - u_part)[:, np.newaxis, :, :]
                + w_bilinear * mu[:, np.newaxis, np.newaxis, :]
                - w_linear[:, :, np.newaxis, :] * u_linear[:, np.newaxis, :, :]
                + u_linear[:, :, np.newaxis, :] * w_linear[:, np.newaxis, :, :]
                - mw[:, np.newaxis, np.newaxis, :] * u_bilinear
            )

            weighted_moment = coeff * moment
            weighted_q = coeff[:, np.newaxis, :] * q_vec
            weighted_p = coeff[:, np.newaxis, :] * p_vec
            weighted_qp = coeff[:, np.newaxis, np.newaxis, :] * qp

            alpha += (
                self.dip[:, np.newaxis, np.newaxis, np.newaxis]
                * self.dip[np.newaxis, :, np.newaxis, np.newaxis]
                * weighted_moment[np.newaxis, np.newaxis, :, :]
            )
            alpha += weighted_q.transpose(1, 0, 2)[:, np.newaxis, :, :] * self.dip[np.newaxis, :, np.newaxis, np.newaxis]
            alpha += self.dip[:, np.newaxis, np.newaxis, np.newaxis] * weighted_p.transpose(1, 0, 2)[np.newaxis, :, :, :]
            alpha += weighted_qp.transpose(1, 2, 0, 3)

        return alpha

    def _batch_integrate_contracted_property(self, base, assignments):
        n_assign = assignments.shape[0]
        alpha = np.zeros((3, 3, n_assign), dtype=complex)
        q_deriv = np.einsum("xh,ht->xt", self.ddip, -0.5 * self.eta, optimize=True)
        p_deriv = q_deriv
        prefactor = _time_vector(self.prefactor, self.n_time)
        cache = {}

        for term_key, coeff in base.items():
            weighted_coeff = coeff * prefactor[np.newaxis, :]
            w_labels = tuple(label[1] for label in term_key if label[0] == "w")
            u_labels = tuple(label[1] for label in term_key if label[0] == "u")
            mw = self._batch_moment_one_kind("w", w_labels, assignments, cache)
            mu = self._batch_moment_one_kind("u", u_labels, assignments, cache)
            moment = mw * mu

            w_linear = self._batch_linear_derivative_moment_one_kind(
                "w",
                w_labels,
                assignments,
                cache,
            )
            u_linear = self._batch_linear_derivative_moment_one_kind(
                "u",
                u_labels,
                assignments,
                cache,
            )
            w_bilinear = self._batch_bilinear_derivative_moment_one_kind(
                "w",
                w_labels,
                assignments,
                cache,
            )
            u_bilinear = self._batch_bilinear_derivative_moment_one_kind(
                "u",
                u_labels,
                assignments,
                cache,
            )

            w_part = w_linear * mu[:, np.newaxis, :]
            u_part = mw[:, np.newaxis, :] * u_linear
            q_vec = q_deriv[np.newaxis, :, :] * moment[:, np.newaxis, :] + w_part + u_part
            p_vec = p_deriv[np.newaxis, :, :] * moment[:, np.newaxis, :] + w_part - u_part

            qp = (
                moment[:, np.newaxis, np.newaxis, :]
                * q_deriv[np.newaxis, :, np.newaxis, :]
                * p_deriv[np.newaxis, np.newaxis, :, :]
                + (w_part + u_part)[:, :, np.newaxis, :]
                * p_deriv[np.newaxis, np.newaxis, :, :]
                + q_deriv[np.newaxis, :, np.newaxis, :]
                * (w_part - u_part)[:, np.newaxis, :, :]
                + w_bilinear * mu[:, np.newaxis, np.newaxis, :]
                - w_linear[:, :, np.newaxis, :] * u_linear[:, np.newaxis, :, :]
                + u_linear[:, :, np.newaxis, :] * w_linear[:, np.newaxis, :, :]
                - mw[:, np.newaxis, np.newaxis, :] * u_bilinear
            )

            weighted_moment = np.einsum("at,at->a", weighted_coeff, moment, optimize=True)
            weighted_q = np.einsum("at,axt->ax", weighted_coeff, q_vec, optimize=True)
            weighted_p = np.einsum("at,ayt->ay", weighted_coeff, p_vec, optimize=True)
            weighted_qp = np.einsum("at,axyt->axy", weighted_coeff, qp, optimize=True)

            alpha += (
                self.dip[:, np.newaxis, np.newaxis]
                * self.dip[np.newaxis, :, np.newaxis]
                * weighted_moment[np.newaxis, np.newaxis, :]
            )
            alpha += weighted_q.T[:, np.newaxis, :] * self.dip[np.newaxis, :, np.newaxis]
            alpha += self.dip[:, np.newaxis, np.newaxis] * weighted_p.T[np.newaxis, :, :]
            alpha += weighted_qp.transpose(1, 2, 0)

        return alpha

    def _batch_state_factor(self, order, position, assignments, *, initial):
        n_assign = assignments.shape[0]
        modes = assignments[:, position]
        eta = self.eta[modes]
        const = self.K[modes, np.newaxis] - 0.5 * eta
        linear = {
            (): const,
            (("w", position),): np.ones((n_assign, self.n_time), dtype=complex),
            (("u", position),): (
                -np.ones((n_assign, self.n_time), dtype=complex)
                if initial else np.ones((n_assign, self.n_time), dtype=complex)
            ),
        }
        return _batch_hermite_state_poly(
            order,
            linear,
            self.identity[modes],
            self.sqrt_omega[modes],
            self.exp_omega[modes],
            n_assign,
            self.n_time,
            initial=initial,
        )

    def _batch_transition_polynomial(self, initial_state, final_state, assignments):
        initial_state, final_state = normalize_transition_states(initial_state, final_state)
        if len(initial_state) != len(final_state):
            initial_state = initial_state + (0,) * (len(final_state) - len(initial_state))
        if assignments.shape[1] != len(final_state):
            raise ValueError("assignments must have one column per final-state position")

        poly = {(): np.ones((assignments.shape[0], self.n_time), dtype=complex)}
        for position, (initial_order, final_order) in enumerate(zip(initial_state, final_state)):
            poly = _batch_mul(poly, self._batch_state_factor(initial_order, position, assignments, initial=True))
            poly = _batch_mul(poly, self._batch_state_factor(final_order, position, assignments, initial=False))
        return poly

    def _batch_expect_raw_ht(self, base, assignments):
        n_assign = assignments.shape[0]
        F = np.zeros((n_assign, self.n_time), dtype=complex)
        Q = np.zeros((n_assign, self.n_modes, self.n_time), dtype=complex)
        P = np.zeros((n_assign, self.n_modes, self.n_time), dtype=complex)
        QP = np.zeros((n_assign, self.n_modes, self.n_modes, self.n_time), dtype=complex)
        q_const = -0.5 * self.eta
        p_const = -0.5 * self.eta
        cache = {}

        for term_key, coeff in base.items():
            w_labels = tuple(label[1] for label in term_key if label[0] == "w")
            u_labels = tuple(label[1] for label in term_key if label[0] == "u")
            mw = self._batch_moment_one_kind("w", w_labels, assignments, cache)
            mu = self._batch_moment_one_kind("u", u_labels, assignments, cache)
            moment = mw * mu
            mw1_raw_e0 = self._batch_moment_one_kind("w", w_labels + ("e0",), assignments, cache)[:, :, 0, :]
            mu1_raw_e0 = self._batch_moment_one_kind("u", u_labels + ("e0",), assignments, cache)[:, :, 0, :]
            mw1_raw_e1 = self._batch_moment_one_kind("w", w_labels + ("e1",), assignments, cache)[:, 0, :, :]
            mu1_raw_e1 = self._batch_moment_one_kind("u", u_labels + ("e1",), assignments, cache)[:, 0, :, :]
            mw1 = mw1_raw_e0 * mu[:, np.newaxis, :]
            mu1 = mw[:, np.newaxis, :] * mu1_raw_e0
            mw2 = self._batch_moment_one_kind("w", w_labels + ("e0", "e1"), assignments, cache) * mu[:, np.newaxis, np.newaxis, :]
            mu2 = mw[:, np.newaxis, np.newaxis, :] * self._batch_moment_one_kind("u", u_labels + ("e0", "e1"), assignments, cache)
            wu = mw1_raw_e0[:, :, np.newaxis, :] * mu1_raw_e1[:, np.newaxis, :, :]
            uw = mu1_raw_e0[:, :, np.newaxis, :] * mw1_raw_e1[:, np.newaxis, :, :]

            F += coeff * moment
            Q += coeff[:, np.newaxis, :] * (q_const[np.newaxis, :, :] * moment[:, np.newaxis, :] + mw1 + mu1)
            P += coeff[:, np.newaxis, :] * (p_const[np.newaxis, :, :] * moment[:, np.newaxis, :] + mw1 - mu1)
            QP += coeff[:, np.newaxis, np.newaxis, :] * (
                q_const[np.newaxis, :, np.newaxis, :] * p_const[np.newaxis, np.newaxis, :, :] * moment[:, np.newaxis, np.newaxis, :]
                + p_const[np.newaxis, np.newaxis, :, :] * (mw1[:, :, np.newaxis, :] + mu1[:, :, np.newaxis, :])
                + q_const[np.newaxis, :, np.newaxis, :] * (mw1[:, np.newaxis, :, :] - mu1[:, np.newaxis, :, :])
                + mw2
                - wu
                + uw
                - mu2
            )
        return F, Q, P, QP

    def evaluate_batch(self, initial_state, final_state, assignments, *, do_HT=True, batch_size=32):
        assignments = np.asarray(assignments, dtype=int)
        if assignments.ndim == 1:
            assignments = assignments[:, np.newaxis]
        outputs = []
        prefactor = _time_vector(self.prefactor, self.n_time)
        for start in range(0, assignments.shape[0], batch_size):
            chunk = assignments[start:start + batch_size]
            base = self._batch_transition_polynomial(initial_state, final_state, chunk)
            if do_HT:
                alpha = self._batch_evaluate_contracted_property(base, chunk)
            else:
                F = np.zeros((chunk.shape[0], self.n_time), dtype=complex)
                cache = {}
                for term_key, coeff in base.items():
                    w_labels = tuple(label[1] for label in term_key if label[0] == "w")
                    u_labels = tuple(label[1] for label in term_key if label[0] == "u")
                    F += coeff * self._batch_moment_one_kind("w", w_labels, chunk, cache) * self._batch_moment_one_kind("u", u_labels, chunk, cache)
                alpha = (
                    self.dip[:, np.newaxis, np.newaxis, np.newaxis]
                    * self.dip[np.newaxis, :, np.newaxis, np.newaxis]
                    * F[np.newaxis, np.newaxis, :, :]
                )
            outputs.append(alpha * prefactor[np.newaxis, np.newaxis, np.newaxis, :])
        return np.concatenate(outputs, axis=2)

    def _batch_factor_components(self, initial_state, final_state, assignments):
        factors = []
        means = []
        modes = []
        signs = []
        constant = np.ones((assignments.shape[0], self.n_time), dtype=complex)
        centered_mean = self.K[:, np.newaxis] - 0.5 * self.eta

        for position, (initial_order, final_order) in enumerate(zip(initial_state, final_state)):
            mode = assignments[:, position]
            for order, initial, sign in (
                (initial_order, True, -1.0),
                (final_order, False, 1.0),
            ):
                if order == 0:
                    constant = constant * self.identity[mode, np.newaxis]
                    continue
                coeffs = np.polynomial.hermite.herm2poly(
                    [0 if idx != order else 1 for idx in range(order + 1)]
                )
                norm = math.sqrt(2.0 ** order * math.factorial(order))
                factor_coeffs = []
                phase = self.exp_omega[mode] ** order if initial and order else 1.0
                for degree, coeff in enumerate(coeffs):
                    if coeff == 0.0:
                        factor_coeffs.append(None)
                        continue
                    scale = coeff / norm
                    if degree:
                        value = scale * self.sqrt_omega[mode, np.newaxis] ** degree
                    else:
                        value = scale * self.identity[mode, np.newaxis]
                    value = value * phase
                    if np.ndim(value) == 0:
                        value = np.full((assignments.shape[0], self.n_time), value, dtype=complex)
                    elif value.ndim == 1:
                        value = np.repeat(value[:, np.newaxis], self.n_time, axis=1)
                    factor_coeffs.append(value)
                factors.append(factor_coeffs)
                means.append(centered_mean[mode])
                modes.append(mode)
                signs.append(sign)

        n_factors = len(factors)
        if n_factors == 0:
            empty = np.zeros((assignments.shape[0], 0, self.n_time), dtype=complex)
            empty_cov = np.zeros((assignments.shape[0], 0, 0, self.n_time), dtype=complex)
            return factors, empty, empty_cov, modes, np.asarray(signs), constant

        means = np.stack(means, axis=1)
        cov = np.zeros((assignments.shape[0], n_factors, n_factors, self.n_time), dtype=complex)
        for left in range(n_factors):
            for right in range(n_factors):
                if self.diagonal_covariance:
                    same_mode = modes[left] == modes[right]
                    diag_cov = 0.5 * (
                        self.D_diag[modes[left], :]
                        + signs[left] * signs[right] * self.C_diag[modes[left], :]
                    )
                    cov[:, left, right, :] = np.where(
                        same_mode[:, np.newaxis],
                        diag_cov,
                        0.0,
                    )
                else:
                    cov[:, left, right, :] = 0.5 * (
                        self.D[modes[left], modes[right], :]
                        + signs[left] * signs[right] * self.C[modes[left], modes[right], :]
                    )
        return factors, means, cov, modes, np.asarray(signs), constant

    def _batch_gaussian_power_moment_getter_recursive(self, means, cov, max_powers):
        cache = {}

        def moment(current):
            current = tuple(int(power) for power in current)
            if current in cache:
                return cache[current]
            if not any(current):
                result = np.ones((means.shape[0], self.n_time), dtype=complex)
            else:
                index = next(i for i, power in enumerate(current) if power)
                reduced = list(current)
                reduced[index] -= 1
                reduced = tuple(reduced)
                result = means[:, index, :] * moment(reduced)
                for partner, count in enumerate(reduced):
                    if count:
                        partner_reduced = list(reduced)
                        partner_reduced[partner] -= 1
                        result = result + count * cov[:, index, partner, :] * moment(tuple(partner_reduced))
            cache[current] = result
            return result

        return moment

    def _batch_gaussian_power_moment_layer(
        self, means, cov, max_powers, degree, previous, older, metadata
    ):
        max_powers, ways, suffix_max = metadata
        layer_size = ways[0][degree]
        layer = np.empty(
            (layer_size, means.shape[0], self.n_time), dtype=complex
        )
        if degree == 0:
            layer[0] = 1.0
            return layer

        for row, powers in enumerate(
            _bounded_power_vectors(max_powers, degree, suffix_max)
        ):
            index = next(i for i, power in enumerate(powers) if power)
            reduced = list(powers)
            reduced[index] -= 1
            reduced = tuple(reduced)
            reduced_index = _bounded_power_rank(
                reduced, degree - 1, max_powers, ways, suffix_max
            )
            value = means[:, index, :] * previous[reduced_index]

            for partner, count in enumerate(reduced):
                if count:
                    partner_reduced = list(reduced)
                    partner_reduced[partner] -= 1
                    partner_reduced = tuple(partner_reduced)
                    older_index = _bounded_power_rank(
                        partner_reduced, degree - 2, max_powers, ways, suffix_max
                    )
                    value = value + (
                        count * cov[:, index, partner, :] * older[older_index]
                    )
            layer[row] = value
        return layer

    def _batch_gaussian_power_moment_layer_getter(
        self, degree, current, previous, older, metadata
    ):
        max_powers, ways, suffix_max = metadata

        def moment(powers):
            powers = tuple(int(power) for power in powers)
            power_degree = sum(powers)
            if power_degree == degree:
                layer = current
            elif power_degree == degree - 1:
                layer = previous
            elif power_degree == degree - 2 and older is not None:
                layer = older
            else:
                raise ValueError("Moment is outside the active Gaussian degree layers")
            index = _bounded_power_rank(
                powers, power_degree, max_powers, ways, suffix_max
            )
            return layer[index]

        return moment

    def _batch_gaussian_power_moment_getter_dp(self, means, cov, max_powers):
        max_powers = tuple(int(power) for power in max_powers)
        ranges = [range(power + 1) for power in max_powers]
        zero = tuple(0 for _ in max_powers)
        cache = {zero: np.ones((means.shape[0], self.n_time), dtype=complex)}

        for total_degree in range(1, sum(max_powers) + 1):
            for powers in product(*ranges):
                if sum(powers) != total_degree:
                    continue
                index = next(i for i, power in enumerate(powers) if power)
                reduced = list(powers)
                reduced[index] -= 1
                reduced = tuple(reduced)
                result = means[:, index, :] * cache[reduced]
                for partner, count in enumerate(reduced):
                    if count:
                        partner_reduced = list(reduced)
                        partner_reduced[partner] -= 1
                        result = result + count * cov[:, index, partner, :] * cache[tuple(partner_reduced)]
                cache[powers] = result

        def moment(current):
            return cache[tuple(int(power) for power in current)]

        return moment

    def _batch_gaussian_power_moment_getter_generating(self, means, cov, max_powers):
        max_powers = tuple(int(power) for power in max_powers)
        n_assign = means.shape[0]
        zero = tuple(0 for _ in max_powers)
        zero_value = np.zeros((n_assign, self.n_time), dtype=complex)
        poly = {zero: np.ones((n_assign, self.n_time), dtype=complex)}

        def multiply_exp_monomial(poly, monomial, value):
            monomial = tuple(monomial)
            if not any(monomial):
                return poly
            max_order = min(
                max_powers[index] // power
                for index, power in enumerate(monomial)
                if power
            )
            terms = []
            term_value = np.ones((n_assign, self.n_time), dtype=complex)
            for order in range(max_order + 1):
                if order:
                    term_value = term_value * value / order
                terms.append((tuple(order * power for power in monomial), term_value))

            result = {}
            for powers, coeff in poly.items():
                for term_powers, term_coeff in terms:
                    new_powers = tuple(left + right for left, right in zip(powers, term_powers))
                    if any(power > max_power for power, max_power in zip(new_powers, max_powers)):
                        continue
                    value = coeff * term_coeff
                    if new_powers in result:
                        result[new_powers] = result[new_powers] + value
                    else:
                        result[new_powers] = value
            return result

        n_factors = len(max_powers)
        for index in range(n_factors):
            monomial = [0] * n_factors
            monomial[index] = 1
            poly = multiply_exp_monomial(poly, monomial, means[:, index, :])

        for left in range(n_factors):
            monomial = [0] * n_factors
            monomial[left] = 2
            poly = multiply_exp_monomial(poly, monomial, 0.5 * cov[:, left, left, :])
            for right in range(left + 1, n_factors):
                monomial = [0] * n_factors
                monomial[left] = 1
                monomial[right] = 1
                poly = multiply_exp_monomial(poly, monomial, cov[:, left, right, :])

        factorials = {}
        for powers in product(*[range(power + 1) for power in max_powers]):
            scale = 1
            for power in powers:
                scale *= math.factorial(power)
            factorials[powers] = scale

        moments = {
            powers: coeff * factorials[powers]
            for powers, coeff in poly.items()
        }

        def moment(current):
            return moments.get(tuple(int(power) for power in current), zero_value)

        return moment

    def _batch_gaussian_power_moment_getter(self, means, cov, max_powers, method):
        if method is None:
            method = _default_moment_method()
        if method == "recursive":
            return self._batch_gaussian_power_moment_getter_recursive(means, cov, max_powers)
        if method == "dp":
            return self._batch_gaussian_power_moment_getter_dp(means, cov, max_powers)
        if method == "generating":
            return self._batch_gaussian_power_moment_getter_generating(means, cov, max_powers)
        raise ValueError("moment_method must be one of 'recursive', 'dp', or 'generating'")

    def _integrate_derivative_batch(
        self,
        initial_state,
        final_state,
        assignments,
        *,
        do_HT=True,
    ):
        factors, means, cov, modes, signs, constant = self._batch_factor_components(
            initial_state,
            final_state,
            assignments,
        )
        n_assign = assignments.shape[0]
        n_factors = len(factors)
        prefactor = _time_vector(self.prefactor, self.n_time)
        max_powers = tuple(len(factor) - 1 for factor in factors)
        metadata = _bounded_power_layer_metadata(max_powers)

        weighted_value = np.zeros((n_assign, self.n_time), dtype=complex)
        weighted_gradient = np.zeros((n_assign, n_factors, self.n_time), dtype=complex)
        weighted_hessian = np.zeros((n_assign, n_factors, n_factors, self.n_time), dtype=complex)

        previous = np.ones((1, n_assign, self.n_time), dtype=complex)
        older = None
        for degree in range(sum(max_powers) + 1):
            current = (
                previous
                if degree == 0
                else self._batch_gaussian_power_moment_layer(
                    means, cov, max_powers, degree, previous, older, metadata
                )
            )
            base_moment = self._batch_gaussian_power_moment_layer_getter(
                degree, current, previous, older, metadata
            )
            for powers in _bounded_power_vectors(
                metadata[0], degree, metadata[2]
            ):
                coeff = prefactor[np.newaxis, :].astype(complex, copy=True) * constant
                for factor, power in zip(factors, powers):
                    factor_coeff = factor[power]
                    if factor_coeff is None:
                        break
                    coeff = coeff * factor_coeff
                else:
                    moment = base_moment(powers)
                    weighted_value += coeff * moment

                    for factor_index, power in enumerate(powers):
                        if not power:
                            continue
                        lowered = list(powers)
                        lowered[factor_index] -= 1
                        weighted_gradient[:, factor_index, :] += (
                            coeff * power * base_moment(tuple(lowered))
                        )

                        if power > 1:
                            lowered_twice = list(lowered)
                            lowered_twice[factor_index] -= 1
                            weighted_hessian[:, factor_index, factor_index, :] += (
                                coeff * power * (power - 1)
                                * base_moment(tuple(lowered_twice))
                            )

                        for partner_index in range(factor_index + 1, n_factors):
                            partner_power = powers[partner_index]
                            if not partner_power:
                                continue
                            lowered_pair = list(lowered)
                            lowered_pair[partner_index] -= 1
                            term = (
                                coeff * power * partner_power
                                * base_moment(tuple(lowered_pair))
                            )
                            weighted_hessian[:, factor_index, partner_index, :] += term
                            weighted_hessian[:, partner_index, factor_index, :] += term
            base_moment = None
            older, previous = previous, current

        F = weighted_value.sum(axis=1)
        alpha = (
            self.dip[:, np.newaxis, np.newaxis]
            * self.dip[np.newaxis, :, np.newaxis]
            * F[np.newaxis, np.newaxis, :]
        )
        if not do_HT:
            return alpha

        q_const = -0.5 * self.eta
        q_mean = np.einsum("xh,ht->xt", self.ddip, q_const, optimize=True)
        p_mean = q_mean

        if n_factors:
            w_deriv_by_mode = self._linear_derivative_covariance_matrix("w")
            u_deriv_by_mode = self._linear_derivative_covariance_matrix("u")
            q_cov = np.empty((n_assign, 3, n_factors, self.n_time), dtype=complex)
            p_cov = np.empty((n_assign, 3, n_factors, self.n_time), dtype=complex)
            for factor_index, mode in enumerate(modes):
                w_deriv = w_deriv_by_mode[:, mode, :].transpose(1, 0, 2)
                u_deriv = signs[factor_index] * u_deriv_by_mode[:, mode, :].transpose(1, 0, 2)
                q_cov[:, :, factor_index, :] = w_deriv + u_deriv
                p_cov[:, :, factor_index, :] = w_deriv - u_deriv
        else:
            q_cov = np.zeros((n_assign, 3, 0, self.n_time), dtype=complex)
            p_cov = q_cov

        qp_cov = self._derivative_covariance_matrix("w") - self._derivative_covariance_matrix("u")

        Q = np.einsum("xt,at->xa", q_mean, weighted_value, optimize=False)
        P = np.einsum("yt,at->ya", p_mean, weighted_value, optimize=False)
        QP = np.einsum("xt,yt,at->xya", q_mean, p_mean, weighted_value, optimize=False)
        QP += np.einsum("xyt,at->xya", qp_cov, weighted_value, optimize=False)

        for factor_index in range(n_factors):
            weighted_grad = weighted_gradient[:, factor_index, :]
            q_cov_i = q_cov[:, :, factor_index, :]
            p_cov_i = p_cov[:, :, factor_index, :]
            Q += np.einsum("axt,at->xa", q_cov_i, weighted_grad, optimize=False)
            P += np.einsum("ayt,at->ya", p_cov_i, weighted_grad, optimize=False)
            QP += np.einsum("xt,ayt,at->xya", q_mean, p_cov_i, weighted_grad, optimize=False)
            QP += np.einsum("yt,axt,at->xya", p_mean, q_cov_i, weighted_grad, optimize=False)

            for partner_index in range(n_factors):
                QP += np.einsum(
                    "axt,ayt,at->xya",
                    q_cov_i,
                    p_cov[:, :, partner_index, :],
                    weighted_hessian[:, factor_index, partner_index, :],
                    optimize=False,
                )

        alpha += Q[:, np.newaxis, :] * self.dip[np.newaxis, :, np.newaxis]
        alpha += self.dip[:, np.newaxis, np.newaxis] * P[np.newaxis, :, :]
        alpha += QP
        return alpha

    def _extend_gaussian_system(self, means, cov, ext_means, ext_cov, ext_self_cov):
        n_assign, n_factors, n_time = means.shape
        n_ext = ext_means.shape[1]
        full_means = np.concatenate([means, ext_means], axis=1)
        full_cov = np.zeros((n_assign, n_factors + n_ext, n_factors + n_ext, n_time), dtype=complex)
        full_cov[:, :n_factors, :n_factors, :] = cov
        full_cov[:, :n_factors, n_factors:, :] = np.swapaxes(ext_cov, 1, 2)
        full_cov[:, n_factors:, :n_factors, :] = ext_cov
        full_cov[:, n_factors:, n_factors:, :] = ext_self_cov
        return full_means, full_cov

    def _integrate_factorized_batch(
        self,
        initial_state,
        final_state,
        assignments,
        *,
        do_HT=True,
        moment_method=None,
    ):
        factors, means, cov, modes, signs, constant = self._batch_factor_components(
            initial_state,
            final_state,
            assignments,
        )
        n_assign = assignments.shape[0]
        n_factors = len(factors)
        prefactor = _time_vector(self.prefactor, self.n_time)

        F = np.zeros(n_assign, dtype=complex)
        Q = np.zeros((3, n_assign), dtype=complex)
        P = np.zeros((3, n_assign), dtype=complex)
        QP = np.zeros((3, 3, n_assign), dtype=complex)

        q_const = -0.5 * self.eta
        q_mean = np.broadcast_to(
            np.einsum("xh,ht->xt", self.ddip, q_const, optimize=True)[np.newaxis, :, :],
            (n_assign, 3, self.n_time),
        )
        p_mean = q_mean

        if n_factors:
            w_deriv = np.zeros((n_assign, 3, n_factors, self.n_time), dtype=complex)
            u_deriv = np.zeros((n_assign, 3, n_factors, self.n_time), dtype=complex)
            for factor_index, mode in enumerate(modes):
                if self.diagonal_covariance:
                    w_deriv[:, :, factor_index, :] = (
                        0.5
                        * self.ddip[:, mode].T[:, :, np.newaxis]
                        * self.D_diag[mode, :][:, np.newaxis, :]
                    )
                    u_deriv[:, :, factor_index, :] = (
                        0.5
                        * self.ddip[:, mode].T[:, :, np.newaxis]
                        * self.C_diag[mode, :][:, np.newaxis, :]
                    )
                else:
                    w_deriv[:, :, factor_index, :] = 0.5 * np.einsum(
                        "xh,aht->axt",
                        self.ddip,
                        self.D[:, mode, :].transpose(1, 0, 2),
                        optimize=True,
                    )
                    u_deriv[:, :, factor_index, :] = 0.5 * np.einsum(
                        "xh,aht->axt",
                        self.ddip,
                        self.C[:, mode, :].transpose(1, 0, 2),
                        optimize=True,
                    )
            q_cov = w_deriv + signs[np.newaxis, np.newaxis, :, np.newaxis] * u_deriv
            p_cov = w_deriv - signs[np.newaxis, np.newaxis, :, np.newaxis] * u_deriv
        else:
            q_cov = np.zeros((n_assign, 3, 0, self.n_time), dtype=complex)
            p_cov = q_cov

        if self.diagonal_covariance:
            qp_cov_base = np.einsum(
                "xh,yh,ht->xyt",
                self.ddip,
                self.ddip,
                0.5 * (self.D_diag - self.C_diag),
                optimize=True,
            )
        else:
            qp_cov_base = np.einsum(
                "xh,yl,hlt->xyt",
                self.ddip,
                self.ddip,
                0.5 * (self.D - self.C),
                optimize=True,
            )
        qp_cov = np.broadcast_to(
            qp_cov_base[np.newaxis, :, :, :],
            (n_assign, 3, 3, self.n_time),
        )

        max_powers = tuple(len(factor) - 1 for factor in factors)
        zero_moment = np.zeros((n_assign, self.n_time), dtype=complex)

        def lowered(powers, first, second=None):
            lowered_powers = list(powers)
            if lowered_powers[first] == 0:
                return None
            lowered_powers[first] -= 1
            if second is not None:
                if lowered_powers[second] == 0:
                    return None
                lowered_powers[second] -= 1
            return tuple(lowered_powers)

        def linear_observable_moment(obs_mean, obs_cov, powers):
            result = obs_mean * base_moment(powers)
            for factor_index, power in enumerate(powers):
                if power:
                    result = result + power * obs_cov[:, factor_index, :] * base_moment(
                        lowered(powers, factor_index)
                    )
            return result

        def bilinear_observable_moment(left_mean, right_mean, left_cov, right_cov, cross_cov, powers):
            base = base_moment(powers)
            result = (left_mean * right_mean + cross_cov) * base
            for factor_index, power in enumerate(powers):
                if not power:
                    continue
                reduced = lowered(powers, factor_index)
                reduced_moment = base_moment(reduced)
                result = result + power * (
                    left_mean * right_cov[:, factor_index, :]
                    + right_mean * left_cov[:, factor_index, :]
                ) * reduced_moment
                for partner_index, partner_power in enumerate(reduced):
                    if partner_power:
                        second_reduced = lowered(reduced, partner_index)
                        if second_reduced is None:
                            second_moment = zero_moment
                        else:
                            second_moment = base_moment(second_reduced)
                        result = result + power * partner_power * (
                            left_cov[:, factor_index, :]
                            * right_cov[:, partner_index, :]
                            * second_moment
                        )
            return result

        def accumulate(powers):
            coeff = prefactor[np.newaxis, :].astype(complex, copy=True) * constant
            for factor, degree in zip(factors, powers):
                factor_coeff = factor[degree]
                if factor_coeff is None:
                    return
                coeff = coeff * factor_coeff

            moment = base_moment(powers)
            F[:] += np.einsum("at,at->a", coeff, moment, optimize=True)
            if not do_HT:
                return

            for x in range(3):
                q_moment = linear_observable_moment(
                    q_mean[:, x, :], q_cov[:, x, :, :], powers
                )
                Q[x] += np.einsum("at,at->a", coeff, q_moment, optimize=True)

                p_moment = linear_observable_moment(
                    p_mean[:, x, :], p_cov[:, x, :, :], powers
                )
                P[x] += np.einsum("at,at->a", coeff, p_moment, optimize=True)

            for x in range(3):
                for y in range(3):
                    qp_moment = bilinear_observable_moment(
                        q_mean[:, x, :],
                        p_mean[:, y, :],
                        q_cov[:, x, :, :],
                        p_cov[:, y, :, :],
                        qp_cov[:, x, y, :],
                        powers,
                    )
                    QP[x, y] += np.einsum(
                        "at,at->a", coeff, qp_moment, optimize=True
                    )

        if moment_method is None:
            moment_method = _default_moment_method()
        if moment_method == "recursive":
            metadata = _bounded_power_layer_metadata(max_powers)
            previous = np.ones((1, n_assign, self.n_time), dtype=complex)
            older = None
            for degree in range(sum(max_powers) + 1):
                current = (
                    previous
                    if degree == 0
                    else self._batch_gaussian_power_moment_layer(
                        means, cov, max_powers, degree, previous, older, metadata
                    )
                )
                base_moment = self._batch_gaussian_power_moment_layer_getter(
                    degree, current, previous, older, metadata
                )
                for powers in _bounded_power_vectors(
                    metadata[0], degree, metadata[2]
                ):
                    accumulate(powers)
                base_moment = None
                older, previous = previous, current
        else:
            base_moment = self._batch_gaussian_power_moment_getter(
                means, cov, max_powers, moment_method
            )
            degree_ranges = [range(power + 1) for power in max_powers]
            for powers in product(*degree_ranges):
                accumulate(powers)

        alpha = (
            self.dip[:, np.newaxis, np.newaxis]
            * self.dip[np.newaxis, :, np.newaxis]
            * F[np.newaxis, np.newaxis, :]
        )
        if do_HT:
            alpha += Q[:, np.newaxis, :] * self.dip[np.newaxis, :, np.newaxis]
            alpha += self.dip[:, np.newaxis, np.newaxis] * P[np.newaxis, :, :]
            alpha += QP
        return alpha

    def integrate_batch(
        self,
        initial_state,
        final_state,
        assignments,
        *,
        do_HT=True,
        batch_size=32,
        moment_method=None,
    ):
        assignments = np.asarray(assignments, dtype=int)
        if assignments.ndim == 1:
            assignments = assignments[:, np.newaxis]
        outputs = []
        prefactor = _time_vector(self.prefactor, self.n_time)
        if moment_method is None:
            moment_method = _default_moment_method()
        for start in range(0, assignments.shape[0], batch_size):
            chunk = assignments[start:start + batch_size]
            if moment_method == "derivative":
                alpha = self._integrate_derivative_batch(
                    initial_state,
                    final_state,
                    chunk,
                    do_HT=do_HT,
                )
            else:
                try:
                    alpha = self._integrate_factorized_batch(
                        initial_state,
                        final_state,
                        chunk,
                        do_HT=do_HT,
                        moment_method=moment_method,
                    )
                except NotImplementedError:
                    base = self._batch_transition_polynomial(initial_state, final_state, chunk)
                    if do_HT:
                        alpha = self._batch_integrate_contracted_property(base, chunk)
                    else:
                        F = np.zeros(chunk.shape[0], dtype=complex)
                        cache = {}
                        for term_key, coeff in base.items():
                            w_labels = tuple(label[1] for label in term_key if label[0] == "w")
                            u_labels = tuple(label[1] for label in term_key if label[0] == "u")
                            moment = self._batch_moment_one_kind(
                                "w",
                                w_labels,
                                chunk,
                                cache,
                            ) * self._batch_moment_one_kind("u", u_labels, chunk, cache)
                            F += np.einsum("at,at,t->a", coeff, moment, prefactor, optimize=True)
                        alpha = (
                            self.dip[:, np.newaxis, np.newaxis]
                            * self.dip[np.newaxis, :, np.newaxis]
                            * F[np.newaxis, np.newaxis, :]
                        )
            outputs.append(alpha)
        return np.concatenate(outputs, axis=2)

    def evaluate_assignments(
        self,
        initial_state,
        final_state,
        assignments,
        *,
        do_HT=True,
        batch_size=32,
        integrate_time=False,
        moment_method=None,
    ):
        """Evaluate a batch of assigned transitions through one public path.

        The method keeps class-specific dispatch out of callers while allowing
        efficient internal plans for low-order polynomial structures.
        """
        initial_state, final_state = normalize_transition_states(initial_state, final_state)
        if len(initial_state) != len(final_state):
            initial_state = initial_state + (0,) * (len(final_state) - len(initial_state))

        assignments = np.asarray(assignments, dtype=int)
        if assignments.ndim == 1:
            assignments = assignments[:, np.newaxis]
        if assignments.ndim != 2:
            raise ValueError("assignments must be a one- or two-dimensional array")
        if assignments.shape[1] != len(final_state):
            raise ValueError("assignments must have one column per final-state position")

        if assignments.shape[0] == 0:
            shape = (3, 3, 0) if integrate_time else (3, 3, 0, self.n_time)
            return np.zeros(shape, dtype=complex)

        if integrate_time:
            return self.integrate_batch(
                initial_state,
                final_state,
                assignments,
                do_HT=do_HT,
                batch_size=batch_size,
                moment_method=moment_method,
            )

        alpha = self.evaluate_batch(
            initial_state,
            final_state,
            assignments,
            do_HT=do_HT,
            batch_size=batch_size,
        )
        return alpha.sum(axis=3) if integrate_time else alpha

    def evaluate_assignments_response(
        self,
        initial_state,
        final_state,
        assignments,
        delta_data,
        *,
        do_HT=True,
        integrate_time=False,
        return_reference=False,
    ):
        initial_state, final_state = normalize_transition_states(initial_state, final_state)
        if len(initial_state) != len(final_state):
            initial_state = initial_state + (0,) * (len(final_state) - len(initial_state))

        assignments = np.asarray(assignments, dtype=int)
        if assignments.ndim == 1:
            assignments = assignments[:, np.newaxis]
        if assignments.ndim != 2:
            raise ValueError("assignments must be a one- or two-dimensional array")
        if assignments.shape[1] != len(final_state):
            raise ValueError("assignments must have one column per final-state position")
        if assignments.shape[0] == 0:
            shape = (3, 3, 0) if integrate_time else (3, 3, 0, self.n_time)
            return np.zeros(shape, dtype=complex)

        if len(initial_state) == 1 and initial_state[0] == 0 and final_state == (1,):
            return self._evaluate_fundamental_response_batch(
                assignments,
                delta_data,
                do_HT=do_HT,
                integrate_time=integrate_time,
                return_reference=return_reference,
            )

        if return_reference:
            raise NotImplementedError(
                "return_reference is only implemented for fundamental responses"
            )

        return self._evaluate_assignments_response_generic(
            initial_state,
            final_state,
            assignments,
            delta_data,
            do_HT=do_HT,
            integrate_time=integrate_time,
        )

    def _evaluate_assignments_response_generic(
        self,
        initial_state,
        final_state,
        assignments,
        delta_data,
        *,
        do_HT=True,
        integrate_time=False,
        return_reference=False,
    ):
        outputs = [
            self.evaluate_property_response(
                initial_state,
                final_state,
                tuple(modes),
                delta_data,
                do_HT=do_HT,
            )
            for modes in assignments
        ]
        alpha = np.stack(outputs, axis=2)
        if integrate_time and alpha.ndim == 4:
            return alpha.sum(axis=3)
        return alpha

    def _evaluate_fundamental_response_batch(
        self,
        assignments,
        delta_data,
        *,
        do_HT=True,
        integrate_time=False,
        return_reference=False,
    ):
        assignments = np.asarray(assignments, dtype=int)
        if assignments.ndim == 1:
            assignments = assignments[:, np.newaxis]
        modes = assignments[:, 0]

        delta_prefactor = _time_vector(delta_data.get("prefactor", 0.0), self.n_time)
        delta_eta = _mode_time(delta_data, "eta", self.n_modes, self.n_time)
        delta_D = _dense_time(delta_data, "D_inv", "D_inv_diag", self.n_modes, self.n_time)
        delta_C = _dense_time(delta_data, "C_inv", "C_inv_diag", self.n_modes, self.n_time)

        scale = np.sqrt(2.0) * self.identity[modes] * self.sqrt_omega[modes]
        mean = self.K[modes, np.newaxis] - 0.5 * self.eta[modes]
        delta_mean = -0.5 * delta_eta[modes]

        F = scale[:, np.newaxis] * mean
        dF = scale[:, np.newaxis] * delta_mean
        alpha = (
            self.dip[:, np.newaxis, np.newaxis, np.newaxis]
            * self.dip[np.newaxis, :, np.newaxis, np.newaxis]
            * F[np.newaxis, np.newaxis, :, :]
        )
        dalpha = (
            self.dip[:, np.newaxis, np.newaxis, np.newaxis]
            * self.dip[np.newaxis, :, np.newaxis, np.newaxis]
            * dF[np.newaxis, np.newaxis, :, :]
        )

        if do_HT:
            q_mean = np.einsum("xh,ht->xt", self.ddip, -0.5 * self.eta, optimize=True)
            dq_mean = np.einsum("xh,ht->xt", self.ddip, -0.5 * delta_eta, optimize=True)

            delta_cov_sum = 0.5 * (delta_D + delta_C)
            delta_cov_diff = 0.5 * (delta_D - delta_C)
            if self.diagonal_covariance:
                cov_sum_diag = 0.5 * (self.D_diag + self.C_diag)
                cov_diff_diag = 0.5 * (self.D_diag - self.C_diag)
                xq_cov = self.ddip[:, modes, np.newaxis] * cov_sum_diag[modes][np.newaxis, :, :]
                xp_cov = self.ddip[:, modes, np.newaxis] * cov_diff_diag[modes][np.newaxis, :, :]
                q_p_cov = np.einsum(
                    "xh,yh,ht->xyt",
                    self.ddip,
                    self.ddip,
                    cov_diff_diag,
                    optimize=True,
                )
            else:
                cov_sum = 0.5 * (self.D + self.C)
                cov_diff = 0.5 * (self.D - self.C)
                xq_cov = np.einsum(
                    "xh,aht->xat",
                    self.ddip,
                    cov_sum[modes],
                    optimize=True,
                )
                xp_cov = np.einsum(
                    "yh,aht->yat",
                    self.ddip,
                    cov_diff[modes],
                    optimize=True,
                )
                q_p_cov = np.einsum(
                    "xh,yl,hlt->xyt",
                    self.ddip,
                    self.ddip,
                    cov_diff,
                    optimize=True,
                )
            dxq_cov = np.einsum(
                "xh,aht->xat",
                self.ddip,
                delta_cov_sum[modes],
                optimize=True,
            )
            dxp_cov = np.einsum(
                "yh,aht->yat",
                self.ddip,
                delta_cov_diff[modes],
                optimize=True,
            )
            dq_p_cov = np.einsum(
                "xh,yl,hlt->xyt",
                self.ddip,
                self.ddip,
                delta_cov_diff,
                optimize=True,
            )

            scaled = scale[np.newaxis, :, np.newaxis]
            Q = scaled * (mean[np.newaxis, :, :] * q_mean[:, np.newaxis, :] + xq_cov)
            P = scaled * (mean[np.newaxis, :, :] * q_mean[:, np.newaxis, :] + xp_cov)
            dQ = scaled * (
                delta_mean[np.newaxis, :, :] * q_mean[:, np.newaxis, :]
                + mean[np.newaxis, :, :] * dq_mean[:, np.newaxis, :]
                + dxq_cov
            )
            dP = scaled * (
                delta_mean[np.newaxis, :, :] * q_mean[:, np.newaxis, :]
                + mean[np.newaxis, :, :] * dq_mean[:, np.newaxis, :]
                + dxp_cov
            )

            mean_xy = mean[np.newaxis, np.newaxis, :, :]
            dmean_xy = delta_mean[np.newaxis, np.newaxis, :, :]
            qx = q_mean[:, np.newaxis, np.newaxis, :]
            qy = q_mean[np.newaxis, :, np.newaxis, :]
            dqx = dq_mean[:, np.newaxis, np.newaxis, :]
            dqy = dq_mean[np.newaxis, :, np.newaxis, :]
            cov_qp = q_p_cov[:, :, np.newaxis, :]
            dcov_qp = dq_p_cov[:, :, np.newaxis, :]
            cov_xp = xp_cov[np.newaxis, :, :, :]
            dcov_xp = dxp_cov[np.newaxis, :, :, :]
            cov_xq = xq_cov[:, np.newaxis, :, :]
            dcov_xq = dxq_cov[:, np.newaxis, :, :]
            scaled_qp = scale[np.newaxis, np.newaxis, :, np.newaxis]

            QP = scaled_qp * (
                mean_xy * qx * qy
                + mean_xy * cov_qp
                + qx * cov_xp
                + qy * cov_xq
            )
            dQP = scaled_qp * (
                dmean_xy * qx * qy
                + mean_xy * dqx * qy
                + mean_xy * qx * dqy
                + dmean_xy * cov_qp
                + mean_xy * dcov_qp
                + dqx * cov_xp
                + qx * dcov_xp
                + dqy * cov_xq
                + qy * dcov_xq
            )

            alpha += (
                Q[:, np.newaxis, :, :]
                * self.dip[np.newaxis, :, np.newaxis, np.newaxis]
            )
            alpha += (
                self.dip[:, np.newaxis, np.newaxis, np.newaxis]
                * P[np.newaxis, :, :, :]
            )
            alpha += QP
            dalpha += (
                dQ[:, np.newaxis, :, :]
                * self.dip[np.newaxis, :, np.newaxis, np.newaxis]
            )
            dalpha += (
                self.dip[:, np.newaxis, np.newaxis, np.newaxis]
                * dP[np.newaxis, :, :, :]
            )
            dalpha += dQP

        prefactor = _time_vector(self.prefactor, self.n_time)
        response = (
            dalpha * prefactor[np.newaxis, np.newaxis, np.newaxis, :]
            + alpha * delta_prefactor[np.newaxis, np.newaxis, np.newaxis, :]
        )
        if return_reference:
            reference = alpha * prefactor[np.newaxis, np.newaxis, np.newaxis, :]
            if integrate_time:
                return reference.sum(axis=3), response.sum(axis=3)
            return reference, response
        if integrate_time:
            return response.sum(axis=3)
        return response


def evaluate_dense_direct_property(initial_state, final_state, mode_indices, data, *, do_HT=True):
    """Evaluate an assigned dense FC/HT dipole property without symbolic formulas."""
    return DenseMomentEvaluator(data).evaluate_property(
        initial_state,
        final_state,
        mode_indices,
        do_HT=do_HT,
    )


__all__ = ["DenseMomentEvaluator", "evaluate_dense_direct_property"]
