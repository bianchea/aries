from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

from ....raman_invariants import (
    raman_activity_from_totals,
    raman_invariant_totals_from_fourth_moment,
)
from ....rroa_correlation import (
    ACAL_CHANNELS,
    A_CHANNELS,
    ALPHA_CHANNELS,
    G_CHANNELS,
    GCAL_CHANNELS,
    _a_weights,
    invariant_channels_from_property_moments,
)


def _accumulate_quartet_invariant_value(total, quartet, value):
    rho, sigma, lam, kappa = quartet
    if rho == sigma and lam == kappa:
        total["alpha2"] += value / 9.0

    sym_weight = 0.25 * (
        (1.0 if (rho == lam and sigma == kappa) else 0.0)
        + (1.0 if (rho == kappa and sigma == lam) else 0.0)
        + (1.0 if (sigma == lam and rho == kappa) else 0.0)
        + (1.0 if (sigma == kappa and rho == lam) else 0.0)
    )
    asym_weight = 0.25 * (
        (1.0 if (rho == lam and sigma == kappa) else 0.0)
        - (1.0 if (rho == kappa and sigma == lam) else 0.0)
        - (1.0 if (sigma == lam and rho == kappa) else 0.0)
        + (1.0 if (sigma == kappa and rho == lam) else 0.0)
    )
    trace_weight = 1.0 if rho == sigma and lam == kappa else 0.0
    total["b_s_alph"] += (3.0 * sym_weight - trace_weight) * value / 2.0
    total["b_a_alph"] += 3.0 * asym_weight * value / 2.0


def raw_activity_from_total(total, setup="SCP(180)"):
    return raman_activity_from_totals(total, setup=setup)


def _four_affine_moment(mu_bar, gamma, columns):
    a, b, c, d = columns
    return (
        mu_bar[a] * mu_bar[b] * mu_bar[c] * mu_bar[d]
        + gamma[a, b] * mu_bar[c] * mu_bar[d]
        + gamma[a, c] * mu_bar[b] * mu_bar[d]
        + gamma[a, d] * mu_bar[b] * mu_bar[c]
        + gamma[b, c] * mu_bar[a] * mu_bar[d]
        + gamma[b, d] * mu_bar[a] * mu_bar[c]
        + gamma[c, d] * mu_bar[a] * mu_bar[b]
        + gamma[a, b] * gamma[c, d]
        + gamma[a, c] * gamma[b, d]
        + gamma[a, d] * gamma[b, c]
    )


@lru_cache(maxsize=1)
def _alpha_like_invariant_weights():
    """Weights for trace, symmetric, and antisymmetric Raman channels."""

    identity = np.eye(3, dtype=np.complex128)
    trace = np.einsum("rs,lk->rslk", identity, identity, optimize=False)
    direct = np.einsum("rl,sk->rslk", identity, identity, optimize=False)
    crossed = np.einsum("rk,sl->rslk", identity, identity, optimize=False)
    return np.stack(
        (
            trace / 9.0,
            0.75 * (direct + crossed) - 0.5 * trace,
            0.75 * (direct - crossed),
        )
    )


def _weighted_four_affine_channels(mean, covariance, slices, weights):
    """Contract weighted Wick terms without forming a fourth-order moment.

    These are complex Gaussian moments, so every contraction uses ordinary
    products and transposes; no property or covariance factor is conjugated.
    """

    indices = tuple(
        np.arange(item.start, item.stop, dtype=int) for item in slices
    )
    a, b, c, d = (mean[index] for index in indices)
    ab, ac, ad, bc, bd, cd = (
        covariance[np.ix_(indices[i], indices[j])]
        for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    )
    return (
        np.einsum("qijkl,i,j,k,l->q", weights, a, b, c, d, optimize=False)
        + np.einsum("qijkl,ij,k,l->q", weights, ab, c, d, optimize=False)
        + np.einsum("qijkl,ik,j,l->q", weights, ac, b, d, optimize=False)
        + np.einsum("qijkl,il,j,k->q", weights, ad, b, c, optimize=False)
        + np.einsum("qijkl,jk,i,l->q", weights, bc, a, d, optimize=False)
        + np.einsum("qijkl,jl,i,k->q", weights, bd, a, c, optimize=False)
        + np.einsum("qijkl,kl,i,j->q", weights, cd, a, b, optimize=False)
        + np.einsum("qijkl,ij,kl->q", weights, ab, cd, optimize=False)
        + np.einsum("qijkl,ik,jl->q", weights, ac, bd, optimize=False)
        + np.einsum("qijkl,il,jk->q", weights, ad, bc, optimize=False)
    )


@lru_cache(maxsize=5)
def _rroa_weights_for_layout(name):
    if name in {"alpha", "G", "G_cal"}:
        return _alpha_like_invariant_weights()
    calibrated = name == "A_cal"
    weight_s, weight_a = _a_weights(calibrated)
    weights = np.stack((weight_s, weight_a))
    if calibrated:
        # The canonical weights act on (r,s,l,q), while the source layout
        # stores A_cal as (r,s,q,l).
        weights = np.swapaxes(weights, 3, 4)
    return weights


_RROA_CHANNEL_NAMES_BY_PROPERTY = {
    "alpha": ALPHA_CHANNELS,
    "G": G_CHANNELS,
    "G_cal": GCAL_CHANNELS,
    "A": A_CHANNELS,
    "A_cal": ACAL_CHANNELS,
}


def _rroa_channel_names(name):
    return _RROA_CHANNEL_NAMES_BY_PROPERTY[name]


def evaluate_dense_rroa_direct(observable, log_scalar, mean, projected_covariance):
    """Contract Gaussian Wick terms directly into the 13 RROA invariants."""

    scalar = np.exp(log_scalar)
    gamma = projected_covariance
    if observable.base_covariance is not None:
        gamma = gamma + observable.base_covariance
    mu_bar = observable.mu0 + observable.derivative_directions.T @ mean
    channels = {}
    for name, slices in observable.rroa_layout.items():
        values = scalar * _weighted_four_affine_channels(
            mu_bar, gamma, slices, _rroa_weights_for_layout(name)
        )
        channels.update(zip(_rroa_channel_names(name), values))
    return channels


def gaussian_wick_moment(mean, covariance, indices):
    """Return an arbitrary Gaussian moment using the Wick recursion."""

    indices = tuple(int(index) for index in indices)
    if not indices:
        return 1.0 + 0.0j
    first = indices[0]
    rest = indices[1:]
    value = mean[first] * gaussian_wick_moment(mean, covariance, rest)
    for position, partner in enumerate(rest):
        reduced = rest[:position] + rest[position + 1 :]
        value += covariance[first, partner] * gaussian_wick_moment(
            mean,
            covariance,
            reduced,
        )
    return value


def _dense_fcht_invariant_totals(mu_bar, gamma):
    a, b, c, d = (mu_bar[start:start + 3] for start in range(0, 12, 3))
    ab = gamma[0:3, 3:6]
    ac = gamma[0:3, 6:9]
    ad = gamma[0:3, 9:12]
    bc = gamma[3:6, 6:9]
    bd = gamma[3:6, 9:12]
    cd = gamma[6:9, 9:12]

    # Wick-expand E[A_r B_s C_l D_k] as one 3x3x3x3 tensor, then contract
    # only the three index patterns used by the Raman invariants.
    moment = (
        np.einsum("r,s,l,k->rslk", a, b, c, d, optimize=False)
        + np.einsum("rs,l,k->rslk", ab, c, d, optimize=False)
        + np.einsum("rl,s,k->rslk", ac, b, d, optimize=False)
        + np.einsum("rk,s,l->rslk", ad, b, c, optimize=False)
        + np.einsum("sl,r,k->rslk", bc, a, d, optimize=False)
        + np.einsum("sk,r,l->rslk", bd, a, c, optimize=False)
        + np.einsum("lk,r,s->rslk", cd, a, b, optimize=False)
        + np.einsum("rs,lk->rslk", ab, cd, optimize=False)
        + np.einsum("rl,sk->rslk", ac, bd, optimize=False)
        + np.einsum("rk,sl->rslk", ad, bc, optimize=False)
    )
    return raman_invariant_totals_from_fourth_moment(moment)


def dense_fc_pair_activity(log_scalar, left, right, *, setup="SCP(180)"):
    scalar = np.exp(log_scalar)
    total = {"alpha2": 0.0j, "b_s_alph": 0.0j, "b_a_alph": 0.0j}
    for quartet in product(range(3), repeat=4):
        rho, sigma, lam, kappa = quartet
        value = (
            scalar
            * left.dip[rho]
            * left.dip[sigma]
            * right.dip[lam].conj()
            * right.dip[kappa].conj()
        )
        _accumulate_quartet_invariant_value(total, quartet, value)
    return raw_activity_from_total(total, setup=setup)


def dense_fcht_pair_activity(
    log_scalar, mu0, derivative_directions, mean, gamma, *, setup="SCP(180)"
):
    scalar = np.exp(log_scalar)
    mu_bar = mu0 + derivative_directions.T @ mean
    total = _dense_fcht_invariant_totals(mu_bar, gamma)
    total = {key: scalar * value for key, value in total.items()}
    return raw_activity_from_total(total, setup=setup)


@dataclass(frozen=True)
class DensePairObservable:
    """Prepared electronic contraction for one dense branch pair."""

    setup: str
    fc_activity_scale: complex
    mu0: object = None
    derivative_directions: object = None
    base_covariance: object = None
    rroa_fc_moments: object = None
    rroa_layout: object = None

    @property
    def uses_fcht(self):
        return self.derivative_directions is not None

    @property
    def uses_rroa(self):
        return self.rroa_fc_moments is not None or self.rroa_layout is not None


def evaluate_dense_pair_observable(observable, log_scalar, mean, projected_covariance):
    if observable.uses_rroa:
        scalar = np.exp(log_scalar)
        if not observable.uses_fcht:
            return {
                key: scalar * value
                for key, value in invariant_channels_from_property_moments(
                    observable.rroa_fc_moments
                ).items()
            }
        return evaluate_dense_rroa_direct(
            observable, log_scalar, mean, projected_covariance
        )
    if not observable.uses_fcht:
        return np.exp(log_scalar) * observable.fc_activity_scale
    gamma = projected_covariance
    if observable.base_covariance is not None:
        gamma = gamma + observable.base_covariance
    return dense_fcht_pair_activity(
        log_scalar,
        observable.mu0,
        observable.derivative_directions,
        mean,
        gamma,
        setup=observable.setup,
    )
