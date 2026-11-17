"""Shared Raman invariant contractions and activity conversion."""

from functools import lru_cache

import numpy as np

from .intensities import IntensityGetter


@lru_cache(maxsize=None)
def _raman_activity_coefficients(setup):
    coefficients = []
    for active_key in ("alpha2", "b_s_alph", "b_a_alph"):
        invariants = {key: 0.0 for key in IntensityGetter.INV_KEYS}
        invariants[active_key] = 1.0
        coefficients.append(
            IntensityGetter._raman_intensities(
                invariants,
                setup=setup,
                do_ROA=False,
                get_activity=True,
            )
        )
    return tuple(coefficients)


def raman_activity_from_totals(total, setup="SCP(180)"):
    """Convert the three Raman invariants to activity using ARIES setup weights."""

    coefficients = _raman_activity_coefficients(str(setup))
    return (
        coefficients[0] * total.get("alpha2", 0.0)
        + coefficients[1] * total.get("b_s_alph", 0.0)
        + coefficients[2] * total.get("b_a_alph", 0.0)
    )


def raman_invariant_totals_from_fourth_moment(moment):
    """Contract Cartesian fourth moments, whose leading axes are (r,s,l,k)."""

    moment = np.asarray(moment, dtype=complex)
    if moment.ndim < 4 or moment.shape[:4] != (3, 3, 3, 3):
        raise ValueError(
            "the Cartesian fourth-moment tensor must start with shape (3, 3, 3, 3)"
        )
    trace_sum = np.einsum("rrll...->...", moment, optimize=False)
    direct_exchange = np.einsum("rsrs...->...", moment, optimize=False)
    crossed_exchange = np.einsum("rssr...->...", moment, optimize=False)
    sym_sum = 0.5 * (direct_exchange + crossed_exchange)
    asym_sum = 0.5 * (direct_exchange - crossed_exchange)
    return {
        "alpha2": trace_sum / 9.0,
        "b_s_alph": (3.0 * sym_sum - trace_sum) / 2.0,
        "b_a_alph": 3.0 * asym_sum / 2.0,
    }


__all__ = [
    "raman_activity_from_totals",
    "raman_invariant_totals_from_fourth_moment",
]
