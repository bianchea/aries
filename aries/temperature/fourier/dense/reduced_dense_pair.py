"""Final-marker assembly for the unified contracted dense pair."""

import numpy as np

from .fcht_projected import DensePairObservable, dense_fc_pair_activity


def _final_marker_in_excited_coordinates(pair, thermal, tau_index):
    return _final_marker_for_branches(
        pair.left,
        pair.right,
        thermal.diag_final[tau_index],
        -thermal.cross_final[tau_index],
    )


def _final_marker_for_branches(left, right, diagonal, cross_diagonal):
    """Build one marker without materializing diagonal matrices."""

    F_left = left.J.T @ (diagonal[:, None] * left.J)
    F_right = right.J.T @ (diagonal[:, None] * right.J)
    H = left.J.T @ (cross_diagonal[:, None] * right.J)
    precision = np.block([[F_left, -H], [-H.T, F_right]])
    linear = np.concatenate(
        (
            left.J.T @ (cross_diagonal * right.K - diagonal * left.K),
            right.J.T @ (cross_diagonal * left.K - diagonal * right.K),
        )
    )
    scalar = (
        -0.5 * left.K @ (diagonal * left.K)
        - 0.5 * right.K @ (diagonal * right.K)
        + left.K @ (cross_diagonal * right.K)
    )
    return precision, linear, complex(scalar)


def build_final_marker_batch(left, right, thermal, start, stop):
    """Prepare bounded final markers shared by branches of one state pair."""

    start = int(start)
    stop = int(stop)
    if not 0 <= start <= stop <= thermal.tau.size:
        raise ValueError("final marker interval is outside the thermal tau grid")
    n_modes = left.omega_initial.size
    dimension = 2 * n_modes
    count = stop - start
    precision = np.empty((count, dimension, dimension), dtype=np.complex128)
    linear = np.empty((count, dimension), dtype=np.complex128)
    scalar = np.empty(count, dtype=np.complex128)
    for offset, tau_index in enumerate(range(start, stop)):
        precision[offset], linear[offset], scalar[offset] = (
            _final_marker_for_branches(
                left,
                right,
                thermal.diag_final[tau_index],
                -thermal.cross_final[tau_index],
            )
        )
    return precision, linear, scalar


def assemble_reduced_dense_tau_system(
    pair, thermal, tau_index, n_modes, final_marker=None
):
    if final_marker is None:
        marker_precision, marker_linear, marker_scalar = (
            _final_marker_in_excited_coordinates(pair, thermal, tau_index)
        )
    else:
        marker_precision, marker_linear, marker_scalar = final_marker
    A = pair.precision + marker_precision
    b = pair.linear + marker_linear
    ell = (
        pair.log_normalization
        + pair.scalar
        + thermal.log_prefactor_final[tau_index]
        + marker_scalar
    )
    return A, b, ell


def prepare_reduced_pair_observable(
    pair, include_ht, setup="SCP(180)", optical_activity=False
):
    if optical_activity:
        left, right = pair.left, pair.right
        if (
            left.mdip is None
            or right.mdip is None
            or left.quad is None
            or right.quad is None
        ):
            raise ValueError(
                "dense tau RROA requires magnetic dipole and quadrupole data"
            )
        endpoint_values = {
            "alpha": (left.dip, left.dip.conj(), right.dip.conj(), right.dip),
            "G": (left.dip, left.dip.conj(), right.dip.conj(), right.mdip),
            "G_cal": (left.dip, left.dip.conj(), right.mdip.conj(), right.dip),
            "A": (left.dip, left.dip.conj(), right.dip.conj(), right.quad),
            "A_cal": (left.dip, left.dip.conj(), right.quad.conj(), right.dip),
        }
        fc_moments = {
            name: np.einsum("r,s,l,k->rslk", *values, optimize=False)
            for name, values in endpoint_values.items()
        }
        if not include_ht or pair.projection_directions is None:
            return DensePairObservable(
                setup=str(setup),
                fc_activity_scale=0.0j,
                rroa_fc_moments=fc_moments,
            )
        return DensePairObservable(
            setup=str(setup),
            fc_activity_scale=0.0j,
            mu0=pair.projection_constant,
            derivative_directions=pair.projection_directions,
            base_covariance=pair.projection_covariance,
            rroa_layout=pair.projection_layout,
        )
    if include_ht and pair.projection_directions is not None:
        return DensePairObservable(
            setup=str(setup),
            fc_activity_scale=0.0j,
            mu0=pair.projection_constant,
            derivative_directions=pair.projection_directions,
            base_covariance=pair.projection_covariance,
        )

    # If HT is disabled or no derivatives were supplied, the observable is
    # the FC limit. Only this path needs the explicit FC tensor contractions.
    fc_activity_scale = dense_fc_pair_activity(
        0.0j,
        pair.left,
        pair.right,
        setup=setup,
    )
    return DensePairObservable(
        setup=str(setup),
        fc_activity_scale=fc_activity_scale,
    )


__all__ = [
    "assemble_reduced_dense_tau_system",
    "build_final_marker_batch",
    "prepare_reduced_pair_observable",
]
