"""Temperature-general caustic-free contraction of the initial coordinates."""

from dataclasses import dataclass, replace

import numpy as np

from ....vibrational.harmonic import HarmonicTransform

try:
    from scipy import linalg as scipy_linalg
except ImportError:  # pragma: no cover - SciPy is optional.
    scipy_linalg = None

from .principal_trace_log import (
    principal_eigenvalues,
    principal_trace_log,
)


@dataclass(frozen=True)
class UnifiedDenseBranch:
    electronic_state: int
    time_index: int
    time: float
    rr_weight: complex
    omega_initial: np.ndarray
    omega_target: np.ndarray
    J: np.ndarray
    K: np.ndarray
    energy: complex
    dip: np.ndarray
    ddip: np.ndarray
    normalization_log_root: object = None
    log_abs_det_J: object = None
    mdip: object = None
    dmdip: object = None
    quad: object = None
    dquad: object = None


@dataclass(frozen=True)
class ContractedInitialPair:
    left: UnifiedDenseBranch
    right: UnifiedDenseBranch
    precision: np.ndarray
    linear: np.ndarray
    scalar: complex
    log_normalization: complex
    projection_constant: object
    projection_directions: object
    projection_covariance: object
    projection_layout: object = None


@dataclass(frozen=True)
class DensePairConstants:
    """Pair data independent of the Raman-time thermal marker.

    ``sine``, ``cosine``, and ``E`` store the diagonals of their respective
    block-diagonal matrices, avoiding dense diagonal temporaries in the
    Raman-time contraction.
    """

    sine: np.ndarray
    cosine: np.ndarray
    E: np.ndarray
    zero_marker_factor: object
    log_anchor: complex
    projection: object


def _factor(A):
    if scipy_linalg is None:
        return np.asarray(A), None
    return scipy_linalg.lu_factor(A, check_finite=False)


def _solve(factorization, rhs):
    if factorization[1] is None:
        return np.linalg.solve(factorization[0], rhs)
    return scipy_linalg.lu_solve(factorization, rhs, check_finite=False)


def _stable_single_branch_log_root(branch):
    omega0 = branch.omega_initial
    omega1 = branch.omega_target
    J = branch.J
    G = J.T @ (omega0[:, np.newaxis] * J)
    Omega = np.diag(omega1)
    A_plus = G + Omega
    A_minus = G - Omega
    W = np.linalg.solve(A_plus, A_minus)
    U2 = np.diag(np.exp(-2.0j * omega1 * branch.time))
    stable = np.eye(omega1.size, dtype=np.complex128) - W @ U2
    eigenvalues = principal_eigenvalues(stable)
    if not float(np.min(eigenvalues.real)) > 0.0:
        raise ArithmeticError(
            "zero-thermal normalization anchor left its principal-root domain: "
            f"state={branch.electronic_state}, time_index={branch.time_index}"
        )
    sign, logdet_aplus = np.linalg.slogdet(A_plus)
    if sign <= 0.0:
        raise ArithmeticError("A_plus must have a positive determinant")
    return (
        0.5 * (np.sum(np.log(2.0 * omega1)) - logdet_aplus)
        - 0.5j * np.sum(omega1) * branch.time
        - 0.5 * principal_trace_log(stable)
    )


def prepare_dense_branch_normalization(branch):
    """Cache the time-branch root and transform determinant once."""

    if (
        branch.normalization_log_root is not None
        and branch.log_abs_det_J is not None
    ):
        return branch
    log_abs_det_J = branch.log_abs_det_J
    if log_abs_det_J is None:
        _, log_abs_det_J = np.linalg.slogdet(branch.J)
    return replace(
        branch,
        normalization_log_root=_stable_single_branch_log_root(branch),
        log_abs_det_J=float(log_abs_det_J),
    )


def build_unified_dense_branches(states, electronic_states=None):
    selected = (
        None
        if electronic_states is None
        else set(int(index) for index in electronic_states)
    )
    branches = []
    for state_index, state in enumerate(states):
        if selected is not None and state_index not in selected:
            continue
        transform = HarmonicTransform(state["omega_initial"], state["omega_target"],
                                      state["J"], state["K"])
        omega0, omega1, J, K = (
            transform.omega_initial, transform.omega_target, transform.J, transform.K
        )
        times = np.asarray(state["times"], dtype=float).reshape(-1)
        weights = np.asarray(state["weights"], dtype=np.complex128).reshape(-1)
        dip = np.asarray(state["dip"], dtype=np.complex128).reshape(-1)
        ddip = np.asarray(
            state.get("ddip", np.zeros((dip.size, omega0.size))),
            dtype=np.complex128,
        )
        mdip = (
            None
            if "mdip" not in state
            else np.asarray(state["mdip"], complex).reshape(-1)
        )
        dmdip = None if "dmdip" not in state else np.asarray(state["dmdip"], complex)
        quad = (
            None
            if "quad" not in state
            else np.asarray(state["quad"], complex).reshape(-1)
        )
        dquad = None if "dquad" not in state else np.asarray(state["dquad"], complex)
        if np.any(omega0 <= 0) or np.any(omega1 <= 0):
            raise ValueError("dense Fourier requires positive harmonic frequencies")
        if times.shape != weights.shape or not np.all(np.isfinite(times)) or not np.all(np.isfinite(weights)):
            raise ValueError("dense branch times and weights must have matching finite shapes")
        _, log_abs_det_J = np.linalg.slogdet(J)
        for time_index, (time, weight) in enumerate(zip(times, weights)):
            branch = UnifiedDenseBranch(
                electronic_state=state_index,
                time_index=time_index,
                time=float(time),
                rr_weight=complex(weight),
                omega_initial=omega0,
                omega_target=omega1,
                J=J,
                K=K,
                energy=complex(state["energy_diff"]),
                dip=dip,
                ddip=ddip,
                log_abs_det_J=float(log_abs_det_J),
                mdip=mdip,
                dmdip=dmdip,
                quad=quad,
                dquad=dquad,
            )
            branches.append(branch)
    if not branches:
        raise ValueError("dense Fourier has no branches after state selection")
    return branches


def build_pair_thermal_blocks(thermal, left, right):
    c = thermal.precision_diag
    s = thermal.precision_cross
    # The thermal operators are diagonal in the shared initial-mode frame:
    # left-scale the mode rows before transforming into each target frame.
    G_left = left.J.T @ (c[:, None] * left.J)
    G_right = right.J.T @ (c[:, None] * right.J)
    H = left.J.T @ (s[:, None] * right.J)
    precision = np.block([[G_left, -H], [-H.T, G_right]])
    linear = np.concatenate(
        (
            left.J.T @ (s * right.K - c * left.K),
            right.J.T @ (s * left.K - c * right.K),
        )
    )
    scalar = (
        -0.5 * left.K @ (c * left.K)
        - 0.5 * right.K @ (c * right.K)
        + left.K @ (s * right.K)
    )
    return precision, linear, complex(scalar)


def build_time_blocks(left, right):
    """Return diagonal vectors for the sine, cosine, and energy blocks."""

    sine = np.concatenate(
        (
            np.sin(left.omega_target * left.time),
            np.sin(right.omega_target * right.time),
        )
    )
    cosine = np.concatenate(
        (
            np.cos(left.omega_target * left.time),
            np.cos(right.omega_target * right.time),
        )
    )
    E = 1j * np.concatenate((left.omega_target, -right.omega_target))
    return sine, cosine, E


def prepare_dense_pair_constants(
    left,
    right,
    include_ht,
    optical_activity=False,
):
    """Prepare electronic-time-pair algebra reused at every Raman time."""

    left = prepare_dense_branch_normalization(left)
    right = prepare_dense_branch_normalization(right)
    sine, cosine, E = build_time_blocks(left, right)
    G_left0 = left.J.T @ (left.omega_initial[:, None] * left.J)
    G_right0 = right.J.T @ (right.omega_initial[:, None] * right.J)
    T0 = np.block(
        [
            [G_left0, np.zeros_like(G_left0)],
            [np.zeros_like(G_right0), G_right0],
        ]
    )
    D0 = np.asarray(T0, dtype=np.complex128) * sine[None, :]
    diagonal = np.diag_indices_from(D0)
    D0[diagonal] -= E * cosine
    zero_marker_factor = _factor(D0.T)

    log_thermal_zero = 0.5 * np.sum(
        np.log(left.omega_initial) - np.log(np.pi)
    )
    log_anchor = (
        log_thermal_zero
        + left.normalization_log_root
        + right.normalization_log_root.conjugate()
    )
    # Q_initial = J @ Q_target + K contributes one abs(det J) wavefunction
    # normalization per electronic amplitude.  Keep this pair normalization
    # explicit for nonorthogonal internal-coordinate transforms.
    log_anchor += left.log_abs_det_J + right.log_abs_det_J
    projection = build_projection_layout(left, right, include_ht, optical_activity)
    return DensePairConstants(
        sine=sine,
        cosine=cosine,
        E=E,
        zero_marker_factor=zero_marker_factor,
        log_anchor=complex(log_anchor),
        projection=projection,
    )


def build_projection_layout(left, right, include_ht, optical_activity=False):
    derivatives_present = np.any(left.ddip != 0.0) or np.any(right.ddip != 0.0)
    if optical_activity:
        derivatives_present = derivatives_present or any(
            value is not None and np.any(value != 0.0)
            for value in (left.dmdip, right.dmdip, left.dquad, right.dquad)
        )
    if not include_ht or not derivatives_present:
        return (None, None, None, None) if optical_activity else (None, None, None)
    if optical_activity:
        for branch in (left, right):
            if branch.mdip is None or branch.quad is None:
                raise ValueError("dense tau RROA requires mdip and quad data")
            if include_ht and (branch.dmdip is None or branch.dquad is None):
                raise ValueError("dense tau FCHT RROA requires dmdip and dquad data")
        property_pairs = {
            "alpha": (
                (left.dip, left.ddip),
                (left.dip.conj(), left.ddip.conj()),
                (right.dip, right.ddip),
                (right.dip.conj(), right.ddip.conj()),
            ),
            "G": (
                (left.dip, left.ddip),
                (left.dip.conj(), left.ddip.conj()),
                (right.dip, right.ddip),
                (right.mdip.conj(), right.dmdip.conj()),
            ),
            "G_cal": (
                (left.dip, left.ddip),
                (left.dip.conj(), left.ddip.conj()),
                (right.mdip, right.dmdip),
                (right.dip.conj(), right.ddip.conj()),
            ),
            "A": (
                (left.dip, left.ddip),
                (left.dip.conj(), left.ddip.conj()),
                (right.dip, right.ddip),
                (right.quad.conj(), right.dquad.conj()),
            ),
            "A_cal": (
                (left.dip, left.ddip),
                (left.dip.conj(), left.ddip.conj()),
                (right.quad, right.dquad),
                (right.dip.conj(), right.ddip.conj()),
            ),
        }
        constants = []
        x_columns = []
        y_columns = []
        layout = {}
        for name, endpoints in property_pairs.items():
            slices = []
            for endpoint, (values, derivatives) in enumerate(endpoints):
                start = len(constants)
                values = np.asarray(values, complex)
                derivatives = np.asarray(derivatives, complex)
                for component in range(values.size):
                    direction = (left if endpoint < 2 else right).J.T @ derivatives[
                        component
                    ]
                    rx = np.zeros(2 * left.omega_initial.size, complex)
                    ry = np.zeros_like(rx)
                    target = (
                        slice(0, left.omega_initial.size)
                        if endpoint < 2
                        else slice(left.omega_initial.size, None)
                    )
                    if endpoint in (1, 3):
                        rx[target] = direction.conj() if endpoint >= 2 else direction
                    else:
                        ry[target] = direction.conj() if endpoint >= 2 else direction
                    constants.append(
                        values[component].conj() if endpoint >= 2 else values[component]
                    )
                    x_columns.append(rx)
                    y_columns.append(ry)
                slices.append(slice(start, len(constants)))
            layout[name] = tuple(slices)
        return (
            np.asarray(constants, complex),
            np.stack(x_columns, axis=1),
            np.stack(y_columns, axis=1),
            layout,
        )
    n_modes = left.omega_initial.size
    R_x = np.zeros((2 * n_modes, 12), dtype=np.complex128)
    R_y = np.zeros((2 * n_modes, 12), dtype=np.complex128)
    constant = np.empty(12, dtype=np.complex128)
    for component in range(3):
        left_direction = left.J.T @ left.ddip[component]
        right_direction = right.J.T @ right.ddip[component].conj()
        constant[component] = left.dip[component]
        constant[3 + component] = left.dip[component]
        constant[6 + component] = right.dip[component].conj()
        constant[9 + component] = right.dip[component].conj()
        R_y[:n_modes, component] = left_direction
        R_x[:n_modes, 3 + component] = left_direction
        R_y[n_modes:, 6 + component] = right_direction
        R_x[n_modes:, 9 + component] = right_direction
    return constant, R_x, R_y


def transform_moment_projections(
    D_factor,
    sine,
    E,
    v,
    constant,
    R_x,
    R_y,
):
    """Preserve arbitrary affine coordinate requests through elimination."""

    V = _solve(D_factor, R_x)
    return (
        constant + R_x.T @ (sine * v),
        R_y - E[:, None] * V,
        R_x.T @ (sine[:, None] * V),
    )


def contract_initial_pair(
    thermal,
    left,
    right,
    include_ht,
    optical_activity=False,
    pair_constants=None,
):
    if not np.allclose(
        left.omega_initial,
        right.omega_initial,
        rtol=1.0e-12,
        atol=1.0e-14,
    ):
        raise ValueError("dense branch pairs must share ground frequencies")
    if pair_constants is None:
        pair_constants = prepare_dense_pair_constants(
            left, right, include_ht, optical_activity
        )
    T, b_x, scalar = build_pair_thermal_blocks(thermal, left, right)
    sine = pair_constants.sine
    cosine = pair_constants.cosine
    E = pair_constants.E
    D = np.asarray(T, dtype=np.complex128) * sine[None, :]
    diagonal = np.diag_indices_from(D)
    D[diagonal] -= E * cosine
    D_factor = _factor(D)
    M = np.asarray(T, dtype=np.complex128) * cosine[None, :]
    M[diagonal] += E * sine
    X = _solve(D_factor, M)
    precision = -E[:, None] * X
    precision = 0.5 * (precision + precision.T)
    v = _solve(D_factor, b_x)
    linear = -E * v
    scalar += 0.5 * b_x @ (sine * v)
    scalar += -1j * left.energy * left.time
    scalar += 1j * right.energy.conjugate() * right.time

    # Normalize the temperature-general determinant against the exactly
    # sheeted q=0 pair at the same two real times.  This is one formula at all
    # temperatures; q=0 simply makes the correction matrix the identity.
    normalized = _solve(pair_constants.zero_marker_factor, D.T).T
    normalized_eigenvalues = principal_eigenvalues(normalized)
    # This ratio of accretive precisions need not be accretive itself. Its
    # eigenvalues can enter the left half-plane, but must avoid zero and the
    # negative-real logarithm cut. Keep their accumulated log phase unwrapped.
    invalid = ~np.isfinite(normalized_eigenvalues) | (
        (normalized_eigenvalues.real <= 0.0) & (normalized_eigenvalues.imag == 0.0)
    )
    if np.any(invalid):
        bad = int(np.flatnonzero(invalid)[0])
        raise ArithmeticError(
            "temperature-normalized contracted root is nonfinite, singular, "
            "or on the logarithm branch cut: "
            f"left={left.time_index}, right={right.time_index}, "
            f"eigenvalue={normalized_eigenvalues[bad]!r}"
        )
    log_normalization = (
        pair_constants.log_anchor
        + thermal.log_normalization
        - 0.5 * np.sum(np.log(thermal.omega) - np.log(np.pi))
        - 0.5 * np.sum(np.log(normalized_eigenvalues))
    )

    projection = pair_constants.projection
    if optical_activity:
        constant, R_x, R_y, projection_layout = projection
    else:
        constant, R_x, R_y = projection
        projection_layout = None
    projection_directions = None
    projection_covariance = None
    if R_x is not None:
        (
            constant,
            projection_directions,
            projection_covariance,
        ) = transform_moment_projections(
            D_factor,
            sine,
            E,
            v,
            constant,
            R_x,
            R_y,
        )

    return ContractedInitialPair(
        left=left,
        right=right,
        precision=precision,
        linear=linear,
        scalar=complex(scalar),
        log_normalization=complex(log_normalization),
        projection_constant=constant,
        projection_directions=projection_directions,
        projection_covariance=projection_covariance,
        projection_layout=projection_layout,
    )


def _build_pair_thermal_blocks_batch(thermal_states, left, right):
    """Build the pair's diagonal-weighted thermal blocks for a tau tile."""

    precision_diag = np.stack([marker.precision_diag for marker in thermal_states])
    precision_cross = np.stack([marker.precision_cross for marker in thermal_states])
    n_batch = len(thermal_states)
    n_modes = left.omega_initial.size
    dimension = 2 * n_modes

    # The thermal operators are diagonal in the initial-mode frame.  Scale
    # their rows before transforming into each target coordinate frame.
    # BLAS batched matmul avoids repeated einsum-path planning for these tiny
    # three-operand contractions. The diagonal weights scale mode rows before
    # the coordinate transformation; no orthogonality of J is assumed.
    G_left = np.matmul(
        left.J.T[None, :, :], precision_diag[:, :, None] * left.J[None, :, :]
    )
    G_right = np.matmul(
        right.J.T[None, :, :], precision_diag[:, :, None] * right.J[None, :, :]
    )
    H = np.matmul(
        left.J.T[None, :, :], precision_cross[:, :, None] * right.J[None, :, :]
    )
    precision = np.empty((n_batch, dimension, dimension), dtype=np.complex128)
    precision[:, :n_modes, :n_modes] = G_left
    precision[:, n_modes:, n_modes:] = G_right
    precision[:, :n_modes, n_modes:] = -H
    precision[:, n_modes:, :n_modes] = -H.transpose(0, 2, 1)

    left_linear = np.einsum(
        "mi,tm->ti",
        left.J,
        precision_cross * right.K - precision_diag * left.K,
    )
    right_linear = np.einsum(
        "mi,tm->ti",
        right.J,
        precision_cross * left.K - precision_diag * right.K,
    )
    linear = np.concatenate((left_linear, right_linear), axis=1)
    scalar = (
        -0.5 * np.sum(precision_diag * left.K**2, axis=1)
        - 0.5 * np.sum(precision_diag * right.K**2, axis=1)
        + np.sum(precision_cross * left.K * right.K, axis=1)
    )
    return precision, linear, scalar


def _transform_batched_moment_projections(
    solution, dimension, sine, E, constant, R_x, R_y
):
    """Transform HT affine moments from the eliminated thermal coordinates."""

    V = solution[:, :, dimension + 1 :]
    return (
        constant[None, :]
        + np.einsum("pd,bd->bp", R_x.T, sine[None, :] * solution[:, :, dimension]),
        R_y[None, :, :] - E[None, :, None] * V,
        np.einsum("pd,bdq->bpq", R_x.T, sine[None, :, None] * V),
    )


def contract_initial_pair_batch(
    thermal_states,
    left,
    right,
    include_ht,
    optical_activity=False,
    pair_constants=None,
):
    """Contract a bounded batch of independent Raman-time thermal markers.

    Each marker has a different coefficient matrix.  The batched solve
    factors each matrix once while solving simultaneously for the matrix,
    displacement, and (when present) HT-projection right-hand sides.  The
    shared zero-marker normalization factor is reused for all batch members.
    """

    thermal_states = tuple(thermal_states)
    if not thermal_states:
        return []
    if not np.allclose(
        left.omega_initial,
        right.omega_initial,
        rtol=1.0e-12,
        atol=1.0e-14,
    ):
        raise ValueError("dense branch pairs must share ground frequencies")
    if pair_constants is None:
        pair_constants = prepare_dense_pair_constants(
            left, right, include_ht, optical_activity
        )

    omega = thermal_states[0].omega
    if omega.shape != left.omega_initial.shape or not np.allclose(
        omega, left.omega_initial, rtol=1.0e-12, atol=1.0e-14
    ):
        raise ValueError("batched thermal states must match the ground frequencies")
    # The production marker builder reuses one frequency array for
    # every row. Use identity as the common fast path; retain value validation
    # for independently constructed states passed directly to this helper.
    if any(marker.omega is not omega for marker in thermal_states[1:]):
        if any(
            marker.omega.shape != omega.shape
            or not np.allclose(marker.omega, omega, rtol=1.0e-12, atol=1.0e-14)
            for marker in thermal_states[1:]
        ):
            raise ValueError("batched thermal states must share frequencies")

    n_batch = len(thermal_states)
    n_modes = omega.size
    dimension = 2 * n_modes
    thermal_precision, thermal_linear, thermal_scalar = (
        _build_pair_thermal_blocks_batch(thermal_states, left, right)
    )

    sine, cosine, E = (
        pair_constants.sine,
        pair_constants.cosine,
        pair_constants.E,
    )
    diagonal = np.arange(dimension)
    D = thermal_precision * sine[None, None, :]
    D[:, diagonal, diagonal] -= E[None, :] * cosine[None, :]
    M = thermal_precision * cosine[None, None, :]
    M[:, diagonal, diagonal] += E[None, :] * sine[None, :]

    if optical_activity:
        constant, R_x, R_y, projection_layout = pair_constants.projection
    else:
        constant, R_x, R_y = pair_constants.projection
        projection_layout = None
    if R_x is None:
        rhs = np.concatenate((M, thermal_linear[:, :, None]), axis=2)
    else:
        rhs = np.concatenate(
            (
                M,
                thermal_linear[:, :, None],
                np.broadcast_to(R_x, (n_batch,) + R_x.shape),
            ),
            axis=2,
        )
    solution = np.linalg.solve(D, rhs)
    X = solution[:, :, :dimension]
    v = solution[:, :, dimension]
    precision = -E[None, :, None] * X
    precision = 0.5 * (precision + precision.transpose(0, 2, 1))
    linear = -E[None, :] * v
    scalar = thermal_scalar + 0.5 * np.einsum(
        "bi,bi->b", thermal_linear, sine[None, :] * v
    )
    scalar += -1j * left.energy * left.time
    scalar += 1j * right.energy.conjugate() * right.time

    # Apply the cached zero-marker factor to all tau-dependent matrices as
    # multiple right-hand sides; retain the established principal-eigenvalue
    # trace-log convention for the normalized thermal determinant.
    normalized_rhs = (
        D.swapaxes(1, 2).transpose(1, 0, 2).reshape(dimension, n_batch * dimension)
    )
    normalized = _solve(pair_constants.zero_marker_factor, normalized_rhs)
    normalized = (
        normalized.reshape(dimension, n_batch, dimension)
        .transpose(1, 0, 2)
        .swapaxes(1, 2)
    )
    eigenvalues = principal_eigenvalues(normalized)
    invalid = ~np.isfinite(eigenvalues) | (
        (eigenvalues.real <= 0.0) & (eigenvalues.imag == 0.0)
    )
    if np.any(invalid):
        bad = int(np.flatnonzero(np.any(invalid, axis=1))[0])
        bad_eigenvalue = eigenvalues[bad, np.flatnonzero(invalid[bad])[0]]
        raise ArithmeticError(
            "temperature-normalized contracted root is nonfinite, singular, "
            "or on the logarithm branch cut: "
            f"left={left.time_index}, right={right.time_index}, batch_index={bad}, "
            f"eigenvalue={bad_eigenvalue!r}"
        )
    log_normalizations = (
        pair_constants.log_anchor
        + np.asarray([marker.log_normalization for marker in thermal_states])
        - 0.5 * np.sum(np.log(omega) - np.log(np.pi))
        - 0.5 * np.sum(np.log(eigenvalues), axis=1)
    )

    projection_constants = None
    projection_directions = None
    projection_covariances = None
    if R_x is not None:
        (
            projection_constants,
            projection_directions,
            projection_covariances,
        ) = _transform_batched_moment_projections(
            solution, dimension, sine, E, constant, R_x, R_y
        )

    return [
        ContractedInitialPair(
            left=left,
            right=right,
            precision=precision[index],
            linear=linear[index],
            scalar=complex(scalar[index]),
            log_normalization=complex(log_normalizations[index]),
            projection_constant=(
                None if projection_constants is None else projection_constants[index]
            ),
            projection_directions=(
                None if projection_directions is None else projection_directions[index]
            ),
            projection_covariance=(
                None if projection_covariances is None else projection_covariances[index]
            ),
            projection_layout=projection_layout,
        )
        for index in range(n_batch)
    ]


__all__ = [
    "ContractedInitialPair",
    "DensePairConstants",
    "UnifiedDenseBranch",
    "build_unified_dense_branches",
    "build_pair_thermal_blocks",
    "build_projection_layout",
    "build_time_blocks",
    "contract_initial_pair",
    "contract_initial_pair_batch",
    "prepare_dense_branch_normalization",
    "prepare_dense_pair_constants",
    "transform_moment_projections",
]
