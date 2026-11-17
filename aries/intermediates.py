import numpy as np
import os

USE_ANALYTIC_PREFACTOR = os.environ.get("ARIES_USE_ANALYTIC_PREFACTOR", "1") not in {
    "0",
    "false",
    "False",
}


def get_a(omega, tau, temperature=None):
    return np.diag(omega / np.sinh(omega * tau))


def get_c(omega, tau):
    return np.diag(omega / np.tanh(0.5 * omega * tau))


def get_d(omega, tau):
    if tau.real == float("inf"):
        return np.diag(omega)
    return np.diag(omega * np.tanh(0.5 * omega * tau))


def get_preintermediates(omega_s0, omega_s1, J, K, time):
    tau_s1 = 1j * time

    gamma = np.diag(omega_s0)
    a_s1 = get_a(omega_s1, tau_s1)

    c_s1 = get_c(omega_s1, tau_s1)
    d_s1 = get_d(omega_s1, tau_s1)

    C = c_s1 + J.T @ gamma @ J
    D = d_s1 + J.T @ gamma @ J

    return 2.0 * gamma, a_s1, C, D, gamma


def _compute_omega_arrays(omega, time):
    tau = 1j * time
    return (
        omega / np.sinh(omega * tau),
        omega / np.tanh(0.5 * omega * tau),
        omega * np.tanh(0.5 * omega * tau),
    )


def _real_prefactor_constant(omega_s0, omega_s1, A_plus):
    """Evaluate the RR normalization using a dimensionless scaled matrix."""
    scale = np.power(omega_s0 * omega_s1, -0.25)
    normalized = 0.5 * scale[:, np.newaxis] * A_plus * scale[np.newaxis, :]
    determinant = np.linalg.det(normalized)
    if not np.isfinite(determinant) or determinant == 0.0:
        raise ArithmeticError(
            "Frequency-scaled A_plus is singular or non-finite while "
            "preparing the RR prefactor"
        )
    return float(1.0 / determinant)


def prepare_intermediate_constants(omega_s0, omega_s1, J, K):
    JT_omega_J = J.T * omega_s0 @ J
    A_plus = JT_omega_J + np.diag(omega_s1)
    A_minus = JT_omega_J - np.diag(omega_s1)
    return {
        "JT_omega_J": JT_omega_J,
        "A_plus": A_plus,
        "A_minus": A_minus,
        "W": np.linalg.solve(A_plus, A_minus),
        "real_constant": _real_prefactor_constant(omega_s0, omega_s1, A_plus),
        "omega_s1_half_sum": np.sum(omega_s1) / 2.0,
        "v": J.T * omega_s0 @ K,
        "K_omega_K": K.T * omega_s0 @ K,
        "a_s0_diag": 2.0 * omega_s0,
    }


def get_intermediates(
    omega_s0,
    omega_s1,
    energy_diff,
    gamma,
    J,
    K,
    time,
    phase,
    constants=None,
    *,
    include_coordinate_jacobian=True,
):
    a_s1_diag, c_s1_diag, d_s1_diag = _compute_omega_arrays(omega_s1, time)

    if constants is None:
        constants = prepare_intermediate_constants(omega_s0, omega_s1, J, K)

    JT_omega_J = constants["JT_omega_J"]
    C = np.diag(c_s1_diag) + JT_omega_J
    D = np.diag(d_s1_diag) + JT_omega_J

    D_inv = np.linalg.inv(D)
    C_inv = np.linalg.inv(C)

    v = constants["v"]

    eta = 2.0 * D_inv @ v

    if USE_ANALYTIC_PREFACTOR:
        phase_factor = np.exp(
            -1j * (constants["omega_s1_half_sum"] + energy_diff) * time
        )

        exp_omega_t = np.exp(-1j * omega_s1 * time)
        WU = constants["W"] * exp_omega_t
        eigenvalues = np.linalg.eigvals(WU)
        factors = 1.0 - eigenvalues * eigenvalues
        stable_root = np.prod(1.0 / np.sqrt(factors))

        prefactor = constants["real_constant"] * phase_factor * stable_root
        new_phase = np.angle(prefactor)
        phase = new_phase
    else:
        a_s1 = np.diag(a_s1_diag)
        a_s0 = np.diag(constants["a_s0_diag"])
        prefactor = a_s0 @ a_s1 @ C_inv @ D_inv

        prefactor = np.sqrt(
            np.linalg.det(prefactor) * np.exp(-2j * energy_diff * time)
        )

        new_phase = np.angle(prefactor)

        old_phase = phase
        while abs(old_phase - new_phase) > np.pi / 2.0:
            prefactor = -prefactor
            if new_phase - old_phase > 0.0:
                new_phase = new_phase - 1.0 * np.pi
            else:
                new_phase = new_phase + 1.0 * np.pi
        phase = new_phase

    chi00 = np.exp(-constants["K_omega_K"] + v.T @ D_inv @ v)

    coordinate_jacobian = abs(np.linalg.det(J)) if include_coordinate_jacobian else 1.0
    prefactor = 1j * coordinate_jacobian * prefactor * chi00

    eta = J @ eta
    D_inv = J @ D_inv @ J.T
    C_inv = J @ C_inv @ J.T

    return prefactor, eta, D_inv, C_inv, phase


def analyze_j_blocks(J, threshold=0.07):
    n = J.shape[0]
    off = np.abs(J - np.diag(np.diag(J)))
    adj = np.maximum(off, off.T)
    strong = adj > threshold

    visited = np.zeros(n, dtype=bool)
    blocks = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        block = []
        while stack:
            i = stack.pop()
            block.append(i)
            for j in np.flatnonzero(strong[i]):
                if not visited[j]:
                    visited[j] = True
                    stack.append(j)
        blocks.append(np.array(sorted(block), dtype=int))
    return blocks


def prepare_block_intermediate_constants(omega_s0, omega_s1, J, K, blocks):
    block_constants = []
    for idx in blocks:
        idx = np.asarray(idx, dtype=int)
        omega_s0_b = omega_s0[idx]
        omega_s1_b = omega_s1[idx]
        K_b = K[idx]
        J_b = J[np.ix_(idx, idx)]
        JT_omega_J_b = J_b.T * omega_s0_b @ J_b
        A_plus = JT_omega_J_b + np.diag(omega_s1_b)
        A_minus = JT_omega_J_b - np.diag(omega_s1_b)
        block_constants.append(
            {
                "idx": idx,
                "block_ix": np.ix_(idx, idx),
                "omega_s0": omega_s0_b,
                "omega_s1": omega_s1_b,
                "K": K_b,
                "J": J_b,
                "JT_omega_J": JT_omega_J_b,
                "A_plus": A_plus,
                "A_minus": A_minus,
                "W": np.linalg.solve(A_plus, A_minus),
                "real_constant": _real_prefactor_constant(
                    omega_s0_b, omega_s1_b, A_plus
                ),
                "omega_s1_half_sum": np.sum(omega_s1_b) / 2.0,
                "v": J_b.T * omega_s0_b @ K_b,
                "K_omega_K": K_b.T * omega_s0_b @ K_b,
                "a_s0_diag": 2.0 * omega_s0_b,
            }
        )
    return {"n_vib": len(omega_s0), "blocks": block_constants}


def get_block_intermediates(
    omega_s0,
    omega_s1,
    energy_diff,
    gamma,
    J,
    K,
    time,
    phase,
    blocks,
    constants=None,
    *,
    include_coordinate_jacobian=True,
):
    if constants is None:
        constants = prepare_block_intermediate_constants(
            omega_s0, omega_s1, J, K, blocks
        )

    n_vib = constants["n_vib"]
    total_eta = np.zeros(n_vib, dtype=np.complex128)
    total_D_inv = np.zeros((n_vib, n_vib), dtype=np.complex128)
    total_C_inv = np.zeros((n_vib, n_vib), dtype=np.complex128)
    total_rc_pf = 1.0 + 0.0j
    new_phases = []
    total_chi_arg = 0.0 + 0.0j
    total_stable_root = 1.0 + 0.0j

    for block in constants["blocks"]:
        idx = block["idx"]
        omega_s0_b = block["omega_s0"]
        omega_s1_b = block["omega_s1"]
        J_b = block["J"]
        coordinate_jacobian = (
            abs(np.linalg.det(J_b)) if include_coordinate_jacobian else 1.0
        )

        a_s1_diag, c_s1_diag, d_s1_diag = _compute_omega_arrays(omega_s1_b, time)

        JT_omega_J_b = block["JT_omega_J"]
        C_b = np.diag(c_s1_diag) + JT_omega_J_b
        D_b = np.diag(d_s1_diag) + JT_omega_J_b

        D_inv_b = np.linalg.inv(D_b)
        C_inv_b = np.linalg.inv(C_b)

        v_b = block["v"]
        eta_b = 2.0 * D_inv_b @ v_b

        if USE_ANALYTIC_PREFACTOR:
            phase_factor = np.exp(-1j * block["omega_s1_half_sum"] * time)

            exp_omega_t = np.exp(-1j * omega_s1_b * time)
            WU = block["W"] * exp_omega_t
            eigenvalues = np.linalg.eigvals(WU)
            factors = 1.0 - eigenvalues * eigenvalues
            total_stable_root *= np.prod(1.0 / np.sqrt(factors))

            total_rc_pf *= (
                coordinate_jacobian
                * block["real_constant"]
                * phase_factor
            )
            new_phases.append(np.angle(block["real_constant"] * phase_factor))
        else:
            a_s1 = np.diag(a_s1_diag)
            a_s0 = np.diag(block["a_s0_diag"])
            prefactor_b = a_s0 @ a_s1 @ C_inv_b @ D_inv_b
            total_stable_root *= (
                coordinate_jacobian * np.sqrt(np.linalg.det(prefactor_b))
            )
            new_phases.append(0.0)

        chi_arg_b = -block["K_omega_K"] + v_b.T @ D_inv_b @ v_b
        total_chi_arg += chi_arg_b

        eta_b = J_b @ eta_b
        total_eta[idx] = eta_b

        D_inv_b = J_b @ D_inv_b @ J_b.T
        C_inv_b = J_b @ C_inv_b @ J_b.T
        total_D_inv[block["block_ix"]] = D_inv_b
        total_C_inv[block["block_ix"]] = C_inv_b

    total_prefactor = (
        1j
        * total_rc_pf
        * total_stable_root
        * np.exp(-1j * energy_diff * time)
        * np.exp(total_chi_arg)
    )

    return total_prefactor, total_eta, total_D_inv, total_C_inv, new_phases
