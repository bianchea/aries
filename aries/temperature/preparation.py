"""Prepare harmonic models for independent-mode temperature methods."""

import warnings

import numpy as np

from ..intermediates import get_block_intermediates, get_intermediates


def effective_independent_mode_input_data(rr, input_data, warning_threshold):
    """Project a coupled target Hessian onto independent mode curvatures."""

    omega_target = np.asarray(input_data["omega_target"], dtype=float)
    J = np.asarray(input_data["J"], dtype=float)
    K = np.asarray(input_data["K"], dtype=float)
    left_curvature = np.linalg.solve(J.T, np.diag(omega_target**2))
    projected_hessian = np.linalg.solve(J.T, left_curvature.T).T
    projected_hessian = 0.5 * (projected_hessian + projected_hessian.T)
    diagonal_curvature = np.diag(projected_hessian)
    if np.any(diagonal_curvature <= 0.0):
        raise ValueError(
            "effective independent-mode frequencies require positive projected diagonal curvatures"
        )

    scale = np.sqrt(np.outer(diagonal_curvature, diagonal_curvature))
    coupling = np.zeros_like(projected_hessian)
    np.divide(projected_hessian, scale, out=coupling, where=scale > 0.0)
    offdiagonal_coupling = coupling.copy()
    np.fill_diagonal(offdiagonal_coupling, 0.0)
    max_coupling = float(np.max(np.abs(offdiagonal_coupling)))

    offdiagonal_hessian = projected_hessian.copy()
    np.fill_diagonal(offdiagonal_hessian, 0.0)
    hessian_norm = float(np.linalg.norm(projected_hessian))
    offdiagonal_norm_ratio = (
        float(np.linalg.norm(offdiagonal_hessian)) / hessian_norm
        if hessian_norm > 0.0
        else 0.0
    )
    if max_coupling > float(warning_threshold):
        rr.add_warning(
            "effective_independent_mode_coupling",
            "Effective independent-mode approximation",
            "The effective independent-mode approximation discards projected "
            "Hessian off-diagonal couplings: "
            f"max |F_ij|/sqrt(F_ii F_jj) = {max_coupling:.4e}, "
            f"off-diagonal Frobenius ratio = {offdiagonal_norm_ratio:.4e}. "
            "Consider checking against the full-dimensional dense backend.",
        )

    effective_data = dict(input_data)
    effective_data["omega_target"] = np.sqrt(diagonal_curvature)
    effective_data["J"] = np.eye(J.shape[0], dtype=J.dtype)
    effective_data["K"] = projected_hessian @ K / diagonal_curvature
    effective_data["j_blocks"] = None
    effective_data["effective_projected_hessian"] = projected_hessian
    effective_data["effective_offdiagonal_coupling_max"] = max_coupling
    effective_data["effective_offdiagonal_norm_ratio"] = offdiagonal_norm_ratio
    return effective_data


def prepare_temperature_trace_data(
    rr,
    input_data,
    *,
    use_effective_independent_mode_frequencies=False,
    allow_independent_mode_approximation=False,
    offdiagonal_coupling_warning_threshold=0.1,
    store_dense=False,
    time_grid=None,
):
    """Prepare one shared independent-mode trace for Cauchy and Fourier."""

    if rr.temperature is None:
        raise ValueError("diagonal traced temperature requires --temperature")
    if rr.HT and "ddip" not in input_data:
        raise ValueError("diagonal traced temperature requires dipole derivative data")

    if use_effective_independent_mode_frequencies:
        input_data = effective_independent_mode_input_data(
            rr, input_data, offdiagonal_coupling_warning_threshold
        )
    elif not np.allclose(
        input_data["J"], np.diag(np.diag(input_data["J"])),
        rtol=1e-10, atol=1e-12,
    ):
        if not allow_independent_mode_approximation:
            raise ValueError(
                "coupled J requires the dense Fourier backend; an independent-mode "
                "approximation requires an explicit approximation option"
            )
        message = (
            "Independent-mode approximation for coupled J discards off-diagonal "
            "Gaussian correlations."
        )
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        rr.add_warning(
            "independent_mode_coupling",
            "Independent-mode approximation",
            message,
        )

    times, weights = (
        rr.electronic_time_grid(input_data, rr._make_integrator())
        if time_grid is None else time_grid
    )
    n_time = len(times)
    rr._resolved_integration_points = max(
        rr._resolved_integration_points, n_time
    )
    n_modes = input_data["omega_initial"].shape[0]
    phase = 0.0
    prefactor = np.empty(n_time, dtype=np.complex128)
    eta = np.empty((n_modes, n_time), dtype=np.complex128)
    exp_omega = np.empty((n_modes, n_time), dtype=np.complex128)
    d_inv_diag = np.empty((n_modes, n_time), dtype=np.complex128)
    c_inv_diag = np.empty((n_modes, n_time), dtype=np.complex128)
    d_inv_dense = (
        np.empty((n_modes, n_modes, n_time), dtype=np.complex128)
        if store_dense else None
    )
    c_inv_dense = (
        np.empty((n_modes, n_modes, n_time), dtype=np.complex128)
        if store_dense else None
    )
    blocks, intermediate_constants = rr._prepare_intermediate_constants(input_data)

    for index, (time, weight) in enumerate(zip(times, weights)):
        if blocks is not None:
            step_prefactor, step_eta, d_inv, c_inv, phase = get_block_intermediates(
                input_data["omega_initial"],
                input_data["omega_target"],
                input_data["energy_diff"],
                input_data["gamma"],
                input_data["J"],
                input_data["K"],
                time,
                phase,
                blocks,
                intermediate_constants,
            )
        else:
            step_prefactor, step_eta, d_inv, c_inv, phase = get_intermediates(
                input_data["omega_initial"],
                input_data["omega_target"],
                input_data["energy_diff"],
                input_data["gamma"],
                input_data["J"],
                input_data["K"],
                time,
                phase,
                intermediate_constants,
            )
        prefactor[index] = weight * step_prefactor
        eta[:, index] = step_eta
        exp_omega[:, index] = np.exp(1j * input_data["omega_initial"] * time)
        d_inv_diag[:, index] = np.diag(d_inv)
        c_inv_diag[:, index] = np.diag(c_inv)
        if store_dense:
            d_inv_dense[:, :, index] = d_inv
            c_inv_dense[:, :, index] = c_inv

    if rr.HT:
        ddip = input_data["ddip"]
    else:
        ddip = np.zeros((input_data["dip"].shape[0], n_modes), dtype=complex)
    traced_data = {
        "times": times,
        "omega_initial": input_data["omega_initial"],
        "prefactor": prefactor,
        "eta": eta,
        "D_inv_diag": d_inv_diag,
        "C_inv_diag": c_inv_diag,
        "K": input_data["K"],
        "identity": np.ones_like(input_data["K"]),
        "sqrt_omega_s0": input_data["sqrt_omega_s0"],
        "exp_omega": exp_omega,
        "dip": input_data["dip"],
        "ddip": ddip,
        "boltzmann_weights": input_data["boltzmann_weights"],
    }
    if rr.do_optical_rotation:
        required = ["mdip", "quad"]
        if rr.HT:
            required.extend(("dmdip", "dquad"))
        for key in required:
            if key not in input_data:
                raise ValueError(f"diagonal traced optical activity requires {key} data")
            traced_data[key] = input_data[key]
    if store_dense:
        traced_data["D_inv"] = d_inv_dense
        traced_data["C_inv"] = c_inv_dense
    return traced_data


__all__ = ["effective_independent_mode_input_data", "prepare_temperature_trace_data"]
