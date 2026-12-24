"""Select a harmonic chart by analytic metric-loss gradients in its null gauge."""

import numpy as np


def _metric_whitener(reference_metric):
    values, vectors = np.linalg.eigh(reference_metric)
    if values[0] <= 0:
        raise ValueError("reference metric must be positive definite")
    return (vectors / np.sqrt(values)) @ vectors.T


def normalized_metric_eigenvalues(C, primitive_metrics, reference_metric):
    """Chart diagnostics without clipping a negative or vanishing eigenvalue."""
    W = _metric_whitener(reference_metric)
    return np.array(
        [np.linalg.eigvalsh(W @ C.T @ H @ C @ W) for H in primitive_metrics]
    )


def harmonic_momentum_covariance(frequencies, *, beta=float("inf")):
    """Canonical harmonic momentum covariance for a stable reference model."""
    frequencies = np.asarray(frequencies, float)
    if np.any(frequencies <= 0) or not np.all(np.isfinite(frequencies)):
        raise ValueError("harmonic momentum covariance requires positive frequencies")
    if beta <= 0 or np.isnan(beta):
        raise ValueError("beta must be positive")
    variance = frequencies / 2
    if np.isfinite(beta):
        variance = variance / np.tanh(beta * frequencies / 2)
    return np.diag(variance)


def metric_loss_gradient(
    C, primitive_metrics, reference_metric, *, momentum_covariance=None
):
    """Mean normalized metric loss and dL/dC; reference metric is fixed."""
    W = _metric_whitener(reference_metric)
    S, kinetic_mean = _momentum_inputs(reference_metric, momentum_covariance)
    identity = np.eye(reference_metric.shape[0])
    gradient = np.zeros_like(C)
    loss = 0.0
    for H in primitive_metrics:
        value, D = _metric_loss_from_metric(
            C.T @ H @ C, reference_metric, W, S, kinetic_mean, identity
        )
        loss += value
        gradient += 2 * H @ C @ D
    return float(loss / len(primitive_metrics)), gradient / len(primitive_metrics)


def _momentum_inputs(reference_metric, covariance):
    S, kinetic_mean = None, None
    if covariance is not None:
        S = np.asarray(covariance, float)
        if (
            S.shape != reference_metric.shape
            or not np.all(np.isfinite(S))
            or not np.allclose(S, S.T)
        ):
            raise ValueError(
                "momentum covariance must be a finite symmetric reference-mode matrix"
            )
        np.linalg.cholesky(S)
        kinetic_mean = 0.5 * np.trace(reference_metric @ S)
        if kinetic_mean <= 0:
            raise ValueError("momentum covariance must give positive mean kinetic energy")
    return S, kinetic_mean


def chart_constraints(
    C, primitive_metrics, reference_metric, lower, upper=None, *, with_gradients=True
):
    """Metric margins, optionally with analytic Cartesian-basis gradients.

    Production validation needs only margins; the full gradient array is kept
    for independent derivative tests and must not be allocated for large charts.
    """
    if not 0 < lower < 1 or (
        upper is not None and (not np.isfinite(upper) or upper <= 1)
    ):
        raise ValueError("chart bounds must bracket the reference eigenvalue one")
    W = _metric_whitener(reference_metric)
    margins, gradients = [], []
    for H in primitive_metrics:
        M = W @ C.T @ H @ C @ W
        if with_gradients:
            values, V = np.linalg.eigh(0.5 * (M + M.T))
        else:
            values = np.linalg.eigvalsh(0.5 * (M + M.T))
        for index, value in enumerate(values):
            margins.append(value - lower)
            if with_gradients:
                vector = W @ V[:, index]
                gradient = 2 * H @ C @ np.outer(vector, vector)
                gradients.append(gradient)
            if upper is not None:
                margins.append(upper - value)
                if with_gradients:
                    gradients.append(-gradient)
    return np.asarray(margins), np.asarray(gradients) if with_gradients else None


def _prepare_reduced_metrics(CA, N, primitive_metrics):
    """Exact metric coefficients for C=CA+N X V.T, without truncating N."""
    reduced = []
    for H in primitive_metrics:
        HC, HN = H @ CA, H @ N
        A, P, Q = CA.T @ HC, N.T @ HC, N.T @ HN
        reduced.append((0.5 * (A + A.T), P, 0.5 * (Q + Q.T)))
    return reduced


def _reduced_metric(Y, coefficients):
    A, P, Q = coefficients
    QY = Q @ Y
    cross = P.T @ Y
    G = A + cross + cross.T + Y.T @ QY
    return 0.5 * (G + G.T), P + QY


def _metric_loss_from_metric(G, reference_metric, whitener, S, kinetic_mean, identity):
    """The physical metric loss and its symmetric derivative dL/dG."""
    if S is None:
        error = whitener @ G @ whitener - identity
        return np.sum(error * error), 2 * whitener @ error @ whitener
    A = G - reference_metric
    trace = np.trace(A @ S)
    loss = (0.5 * np.trace(A @ S @ A @ S) + 0.25 * trace**2) / kinetic_mean**2
    return loss, (S @ A @ S + 0.5 * trace * S) / kinetic_mean**2


def _barrier_loss_and_derivative(G, whitener, identity, lower, upper, strength):
    """Log-det chart barrier; failed Cholesky means an infeasible trial."""
    from scipy.linalg import cho_factor, cho_solve

    M = whitener @ G @ whitener
    M = 0.5 * (M + M.T)
    loss, derivative = 0.0, np.zeros_like(G)
    bounds = [(M - lower * identity, -1)]
    if upper is not None:
        bounds.append((upper * identity - M, 1))
    for matrix, sign in bounds:
        factor = cho_factor(matrix, lower=True, check_finite=False)
        loss -= strength * 2 * np.log(np.diag(factor[0])).sum()
        derivative += sign * strength * (
            whitener @ cho_solve(factor, whitener, check_finite=False)
        )
    return loss, derivative


def _phase_one_loss_and_derivative(G, whitener, lower, upper, interior):
    M = whitener @ G @ whitener
    values, vectors = np.linalg.eigh(0.5 * (M + M.T))
    low = np.maximum(0.0, lower + interior - values)
    high = np.zeros_like(low) if upper is None else np.maximum(
        0.0, values - upper + interior
    )
    derivative = (vectors * (high - low)) @ vectors.T
    return 0.5 * (low @ low + high @ high), whitener @ derivative @ whitener


def _barrier_lbfgs(objective, start, max_iterations):
    """Ten-pair L-BFGS with Armijo backtracking inside the Cholesky domain.

    SciPy's line search can report convergence at the starting point after an
    infinite barrier trial. Explicit backtracking must find a feasible decrease.
    Only curvature pairs of variable-sized vectors are stored, never a Hessian.
    """
    x = start.copy()
    value, gradient = objective(x)
    history = []
    for iteration in range(max_iterations):
        if np.max(np.abs(gradient)) <= 1e-9:
            return x, iteration
        q, alphas = gradient.copy(), []
        for s, y, rho in reversed(history):
            alpha = rho * np.dot(s, q)
            alphas.append(alpha)
            q -= alpha * y
        scale = 1.0
        if history:
            s, y, _ = history[-1]
            scale = np.dot(s, y) / np.dot(y, y)
        direction = scale * q
        for (s, y, rho), alpha in zip(history, reversed(alphas)):
            direction += s * (alpha - rho * np.dot(y, direction))
        direction = -direction
        slope = np.dot(gradient, direction)
        if not np.isfinite(slope) or slope >= 0:
            history.clear()
            direction, slope = -gradient, -np.dot(gradient, gradient)
        step = 1.0
        for _ in range(60):
            trial = x + step * direction
            trial_value, trial_gradient = objective(trial)
            if np.isfinite(trial_value) and trial_value <= value + 1e-4 * step * slope:
                break
            step *= 0.5
        else:
            raise ArithmeticError("harmonic chart barrier line search found no feasible decrease")
        s, y = trial - x, trial_gradient - gradient
        curvature = np.dot(s, y)
        if curvature > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
            history.append((s, y, 1.0 / curvature))
            if len(history) > 10:
                history.pop(0)
        decrease = value - trial_value
        x, value, gradient = trial, trial_value, trial_gradient
        if np.max(np.abs(gradient)) <= 1e-9 or decrease <= 1e-15 * max(1.0, abs(value)):
            return x, iteration + 1
    raise ArithmeticError(
        f"harmonic chart optimization reached its {max_iterations}-iteration budget; "
        f"gradient infinity norm {np.max(np.abs(gradient)):.6g}"
    )


def potential_loss_gradient(C, force, samples, masses):
    """Fit supplied Cartesian gradients, including both occurrences of C.

    samples contains (B, periodic primitive displacement, electronic gradient).
    Normalize by the supplied mass-weighted gradient norm; no path is fabricated.
    """
    normalization = sum(np.sum(g * g / masses) for _, _, g in samples) / len(samples)
    if normalization <= 0:
        raise ValueError(
            "potential_path must contain nonzero electronic gradient information"
        )
    loss, derivative = 0.0, np.zeros_like(C)
    for B, d, g in samples:
        q = C.T @ d
        residual = B.T @ C @ force @ q - g
        v = B @ (residual / masses)
        loss += np.sum(residual * residual / masses)
        derivative += 2 * (np.outer(v, force @ q) + np.outer(d, force @ C.T @ v))
    return float(loss / len(samples) / normalization), derivative / len(
        samples
    ) / normalization


def optimize_harmonic_basis(
    CA,
    N,
    primitive_metrics,
    reference_metric,
    *,
    regularization=1e-5,
    metric_weight=1.0,
    chart_lower=0.05,
    chart_upper=None,
    momentum_covariance=None,
    potential_samples=None,
    reference_force=None,
    reference_gradient=None,
    masses=None,
    max_iterations=200,
):
    """C=CA+NZ, with analytic gradients and hard chart constraints.

    At a nonstationary reference also enforce Z g_q = 0. B is unchanged by
    any primitive null update, but the reference force matrix contains
    sum_p (C g_q)_p DB_p; this additional condition preserves that curvature.
    Parameterize Z=X V.T with orthonormal V spanning null(g_q.T). Metric
    coefficients are reduced once; L-BFGS stores ten curvature vector pairs.
    """
    if (
        not np.isfinite(regularization)
        or not np.isfinite(metric_weight)
        or regularization < 0
        or metric_weight < 0
        or max_iterations < 1
    ):
        raise ValueError(
            "optimization weights must be nonnegative and iterations positive"
        )
    CA, N = np.asarray(CA, dtype=float), np.asarray(N, dtype=float)
    reference_metric = np.asarray(reference_metric, dtype=float)
    primitive_metrics = tuple(np.asarray(H, dtype=float) for H in primitive_metrics)
    directions = np.eye(CA.shape[1])
    if reference_gradient is not None:
        reference_gradient = np.asarray(reference_gradient, float)
        if reference_gradient.shape != (CA.shape[1],) or not np.all(
            np.isfinite(reference_gradient)
        ):
            raise ValueError(
                "reference gradient must be a finite normal-coordinate vector"
            )
        if np.any(reference_gradient != 0):
            _, _, vh = np.linalg.svd(reference_gradient[None, :], full_matrices=True)
            directions = vh[1:].T
    shape = (N.shape[1], directions.shape[1])
    if not 0 < chart_lower < 1 or (
        chart_upper is not None and (not np.isfinite(chart_upper) or chart_upper <= 1)
    ):
        raise ValueError("chart bounds must bracket the reference eigenvalue one")
    reduced = _prepare_reduced_metrics(CA, N, primitive_metrics)
    whitener = _metric_whitener(reference_metric)
    S, kinetic_mean = _momentum_inputs(reference_metric, momentum_covariance)
    identity = np.eye(CA.shape[1])
    count = len(reduced)
    evaluations = 0

    def objective(z, *, barrier=0.0, phase_penalty=0.0):
        nonlocal evaluations
        evaluations += 1
        X = z.reshape(shape)
        Y = X @ directions.T
        loss, gradient = 0.0, np.zeros_like(X)
        for coefficients in reduced:
            G, P_plus_QY = _reduced_metric(Y, coefficients)
            if phase_penalty:
                value, D = _phase_one_loss_and_derivative(
                    G, whitener, chart_lower, chart_upper, 1e-6
                )
                value, D = phase_penalty * value, phase_penalty * D
            else:
                value, D = _metric_loss_from_metric(
                    G, reference_metric, whitener, S, kinetic_mean, identity
                )
                value, D = metric_weight * value, metric_weight * D
                if barrier:
                    try:
                        extra, derivative = _barrier_loss_and_derivative(
                            G, whitener, identity, chart_lower, chart_upper, barrier
                        )
                    except np.linalg.LinAlgError:
                        return float("inf"), np.zeros_like(z)
                    value, D = value + extra, D + derivative
            loss += value / count
            gradient += 2 * P_plus_QY @ D @ directions / count
        # The optional potential fit retains its exact primitive-space algebra.
        # Only the metric/chart part needs reduced matrices for large default runs.
        if potential_samples is not None and not phase_penalty:
            C = CA + N @ Y
            extra, derivative = potential_loss_gradient(
                C, reference_force, potential_samples, masses
            )
            loss += extra
            gradient += N.T @ derivative @ directions
        weight = 1e-12 if phase_penalty else regularization
        return float(loss + weight * np.sum(X * X)), (
            gradient + 2 * weight * X
        ).reshape(-1)

    def eigenvalues(z):
        Y = z.reshape(shape) @ directions.T
        return np.array([
            np.linalg.eigvalsh(whitener @ _reduced_metric(Y, item)[0] @ whitener)
            for item in reduced
        ])

    def feasible(z, interior=0.0):
        values = eigenvalues(z)
        return values.min() > chart_lower + interior and (
            chart_upper is None or values.max() < chart_upper - interior
        )

    zero = np.zeros(shape).reshape(-1)
    initial_loss = objective(zero)[0]
    evaluations = 0
    z, phase_iterations, barrier_iterations = zero, 0, 0
    # A small fixed barrier leaves the reported physical objective unbiased to
    # the small-system optimization tolerance; its value is reported separately.
    barrier_strength = 1e-10
    if zero.size:
        if not feasible(z):
            from scipy.optimize import minimize

            for penalty in (1.0, 100.0, 10000.0):
                budget = min(max(1, max_iterations // 6), max_iterations - phase_iterations)
                if budget <= 0:
                    break

                def stop_when_feasible(candidate):
                    if feasible(candidate, interior=5e-7):
                        raise StopIteration

                result = minimize(
                    lambda x: objective(x, phase_penalty=penalty), z,
                    jac=True, method="L-BFGS-B", callback=stop_when_feasible,
                    options={"maxiter": budget, "maxls": 60, "ftol": 1e-15, "gtol": 1e-9},
                )
                z = result.x
                phase_iterations += int(result.nit)
                if feasible(z, interior=5e-7):
                    break
            if not feasible(z):
                values = eigenvalues(z)
                raise ArithmeticError(
                    "harmonic chart Phase I could not find a feasible chart: "
                    f"minimum eigenvalue {values.min():.6g}, maximum {values.max():.6g}"
                )
        budget = max_iterations - phase_iterations
        if budget <= 0:
            raise ArithmeticError("harmonic chart optimization exhausted its iteration budget in Phase I")
        z, barrier_iterations = _barrier_lbfgs(
            lambda x: objective(x, barrier=barrier_strength), z, budget
        )
    optimizer_evaluations = evaluations
    Z = z.reshape(shape) @ directions.T
    C = CA + N @ Z
    margins, _ = chart_constraints(
        C, primitive_metrics, reference_metric, chart_lower, chart_upper,
        with_gradients=False,
    )
    if np.min(margins) <= 0:
        raise ArithmeticError("optimized harmonic chart violates its metric eigenvalue bounds")
    final_loss, _ = objective(z)
    optimizer_loss, optimizer_gradient = objective(
        z, barrier=barrier_strength if zero.size else 0.0
    )
    values = eigenvalues(z)
    return C, {
        "initial_objective": float(initial_loss),
        "final_objective": float(final_loss),
        "iterations": phase_iterations + barrier_iterations,
        "Z_norm": float(np.linalg.norm(z)),
        "minimum_chart_margin": float(np.min(margins)),
        "reference_curvature_constraint_residual": float(np.linalg.norm(Z @ reference_gradient))
        if reference_gradient is not None else 0.0,
        "optimizer": "reduced_lbfgs_logdet",
        "variables": int(z.size),
        "null_dimension": shape[0],
        "direction_dimension": shape[1],
        "function_evaluations": optimizer_evaluations,
        "gradient_norm": float(np.linalg.norm(optimizer_gradient)),
        "phase1_iterations": phase_iterations,
        "barrier_iterations": barrier_iterations,
        "final_barrier_value": float(optimizer_loss - final_loss),
        "optimizer_objective": float(optimizer_loss),
        "minimum_normalized_metric_eigenvalue": float(values.min()),
        "maximum_normalized_metric_eigenvalue": float(values.max()),
    }
