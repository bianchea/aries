"""Bind cheap FC/optical scalar models to a general per-coordinate estimator."""
from dataclasses import replace
import numpy as np
from scipy.stats import qmc
from ..temporal.weighted_estimator import estimate_order, EstimationLimit
from .._semantic_identity import semantic_digest
from ..temporal.convergence import preparation_phase, optional_estimate, OptionalEstimateLimit


def _weighted_fc(model, rows, rates, weight):
    """Screen optically negligible samples of a normalized vacuum overlap."""
    optical = weight * np.exp(-rows @ rates)[:, None]
    # The FC modulus is at most one. Bound discarded contributions by
    # roundoff relative to an actual computed sample, even for weak signals.
    bound = np.max(np.abs(optical), axis=1)
    if not np.isfinite(bound).all():
        raise EstimationLimit("nonfinite damped optical weight")
    active = bound > np.finfo(float).eps * bound.max()
    if active.all():
        return optical * model(rows)[:, None]
    result = np.zeros_like(optical, dtype=complex)
    if active.any():
        result[active] = optical[active] * model(rows[active])[:, None]
        cutoff = np.finfo(float).eps * np.max(np.abs(result))
        remaining = ~active & (bound > cutoff)
        if remaining.any():
            result[remaining] = optical[remaining] * model(rows[remaining])[:, None]
    return result


def _damped_gaussian_domain(problem, optical, rates, tolerance):
    """Limit causal durations by the damped Gaussian envelope at pulse overlap.

    At zero durations the product integrated over the common origin loses
    exp(-loss) relative to perfectly coincident pulses. At any durations the
    undamped overlap cannot exceed that ideal peak. Each pair straddling a
    duration also bounds the overlap by its own Gaussian mismatch.
    """
    from ..temporal.optical import AffineGaussianOpticalContraction
    if (not isinstance(optical, AffineGaussianOpticalContraction) or optical.domains
            or any(w is None for w in optical.widths)
            or any(c.role != 'integrated' or c.bounds[0] != 0 for c in problem.coordinates[:len(rates)])
            or np.any(rates < 0)):
        return problem
    centers = np.asarray(optical.centers.offsets)
    variance = np.square(optical.widths)
    events = optical.occurrence_intervals or tuple(range(len(centers)))
    center = np.average(centers, weights=1 / variance)
    loss = .5 * np.sum((centers - center)**2 / variance)
    # Use a smaller tail allowance than the scalar quadrature target.
    limit = loss + np.log(len(rates) / tolerance**2)
    coordinates = list(problem.coordinates)
    for j, rate in enumerate(rates):
        upper = coordinates[j].bounds[1]
        if rate > 0:
            upper = min(upper, limit / rate)
        for a, first in enumerate(events):
            for b, last in enumerate(events):
                if first <= j < last:
                    lag = centers[b] - centers[a]
                    upper = min(upper, lag + np.sqrt(2 * limit * (variance[a] + variance[b])))
        if 0 < upper < coordinates[j].bounds[1]:
            coordinates[j] = replace(coordinates[j], bounds=(0., float(upper)))
    return replace(problem, coordinates=tuple(coordinates))


@preparation_phase('weighted_apriori_estimator')
def estimate_rectangular_plan(problem, optical, paths, *, tolerance, localize=True, exponentials=()):
    """Return approximate initial rules, or None for unsupported geometries.

    Chronological durations may have a trailing common time origin.
    Actual Gaussian kernels, polynomial operators and physical domains are
    untouched. Calibrated approximate plans are labelled ``estimated`` and run
    once; explicit verification can still assess the full molecular response.
    """
    from ..gaussian.resolution_surrogate import IndependentFCHistory, SurrogateUnavailable
    from ..temporal.optical import AffineGaussianOpticalContraction
    from ..temporal.phase import GaussianFieldFourierContraction, AffineImpulseContraction
    from ..temporal.model import CoordinateRule
    from ..temporal.resolution import resolve_temporal_plan
    from .temporal_binding import bind_bandwidth_inputs
    from .. import setting
    n = len(problem.event_map.offsets) - 1
    slopes = problem.event_map.duration_slopes
    origin = len(problem.coordinates) == n + 1 and problem.coordinates[-1].role == 'global_origin'
    if (n < 1 or (not origin and len(problem.coordinates) != n)
            or any(problem.dependencies) or problem.ordered_event_coordinates
            or not np.array_equal(slopes[:, :n], np.eye(n))
            or np.any(slopes[:, n:]) or np.any(np.diff(problem.event_map.offsets))):
        return None
    if any(c.role not in {'integrated', 'transformed', 'fixed', 'global_origin'} for c in problem.coordinates):
        return None
    if optical is not None and not isinstance(optical, (AffineGaussianOpticalContraction, GaussianFieldFourierContraction, AffineImpulseContraction)):
        return None
    models = []
    try:
        for path in paths:
            model = IndependentFCHistory(bind_bandwidth_inputs(path))
            if len(model.ket) != n:
                return None
            models.append((model, np.asarray(path.experiment.interval_dephasing, float)))
    except SurrogateUnavailable as exc:
        setting.inspect_print('Weighted temporal estimate unavailable: ' + str(exc))
        return None
    # Constant phase and normalization do not affect relative calibration.
    # Include the signed CW carrier and real observation window exactly once.
    linear = np.zeros(n, complex)
    for factor in exponentials:
        linear += factor.rate * np.asarray(factor.argument.slopes[0])
    if exponentials:
        models = [(model, rates + linear.real) for model, rates in models]
    axes = (optical.output_axes if getattr(optical, "output_axes", ()) else
            tuple((c.label, c.frequency_range) for c in problem.coordinates if c.role == 'transformed'))
    # Cover endpoints, interior and corners; output-bin density is irrelevant.
    dimensions = len(axes)
    fractions = qmc.Sobol(dimensions, scramble=False).random_base2(3) if dimensions else np.empty((1, 0))
    if dimensions:
        from itertools import product
        # Exhaust the corners only in low dimension. Probe opposite axis
        # extremes in larger spaces without allocating 2**dimensions rows.
        corners = (list(product((0., 1.), repeat=dimensions)) if dimensions <= 3
                   else np.vstack((np.eye(dimensions), 1. - np.eye(dimensions), np.ones(dimensions))))
        fractions = np.unique(np.vstack((fractions, corners, [.5] * dimensions)), axis=0)
    frequencies = tuple(min(values) + fractions[:, j] * (max(values) - min(values)) for j, (_, values) in enumerate(axes))
    if models and localize:
        rates = np.min([rates for _, rates in models], axis=0)
        problem = _damped_gaussian_domain(problem, optical, rates, tolerance)
    bounds = np.array([c.bounds if c.bounds else (c.values[0], c.values[0]) if c.values else (0., 0.)
                       for c in problem.coordinates[:n]])
    if not np.isfinite(bounds).all():
        return None
    extent = bounds[:, 1] - bounds[:, 0]
    precision = np.asarray(optical.localization_precision) if optical is not None and hasattr(optical, 'localization_precision') else np.zeros((n, n))
    if precision.shape != (n, n):
        return None
    if not models:
        return None
    gamma = np.min([rates for _, rates in models], axis=0)
    for j in range(n):
        if precision[j, j] > 0:
            extent[j] = min(extent[j], 4 / np.sqrt(precision[j, j]))
        if gamma[j] > 0:
            extent[j] = min(extent[j], 4 / gamma[j])
    fractions = qmc.Sobol(n, scramble=False).random_base2(3)
    contexts = bounds[:, 0] + np.vstack((fractions, np.zeros(n), np.ones(n) * .5)) * extent
    contexts = np.unique(contexts, axis=0)
    dimensions_to_integrate = sum(c.role in {'integrated', 'transformed'} for c in problem.coordinates[:n])
    rules = {}; diagnostics = []
    for j, coordinate in enumerate(problem.coordinates[:n]):
        if coordinate.role not in {'integrated', 'transformed'}:
            continue
        local_contexts = contexts.copy()
        local_contexts[:, j] = bounds[j, 0]
        local_contexts = np.unique(local_contexts, axis=0)
        def evaluate(rows):
            columns = len(frequencies[0]) if dimensions else 1
            modes = sum(len(model.omega) for model, _ in models)
            # Count chronological scalar rows once; vector output-phase work
            # and independent-mode propagation are charged as work terms.
            terms = max(1, sum(max(1, len(model.terms)) for model, _ in models) + columns * len(models))
            workspace = 128 * max(1, modes) * 16 * 16 + len(rows) * columns * len(models) * 64
            with optional_estimate('weighted_fc_optical', probes=len(rows), terms=terms, workspace=workspace):
                if optical is not None:
                    weight = np.asarray(optical.weights(rows, *frequencies)).T
                else:
                    q = np.column_stack((rows, np.zeros(len(rows)))) if origin else rows
                    phase = np.zeros((len(rows), columns))
                    for values, c, direction in zip(frequencies,
                            (c for c in problem.coordinates if c.role == 'transformed'), problem.transform_slopes):
                        phase += (q @ direction)[:, None] * (c.transform_sign * values)[None, :]
                    if exponentials:
                        phase -= (rows @ linear.imag)[:, None]
                    weight = np.exp(1j * phase)
                return np.column_stack([_weighted_fc(model, rows, rates, weight)
                                        for model, rates in models])
        try:
            estimate = estimate_order(coordinate.bounds, local_contexts, j, evaluate, tolerance / dimensions_to_integrate)
        except (EstimationLimit, OptionalEstimateLimit) as exc:
            raise EstimationLimit(
                f'Automatic quadrature failed for {coordinate.label}: {exc}. '
                'Check the estimator budget or specify an explicit quadrature.') from exc
        rules[j] = CoordinateRule(estimate.order, method='gauss_legendre', selection='automatic',
            reason='weighted independent-mode FC/optical surrogate calibration with safety margin',
            estimator_status='estimated', estimator_note=IndependentFCHistory.assumptions,
            amplitude_representation='weighted FC/optical scalar surrogate',
            defects=((estimate.calibrated_order, estimate.defect), (estimate.reference_order, estimate.reference_defect)),
            conditional_context_count=len(local_contexts),
            error_scope='approximate scalar-model initialization; not a full molecular error certificate')
        diagnostics.append(dict(coordinate=j, **vars(estimate)))
    resolved = resolve_temporal_plan(problem, tolerance=tolerance, fixed_rules=rules, materialize=False)
    identity = semantic_digest(dict(policy='weighted_fc_optical_v3', models=[m.identity for m, _ in models],
                                    decay=[tuple(rates) for _, rates in models], scalar_phase=tuple(linear.imag), tolerance=tolerance))
    resolved = replace(resolved, policy_identity=identity)
    return resolved, dict(method='weighted_fc_optical', selected_orders=[r.order for r in resolved.rules],
                          coordinates=diagnostics, assumptions=IndependentFCHistory.assumptions)


def estimate_fixed_impulse_plan(optical, paths, *, tolerance):
    """Use the same model when delta elimination leaves only detection free.

    A general affine/simplex source keeps its existing planner. With no free
    source delays the earlier chronological durations are exactly pinned, so
    the single detection rule can be calibrated in physical durations and
    transferred without changing any source geometry or contact coefficient.
    """
    if optical.source_signs:
        return None
    from ..temporal.model import Coordinate, TemporalProblem
    from ..temporal.inference import chronological_event_map
    from ..temporal.affine import prepare_affine_rule
    n = len(optical.molecular_bounds)
    prefix = np.diff(optical.centers.offsets)
    if n < 1 or len(prefix) != n - 1 or np.any(prefix < 0):
        return None
    coordinates = tuple(Coordinate(f'interval_{j}', 'fixed', values=(value,))
                        for j, value in enumerate(prefix))
    coordinates += (Coordinate(f'interval_{n-1}', 'integrated', bounds=optical.molecular_bounds[-1]),
                    Coordinate('origin', 'global_origin'))
    problem = TemporalProblem(coordinates, chronological_event_map(n))
    result = estimate_rectangular_plan(problem, optical, paths, tolerance=tolerance)
    if result is None:
        return None
    weighted, diagnostic = result
    template = prepare_affine_rule(optical, (), (), tolerance=tolerance, materialize=False, fixed_order=8)
    resolved = replace(template, rules=(weighted.rules[n-1],),
        policy_identity=semantic_digest(dict(geometry=optical.as_dict(), estimate=weighted.policy_identity)))
    return resolved, dict(diagnostic, strategy='weighted_fixed_impulse',
                          rules=(resolved.rules[0].order,), rows=resolved.rules[0].order)
