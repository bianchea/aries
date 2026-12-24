"""Coherent summation and per-history reuse during temporal refinement."""
from ..temporal import convergence


def assess_histories(plans, evaluate_history, *, reuse, **assessment):
    """Assess the complex sum on compatible axes before nonlinear detection.

    The caller binds the optical phase and tensor order for each history.
    Keep the most recent result for each history across refinements.
    """
    plans = tuple(plans)
    if not plans:
        raise ValueError("a coherent sum needs at least one history")
    saved = [{} for _ in plans]

    def evaluate(sources):
        value = None
        work = dict(source_rows=0, evaluated_rows=0, cached_rows=0,
                    molecular_seconds=0., fourier_seconds=0., tensor_seconds=0.,
                    orientation_seconds=0., reused_history_integrals=0)
        backends = set()
        for index, (source, cache) in enumerate(zip(sources, saved, strict=True)):
            key = source.identity
            if key in cache:
                part = cache[key]
                work["reused_history_integrals"] += 1
            else:
                part, stats = evaluate_history(index, source)
                for name in work:
                    work[name] += stats.get(name, 0)
                backends.update(stats.get("worker_backends", ()))
                if reuse:
                    cache.clear()
                    cache[key] = part
            if value is None:
                value = part.copy()
            else:
                if value.shape != part.shape:
                    raise ValueError("coherent histories require matching tensor shapes")
                value += part
        work["worker_backends"] = backends
        return value, work

    def estimate_work(sources):
        return dict(source_rows=sum(
            convergence.resource_estimate(source)["source_rows"]
            for source, cache in zip(sources, saved, strict=True)
            if source.identity not in cache))

    if reuse:
        evaluate.estimate_work = estimate_work
    return convergence.assess(plans, evaluate, **assessment)
