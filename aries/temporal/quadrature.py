"""Explicit one-coordinate numerical prescriptions; no physics or INI parsing.

Domains are numerical windows, not new physical support. Existing affine causal
constraints and scalar factors remain owned by the integral and its executor.
"""
from dataclasses import replace
import numpy as np


def make_rule(bounds, specification):
    """Construct an ordinary frozen rule with measure-only weights."""
    from .model import CoordinateRule
    from .geometry import _legendre_rule
    lo, hi = bounds
    if not np.isfinite((lo, hi)).all() or lo >= hi:
        raise ValueError('explicit quadrature requires a finite increasing domain')
    method = specification['type']
    if method not in {'explicit','gauss_legendre','segmented_gauss_legendre','trapezoidal'}:
        raise ValueError('unsupported fixed quadrature method: '+method)
    if method == 'explicit':
        x = np.asarray(specification['nodes'], float)
        w = np.asarray(specification['weights'], float)
        if (x.ndim != 1 or w.shape != x.shape or len(x) < 2 or
                not np.isfinite(x).all() or not np.isfinite(w).all() or
                np.any(np.diff(x) <= 0) or x[0] < lo or x[-1] > hi):
            raise ValueError('explicit nodes/weights must be finite equal-length vectors with ordered nodes inside the domain')
        panels = orders = ()
    else:
        edges = (lo, *specification.get('breakpoints', ()), hi)
        if any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError('breakpoints must be ordered strictly inside the domain')
        counts = specification.get('n_nodes_per_panel', ())
        if counts:
            orders = counts * (len(edges)-1) if len(counts) == 1 else counts
            if len(orders) != len(edges)-1:
                raise ValueError('one node count is required per panel')
        else:
            orders = (specification['n_nodes'],)
        if any(not np.isfinite(n) or int(n)!=n or n<2 for n in orders):
            raise ValueError('node counts must be integers >= 2')
        orders=tuple(map(int,orders))
        panels = tuple(zip(edges[:-1], edges[1:]))
        xs, ws = [], []
        for (a, b), n in zip(panels, orders, strict=True):
            if method == 'trapezoidal':
                x = np.linspace(a, b, n)
                w = np.full(n, (b-a)/(n-1));w[[0, -1]] *= .5
            else:
                x, w = _legendre_rule(n)
                x = (a+b)/2+(b-a)*x/2;w = (b-a)*w/2
            xs.extend(x);ws.extend(w)
        x, w = np.asarray(xs), np.asarray(ws)
    return CoordinateRule(len(x), nodes=tuple(x), weights=tuple(w), method=method,
        selection='explicit', reason='declared coordinate quadrature; no tolerance-based order selection',
        segment_bounds=panels if len(panels)>1 else (),
        segment_orders=tuple(orders) if len(panels)>1 else (),
        segment_methods=('gauss_legendre',)*len(panels) if len(panels)>1 else (),
        error_scope='explicit numerical window and rule; convergence and omitted tails unverified')


def apply_domains(integral, requests):
    """Apply declared windows without touching factors or affine maps."""
    from .model import TemporalPreparationStep
    coordinates = list(integral.problem.coordinates)
    for j, spec in requests.items():
        c = coordinates[j]
        if c.role not in {'integrated', 'transformed'}:
            raise ValueError(f'quadrature cannot sample retained, pinned or origin coordinate {c.label}')
        if 'domain' in spec:
            lo, hi = spec['domain']
            # An infinite physical interval can have a finite causal endpoint.
            # Never admit points beyond that endpoint by declaring a window.
            a, b = c.bounds
            if (np.isfinite(a) and lo < a or np.isfinite(b) and hi > b):
                raise ValueError(f'numerical domain for {c.label} crosses its physical endpoint')
            coordinates[j] = replace(c, bounds=(lo, hi))
    before = integral.problem;after = replace(before, coordinates=tuple(coordinates))
    if before == after:return integral
    step = TemporalPreparationStep('declared_numerical_domains', before, after, exact=False,
        details=(('scope', 'user finite windows; omitted tails unassessed'),))
    return replace(integral, problem=after, preparation_history=integral.preparation_history+(step,))


def resolve_requests(problem, requests, *, strict=False):
    """Resolve requests already bound to current numerical coordinates."""
    rules, preferences = {}, {}
    for j, c in enumerate(problem.coordinates):
        if c.role not in {'integrated', 'transformed'}:continue
        spec = requests.get(j, {})
        if strict and (not spec or spec.get('type', 'auto') == 'auto' or
                       not np.isfinite(c.bounds).all()):
            raise ValueError(f'explicit integration requires a finite domain and fixed rule for {c.label}')
        method = spec.get('type', 'auto')
        if method == 'auto':continue
        if method == 'gauss_legendre' and 'n_nodes' not in spec:
            if strict:raise ValueError(f'explicit integration requires n_nodes for {c.label}')
            preferences[j] = method
        else:
            rules[j] = make_rule(c.bounds, spec)
    return rules, preferences
