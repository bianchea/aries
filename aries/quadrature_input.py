"""Strict INI quadrature requests and binding to existing coordinate labels.

This frontend never constructs a quadrature or interprets molecular dynamics.
The temporal module receives only coordinate-indexed numerical specifications.
"""
import re
import numpy as np


FIELDS = {'type', 'domain', 'n_nodes', 'breakpoints', 'n_nodes_per_panel', 'nodes', 'weights'}
METHODS = {'auto', 'gauss_legendre', 'segmented_gauss_legendre', 'trapezoidal', 'explicit'}


def uses_interval_chart(numerics):
    """Recognize prescriptions for the existing chronological-duration chart.

    Unqualified defaults alone retain the ordinary event-coordinate chart.
    A named duration selects its established scalar reduction; every other
    named selector must then refer to that same chart.
    """
    selectors = []
    for key in numerics:
        if not key.startswith('quadrature.'):continue
        selector = key[len('quadrature.'):].rpartition('.')[0]
        if selector.startswith('pathway.'):
            selector = selector.split('.', 2)[-1]
        if selector:selectors.append(selector)
    return bool(selectors) and all(re.fullmatch(r'interval_\d+', s) for s in selectors)


def parse_quadrature(source):
    groups = {}
    for key, raw in source.sections.get('numerics', {}).items():
        if not key.startswith('quadrature.'):continue
        selector, _, field = key[len('quadrature.'):].rpartition('.')
        if not field:field, selector = selector, ''
        if key[len('quadrature.'):] in FIELDS:selector, field = '', key[len('quadrature.'):]
        if field not in FIELDS:source.error('numerics', key, 'unknown quadrature field')
        if selector.startswith('pathway.') and len(selector.split('.')) < 3:
            source.error('numerics', key, 'expected quadrature.pathway.ID.COORDINATE.FIELD')
        spec = groups.setdefault(selector, {})
        if field == 'type':
            if raw not in METHODS:source.error('numerics', key, 'unknown quadrature type; expected '+', '.join(sorted(METHODS)))
            spec[field] = raw
        elif field == 'domain':
            match=re.fullmatch(r'\(\s*([^,()]+),([^,()]+)\)\s*(\S+)',raw)
            if match is None:
                source.error('numerics',key,'expected (lower,upper) with physical time units; integrate(...) is no longer supported for quadrature domains')
            bounds=tuple(float(source.quantity('numerics',key,'time',shape=(),
                expression=f'{match.group(j).strip()} {match.group(3)}')) for j in (1,2))
            if bounds[0]>=bounds[1]:source.error('numerics',key,'domain bounds must be strictly increasing')
            spec[field]=bounds
        elif field in {'nodes', 'weights'}:
            value = source.quantity('numerics', key, 'time')
            if value.ndim != 1:source.error('numerics', key, 'expected a one-dimensional time array')
            spec[field] = tuple(value)
        elif field == 'breakpoints':
            if raw.startswith('@'):value = source.quantity('numerics', key, 'time')
            else:
                parts = raw.rsplit(None, 1)
                if len(parts) != 2:source.error('numerics', key, 'breakpoints require explicit time units')
                value = np.array([float(source.quantity('numerics', key, 'time', shape=(),
                    expression=v.strip()+' '+parts[1])) for v in parts[0].split(',')])
            if value.ndim != 1 or not len(value) or np.any(np.diff(value) <= 0):
                source.error('numerics', key, 'breakpoints must be a nonempty strictly increasing vector')
            spec[field] = tuple(value)
        else:
            if field == 'n_nodes':value = source.quantity('numerics', key, 'number', shape=()).reshape(1)
            elif raw.startswith('@'):value = source.quantity('numerics', key, 'number')
            else:value = np.array([float(source.quantity('numerics', key, 'number', shape=(), expression=v.strip())) for v in raw.split(',')])
            if value.ndim != 1 or not len(value) or np.any(value < 2) or np.any(value != np.floor(value)):
                source.error('numerics', key, 'node counts must be integers >= 2')
            spec[field] = int(value[0]) if field == 'n_nodes' else tuple(map(int, value))
    default = groups.get('', {})
    for selector, supplied in groups.items():
        parent = groups.get(selector.split('.', 2)[2], {}) if selector.startswith('pathway.') else {}
        spec = {**default, **parent, **supplied}
        method = spec.get('type', 'auto')
        required = {'explicit': {'nodes', 'weights'}, 'trapezoidal': {'n_nodes'},
                    'segmented_gauss_legendre': {'breakpoints', 'n_nodes_per_panel'}}.get(method, set())
        allowed = {'type', 'domain'} | {
            'auto': set(), 'gauss_legendre': {'n_nodes'}, 'trapezoidal': {'n_nodes'},
            'segmented_gauss_legendre': {'breakpoints', 'n_nodes_per_panel'},
            'explicit': {'nodes', 'weights'}}[method]
        if required-spec.keys() or spec.keys()-allowed:
            source.error('numerics', 'quadrature'+('.'+selector if selector else '')+'.type',
                f'{method} requires {sorted(required)} and accepts only {sorted(allowed)}')
        if method == 'explicit' and len(spec['nodes']) != len(spec['weights']):
            source.error('numerics', 'quadrature.'+selector+'.weights', 'nodes and weights must have equal lengths')
    return groups


def for_path(calculation, history):
    """Filter by existing generated pathway names; never invent a chart."""
    groups = calculation.numerics.get('quadrature', {})
    if not groups:return None
    identity = getattr(history, 'pathway_id', None)
    names = {name for (name, _), symbolic in zip(calculation.pathways, calculation.symbolic_pathways)
             if symbolic.pathway_id == identity}
    names.update(name for name, path in calculation.pathways if path is history)
    if identity is not None:names.add(str(identity))
    selected = {key: dict(value) for key, value in groups.items() if not key.startswith('pathway.')}
    for key, value in groups.items():
        if not key.startswith('pathway.'):continue
        _, name, coordinate = key.split('.', 2)
        if name in names:selected[coordinate] = {**selected.get(coordinate, {}), **value}
    # The public terminal observation can denote an absolute Fourier output;
    # the existing event binder names its numerical source detector_frequency.
    from .spectroscopy.requests import FrequencyCoordinate,ObservationTime
    terminal=calculation.provenance.get('terminal_observation')
    if terminal in selected and any(isinstance(a.coordinate,FrequencyCoordinate) and
            isinstance(a.coordinate.source,ObservationTime) for a in calculation.axes):
        if 'detector_frequency' in selected:raise ValueError('duplicate terminal-observation quadrature selectors')
        selected['detector_frequency']=selected.pop(terminal)
    return selected


def bind_requests(problem, requests):
    """Match public physical differences and interaction occurrences exactly."""
    if requests is None:return {}
    default = requests.get('', {})
    result, matched = {}, set()
    for j, coordinate in enumerate(problem.coordinates):
        aliases = {coordinate.label}
        if coordinate.label.endswith('.local_time'):aliases.add(coordinate.label[:-len('.local_time')])
        if '_to_' in coordinate.label:
            right, left = coordinate.label.split('_to_', 1);aliases.add(left+'-'+right)
        selected = aliases & (requests.keys()-{''})
        if len(selected)>1:raise ValueError(f'ambiguous quadrature selectors for {coordinate.label}: {sorted(selected)}')
        key = next(iter(selected), None)
        if key is not None:
            matched.add(key)
            if coordinate.role not in {'integrated','transformed'}:
                raise ValueError(f'quadrature cannot sample {coordinate.role} coordinate {coordinate.label}')
        if (key is not None or default) and coordinate.role in {'integrated','transformed'}:
            result[j] = {**default, **requests.get(key, {})}
    unknown = requests.keys()-matched-{''}
    if unknown:
        raise ValueError('quadrature selector not found in this coordinate chart: '+', '.join(sorted(unknown))+
            '; available: '+', '.join(c.label.removesuffix('.local_time') for c in problem.coordinates))
    return result
