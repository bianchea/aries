"""Resolve synchronized laboratory settings into weighted coherent measurements."""
from dataclasses import dataclass, replace
from itertools import product
import numpy as np

from .spectroscopy.optical_polarization import direction_vector, polarization_state


@dataclass(frozen=True)
class Setting:
    column: int
    weight: float
    symbols: tuple

    def experiment(self, base):
        fields = dict(base.fields)
        detector = base.detector
        analyzers = {}
        for name, symbol, direction in self.symbols:
            state = polarization_state(symbol, direction_vector(direction))
            if name in fields:
                fields[name] = replace(fields[name], polarization=state)
            else:
                analyzers[name] = tuple(state.vector)
                detector = replace(detector, polarization=state)
        if analyzers:
            detector = replace(detector,
                geometry={**detector.geometry, 'observation_polarizations': analyzers})
        return replace(base, fields=fields, detector=detector)


def resolve_settings(source, exp, fields, observed):
    names = [n for n in (*fields, *observed) if n+'.polarization' in exp]
    columns = {n: tuple(v.strip().upper() for v in exp[n+'.polarization'].split(',')) for n in names}
    width = max(map(len, columns.values()), default=1)
    if width == 1 and not any('U' in row for row in columns.values()):
        return ()
    operation = getattr(source.signal_expression, 'operation', None)
    reference = getattr(source.signal_expression, 'reference', None)
    if operation == 'absorption' and len(fields) == 1:
        reference = fields[0]
    def fail(name, message):
        source.error('experiment', name+'.polarization', message)
    directions = {n: exp.get(n+'.direction') for n in names}
    for n, row in columns.items():
        if len(row) not in (1, width):
            fail(n, 'polarization lists must have equal lengths or a single value')
        for symbol in row:
            try:
                polarization_state(symbol, direction_vector(directions[n]))
            except ValueError as exc:
                fail(n, str(exc))
    settings = []
    for i in range(width):
        symbols = {n: row[i if len(row)>1 else 0] for n,row in columns.items()}
        detectors = tuple(n for n in observed if symbols.get(n) == 'U')
        pairs = []
        weight = 1.
        for n in fields:
            if symbols.get(n) != 'U':
                continue
            signs = [sorted(s for label,s in group if label == n) for group in source.event_groups]
            if reference == n and all(len(row)==1 for row in signs):
                if detectors != (observed[-1],) or directions[n] != directions[observed[-1]]:
                    fail(n, 'unpolarized reference requires a matching U analyzer and direction')
                pairs.append((n, *detectors))
                detectors = ()
            elif all(row == [-1,1] for row in signs) or (
                    operation == 'abs2' and all(len(row)==1 for row in signs)):
                pairs.append((n,))
            else:
                fail(n, 'U requires a conjugate field pair or a quadratic measurement')
            weight *= .5
        if detectors:
            if source.endpoint_names and operation != 'abs2':
                fail(detectors[0], 'U detection requires a quadratic projected measurement')
            if len(detectors)==2 and operation != 'abs2':
                for group in source.event_groups:
                    signs = [sign for name,sign in group if name in detectors]
                    if sum(signs) != 0:
                        fail(detectors[0], 'paired U analyzers require conjugate observations')
                if directions[detectors[0]] != directions[detectors[1]]:
                    fail(detectors[0], 'paired U analyzers require the same direction')
            elif len(detectors)!=1 or operation != 'abs2':
                fail(detectors[0], 'U requires two matched observations or a quadratic measurement')
            pairs.append(detectors)
        choices = [tuple(axis for axis in 'XYZ' if axis != directions[pair[0]][-1].upper())
                   for pair in pairs]
        for axes in product(*choices):
            for pair, axis in zip(pairs, axes):
                symbols.update(dict.fromkeys(pair, axis))
            settings.append(Setting(i, weight, tuple((n,symbols[n],directions[n]) for n in names)))
    for n,symbol,_ in settings[0].symbols:
        exp[n+'.polarization'] = symbol
    return tuple(settings)


def combine(settings, measure):
    """Sum complete measurements within each column, preserving column order."""
    columns = []
    for index, setting in enumerate(settings):
        result = measure(index, setting)
        if index == 0:
            template = result
        if setting.column == len(columns):
            columns.append([setting.weight*d.values for d in result.datasets])
        else:
            for values, dataset in zip(columns[-1], result.datasets, strict=True):
                values += setting.weight*dataset.values
    def output(j, dataset):
        if len(columns) == 1:
            return replace(dataset, values=columns[0][j])
        return replace(dataset, axes=(*dataset.axes, 'polarization'),
            coordinates={**dataset.coordinates, 'polarization': np.arange(1,len(columns)+1)},
            axis_units={**dataset.axis_units, 'polarization':'index'},
            values=np.stack([column[j] for column in columns], axis=-1))
    return replace(template, datasets=tuple(output(j,d) for j,d in enumerate(template.datasets)))


def bind_response(experiment, optics):
    from .spectroscopy.optical_contraction import bind_cartesian_response
    base = experiment.response_optical_contraction
    bindings = experiment.optical_field_bindings
    bound = {label for _,label in bindings}
    readout = tuple(label for label in base.indices if label not in bound)
    experiment.response_settings = tuple(bind_cartesian_response(
        base.indices, readout, bindings,
        {name: replace(field, polarization=tuple(optical.fields[name].polarization.vector))
         for name,field in experiment.fields.items()},
        dict(detector_polarization=optical.detector.polarization.vector,
             orientation_distribution=base.orientation)) for optical in optics)
