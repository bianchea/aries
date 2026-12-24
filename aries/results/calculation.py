"""Typed native datasets and portable CSV/NPZ export for ordinary inputs.

Export performs no Fourier transform, broadening, or optical measurement.
Measured quantities must already be complete before reaching this boundary.
"""
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import csv
import json
from math import prod
import numpy as np


@dataclass(frozen=True)
class CalculationDataset:
    quantity: str
    units: str
    channel_signature: tuple
    axes: tuple
    coordinates: dict
    axis_units: dict
    values: np.ndarray

    def __post_init__(self):
        coordinates = {}
        for name in self.axes:
            array = np.array(self.coordinates[name], copy=True)
            if array.ndim != 1:
                raise ValueError('native result coordinates must be one-dimensional')
            array.setflags(write=False)
            coordinates[name] = array
        values = np.array(self.values, copy=True)
        if values.shape != tuple(len(coordinates[name]) for name in self.axes):
            raise ValueError('native measured data do not match their declared axes')
        if not np.all(np.isfinite(values)):
            raise ValueError('native measured data are not finite')
        values.setflags(write=False)
        object.__setattr__(self, 'values', values)
        object.__setattr__(self, 'coordinates', MappingProxyType(coordinates))
        object.__setattr__(self, 'axis_units', MappingProxyType(dict(self.axis_units)))


@dataclass(frozen=True)
class CalculationResult:
    datasets: tuple[CalculationDataset, ...]
    provenance: dict


def csv_paths(result, path):
    return [path if i == len(result.datasets)-1 else path.with_name(
        f'{path.stem}.{i}.{dataset.quantity}.csv') for i, dataset in enumerate(result.datasets)]


def _export_convergence(record):
    if isinstance(record, (list, tuple)):
        return [_export_convergence(item) for item in record]
    if not isinstance(record, dict) or record.get('status') != 'a_priori_estimate':
        return record
    return dict(record, status='fixed_quadrature', convergence_verified=False,
                reason='No independent refinement of the full response was performed.')


def _export_provenance(original):
    """Keep the input line numbers and scientific settings without INI comments."""
    provenance = dict(original)
    if 'source_ini' in provenance:
        lines = provenance['source_ini'].splitlines(keepends=True)
        provenance['source_ini'] = ''.join(
            '\n' if line.lstrip().startswith(';') else line for line in lines)
    if 'numerical_convergence' in provenance:
        provenance['numerical_convergence'] = _export_convergence(provenance['numerical_convergence'])
    if isinstance(provenance.get('performance'), (list, tuple)):
        provenance['performance'] = [
            dict(item, numerical_convergence=_export_convergence(item['numerical_convergence']))
            if isinstance(item, dict) and 'numerical_convergence' in item else item
            for item in provenance['performance']]
    merge = provenance.get('partition_merge')
    if isinstance(merge, dict) and merge.get('convergence') == 'complete_fixed_generation_not_convergence_certified':
        provenance['partition_merge'] = dict(
            merge, convergence='fixed_quadrature', convergence_verified=False)
    return provenance


def _scan_labels(provenance):
    cases = provenance.get('frequency_scan_cases')
    if not cases:
        return {}
    return {'frequency_scan_cases': [
        {key: case[key] for key in ('carriers_au', 'dataset_indices') if key in case}
        for case in cases]}


def export_calculation(result, path, format, *, diagnostics=False):
    """Write native datasets with optional execution diagnostics."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    provenance = (_export_provenance(result.provenance) if diagnostics
                  else _scan_labels(result.provenance))
    if format == 'npz':
        arrays, metadata = {}, []
        for index, dataset in enumerate(result.datasets):
            prefix = f'dataset_{index}'
            arrays[f'{prefix}.values'] = dataset.values
            for name in dataset.axes:
                arrays[f'{prefix}.axis.{name}'] = dataset.coordinates[name]
            metadata.append({'prefix': prefix, 'quantity': dataset.quantity,
                'units': dataset.units, 'signature': dataset.channel_signature,
                'axes': dataset.axes, 'axis_units': dict(dataset.axis_units)})
        arrays['manifest'] = json.dumps({'schema': 'aries-native-result/1',
            'datasets': metadata, 'provenance': provenance}, sort_keys=True)
        with path.open('wb') as stream:
            np.savez(stream, **arrays)
    elif format == 'csv':
        # Different native grids get separate files, never a sparse fake grid.
        # The last dataset is the final measured quantity; preceding datasets
        # retain complete native sticks/amplitudes as deterministic sidecars.
        for dataset, destination in zip(result.datasets, csv_paths(result, path), strict=True):
            with destination.open('w', newline='', encoding='utf-8') as stream:
                stream.write('; ' + json.dumps({'schema': 'aries-native-result/1',
                    'provenance': provenance, 'axes': dataset.axes, 'shape': dataset.values.shape,
                    'axis_units': dict(dataset.axis_units), 'complex_values': bool(np.iscomplexobj(dataset.values))}, sort_keys=True) + '\n')
                writer = csv.writer(stream)
                writer.writerow(['channel_signature', 'quantity', 'units',
                    *(f'{name}[{dataset.axis_units[name]}]' for name in dataset.axes),
                    'value_real', 'value_imag'])
                for point in np.ndindex(dataset.values.shape):
                    value = complex(dataset.values[point])
                    writer.writerow([json.dumps(dataset.channel_signature), dataset.quantity, dataset.units,
                        *(format_float(dataset.coordinates[name][i]) for name,i in zip(dataset.axes,point)),
                        format_float(value.real), format_float(value.imag)])
    else:
        raise ValueError('result format must be csv or npz')


def format_float(value):
    return f'{value:.17g}'


def load_calculation_result(path):
    """Read our native export, without executing or modifying any calculation."""
    path=Path(path)
    if path.suffix.lower()=='.npz':
        with np.load(path,allow_pickle=False) as data:
            manifest=json.loads(str(data['manifest']))
            if manifest.get('schema')!='aries-native-result/1':raise ValueError('not a native ARIES result')
            datasets=[]
            for item in manifest['datasets']:
                prefix=item['prefix'];axes=tuple(item['axes'])
                datasets.append(CalculationDataset(item['quantity'],item['units'],
                    tuple(tuple(p) for p in item['signature']),axes,
                    {a:data[f'{prefix}.axis.{a}'] for a in axes},item['axis_units'],data[f'{prefix}.values']))
        return CalculationResult(tuple(datasets),manifest['provenance'])
    if path.suffix.lower()!='.csv':raise ValueError('native results must be CSV or NPZ')
    with path.open(encoding='utf-8',newline='') as stream:
        header=stream.readline()
        if not header.startswith('; '):raise ValueError('CSV requires the native ARIES metadata header')
        manifest=json.loads(header[2:])
        if manifest.get('schema')!='aries-native-result/1':raise ValueError('not a native ARIES result')
        rows=list(csv.DictReader(stream))
    if not rows:raise ValueError('empty native CSV')
    axes=tuple(manifest['axes']);units=manifest['axis_units'];first=rows[0]
    signature=first['channel_signature'];quantity=first['quantity'];value_units=first['units']
    if any((r['channel_signature'],r['quantity'],r['units'])!=(signature,quantity,value_units) for r in rows):
        raise ValueError('CSV must contain one native dataset')
    if 'shape' in manifest:
        shape = tuple(manifest['shape'])
        if len(shape) != len(axes) or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError('invalid native CSV dataset shape')
    else:
        # Raman sticks may share transition energies. Other scan axes
        # identify distinct grid points.
        shape = [len({float(row[f'{a}[{units[a]}]']) for row in rows}) for a in axes]
        if 'transition_energy' in axes:
            k = axes.index('transition_energy')
            shape[k] = len(rows) // prod(shape[:k] + shape[k+1:])
        shape = tuple(shape)
    if prod(shape) != len(rows):
        raise ValueError('CSV is not a complete rectangular grid')
    coordinates = {}
    for k, a in enumerate(axes):
        stride = prod(shape[k+1:])
        coordinates[a] = np.array([float(rows[i*stride][f'{a}[{units[a]}]']) for i in range(shape[k])])
    # Validate each coordinate tuple against the declared C-order traversal.
    for row,point in zip(rows,np.ndindex(shape),strict=True):
        if any(float(row[f'{a}[{units[a]}]'])!=coordinates[a][i] for a,i in zip(axes,point)):
            raise ValueError('CSV rows do not follow the declared rectangular grid')
    values=np.array([float(r['value_real'])+1j*float(r['value_imag']) for r in rows]).reshape(shape)
    if not manifest.get('complex_values', False):
        if np.any(values.imag):raise ValueError('complex CSV requires declared complex_values metadata; use native NPZ for older exports')
        values=values.real
    dataset=CalculationDataset(quantity,value_units,tuple(tuple(p) for p in json.loads(signature)),axes,coordinates,units,values)
    return CalculationResult((dataset,),manifest['provenance'])
