"""Partition INI calculations and merge through the ordinary acquisition.

Response parts contain unmeasured complex source integrals. Projected parts
contain disjoint, orthogonal final states. Neither scheme adapts a numerical
rule independently. Files contain data and identities, never executable pickle.
"""
from contextlib import contextmanager
from .temporal.partition import using_source_session
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile
import zipfile

import numpy as np


SCHEMA = 'aries-ini-part/1'


def parse_part(text):
    try:
        i, n = map(int, text.split('/'))
    except (ValueError, TypeError, AttributeError):
        raise ValueError('part must be one-based I/N') from None
    if not 1 <= i <= n:
        raise ValueError('part must satisfy 1 <= I <= N')
    return i, n


def _identity(calculation):
    from ._semantic_identity import semantic_digest
    # Worker count is an execution resource. Numerical controls, including
    # fixed order and domains, identify the actual generation even when a
    # Python caller derives a case from the same original input file.
    def finite(value):
        if isinstance(value,dict):return {k:finite(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)):return tuple(finite(v) for v in value)
        if isinstance(value,np.ndarray):return finite(value.tolist())
        if isinstance(value,(float,np.floating)) and not np.isfinite(value):
            return '+infinity' if value>0 else '-infinity'
        return value
    actual=finite(dict(numerics={k:v for k,v in calculation.numerics.items()
                                if k not in {'workers','molecular_cache'}},
                       axes=[a.as_dict() for a in calculation.axes],
                       boundaries=calculation.boundaries,model=calculation.model.semantic_hash,
                       dynamics=calculation.dynamics.as_dict()))
    return dict(science=calculation.provenance['science_identity'],
                source=calculation.provenance['source_python_sha256'],
                input=sha256(calculation.source.read_bytes()).hexdigest(),
                generation=semantic_digest(actual))


def _array_spec(array):
    a = np.ascontiguousarray(array)
    return dict(shape=list(a.shape), dtype=a.dtype.str,
                sha256=sha256(a.tobytes()).hexdigest())


def _write_array(archive, name, value):
    a = np.asarray(value)
    if a.dtype.kind not in 'fciub' or not np.isfinite(a).all():
        raise ValueError('part arrays must be finite numerical data')
    with archive.open(name+'.npy', 'w', force_zip64=True) as stream:
        np.lib.format.write_array(stream, a, allow_pickle=False)
    return _array_spec(a)


def _read_array(path, name, spec):
    shape = spec['shape'];dtype = np.dtype(spec['dtype'])
    if dtype.kind not in 'fciub' or any(type(x) is not int or x < 0 for x in shape):
        raise ValueError('invalid part array type or shape')
    with np.load(path, allow_pickle=False) as data:
        if name not in data:raise ValueError('missing part array')
        a = data[name]
    if _array_spec(a) != spec or not np.isfinite(a).all():
        raise ValueError('corrupt or incompatible part array')
    return a


@contextmanager
def _archive(output):
    """Publish atomically without overwriting a reference or another worker."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():raise FileExistsError(f'output already exists: {output}')
    fd, temporary = tempfile.mkstemp(prefix=output.name+'.', dir=output.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            yield archive
        os.link(temporary, output)
    finally:
        os.unlink(temporary)


def _manifest(archive, metadata):
    # Use a normal scalar Unicode NPY so np.load never needs pickle.
    with archive.open('manifest.npy', 'w') as stream:
        np.lib.format.write_array(stream, np.asarray(json.dumps(metadata, sort_keys=True)), allow_pickle=False)


def _metadata(path):
    with np.load(path, allow_pickle=False) as data:
        if 'manifest' not in data:raise ValueError('missing part manifest')
        meta = json.loads(str(data['manifest']))
    if meta.get('schema') != SCHEMA:raise ValueError('not an ARIES INI part')
    return meta


def _response_plan(prepared):
    bindings = tuple(prepared.temporal_plan_bindings)
    if not bindings or any(not hasattr(p, 'integral') for _, p in bindings):
        raise ValueError('this request has no partitionable frozen source integral; ordinary INI execution remains available')
    return [[list(members), plan.identity] for members, plan in bindings]


_WORK = ('source_rows', 'evaluated_rows', 'cached_rows', 'molecular_seconds',
         'fourier_seconds', 'tensor_seconds', 'orientation_seconds')


class _SourcePart:
    replay = False

    def __init__(self, archive, part):
        self.archive, self.part = archive, part
        self.records = []

    def evaluate(self, plan, paths, execute, block_size):
        from .temporal import iter_blocks
        # Fixed canonical tiles independent of worker count and available RAM.
        # Large canonical tiles expose work to local process pools. They are
        # sliced to the ordinary executor's scheduling window before evaluation.
        grain = 64 if max((p.experiment.molecular_kernel.runtime_context.n_modes for p in paths), default=0) <= 6 else 1024
        i, n = self.part
        count = selected = 0
        def blocks():
            nonlocal count, selected
            for index, block in enumerate(iter_blocks(plan, block_size=grain)):
                count += 1
                if index % n == i-1:
                    selected += 1
                    for start in range(0,len(block.weights),block_size):
                        stop=start+block_size
                        yield replace(block,coordinates=block.coordinates[start:stop],
                            events=block.events[start:stop],
                            molecular_intervals=block.molecular_intervals[start:stop],
                            weights=block.weights[start:stop])
        with using_source_session(None):
            value, work = execute(blocks())
        name = f'source_{len(self.records)}'
        spec = _write_array(self.archive, name, np.asarray(value, complex))
        self.records.append(dict(plan=plan.identity, grain=grain, blocks=count,
            selected=selected, array=spec, work={k:work.get(k,0) for k in _WORK}))
        return value, work


class _SourceMerge:
    replay = True

    def __init__(self, parts):
        self.parts = parts
        self.index = 0

    def evaluate(self, plan, paths, execute, block_size):
        index = self.index;self.index += 1
        if index>=len(self.parts[0][1]['sources']):raise ValueError('missing source replay record')
        first = self.parts[0][1]['sources'][index]
        if first['plan'] != plan.identity:
            raise ValueError('part source differs from the current frozen execution')
        total = correction = None
        work = dict.fromkeys(_WORK, 0.)
        for path, meta in self.parts:
            row = meta['sources'][index]
            if (row['plan'],row['grain'],row['blocks'],row['array']['shape'],row['array']['dtype']) != (
                    first['plan'],first['grain'],first['blocks'],first['array']['shape'],first['array']['dtype']):
                raise ValueError('parts have incompatible source traversals or tensor layouts')
            value = _read_array(path, f'source_{index}', row['array'])
            if total is None:total=np.zeros_like(value);correction=np.zeros_like(value)
            y=value-correction;updated=total+y;correction=(updated-total)-y;total=updated
            for key in _WORK:work[key]+=row['work'][key]
        work.update(worker_backends=set(), parameters={})
        # This is assembly, not new molecular work. Historical work is stored
        # separately; do not charge it to the merge's execution resource budget.
        for key in _WORK:work[key]=0
        return total, work


def _write_result(archive, result):
    datasets=[]
    for j, d in enumerate(result.datasets):
        arrays={'values':_write_array(archive,f'dataset_{j}',d.values)}
        for k, name in enumerate(d.axes):
            arrays[name]=_write_array(archive,f'coordinate_{j}_{k}',d.coordinates[name])
        datasets.append(dict(quantity=d.quantity, units=d.units, signature=d.channel_signature,
            axes=list(d.axes), axis_units=dict(d.axis_units), arrays=arrays))
    return datasets


def run_ini_part(calculation, part, output):
    """Execute a fixed source partition, or disjoint projected final states."""
    from .calculation_execution import prepare_calculation_ini, execute_calculation_ini
    i,n=parse_part(part)
    projected=bool(calculation.pathways and calculation.pathways[0][1].closure=='amplitude')
    meta=dict(schema=SCHEMA, identity=_identity(calculation), part=[i,n],
              mode='final_states' if projected else 'linear_sources',
              convergence='frozen_generation_unverified')
    with _archive(output) as archive:
        if projected:
            if calculation.numerics['integration'] != 'fixed':
                raise ValueError('projected final-state partitions require a fixed grid shared by all final states')
            surfaces={p.steps[-1].after.surface for _,p in calculation.pathways}
            if len(calculation.boundary_cases)>1 or len(surfaces)!=1:
                raise ValueError('partitioning multiple projected boundary sectors is not yet supported; ordinary execution remains available')
            start,finish=calculation.provenance['endpoint_names']
            assignments=calculation.boundaries[finish]
            if n>len(assignments):raise ValueError('more parts than orthogonal final states')
            indices=list(range(i-1,len(assignments),n))
            child=replace(calculation,boundary_cases=(),boundaries={**calculation.boundaries,
                finish:tuple(assignments[k] for k in indices)},provenance=dict(
                    calculation.provenance,final_surface=next(iter(surfaces))))
            result=execute_calculation_ini(prepare_calculation_ini(child))
            meta.update(indices=indices, final_states=len(assignments),
                        datasets=_write_result(archive,result),work=result.provenance.get('numerical_work_budget',{}))
        else:
            prepared=prepare_calculation_ini(calculation)
            meta['bindings']=_response_plan(prepared)
            session=_SourcePart(archive,(i,n))
            # The normal assembly may run on partial data, but its detected
            # output is discarded. Only the pre-acquisition complex sources
            # above are persisted; merge replays them through normal detection.
            with using_source_session(session):execute_calculation_ini(prepared)
            if not session.records:raise ValueError('request did not execute a partitionable source')
            meta['sources']=session.records
        _manifest(archive,meta)
    return meta


def _merged_final_states(calculation, parts):
    from .results.calculation import CalculationResult, CalculationDataset
    finish=calculation.provenance['endpoint_names'][1]
    count=len(calculation.boundaries[finish]);first=parts[0][1];datasets=[]
    for j, base in enumerate(first['datasets']):
        axes=tuple(base['axes']);coordinates={};value=correction=None
        for k,name in enumerate(axes):
            if name=='transition_energy':coordinates[name]=np.empty(count)
            else:coordinates[name]=_read_array(parts[0][0],f'coordinate_{j}_{k}',base['arrays'][name])
        for path,meta in parts:
            d=meta['datasets'][j]
            if any(d[key]!=base[key] for key in ('axes','axis_units','quantity','units','signature')):
                raise ValueError('projected parts have different acquisition layouts')
            a=_read_array(path,f'dataset_{j}',d['arrays']['values'])
            for k,name in enumerate(axes):
                coordinate=_read_array(path,f'coordinate_{j}_{k}',d['arrays'][name])
                if name=='transition_energy':coordinates[name][meta['indices']]=coordinate
                elif not np.array_equal(coordinate,coordinates[name]):raise ValueError('projected output coordinates differ')
            if value is None:
                shape=list(a.shape)
                if 'transition_energy' in axes:shape[axes.index('transition_energy')]=count
                value=np.zeros(shape,a.dtype);correction=np.zeros_like(value)
            if 'transition_energy' in axes:
                selection=[slice(None)]*len(axes);selection[axes.index('transition_energy')]=meta['indices']
                value[tuple(selection)]=a
            else:
                y=a-correction;updated=value+y;correction=(updated-value)-y;value=updated
        datasets.append(CalculationDataset(base['quantity'],base['units'],tuple(map(tuple,base['signature'])),
            axes,coordinates,base['axis_units'],value))
    return CalculationResult(tuple(datasets),dict(calculation.provenance))


def merge_ini_parts(calculation, paths):
    """Require complete compatible coverage, then perform ordinary acquisition."""
    from .calculation_execution import prepare_calculation_ini, execute_calculation_ini
    paths=[Path(p) for p in paths]
    if not paths or len(set(p.resolve() for p in paths))!=len(paths):raise ValueError('supply distinct part files')
    parts=sorted(((p,_metadata(p)) for p in paths),key=lambda x:x[1]['part'][0])
    first=parts[0][1];n=first['part'][1];identity=_identity(calculation)
    if len(parts)!=n or any(m['part'][0]!=i for i,(_,m) in enumerate(parts,1)):
        raise ValueError('missing or duplicate part indices; complete coverage is required')
    for _,m in parts:
        if m['identity']!=identity or m['mode']!=first['mode'] or m['part'][1]!=n:
            raise ValueError('different input, source, physics or partition count')
    if first['mode']=='linear_sources':
        layout=first['sources']
        if any(len(m['sources'])!=len(layout) or m['bindings']!=first['bindings'] for _,m in parts):
            raise ValueError('different frozen source generations')
        for index,row in enumerate(layout):
            for _,m in parts:
                i=m['part'][0];other=m['sources'][index]
                expected=len(range(i-1,row['blocks'],n))
                if other['selected']!=expected:raise ValueError('incomplete source partition')
        prepared=prepare_calculation_ini(calculation)
        if _response_plan(prepared)!=first['bindings']:raise ValueError('current frozen plans differ from parts')
        session=_SourceMerge(parts)
        with using_source_session(session):result=execute_calculation_ini(prepared)
        if session.index!=len(layout):raise ValueError('incomplete source replay')
        work={key:sum(row['work'][key] for _,m in parts for row in m['sources']) for key in _WORK}
    elif first['mode']=='final_states':
        count=len(calculation.boundaries[calculation.provenance['endpoint_names'][1]])
        for _,m in parts:
            if m['final_states']!=count or m['indices']!=list(range(m['part'][0]-1,count,n)):
                raise ValueError('incomplete or incompatible final-state partition')
        result=_merged_final_states(calculation,parts)
        work={key:sum(m['work'].get(key,0) for _,m in parts) for key in ('molecular_evaluations','source_rows')}
    else:raise ValueError('unknown INI part mode')
    return replace(result,provenance=dict(result.provenance,partition_merge=dict(
        parts=n, mode=first['mode'], original_work=work,
        convergence='complete_frozen_generation_not_convergence_certified')))
