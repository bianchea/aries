"""Command-line entry point for strict INI and expert bundle calculations.

Positional inputs:
    aries calculation.ini
    aries inspect calculation.ini
    aries inspect calculation.ini --section pathways
    aries validate calculation.ini
    aries 'MOLECULAR_PATHWAY' 'ACQUISITION' calculation.npz
    aries inspect 'MOLECULAR_PATHWAY' 'ACQUISITION' calculation.npz
    aries validate 'MOLECULAR_PATHWAY' 'ACQUISITION' calculation.npz
"""
from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
from enum import Enum
import json
from pathlib import Path
import sys
import time
from collections.abc import Mapping

import numpy as np

from .spectroscopy.acquisition_parser import parse_acquisition
from .spectroscopy.calculation_bundle import CalculationBundle
from .spectroscopy.pathway_parser import parse_pathway
from .spectroscopy.prepare import prepare
from .spectroscopy.runtime import execute
from .spectroscopy.schema import SpectroscopyError


def _parser(command):
    parser = argparse.ArgumentParser(prog="aries", epilog=
        'Ordinary Strict INI v2.0: aries calculation.ini | aries validate calculation.ini | '
        'aries inspect calculation.ini [--format text|md|json|dot]. The three positional arguments above '
        'remain the expert NPZ workflow.')
    parser.add_argument("molecular_pathway", help="molecular pathway string")
    parser.add_argument("acquisition", help="acquisition recipe string")
    parser.add_argument("calculation_bundle", help="path to calculation NPZ bundle")
    parser.add_argument("--output", help="write result JSON to this path")
    parser.set_defaults(command=command)
    return parser


def _json_value(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value):
        return {item.name: getattr(value, item.name) for item in fields(value)}
    raise TypeError(f"cannot serialize {type(value).__name__}")


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == 'merge':
        return _merge_ini_main(arguments[1:])
    if arguments and arguments[0] == "scan":
        return _scan_main(arguments[1:])
    command = "run"
    if arguments and arguments[0] in {"inspect", "explain", "validate", "pathways"}:
        command = arguments.pop(0)
    if command in {'inspect','explain','pathways'}:
        return _inspect_main(arguments,command)
    if arguments and arguments[0].endswith('.ini'):
        return _ini_main(arguments, command)
    parser = _parser(command)
    args = parser.parse_args(arguments)
    try:
        if args.output and command == "run":
            _protect_paths((Path(args.calculation_bundle),), (Path(args.output),))
        pathway = parse_pathway(args.molecular_pathway)
        acquisition = parse_acquisition(args.acquisition)
        bundle = CalculationBundle.from_npz(args.calculation_bundle)
        prepared = prepare(pathway, acquisition, bundle)
        if command == "validate":
            print("valid calculation")
            return 0
        value = execute(prepared)
        rendered = json.dumps(value, indent=2, default=_json_value) + "\n"
        if args.output and command != "validate":
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered)
            print(f"wrote {output}")
        else:
            print(rendered, end="")
        return 0
    except (SpectroscopyError, OSError, ValueError, TypeError, ArithmeticError, MemoryError) as exc:
        parser.exit(2, f"aries: error: {exc}\n")


def _scan_main(arguments):
    from .frequency_scan import execute_frequency_scan
    from .results.calculation import export_calculation
    parser = argparse.ArgumentParser(prog='aries scan', description=
        'Evaluate scalar-carrier strict INIs, sharing compatible molecular propagation.')
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--diagnostics', action='store_true', help='include full execution provenance in the result')
    args = parser.parse_args(arguments)
    try:
        if args.output.suffix.lower() not in {'.npz', '.csv'}:
            raise ValueError('scan output must end in .npz or .csv')
        from .calculation_ini import load_calculation_ini
        from .results.calculation import csv_paths
        cases = tuple(load_calculation_ini(path) for path in args.inputs)
        for case in cases:
            _protect_input_files(case, (args.output,))
        result = execute_frequency_scan(cases)
        if args.output.suffix.lower() == '.csv':
            for case in cases:
                _protect_input_files(case, csv_paths(result, args.output))
        export_calculation(result, args.output, args.output.suffix.lower()[1:], diagnostics=args.diagnostics)
        print(f'wrote {args.output}')
        return 0
    except (SpectroscopyError, OSError, ValueError, TypeError, ArithmeticError, MemoryError) as exc:
        parser.exit(2, f'aries: error: {exc}\n')


def _protect_input_files(calculation, destinations):
    inputs = {calculation.source}
    for ref in calculation.provenance['array_sha256']:
        inputs.add(calculation.source.parent / ref.partition(':')[0])
    if cache := calculation.numerics.get('molecular_cache'):
        inputs.add(Path(cache))
    _protect_paths(inputs, destinations)


def _protect_paths(inputs, destinations):
    for destination in destinations:
        resolved = destination.resolve()
        for path in inputs:
            if resolved == path.resolve() or (destination.exists() and path.exists() and destination.samefile(path)):
                raise ValueError(f'output would overwrite an input or molecular cache: {destination}')


def _ini_main(arguments, command):
    started = time.perf_counter()
    from .calculation_ini import load_calculation_ini, CalculationInputError
    from .calculation_execution import prepare_calculation_ini, execute_calculation_ini
    from .results.calculation import export_calculation
    parser = argparse.ArgumentParser(prog='aries' + ('' if command == 'run' else f' {command}'))
    parser.add_argument('calculation_ini', help='strict ARIES INI v2.0 calculation (explicit events and typed signal)')
    parser.add_argument('--part',metavar='I/N',help='execute a disjoint source or orthogonal-final-state partition')
    parser.add_argument('--workers',type=int,help='local worker count; overrides the INI without changing numerical rules')
    parser.add_argument('--output',type=Path,help='result path; parts default to a unique numbered NPZ')
    if command == 'run':
        parser.add_argument('--diagnostics', action='store_true', help='include full execution provenance in the result')
    args = parser.parse_args(arguments)
    try:
        calculation = load_calculation_ini(args.calculation_ini)
        if args.workers is not None:
            if args.workers<1:raise ValueError('--workers must be a positive integer')
            from dataclasses import replace
            calculation=replace(calculation,numerics=dict(calculation.numerics,workers=args.workers))
        if command!='run' and (args.output or args.part):
            raise ValueError('--part and --output are execution options')
        if args.part:
            from .calculation_parts import run_ini_part,parse_part
            i,n=parse_part(args.part)
            output=args.output or calculation.output.with_name(
                f'{calculation.output.stem}.part{i:04d}-of-{n:04d}.npz')
            if output.suffix.lower()!='.npz':raise ValueError('part output must be NPZ')
            run_ini_part(calculation,args.part,output)
            print(f'wrote unmerged part {output}')
            return 0
        output=args.output or calculation.output
        if command=='run' and output.suffix.lower()!='.'+calculation.output_format:
            raise ValueError('--output must preserve the INI output format')
        if command == 'run':
            _protect_input_files(calculation, (output, output.with_suffix('.md')))
        prepared = prepare_calculation_ini(calculation)
        if command == 'validate':
            print('valid calculation')
            return 0
        result = execute_calculation_ini(prepared)
        if calculation.output_format == 'csv':
            from .results.calculation import csv_paths
            _protect_input_files(calculation, csv_paths(result, output))
        export_calculation(result, output, calculation.output_format, diagnostics=args.diagnostics)
        from .results.pathways import write_pathways
        write_pathways(calculation, output=output, result=result, elapsed=time.perf_counter() - started)
        print(f'wrote {output}')
        return 0
    except (SpectroscopyError, OSError, ValueError, TypeError, ArithmeticError, MemoryError) as exc:
        parser.exit(2, f'aries: error: {exc}\n')


def _merge_ini_main(arguments):
    from .calculation_ini import load_calculation_ini
    from .calculation_parts import merge_ini_parts
    from .results.calculation import export_calculation
    parser=argparse.ArgumentParser(prog='aries merge',description='Merge complete compatible INI parts, then apply ordinary acquisition.')
    parser.add_argument('calculation_ini',type=Path)
    parser.add_argument('parts',nargs='+',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--diagnostics', action='store_true', help='include full execution provenance in the result')
    args=parser.parse_args(arguments)
    try:
        calculation=load_calculation_ini(args.calculation_ini)
        output=args.output or calculation.output
        if output.exists():raise FileExistsError(f'output already exists: {output}')
        if output.suffix.lower() not in {'.npz','.csv'}:raise ValueError('merged output must be NPZ or CSV')
        result=merge_ini_parts(calculation,args.parts)
        import os,tempfile
        output.parent.mkdir(parents=True,exist_ok=True)
        # CSV may have channel/stick sidecars. Publish all outputs without
        # overwriting existing results; remove only links created by this call
        # if another writer wins the publication race.
        with tempfile.TemporaryDirectory(prefix=output.name+'.',dir=output.parent) as directory:
            temporary=Path(directory)/output.name
            export_calculation(result,temporary,output.suffix.lower()[1:], diagnostics=args.diagnostics)
            files=sorted(Path(directory).iterdir(),key=lambda f:f.name==output.name)
            if any((output.parent/f.name).exists() for f in files):
                raise FileExistsError('merged output or sidecar already exists')
            created=[]
            try:
                for f in files:
                    destination=output.parent/f.name
                    os.link(f,destination);created.append(destination)
            except BaseException:
                for f in created:f.unlink()
                raise
        print(f'wrote merged result {output}')
        return 0
    except (SpectroscopyError,OSError,ValueError,TypeError,ArithmeticError,MemoryError) as exc:
        parser.exit(2,f'aries: error: {exc}\n')




def _inspect_main(arguments, command='inspect'):
    from .results.inspection import (inspect_calculation,attach_result,render,select,export_nodes,SECTIONS)
    from .calculation_ini import load_calculation_ini
    from .calculation_execution import prepare_calculation_ini
    parser=argparse.ArgumentParser(prog='aries '+command,
        description='Inspect the same quantum histories and frozen temporal plans used for execution; no molecular propagation.')
    parser.add_argument('inputs',nargs='+',help='calculation.ini or expert PATHWAY ACQUISITION bundle.npz')
    parser.add_argument('--section',choices=SECTIONS,default='pathways' if command=='pathways' else 'all')
    parser.add_argument('--format',choices=('text','md','json','dot'),default='json' if command=='explain' else 'text')
    parser.add_argument('--stage',choices=('compiled','prepared'),default=None)
    parser.add_argument('--detail',action='store_true')
    parser.add_argument('--pathway',help='compiled pathway index/name or exact temporal-plan identity')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--result',type=Path,help='verify and include a matching native NPZ result')
    parser.add_argument('--nodes-output',type=Path,help='explicit bounded-memory JSONL export of complete scalar source blocks')
    args=parser.parse_args(arguments)
    args.stage = args.stage or ('compiled' if command=='pathways' or args.section=='molecular_reduction' else 'prepared')
    try:
        ordinary=len(args.inputs)==1 and args.inputs[0].endswith('.ini')
        if ordinary:
            calculation=load_calculation_ini(args.inputs[0], reduction_diagnostic_detail=args.detail);preparer=lambda:prepare_calculation_ini(calculation)
            numerical_output=calculation.output
        elif len(args.inputs)==3:
            calculation=parse_pathway(args.inputs[0]);acquisition=parse_acquisition(args.inputs[1])
            bundle=CalculationBundle.from_npz(args.inputs[2]);preparer=lambda:prepare(calculation,acquisition,bundle)
            numerical_output=None
        else:raise ValueError('inspect needs one strict INI input or the three expert NPZ arguments')
        if ordinary:
            _protect_input_files(calculation, (p for p in (args.output, args.nodes_output) if p is not None))
        for destination in (args.output,args.nodes_output):
            if destination is not None and (destination.resolve()==Path(args.inputs[-1]).resolve() or
                    numerical_output is not None and destination.resolve()==numerical_output.resolve() or
                    args.result is not None and destination.resolve()==args.result.resolve()):
                raise ValueError('inspection output cannot overwrite an input or numerical result')
        if args.output is not None and args.nodes_output is not None and args.output.resolve()==args.nodes_output.resolve():
            raise ValueError('inspection and node output destinations must differ')
        prepared=None;failure=None
        if args.stage=='prepared':
            from . import setting
            token=setting.INSPECT.set(True)
            try:
                try:prepared=preparer()
                except (SpectroscopyError,ValueError,ArithmeticError,MemoryError) as exc:failure=exc
            finally:
                setting.INSPECT.reset(token)
        record=inspect_calculation(calculation if ordinary or prepared is None else prepared,
            prepared,detail=args.detail,error=failure,stage=args.stage)
        if not ordinary:
            from .results.inspection import value
            record['molecular_reduction'] = value(dict(bundle.model.reduction_metadata))
        if args.result:
            if prepared is None:raise ValueError('result verification requires successful prepared inspection')
            record=attach_result(record,args.result)
        if args.nodes_output:
            if prepared is None:raise ValueError('node export requires successful numerical preparation')
            bindings=prepared.temporal_plan_bindings if ordinary else tuple(((0,),p) for p in prepared.inspection_temporal_plans)
            export_nodes(bindings,args.nodes_output)
        rendered=render(select(record,args.section,args.pathway),args.format)
        if args.output:
            args.output.write_text(rendered,encoding='utf-8')
        else:print(rendered,end='')
        return 2 if failure is not None else 0
    except (SpectroscopyError,OSError,ValueError,TypeError) as exc:
        parser.exit(2,f'aries: error: {exc}\n')


if __name__ == "__main__":
    main()
