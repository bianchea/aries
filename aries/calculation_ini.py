"""Strict ordinary INI v2.0 input boundary; expert NPZ semantics stay separate.

Technique aliases resolve installed input skeletons. State connectivity resolves
dipole direction and commutator side. Requested experimental axes never become molecular grids.
"""
from __future__ import annotations

from configparser import ConfigParser, Error as IniError
from dataclasses import dataclass, replace
from itertools import permutations, product
from importlib.resources import files as resource_files
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
import hashlib
import re
from zipfile import BadZipFile
import numpy as np

from ._semantic_identity import semantic_digest
from .errors import SpectroscopyError
from .cartesian_harmonic import align_cartesian_geometry, preprocess_surfaces, relative_harmonic_map
from .response.properties import PropertyBlock
from .spectroscopy import parse_pathway
from .spectroscopy.pathway_syntax import PropertyUse, FieldUse
from .spectroscopy.molecular_model import MolecularModel, SurfaceData
from .spectroscopy.calculation_bundle import (CalculationBundleError, DynamicsSpec, PropagationDephasing)
from .spectroscopy.experiment_spec import Field, Detector, Experiment
from .spectroscopy.optical_polarization import polarization_state, direction_vector
from .spectroscopy.requests import (Request, AxisRequest,
    FieldTime, EventTime, ObservationTime, DifferenceCoordinate, FrequencyCoordinate)

def _parse_mode_exclusions(text):
    """Parse the closed selector grammar, never evaluate user expressions."""
    import ast
    from .molecular.reduction.contracts import GeometricCoordinate
    try:
        nodes=ast.parse('['+str(text)+']',mode='eval').body.elts
    except (SyntaxError,ValueError) as exc:
        raise ValueError('expected mode indices or distance(a,b), angle(a,b,c), dihedral(a,b,c,d)') from exc
    if not nodes:raise ValueError('modes.exclude requires at least one selector')
    modes=[];geometry=[]
    def index(node):
        if not isinstance(node,ast.Constant) or type(node.value) is not int or node.value<1:
            raise ValueError('mode and atom indices must be positive integers (1-based)')
        return node.value-1
    for node in nodes:
        if isinstance(node,ast.Constant):modes.append(index(node))
        elif isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
            geometry.append(GeometricCoordinate(node.func.id,tuple(index(a) for a in node.args)))
        else:raise ValueError('unsupported modes.exclude expression; expected integer, distance, angle, or dihedral')
    return tuple(modes),tuple(geometry)


_NAME = r'[A-Za-z][A-Za-z0-9_]*'
SPECIFICATION_ID = 'ARIES Strict INI Specification v2.0'
_ENERGY = {'hartree': 1., 'eV': 1/27.211386245988, 'cm-1': 1/219474.63136320}
_BOHR = .529177210903
_UNITS = {
    'energy': ('hartree', _ENERGY),
    'carrier': ('hartree', dict(_ENERGY, nm=45.5633525316)),
    'geometry': ('bohr', {'bohr': 1., 'angstrom': 1/_BOHR}),
    'gradient': ('hartree/bohr', {'hartree/bohr': 1., 'eV/angstrom': _BOHR/27.211386245988}),
    'hessian': ('hartree/bohr^2', {'hartree/bohr^2': 1., 'eV/angstrom^2': _BOHR**2/27.211386245988}),
    'masses': ('amu', {'amu': 1.}),
    'dipole': ('au', {'au': 1.}),
    'derivative': ('au/bohr', {'au/bohr': 1.}),
    'time': ('au', {'au': 1., 'fs': 1/.024188843265857}),
    'phase': ('rad', {'rad': 1.}),
    'number': ('', {'': 1., 'au': 1.}),
}


def _split_scalar_unit(value):
    match = re.fullmatch(
        r'\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(\S*)\s*',
        str(value))
    if not match:
        return '', ''
    return match.group(1), match.group(2)


def _parse_interaction_groups(source, text, field_names):
    """Parse channel events; observations anchor chronology during generation."""
    text = str(text).strip()
    if text.startswith('('):
        if not re.fullmatch(r'\([^()]+\)(?:\s*,\s*\([^()]+\))*', text):
            source.error('spectroscopy', 'interactions',
                         'expected comma-separated parenthesized signed-field channels')
        entries = re.findall(r'\(([^()]*)\)', text)
    else:
        entries = [text]
    groups, signatures = [], set()
    for index, entry in enumerate(entries, 1):
        fields = []
        for token in entry.split(','):
            match = re.fullmatch(rf'\s*({_NAME})([+-]?)\s*', token)
            if not match:
                source.error('spectroscopy', 'interactions',
                             f'channel {index} has invalid signed field {token.strip()!r}')
            name, sign_text = match.groups()
            if name not in field_names:
                source.error('spectroscopy', 'interactions',
                             f'channel {index} references undeclared field {name!r}')
            if not sign_text and name not in source.observations:
                source.error('spectroscopy', 'interactions', 'physical fields require + or -')
            fields.append((name, 1 if sign_text == '+' else -1 if sign_text == '-' else 0))
        if not fields:
            source.error('spectroscopy', 'interactions', 'an optical channel cannot be empty')
        observed = [name for name, _sign in fields if name in source.observations]
        if len(observed) != len(set(observed)):
            source.error('spectroscopy', 'interactions', 'reused observation labels have ambiguous event times')
        signature = tuple(fields) if observed else tuple(sorted(fields))
        if signature in signatures:
            source.error('spectroscopy', 'interactions',
                         'duplicate signed optical channel would double-count a response')
        signatures.add(signature)
        groups.append(tuple(fields))
    return tuple(groups)


def _transition_edge(transitions, left, right):
    return left != right and frozenset((left, right)) in transitions


def _pathway_text(initial, history, *, readout=True, terminal=None, observations=()):
    first = history[0][0]
    text = f'|{first[0]}><{first[1]}|'
    for before, after, field in history:
        name, sign = field
        component = '+' if sign > 0 else '-' if sign < 0 else ''
        token = name + component if observations else f'mu[{name}{component}]'
        text += f' -- {token} --> |{after[0]}><{after[1]}|'
    if readout:
        token = ('mu' if terminal is None else terminal[0] +
                 ('+' if terminal[1] > 0 else '-' if terminal[1] < 0 else ''))
        text += ' => ' + token
    return text


def _event_orders(channel, observations):
    """Permute driven blocks, without crossing chronological observations."""
    if not any(name in observations for name, _ in channel):
        return dict.fromkeys(permutations(channel))
    blocks, fields = [], []
    for event in channel:
        if event[0] in observations:
            blocks.extend((tuple(dict.fromkeys(permutations(fields))), ((event,),)))
            fields = []
        else:
            fields.append(event)
    blocks.append(tuple(dict.fromkeys(permutations(fields))))
    return (tuple(event for block in chosen for event in block)
            for chosen in product(*blocks))


def _generate_response_pathways(source, groups, initial, states, transitions,
                                energies):
    """Expand all RWA-compatible chronological/ket/bra histories generically."""
    from .spectroscopy.interaction_models import action_choices
    from .spectroscopy.schema import Direction

    observations = getattr(source, 'observations', frozenset())
    paths, seen = {}, set()
    source.pathway_terminals = {}
    for channel_index, channel in enumerate(groups, 1):
        terminal = channel[-1] if channel[-1][0] in observations else None
        driven = channel[:-1] if terminal else channel
        for ordered_fields in _event_orders(driven, observations):
            partial = [((initial, initial), ())]
            for field in ordered_fields:
                name, sign = field
                component = 'positive' if sign > 0 else 'negative'
                observation = name in observations
                if observation:
                    component = 'positive' if sign > 0 else 'negative' if sign < 0 else 'full'
                choices = action_choices('dipole_observation' if observation else
                                         'electric_dipole_rwa', component)
                next_partial = []
                for (ket, bra), history in partial:
                    for choice in choices:
                        branch = choice.branch.value
                        current = ket if branch == 'ket' else bra
                        for target in states:
                            if not _transition_edge(transitions, current, target):
                                continue
                            delta = energies[target] - energies[current]
                            if abs(delta) <= 1e-12 and not (observation and sign == 0):
                                continue
                            if choice.direction is Direction.RAISING and delta <= 0:
                                continue
                            if choice.direction is Direction.LOWERING and delta >= 0:
                                continue
                            after = ((target, bra) if branch == 'ket'
                                     else (ket, target))
                            next_partial.append((after, history + (
                                ((ket, bra), after, field),)))
                partial = next_partial
                if not partial:
                    break
            for (ket, bra), history in partial:
                if not _transition_edge(transitions, ket, bra):
                    continue
                if terminal:
                    delta = energies[bra] - energies[ket]
                    if (terminal[1] > 0 and delta >= 0) or (terminal[1] < 0 and delta <= 0):
                        continue
                text = _pathway_text(initial, history, terminal=terminal,
                                     observations=observations)
                if text in seen:
                    continue
                seen.add(text)
                name = f'channel_{channel_index}_history_{len(paths)+1}'
                paths[name] = text
                source.pathway_terminals[name] = terminal
    return paths


def _generate_amplitude_pathways(source, groups, states, initial, final,
                                 transitions, energies, *, terminal=False):
    """Pure-ket histories, including each explicitly declared observation.

    The same chronological block permutation and electronic RWA rules used by
    Liouville generation apply; only the quantum closure differs.
    """
    from .spectroscopy.interaction_models import action_choices
    from .spectroscopy.schema import Direction
    start,finish=source.endpoint_names
    paths={};seen=set();source.pathway_terminals={}
    for channel in groups:
        for ordered in _event_orders(channel,source.observations):
            partial=[(initial,())]
            for name,sign in ordered:
                observation=name in source.observations
                component=('positive' if sign>0 else 'negative' if sign<0 else 'full')
                choices=[c for c in action_choices('dipole_observation' if observation else 'electric_dipole_rwa',component)
                         if c.branch.value=='ket']
                following=[]
                for current,history in partial:
                    for target in states:
                        if not _transition_edge(transitions,current,target):continue
                        delta=energies[target]-energies[current]
                        if not any(c.direction not in {Direction.RAISING,Direction.LOWERING} or (c.direction is Direction.RAISING and delta>0) or
                                   (c.direction is Direction.LOWERING and delta<0) for c in choices):continue
                        following.append((target,history+((name,sign,target,observation),)))
                partial=following
            for current,history in partial:
                text=f'|{initial};{start}>'
                for j,(name,sign,target,observation) in enumerate(history):
                    token=name+('+' if sign>0 else '-' if sign<0 else '')
                    if not observation:token='mu['+token+']'
                    text+=f' -- {token} --> |{target}'+(f';{finish}>' if j==len(history)-1 else '>')
                if text not in seen:
                    seen.add(text);key=f'history_{len(paths)+1}';paths[key]=text
                    source.pathway_terminals[key]=channel[-1]
    return paths


def _canonical_event_path(source, text, fields, terminal=None):
    """Bind minimal named events to the existing molecular pathway syntax."""
    spec = parse_pathway(text)

    def bind(use, *, readout=False):
        if readout and terminal is None:
            if use.property_name != 'mu' or use.fields or use.observation is not None:
                raise ValueError('implicit terminal readout must be mu')
            return use
        event = use.observation
        if event is None and not use.fields and use.property_name in source.observations:
            event = FieldUse(use.property_name)
        if readout:
            if event is None or (event.name, event.sign or 0) != terminal:
                raise ValueError('terminal observation does not match interactions')
        if event is not None:
            if event.name in source.observations:
                return PropertyUse('mu', side=use.side, observation=event)
            if event.name in fields and event.sign is not None:
                return PropertyUse('mu', (event,), use.side)
            raise ValueError('unknown event or missing classical-field sign')
        if use.property_name != 'mu':
            raise ValueError('expected a declared event or expert mu[field+] spelling')
        if any(field.name not in fields for field in use.fields):
            raise ValueError('mu references an undeclared physical field')
        return use

    steps = []
    for step in spec.steps:
        use = bind(step.use)
        if spec.closure == 'response':
            changed = (step.before[0] != step.after[0], step.before[1] != step.after[1])
            inferred = 'ket' if changed == (True, False) else 'bra' if changed == (False, True) else None
            if use.side is not None and use.side != inferred:
                raise ValueError('K/B annotation contradicts the electronic state history')
            if use.observation is not None and inferred != 'ket':
                raise ValueError('right/bra or unchanged observation insertions are not supported')
        steps.append(replace(step, use=use))
    return replace(spec, steps=tuple(steps),
                   readout=bind(spec.readout, readout=True) if spec.readout else None)


def _selection_identity(spec):
    # Explicit K/B may disambiguate, but cannot change a determined branch.
    return replace(spec, mode='response' if spec.closure == 'response' else spec.mode,
        steps=tuple(replace(step, use=replace(step.use, side=None)) for step in spec.steps)).semantic_hash


def _select_pathways(source, generated, selection, fields):
    terminals = getattr(source, 'pathway_terminals', {})
    candidates = {name: _selection_identity(_canonical_event_path(
        source, text, fields, terminals.get(name))) for name, text in generated.items()}
    identities = set(candidates.values())
    contexts = tuple(dict.fromkeys(terminals.values())) or (None,)
    selected = set()
    lines = selection.strip().splitlines()
    key_line = source.locations.get(('spectroscopy', 'interactions.pathways'), 1)
    original = source.text.splitlines()
    entry_lines = [key_line] if original[key_line - 1].split('=', 1)[-1].strip() else []
    for number, raw in enumerate(original[key_line:], key_line + 1):
        if raw[:1].isspace() and raw.strip().startswith('|'):
            entry_lines.append(number)
        elif raw.strip() and not raw.strip().startswith(';'):
            break
    for index, text in enumerate(lines):
        line = entry_lines[index] if index < len(entry_lines) else key_line
        if not text.strip():
            source.error('spectroscopy', 'interactions.pathways', 'empty pathway entry', line=line)
        matches, errors = set(), []
        for terminal in contexts:
            try:
                identity = _selection_identity(_canonical_event_path(source, text.strip(), fields, terminal))
                if identity in identities:
                    matches.add(identity)
            except ValueError as exc:
                errors.append(str(exc))
        if len(matches) != 1:
            source.error('spectroscopy', 'interactions.pathways',
                'pathway is malformed or contradicts the declared events, initial state, '
                'chronology, component, connectivity or energies' +
                (': ' + errors[0] if errors else ''), line=line)
        identity = matches.pop()
        if identity in selected:
            source.error('spectroscopy', 'interactions.pathways', 'duplicate physical pathway', line=line)
        selected.add(identity)
    return {name: text for name, text in generated.items() if candidates[name] in selected}


def _numeric_identity(value):
    """Serialize numerical arrays explicitly at the new model input boundary."""
    if isinstance(value, np.ndarray):
        return _numeric_identity(value.tolist())
    if isinstance(value, dict):
        return {str(key): _numeric_identity(item) for key,item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_numeric_identity(item) for item in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _ordered_output(values):
    if values.ndim != 1 or not len(values):
        return False
    differences = np.diff(values)
    return bool(np.all(differences > 0) or np.all(differences < 0))


class CalculationInputError(SpectroscopyError):
    """Ordinary input/preparation failure with owner-recorded classification."""

    def __init__(self,message,*,classification='invalid_input',stage='input'):
        super().__init__(message)
        self.classification=classification
        self.preparation_stage=stage


class _Input:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.text = self.path.read_text(encoding='utf-8')
        self.locations, self.units, self.references = {}, {}, {}
        self.archive_snapshots = {}
        section, previous_key = '', ''
        for line, raw in enumerate(self.text.splitlines(), 1):
            value = raw.strip()
            if not value or value.startswith(';'):
                continue
            if raw[:1].isspace() and value.startswith('|'):
                if section != 'spectroscopy' or previous_key != 'interactions.pathways':
                    self.error(section, previous_key, 'pathway continuations belong only to interactions.pathways', line)
                continue
            if value.startswith('[') and value.endswith(']'):
                section = value[1:-1]
                previous_key = ''
                if section == 'DEFAULT':
                    self.error(section, '', 'DEFAULT inheritance is forbidden', line)
                self.locations[(section, '')] = line
            elif '=' in value:
                key = value.split('=', 1)[0].strip()
                previous_key = key
                self.locations[(section, key)] = line
            else:
                self.error(section, previous_key, 'expected key = value or an indented interactions.pathways entry; colon delimiters are unsupported', line)
        parser = ConfigParser(interpolation=None, strict=True, delimiters=('=',),
            comment_prefixes=(';',), inline_comment_prefixes=None, empty_lines_in_values=False)
        parser.optionxform = str
        try:
            parser.read_string(self.text, source=str(self.path))
        except IniError as exc:
            errors = getattr(exc, 'errors', ())
            if any(str(text).strip("'\"\n ").startswith('|') for _line, text in errors):
                self.error('spectroscopy', 'interactions.pathways',
                           'malformed or blank-separated pathway continuation: ' + str(exc))
            raise CalculationInputError(f'{self.path}: {exc}') from exc
        self.original_sections = {name: dict(parser[name])
                                  for name in parser.sections()}
        self.preset = None
        self.sections = {name: dict(values)
                          for name, values in self.original_sections.items()}
        self.molecular_cache = self.sections.get('numerics',{}).pop('molecular_cache',None)
        from .parameter_scan import extract_parameters
        self.parameter_axes = extract_parameters(self)
        self.sections = self._normalize_frozen_v2(self.sections)
        for name in self.sections:
            if name not in {'calculation', 'pathways', 'molecule', 'experiment',
                            'amplitudes', 'coordinates', 'numerics', 'output'} and not re.fullmatch(
                    rf'surface\.{_NAME}|transition\.{_NAME}\.{_NAME}', name):
                self.error(name, '', 'unknown section in strict ARIES spectroscopy INI v2.0')
        for name in ('calculation', 'molecule', 'experiment', 'pathways'):
            if name not in self.sections:
                self.error(name, '', 'required normalized section is missing')

    def _normalize_frozen_v2(self, supplied):
        """The sole ordinary grammar: immutable events plus experimental values.

        The returned sections are private inputs to the established molecular,
        pathway and temporal binders, not a second public INI language.
        """
        from .acquisition.signals import (parse_signal, quantum_result,
            TransitionAmplitude, SignalTransform)
        directory = resource_files('aries').joinpath('presets')
        aliases = {p.name[:-4] for p in directory.iterdir() if p.name.endswith('.ini')}
        chosen = aliases.intersection(supplied)
        if len(chosen)>1 or chosen and 'spectroscopy' in supplied:
            self.error('spectroscopy','','choose one [spectroscopy] or one installed preset')
        defaults = {}
        if chosen:
            self.preset = next(iter(chosen))
            if supplied[self.preset]:
                self.error(self.preset,'','preset sections must be empty; use [experiment]')
            parser=ConfigParser(interpolation=None,strict=True,delimiters=('=',),comment_prefixes=(';',))
            parser.optionxform=str
            parser.read_string(directory.joinpath(self.preset+'.ini').read_text())
            raw={s:dict(parser[s]) for s in parser.sections()}
            defaults=dict(raw.get('experiment',{}))
            for name, values in supplied.items():
                if name==self.preset:continue
                if name=='experiment':raw[name]={**defaults,**values}
                else:raw[name]=dict(values)
        else:raw={s:dict(v) for s,v in supplied.items()}
        for name in raw:
            if name not in {'spectroscopy','experiment','molecule','numerics','output'} and not re.fullmatch(rf'surface\.{_NAME}|transition\.{_NAME}\.{_NAME}',name):
                self.error(name,'','obsolete or unknown section in Strict INI v2.0; see docs/strict_ini_v2.md')
        for name in ('spectroscopy','experiment'):
            if name not in raw:self.error(name,'','required v2.0 section is missing')
        spec=raw['spectroscopy']; exp=raw['experiment']
        # A Gaussian preset's width is a conditional default, not a parameter
        # of an explicitly selected delta/CW profile. Explicit incompatible
        # widths still reach the normal physical validation below.
        if self.preset:
            overrides=supplied.get('experiment',{})
            for key,profile in overrides.items():
                if key.endswith('.profile') and profile in {'impulsive','cw'}:
                    width=key[:-7]+'width'
                    if width in defaults and width not in overrides:exp.pop(width,None)
        self.parameter_provenance={k:('override' if self.preset and k in supplied.get('experiment',{}) else 'preset' if k in defaults else 'input') for k in exp}
        required={'states','initial','interactions','signal'}
        for key in required:
            if key not in spec:self.error('spectroscopy',key,'required structural key is missing')
        reserved={'interactions','coordinates','signal','states','initial','orientation','type','profile',
                  'frequency','width','amplitude','phase','polarization','direction','acquisition'}
        states=tuple(s.strip() for s in spec['states'].split(','))
        if not states or len(set(states))!=len(states) or any(not re.fullmatch(_NAME,s) or s in reserved for s in states):
            self.error('spectroscopy','states','expected distinct nonreserved electronic identifiers')
        names=[]; coords={}
        for key,value in spec.items():
            if key in required|{'interactions.pathways','interactions.amplitudes'}:continue
            if key.startswith('coordinates.'):
                if key=='coordinates.acquisition':self.error('spectroscopy',key,'v2.0 requires the named terminal observation')
                coords[key[12:]]=value;continue
            match=re.fullmatch(rf'({_NAME})\.type',key)
            if not match:self.error('spectroscopy',key,'unknown structural key; physical parameters belong in [experiment]')
            name=match[1]
            if name in reserved or name in states:self.error('spectroscopy',key,'event identifier collides with a reserved or electronic name')
            if value not in {'field','observation'}:self.error('spectroscopy',key,'type must be field or observation; use NAME.profile in [experiment]')
            names.append(name)
        self.observations=frozenset(n for n in names if spec[n+'.type']=='observation')
        groups=_parse_interaction_groups(self,spec['interactions'],names)
        used={n for group in groups for n,_ in group}
        if used!=set(names):self.error('spectroscopy','interactions','every declared event must be used')
        if any(group[-1][0] not in self.observations for group in groups):
            self.error('spectroscopy','interactions','every channel requires an explicit terminal observation')
        observed=tuple(n for n,_ in groups[0] if n in self.observations)
        if any(tuple(n for n,_ in g if n in self.observations)!=observed for g in groups):
            self.error('spectroscopy','interactions','channels must share ordered observation identities')
        terminal=observed[-1];self.terminal_observation=terminal
        self.event_groups=groups
        initial=re.fullmatch(rf'\|({_NAME})><({_NAME})\|',spec['initial'])
        if not initial or initial[1]!=initial[2] or initial[1] not in states:
            self.error('spectroscopy','initial','expected a declared pure population |state><state|')
        self.initial_state=initial[1]
        pair=None
        if 'interactions.amplitudes' in spec:
            match=re.fullmatch(rf'\(\s*({_NAME})\s*,\s*({_NAME})\s*\)',spec['interactions.amplitudes'])
            if not match or match[1]==match[2]:self.error('spectroscopy','interactions.amplitudes','expected exactly two distinct endpoint identifiers')
            pair=match.groups()
            if any(n in reserved or n in names or n in states for n in pair):
                self.error('spectroscopy','interactions.amplitudes','endpoint names collide with another namespace')
        self.endpoint_names=pair
        try:self.signal_expression=parse_signal(spec['signal'],len(observed))
        except ValueError as exc:self.error('spectroscopy','signal',str(exc))
        quantum=quantum_result(self.signal_expression)
        amplitude=pair is not None
        if isinstance(quantum,TransitionAmplitude)!=amplitude:
            self.error('spectroscopy','signal','A/abs2(A) requires interactions.amplitudes; P/E requires its absence')
        # Scalar shorthand is intentionally one-point, never tuple broadcasting.
        if not amplitude and len(observed)>1 and '(' not in spec['signal'].removeprefix('abs2(').rstrip(')'):
            self.error('spectroscopy','signal','multiple observations require an explicit ordered P/E tuple')
        fields=tuple(n for n in names if n not in self.observations)
        from .polarization_scan import resolve_settings
        self.polarizations = resolve_settings(self, exp, fields, observed)
        normalized_exp={}; self.observation_polarizations=()
        endpoint_keys={f'interactions.amplitudes.{n}' for n in pair} if pair else set()
        allowed={'orientation','signal.broadening','signal.broadening.hwhm'}|endpoint_keys
        for n in names:
            allowed|={n+'.'+s for s in ({'polarization','direction'} if n in self.observations else {'profile','frequency','width','polarization','direction','amplitude','phase'})}
        for key in exp:
            if key not in allowed and not key.startswith('coordinates.'):
                self.error('experiment',key,'unknown or structural parameter; event types and signal belong in [spectroscopy]')
        orientation=exp.get('orientation','fixed')
        if orientation not in {'fixed','isotropic'}:self.error('experiment','orientation','expected fixed or isotropic')
        normalized_exp['orientation']='oriented' if orientation=='fixed' else orientation
        for name in fields:
            for suffix in ('profile','frequency','polarization','direction'):
                if name+'.'+suffix not in exp:self.error('experiment',name+'.'+suffix,'required field parameter is missing')
            if not _split_scalar_unit(exp[name+'.frequency'])[1]:self.error('experiment',name+'.frequency','fixed optical carrier requires explicit physical units')
            profile=exp[name+'.profile']
            if profile not in {'gaussian','impulsive','cw'}:self.error('experiment',name+'.profile','expected gaussian, impulsive or cw')
            if (name+'.width' in exp)!=(profile=='gaussian'):
                self.error('experiment',name+'.width','Gaussian requires a width; CW and impulsive profiles forbid it')
            normalized_exp[name+'.profile']='monochromatic' if profile=='cw' else profile
            for suffix in ('frequency','width','polarization','direction','amplitude','phase'):
                if name+'.'+suffix in exp:normalized_exp[name+'.'+suffix]=exp[name+'.'+suffix]
        projections=[]
        for name in observed:
            if name+'.direction' in exp and name+'.polarization' not in exp:
                self.error('experiment',name+'.direction','direction requires an analyzer')
            if name+'.polarization' in exp:
                try:
                    direction=direction_vector(exp[name+'.direction']) if name+'.direction' in exp else None
                    pol=polarization_state(exp[name+'.polarization'],direction,role='detector')
                    if pol.vector is None:raise ValueError('observation analyzer must be coherent')
                except ValueError as exc:self.error('experiment',name+'.polarization',str(exc))
                projections.append((name,tuple(pol.vector)))
        self.observation_polarizations=tuple(projections)
        if amplitude and isinstance(self.signal_expression,SignalTransform) and any(n not in dict(projections) for n in observed):
            self.error('experiment',terminal+'.polarization','quadratic projected strengths require explicit observation analyzers')
        # Detector is an existing typed optical contract, never a hidden vertex.
        normalized_exp['detector.polarization']=exp.get(terminal+'.polarization','free')
        if terminal+'.direction' in exp:normalized_exp['detector.direction']=exp[terminal+'.direction']
        if isinstance(self.signal_expression,SignalTransform) and self.signal_expression.reference:
            ref=self.signal_expression.reference
            if ref not in fields:self.error('spectroscopy','signal','reference must name a declared classical field')
            normalized_exp['detector.local_oscillator']=ref
        # Acquisition windows belong to declared Fourier coordinates, not to
        # pulse-center overrides or hidden molecular interval numbers.
        shape_pattern = r'coordinates\.(.+)\.lineshape(?:\.hwhm)?'
        shape_names = {re.fullmatch(shape_pattern, key)[1] for key in exp
                       if re.fullmatch(shape_pattern, key)}
        self.coordinate_lineshapes = {}
        for key,value in exp.items():
            if not key.startswith('coordinates.'):continue
            if re.fullmatch(shape_pattern, key):continue
            suffix=key[12:];component=re.fullmatch(r'(.+)\.(start|stop|step)',suffix)
            name=component[1] if component else suffix
            if name not in coords:self.error('experiment',key,'coordinate overrides cannot add axes')
            old_mode,old=self._canonical_axis(name,coords[name])
            if component:
                m=re.fullmatch(r'scan\(([^,]+),([^,]+),([^\)]+)\)\s+(\S+)',coords[name])
                if not m:self.error('experiment',key,'component overrides require a declared scan')
                number,unit=_split_scalar_unit(value)
                if not number or unit and unit!=m[4]:self.error('experiment',key,'component override must preserve units')
                parts=[m[j].strip() for j in (1,2,3)];parts[{'start':0,'stop':1,'step':2}[component[2]]]=number
                value=f'scan({",".join(parts)}) {m[4]}'
            mode,new=self._canonical_axis(name,value)
            if mode!=old_mode or (old[-1] in _UNITS['time'][1])!=(new[-1] in _UNITS['time'][1]):
                self.error('experiment',key,'override must preserve fixed/scanned/transformed coordinate role and dimension')
            coords[name]=value
        for name in sorted(shape_names):
            key = f'coordinates.{name}.lineshape'
            width_key = key + '.hwhm'
            if name not in coords:
                self.error('experiment', key, 'line shape references an undeclared coordinate')
            if self._canonical_axis(name, coords[name])[0] != 'frequency':
                self.error('experiment', key, 'line shape requires a Fourier-transformed coordinate; the coordinate is currently a time coordinate')
            if amplitude and name in self.observations:
                self.error('experiment', key, 'a projected Raman line-strength grid is not a time Fourier coordinate; use signal.broadening')
            if key not in exp or width_key not in exp:
                self.error('experiment', key, 'line shape and lineshape.hwhm must be supplied together')
            if exp[key] not in {'lorentzian', 'gaussian'}:
                self.error('experiment', key, 'expected lorentzian or gaussian')
            number, unit = _split_scalar_unit(exp[width_key])
            if not number or unit not in _ENERGY:
                self.error('experiment', width_key, 'HWHM requires explicit energy units: hartree, eV or cm-1')
            width = float(number)*_ENERGY[unit]
            if not np.isfinite(width) or width <= 0:
                self.error('experiment', width_key, 'HWHM must be positive and finite')
            self.coordinate_lineshapes[name] = (exp[key], width)
            self.units[f'experiment.{width_key}'] = {'input': unit, 'canonical': 'hartree'}
        acquisition=('|A|2' if isinstance(self.signal_expression,SignalTransform) else 'A') if amplitude else 'C'
        normalized_coords={}
        self.output_coordinate_order=tuple(coords)
        self.structural_identity=semantic_digest((SPECIFICATION_ID,states,spec['initial'],groups,pair,spec['signal'],tuple((n,spec[n+'.type']) for n in names),tuple((k,self._canonical_axis(k,v)[0]) for k,v in coords.items())))
        for key,value in coords.items():
            if not str(value).strip().startswith('scan(') and '(' in str(value):self.error('spectroscopy','coordinates.'+key,'scan is the sole coordinate constructor')
            mode,v=self._canonical_axis(key,value)
            if key in self.observations:
                if key!=terminal:self.error('spectroscopy','coordinates.'+key,'absolute output coordinate belongs to the terminal observation')
                if amplitude and mode=='frequency':
                    if 'signal.broadening' not in exp:
                        self.error('spectroscopy','coordinates.'+key,'a Raman-shift scan requires explicitly broadened quadratic strengths; omit the scan for discrete projected sticks')
                    continue # Raman energy transfer, not an extra time Fourier variable
                normalized_coords['detector' if mode=='frequency' else 'detector_time']=(
                    f'frequency scan({v[0]},{v[1]},{v[2]}) {v[3]}' if mode=='frequency' else
                    f'fixed {v[0]} {v[1]}' if mode=='fixed' else f'scan({v[0]},{v[1]},{v[2]}) {v[3]}')
                continue
            match=re.fullmatch(rf'({_NAME})-({_NAME})',key)
            if not match or match[1] == match[2] or not set(match.groups()).issubset(names):
                self.error('spectroscopy','coordinates.'+key,'relative coordinates require two distinct declared event names')
            second,first=match.groups();backend=f'{first} -> {second}'
            if backend in normalized_coords:self.error('spectroscopy','coordinates.'+key,'duplicate relative coordinate')
            normalized_coords[backend]=(f'fixed {v[0]} {v[1]}' if mode=='fixed' else ('frequency ' if mode=='frequency' else '')+f'scan({v[0]},{v[1]},{v[2]}) {v[3]}')
        molecule = raw.get('molecule', {})
        options = {key: molecule.pop(key) for key in
                   ('coordinates', 'coordinates.internal.policy', 'coordinates.internal.reference')
                   if key in molecule}
        reduction_options = {key: molecule.pop(key) for key in ('modes.exclude_below', 'modes.exclude')
                             if key in molecule}
        self.mode_mixing = {}
        for state in states:
            section = 'surface.' + state
            values = raw.get(section, {})
            if 'mode_mixing' in values:
                if state == self.initial_state:
                    self.error(section, 'mode_mixing', 'set mode_mixing only on non-reference surfaces')
                mixing = values.pop('mode_mixing').lower()
                if mixing not in ('true', 'false'):
                    self.error(section, 'mode_mixing', 'expected true or false')
                self.mode_mixing[state] = mixing == 'true'
        from .molecular.reduction import ReductionSpec
        self.reduction_spec = None
        if reduction_options:
            section = 'molecule'
            cutoff = None
            if 'modes.exclude_below' in reduction_options:
                cutoff = float(self.quantity(section, 'modes.exclude_below', 'energy', shape=(),
                    expression=reduction_options['modes.exclude_below']))
            try:
                indices,geometry=_parse_mode_exclusions(reduction_options['modes.exclude']) if 'modes.exclude' in reduction_options else ((),())
                self.reduction_spec = ReductionSpec(exclude_below=cutoff, exclude=indices, geometric=geometry)
            except ValueError as exc:
                self.error(section, 'modes.exclude', str(exc))
        coordinate_kind = options.get('coordinates', 'cartesian')
        if coordinate_kind not in {'cartesian', 'internal'}:
            self.error('molecule', 'coordinates', 'expected cartesian or internal')
        if coordinate_kind == 'cartesian' and len(options) > int('coordinates' in options):
            self.error('molecule', 'coordinates', 'policy/reference options require internal coordinates')
        if self.reduction_spec is not None and self.reduction_spec.geometric and coordinate_kind!='internal':
            self.error('molecule','modes.exclude','geometric exclusions require coordinates = internal')
        self.internal_coordinate_options = options if coordinate_kind == 'internal' else None
        # Import physical data before inspecting energies/connectivity. No modes
        # or Gaussian tensors are evaluated by the input importer.
        from .molecular_sources import resolve_molecular_sources
        raw,masses,nuclear=resolve_molecular_sources(self,raw,states)
        self.nuclear_provenance=nuclear
        self.sections=raw
        self.sections['experiment']=normalized_exp
        transitions={}
        for section,values in raw.items():
            if section.startswith('transition.'):
                _,a,b=section.split('.')
                if a not in states or b not in states or a==b:self.error(section,'','transition endpoints must be distinct declared surfaces')
                edge=frozenset((a,b))
                if edge in transitions:self.error(section,'','duplicate Hermitian transition')
                if 'electric_dipole' not in values:self.error(section,'electric_dipole','transition requires electric_dipole')
                transitions[edge]=(a,b)
        energies={}
        for state in states:
            section='surface.'+state
            if section not in raw:self.error(section,'','every electronic state requires surface data')
            energies[state]=float(self.quantity(section,'energy','energy',shape=()))
        selection=spec.get('interactions.pathways','auto');self.explicit_selection=selection!='auto'
        if not selection.strip():self.error('spectroscopy','interactions.pathways','empty pathway selection')
        if amplitude:
            path_values=_generate_amplitude_pathways(self,groups,states,self.initial_state,None,transitions,energies)
            normalized_amp={pair[0]:exp.get('interactions.amplitudes.'+pair[0],'0')}
            final_key='interactions.amplitudes.'+pair[1]
            if not exp.get(final_key,'').strip():self.error('experiment',final_key,'final occupation class selector is required')
            normalized_amp[pair[1]]=exp[final_key]
            if 'signal.broadening' in exp or 'signal.broadening.hwhm' in exp:
                if acquisition!='|A|2' or exp.get('signal.broadening')!='lorentzian' or 'signal.broadening.hwhm' not in exp:
                    self.error('experiment','signal.broadening','Lorentzian HWHM applies only to quadratic projected strengths')
                if terminal not in coords or not coords[terminal].startswith('scan('):self.error('spectroscopy','coordinates.'+terminal,'broadened lines require a Raman-shift output scan')
                normalized_amp['broadening']=f"lorentzian(hwhm={exp['signal.broadening.hwhm']})"
                normalized_amp['spectrum']=coords[terminal]
        else:
            if any(k.startswith('signal.broadening') for k in exp):self.error('experiment','signal.broadening','broadening is a projected line-strength operation')
            path_values=_generate_response_pathways(self,groups,self.initial_state,states,transitions,energies)
        if self.explicit_selection:path_values=_select_pathways(self,path_values,selection,fields)
        self.structural_identity=semantic_digest((self.structural_identity,tuple(path_values.values())))
        # The existing optimized single-terminal response reduction remains
        # available. Its terminal dipole is explicitly supplied by the graph.
        self.single_terminal_frequency_convention=(not amplitude and len(observed)==1 and terminal in coords
            and self._canonical_axis(terminal,coords[terminal])[0]=='frequency'
            and terminal+'.polarization' in exp)
        from .quadrature_input import uses_interval_chart
        self.single_terminal_response=(self.single_terminal_frequency_convention
            and (not any(k.startswith('quadrature.') for k in raw.get('numerics',{}))
                 or uses_interval_chart(raw.get('numerics',{}))))
        if self.single_terminal_response:acquisition='P'
        normalized={s:dict(v) for s,v in raw.items() if s.startswith(('surface.','transition.')) or s in {'numerics','output'}}
        normalized.setdefault('output',{});normalized.setdefault('numerics',{})
        normalized.update(calculation={'acquisition':acquisition},pathways=path_values,
                          experiment=normalized_exp,coordinates=normalized_coords,molecule={'masses':masses})
        if amplitude:normalized['amplitudes']=normalized_amp
        for section,values in normalized.items():
            if section.startswith('transition.'):
                values['mu']=values.pop('electric_dipole')
                if (section,'electric_dipole') in self.import_units:self.import_units[(section,'mu')]=self.import_units[(section,'electric_dipole')]
                for key in tuple(values):
                    if key.startswith('electric_dipole.derivative.'):
                        target='mu.derivative.'+key.rsplit('.',1)[1];values[target]=values.pop(key)
                        if (section,key) in self.import_units:self.import_units[(section,target)]=self.import_units[(section,key)]
        return normalized

    def _canonical_axis(self, key, raw):
        """Return canonical kind and normalized backend-axis components."""
        match = re.fullmatch(r'scan\(([^,]+),([^,]+),([^\)]+)\)\s*(\S+)?', raw)
        if match:
            unit = match.group(4)
            if unit is None:self.error('spectroscopy','coordinates.'+key,'coordinate units are required')
            time_units = {'fs'}
            frequency_units = {'cm-1', 'cm^-1', 'eV', 'hartree'}
            if unit not in time_units | frequency_units:
                self.error('spectroscopy', f'coordinates.{key}',
                           'use fs for time or cm-1, eV, or hartree for frequency; bare au is ambiguous')
            kind = 'frequency' if unit in frequency_units else 'time'
            return kind, (match.group(1).strip(), match.group(2).strip(),
                          match.group(3).strip(), unit)
        scalar = re.fullmatch(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(\S+)?', raw)
        if scalar:
            if scalar.group(2) not in {'fs','au'}:self.error('spectroscopy','coordinates.'+key,'fixed temporal settings require explicit time units')
            return 'fixed', (scalar.group(1), scalar.group(2))
        self.error('spectroscopy', f'coordinates.{key}',
                   'coordinate must be a fixed scalar or scan(start,stop,step) with units')

    def error(self, section, key, reason, line=None):
        if section == 'pathways':
            section, key = 'spectroscopy', 'interactions.pathways'
        if section == 'molecule' and 'molecule' not in self.original_sections:section='surface.'+str(getattr(self,'initial_state','initial'))
        line = line or self.locations.get((section, key), self.locations.get((section, ''), 1))
        raise CalculationInputError(f'{self.path}:{line} [{section}]' +
                                    (f'.{key}' if key else '') + f': {reason}')

    def keys(self, section, allowed, required=()):
        values = self.sections.get(section, {})
        for key in values:
            if key not in allowed:
                self.error(section, key, 'unknown key; allowed: ' + ', '.join(sorted(allowed)))
        for key in required:
            if key not in values:
                self.error(section, key, 'required key is missing')
        return values

    def quantity(self, section, key, kind, *, shape=None, complex_ok=False,
                 scan_ok=False, default=None, integer_arrays=False, expression=None):
        """Convert a declared quantity without changing its source text.

        ``expression`` is the value portion of a typed enclosing operation,
        such as a broadening width; diagnostics retain the original location.
        """
        raw = expression if expression is not None else self.sections.get(section, {}).get(key, default)
        if raw is None:
            self.error(section, key, 'required quantity is missing')
        imported = isinstance(raw, np.ndarray)
        imported_value = raw if imported else None
        raw = '0' if imported else str(raw).strip()
        derivative_kind = re.fullmatch(r'derivative\.([1-9][0-9]*)', kind)
        if derivative_kind:
            degree = int(derivative_kind.group(1))
            default_unit = 'au/bohr' if degree == 1 else f'au/bohr^{degree}'
            factors = {default_unit: 1.}
        else:
            default_unit, factors = _UNITS[kind]
        match = re.fullmatch(r'(@\S+|\[[^\n]*\]|scan\([^\n]*\)|\S+)(?:\s+(\S+))?', raw)
        if not match:
            self.error(section, key, 'invalid quantity or repeated unit suffix')
        token, unit = match.groups()
        unit = getattr(self, 'import_units', {}).get((section,key), default_unit if unit is None else unit)
        if unit not in factors:
            self.error(section, key, f'incompatible/unknown unit {unit!r}; expected one of {tuple(factors)}')
        try:
            if imported:
                value = imported_value
            elif token.startswith('@'):
                filename, separator, member = token[1:].partition(':')
                relative = Path(filename)
                if relative.is_absolute() or '..' in relative.parts or relative.suffix not in {'.npy', '.npz'}:
                    self.error(section, key, 'array references must be relative .npy or .npz paths without ..')
                if relative.suffix == '.npz' and (not separator or not member):
                    self.error(section, key, 'NPZ references require an array key: @file.npz:key')
                if relative.suffix == '.npy' and separator:
                    self.error(section, key, 'NPY references do not accept an array key')
                path = (self.path.parent / relative).resolve()
                if not path.is_relative_to(self.path.parent):
                    self.error(section, key, 'array symlink escapes the INI directory')
                snapshot = self.archive_snapshots.get(path)
                if snapshot is None:
                    contents = path.read_bytes()
                    digest = hashlib.sha256(contents).hexdigest()
                    if separator:
                        self.archive_snapshots[path] = contents, digest
                else:
                    contents, digest = snapshot
                loaded = np.load(BytesIO(contents), allow_pickle=False)
                if isinstance(loaded, np.lib.npyio.NpzFile):
                    with loaded as archive:
                        if relative.suffix != '.npz':
                            self.error(section, key, 'expected an NPY array, got an NPZ archive')
                        if member not in archive.files:
                            self.error(section, key, f'NPZ array key {member!r} not found in {relative}')
                        value = archive[member]
                else:
                    if relative.suffix != '.npy':
                        self.error(section, key, 'expected an NPZ archive, got an NPY array')
                    value = loaded
                self.references[str(relative) + (f':{member}' if separator else '')] = digest
            elif token.startswith('scan('):
                if not scan_ok:
                    self.error(section, key, 'scan is an output operation, invalid for this quantity')
                parts = token[5:-1].split(',')
                if len(parts) != 3:
                    self.error(section, key, 'scan needs start, stop, step')
                start, stop, step = map(float, parts)
                if not np.all(np.isfinite([start, stop, step])) or step == 0:
                    self.error(section, key, 'scan parameters must be finite and step nonzero')
                length = (stop-start)/step
                if length < 0 or abs(length-round(length)) > 1e-9*max(1.,abs(length)):
                    self.error(section, key, 'scan endpoints require an integral, correctly signed step count')
                if length > 10_000_000:
                    self.error(section, key, 'requested scan exceeds supported output size')
                value = start + np.arange(round(length)+1)*step
            elif token.startswith('['):
                self.error(section, key,
                           'inline arrays are not part of the strict language; use a relative @file.npy reference')
            else:
                value = np.asarray(complex(token) if complex_ok else float(token))
            value = np.asarray(value)
            if integer_arrays and token.startswith(('@', '[')) and value.dtype.kind not in 'iu':
                self.error(section, key, 'occupation arrays must have integer dtype')
            if value.dtype.kind not in ('iufc' if complex_ok else 'iuf') or not np.all(np.isfinite(value)):
                self.error(section, key, 'expected finite numeric ' + ('real/complex' if complex_ok else 'real') + ' data')
            if shape is not None and value.shape != shape:
                self.error(section, key, f'expected shape {shape}, got {value.shape}')
            if unit == 'nm':
                if np.any(value <= 0):
                    self.error(section, key, 'vacuum wavelength must be positive')
                normalized = factors[unit] / value
            else:
                normalized = value * factors[unit]
            self.units[f'{section}.{key}'] = {'input': unit, 'default': default_unit,
                'canonical': 'hartree' if kind in {'energy','carrier'} else
                             'bohr' if kind == 'geometry' else default_unit or 'dimensionless'}
            normalized = np.array(normalized, copy=True)
            if not np.all(np.isfinite(normalized)):
                self.error(section, key, 'unit conversion produced non-finite canonical values')
            normalized.setflags(write=False)
            return normalized
        except (OSError, ValueError, TypeError, BadZipFile, EOFError) as exc:
            if isinstance(exc, CalculationInputError):
                raise
            self.error(section, key, str(exc))

    def interval_quantity(self, section, key):
        raw=self.sections[section][key]
        match=re.fullmatch(r'integrate\(([^,]+),([^\)]+)\)\s*(\S+)',raw)
        if match is None:self.error(section,key,'expected integrate(lower,upper) with physical time units')
        values=np.array([float(self.quantity(section,key,'time',shape=(),expression=f'{match.group(j)} {match.group(3)}')) for j in (1,2)])
        if values[0]>=values[1]:self.error(section,key,'source-time bounds must be strictly increasing')
        return values

    def axis(self, section, key):
        raw = self.sections[section][key]
        if raw.startswith('integrate('):return 'integrate',self.interval_quantity(section,key)
        if raw.startswith('fixed '):
            mode, value, kind = 'fixed', raw[6:], 'time'
        elif raw.startswith('integrate '):
            mode, value, kind = 'integrate', raw[10:], 'time'
        elif raw.startswith('frequency '):
            mode, value, kind = 'frequency', raw[10:], 'energy'
        elif raw.startswith('scan('):
            mode, value, kind = 'scan', raw, 'time'
        else:
            self.error(section, key, 'expected a fixed scalar or scan(start, stop, step)')
        if mode == 'frequency' and not value.startswith('scan('):
            self.error(section, key, 'frequency output requires scan(start, stop, step)')
        values = self.quantity(section, key, kind, scan_ok=True, expression=value)
        if mode == 'fixed' and values.shape != ():
            self.error(section, key, 'fixed delay must be scalar')
        if mode != 'fixed' and not _ordered_output(values):
            self.error(section, key, 'output samples must be nonempty, one-dimensional and strictly monotone')
        pair = re.fullmatch(rf'({_NAME})\s*->\s*({_NAME})', key)
        relative_time_difference = pair is not None
        if mode == 'frequency' and np.any(values <= 0) and not relative_time_difference:
            self.error(section, key, 'ordinary optical output frequencies must be positive; signed internal Fourier axes are not output photon energies')
        return mode, values


@dataclass(frozen=True)
class IniCalculation:
    """Resolved input science; no molecular propagation occurs while loading."""
    source: Path
    pathways: tuple
    model: MolecularModel
    dynamics: DynamicsSpec
    experiment: Experiment
    axes: tuple
    boundaries: dict
    acquisition: str
    numerics: dict
    broadening: tuple | None
    band_grid: np.ndarray | None
    groups: tuple
    provenance: dict
    surface_diagnostics: dict
    output: Path
    output_format: str
    observations: tuple[str, ...] = ()
    symbolic_pathways: tuple = ()
    event_groups: tuple = ()
    signal_expression: object = None
    observation_polarizations: tuple = ()
    boundary_cases: tuple = ()
    parameter_axes: tuple = ()
    polarizations: tuple = ()

    def __post_init__(self):
        for name in ('boundaries', 'numerics', 'provenance', 'surface_diagnostics'):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def explain(self):
        return {'specification': SPECIFICATION_ID,
            'preset': self.provenance.get('preset'),
            'closure': 'projected_hilbert_amplitude' if self.acquisition in {'A','|A|2'} else 'liouville_response',
            'state_graph': self.provenance.get('declared_state_graph', sorted({
                tuple(sorted((block.source_surface, block.target_surface)))
                for block in self.model.properties.values()})),
            'pathway_count': len(self.pathways),
            'source': str(self.source), 'science_identity': self.provenance['science_identity'],
            'software_source_sha256': self.provenance['source_python_sha256'],
            'surfaces': self.surface_diagnostics,
            'coordinate_convention': 'Q_surface = J Q_initial - displacement (backend); K = -displacement in Q_surface = J Q_initial + K',
            'initial_state': 'pure vibrational vacuum for responses; explicit occupations for amplitudes',
            'dipoles': [{'internal_operator': name, 'source_surface': block.source_surface,
                'target_surface': block.target_surface,
                'expansion_at': block.convention_metadata['expansion_at'],
                'coordinate_reference': block.coordinate_reference,
                'property_polynomial_order': block.maximum_polynomial_degree}
                for name, block in self.model.properties.items()],
            'channels': [{'signature': signature, 'pathways': [self.pathways[i][0] for i in indices]}
                         for signature, indices in self.groups],
            'pathways': [{'name': name, 'source': path.source,
                          'actions': [step.use.side for step in path.steps],
                          'directed_properties': [step.use.property_name for step in path.steps]}
                         for name, path in self.pathways],
            'acquisition': self.acquisition,
            'signal': self.provenance.get('signal', self.acquisition),
            'output': {'file': str(self.output), 'format': self.output_format},
            'axes': [axis.as_dict() for axis in self.axes],
            'numerics': self.numerics, 'units': self.provenance['units'],
            'limitations': ['finite-pulse experimental-delay Fourier execution requires a validated field contraction',
                'projected workers is a maximum scheduling budget; shared tensor batches execute serially',
                'normalized optical field scaling is not an absolute laboratory intensity']}


def _surface_expansions(source, reference, masses):
    """Resolve each expansion independently, in the initial surface's frame."""
    surfaces = {}
    models = {}
    shape = (len(masses), 3)
    shapes = dict(energy=(), geometry=shape, gradient=shape, hessian=(3*len(masses),)*2)
    names = [section[8:] for section in source.sections if section.startswith('surface.')]
    if reference not in names:
        source.error('calculation', 'pathway', f'unknown initial surface {reference!r}')
    names.remove(reference)
    for name in [reference, *names]:
        section = 'surface.' + name
        required = {'energy', 'geometry', 'hessian'} if name == reference else {'energy'}
        values = source.keys(section, set(shapes) | {'population_decay'}, required)
        data = {key: source.quantity(section, key, key, shape=size)
                for key, size in shapes.items() if key in values}
        if name == reference:
            kind = 'reference'
        else:
            origin = surfaces[reference]['geometry']
            data.setdefault('geometry', origin)
            center = origin - np.average(origin, axis=0, weights=masses)
            aligned, _ = align_cartesian_geometry(data['geometry'], center, masses)
            same = np.allclose(aligned, center, rtol=0, atol=1e-9)
            if 'hessian' in data:
                kind = 'VH' if same and 'gradient' in data else 'AH'
            elif same and 'gradient' in data:
                kind = 'VG'
            elif 'gradient' in data and np.any(data['gradient']):
                kind = 'displaced gradient (reference Hessian)'
            else:
                kind = 'AS'
        if 'hessian' not in data and source.mode_mixing.get(name):
            source.error(section, 'mode_mixing', 'mode mixing requires a Hessian for this surface')
        data.setdefault('gradient', np.zeros(shape))
        data.setdefault('hessian', None)
        surfaces[name] = data
        models[name] = kind
    return surfaces, models


def _molecular_surfaces(source, reference, *, diagnostic_detail=False):
    """Convert Cartesian expansions into one common harmonic coordinate frame."""
    source.keys('molecule', {'masses'}, {'masses'})
    masses = np.asarray(source.sections['molecule']['masses'])
    if masses.ndim != 1 or not len(masses) or np.any(masses <= 0):
        source.error('molecule', 'masses', 'expected a nonempty vector of positive atomic masses')
    surfaces, models = _surface_expansions(source, reference, masses)
    try:
        if source.internal_coordinate_options is None:
            if source.reduction_spec is None:
                frames, root = preprocess_surfaces(surfaces, masses, reference)
            else:
                from .cartesian_harmonic import prepare_projected_surfaces
                frames, root = prepare_projected_surfaces(surfaces, masses, reference, source.reduction_spec, diagnostic_detail=diagnostic_detail)
        else:
            from .internal_coordinates.preparation import preprocess_internal_surfaces
            options = source.internal_coordinate_options
            frames, root = preprocess_internal_surfaces(surfaces, masses, reference,
                source.nuclear_provenance['atomic_numbers'],
                coordinate_policy=options.get('coordinates.internal.policy', 'conventional'),
                chart_reference=options.get('coordinates.internal.reference', 'initial'),
                reduction_spec=source.reduction_spec, diagnostic_detail=diagnostic_detail)
    except (ValueError, ArithmeticError, ImportError, np.linalg.LinAlgError) as exc:
        if source.reduction_spec is not None:
            source.error('surface.'+reference, 'modes.exclude', str(exc))
        source.error('molecule', 'masses', str(exc))
    ref = frames[reference]
    model_surfaces = {}
    for name, frame in frames.items():
        frame.diagnostics['harmonic_model'] = models[name]
        arrays = {'frequencies': frame.frequencies, 'energy': np.array(frame.energy),
                  'displacement': np.zeros(len(frame.frequencies))}
        metadata = {'units': 'hartree'}
        if name != reference:
            try:
                shared = surfaces[name]['hessian'] is None
                if shared and not hasattr(frame, 'duschinsky'):
                    displacement = ref.modes.T @ (root * (frame.minimum - ref.minimum).ravel())
                elif hasattr(frame, 'duschinsky'):
                    rotation, displacement = frame.duschinsky, frame.displacement
                else:
                    rotation, displacement = relative_harmonic_map(ref, frame, root)
            except ValueError as exc:
                source.error('surface.'+name, 'geometry', str(exc))
            if shared:
                arrays['frequencies'] = ref.frequencies
                if source.reduction_spec is not None:
                    displacement = np.linalg.solve(rotation, displacement)
            arrays['displacement'] = displacement
            if not shared and source.mode_mixing.get(name, True):
                arrays['duschinsky'] = rotation
                metadata.update(reference=reference, coordinate_structure='general_linear')
        frame.diagnostics['mode_mixing'] = 'duschinsky' in arrays
        for value in arrays.values():
            value.setflags(write=False)
        model_surfaces[name] = SurfaceData(name, arrays, metadata)
    return frames, root, model_surfaces


def _molecular_transitions(source, frames, root, reference):
    """Translate and project directed Hermitian dipoles and coherence rates."""
    ref = frames[reference]
    transitions, rates = {}, []
    for section in source.sections:
        if not section.startswith('transition.'):
            continue
        _, a, b = section.split('.')
        derivative_keys = {key for key in source.sections[section]
                           if re.fullmatch(r'mu\.derivative\.([1-9][0-9]*)', key)}
        source.keys(section, {'mu', 'at', 'dephasing'} | derivative_keys, {'mu'})
        if a not in frames or b not in frames:
            source.error(section, '', 'transition surfaces must be declared')
        pair = frozenset((a, b))
        if pair in transitions:
            source.error(section, '', 'duplicate Hermitian transition pair; declare one orientation only')
        at = source.sections[section].get('at', a)
        if at not in frames:
            source.error(section, 'at', 'property expansion surface must be declared')
        rotation=frames[at].rotation;expansion_geometry=frames[at].reference_geometry
        imported_geometry=source.transition_reference_geometries.get(section)
        if imported_geometry is not None:
            masses=root.reshape(-1,3)[:,0]**2
            expansion_geometry,rotation=align_cartesian_geometry(imported_geometry,ref.reference_geometry,masses)
            matches = [name for name, frame in frames.items()
                       if np.allclose(expansion_geometry, frame.reference_geometry, rtol=0, atol=1e-9)]
            if 'at' in source.sections[section]:
                if at not in matches:
                    source.error(section, 'at', 'declared expansion surface conflicts with the source property geometry')
            elif matches:
                # Coincident surfaces have the same local geometry. Prefer the
                # transition endpoints over unrelated surfaces at that geometry.
                at = next((name for name in (a, b) if name in matches), matches[0])
            elif source.internal_coordinate_options is not None:
                source.error(section, 'source', 'internal coordinates require the transition geometry to match a surface geometry')
        mu = source.quantity(section, 'mu', 'dipole', shape=(3,), complex_ok=True) @ rotation
        coefficients = {0: mu}
        # Raw Cartesian Taylor derivatives are converted explicitly into
        # coefficients (D^(d)/d!) in the common reference normal coordinates.
        # An augmented affine map retains all shift-induced lower degrees.
        cartesian_rotation = np.kron(np.eye(len(ref.minimum)), rotation)
        if source.internal_coordinate_options is None:
            offset = (ref.minimum-expansion_geometry).ravel()
            mode_map = ref.modes / root[:, None]
        else:
            # A Cartesian property expanded at a different endpoint must use
            # that endpoint's tangent map, composed with the general J.
            offset = frames[at].property_offset
            mode_map = frames[at].property_modes
        nonlinear=getattr(frames[at],'property_coordinate_map',None)
        diagnostic_source = getattr(frames[at], 'diagnostic_source', None)
        original_cartesian_coefficients = {0: mu} if diagnostic_source is not None else None
        if nonlinear is not None:
            from .molecular.reduction.properties import transform_polynomial
            from math import factorial
            raw_coefficients={0:mu}
            for key in sorted(derivative_keys):
                degree=int(key.rsplit('.',1)[1])
                cart=source.quantity(section,key,f'derivative.{degree}',shape=(3,)+(len(root),)*degree,complex_ok=True)
                raw_coefficients[degree]=np.tensordot(rotation.T,cart,axes=(1,0))/factorial(degree)
            original_cartesian_coefficients = raw_coefficients
            # Taylor truncation is at the frozen reference point, before the
            # final harmonic stationary rebase. Do not truncate after rebasing.
            local_coefficients=nonlinear.pullback(raw_coefficients,1,output_rotation=cartesian_rotation)
            coefficients=transform_polynomial(local_coefficients,frames[at].property_rebase_matrix,
                frames[at].property_rebase_offset,1)
        else:
            affine = np.column_stack((cartesian_rotation @ offset,
                                      cartesian_rotation @ mode_map))
            from itertools import product
            from math import factorial
            for key in sorted(derivative_keys):
                degree = int(key.rsplit('.', 1)[1])
                cart = source.quantity(section, key, f'derivative.{degree}',
                    shape=(3,) + (len(root),)*degree, complex_ok=True)
                transformed = np.tensordot(rotation.T, cart, axes=(1,0)) / factorial(degree)
                if original_cartesian_coefficients is not None:
                    original_cartesian_coefficients[degree] = transformed
                for axis in range(1, degree+1):
                    transformed = np.moveaxis(np.tensordot(transformed, affine, axes=(axis,0)), -1, axis)
                for selected in product((False,True), repeat=degree):
                    order = sum(selected)
                    term = transformed[(slice(None),) + tuple(slice(1,None) if x else 0 for x in selected)]
                    coefficients[order] = coefficients.get(order,0) + term
        if diagnostic_source is not None:
            from .molecular.reduction.diagnostics import property_diagnostics
            from .molecular.reduction.properties import compose_polynomial, transform_polynomial
            original = diagnostic_source['local']
            if derivative_keys:
                raw = original_cartesian_coefficients
                if 'coordinate_polynomial' in original:
                    full_map = {d: np.tensordot(cartesian_rotation, c, axes=(1, 0))
                        for d, c in original['coordinate_polynomial'].items()}
                    full_coefficients = compose_polynomial(raw, full_map, 1)
                else:
                    full_coefficients = transform_polynomial(raw, cartesian_rotation @ original['map'],
                        cartesian_rotation @ ((ref.reference_geometry-expansion_geometry).ravel()
                            if source.internal_coordinate_options is None else original['offset']), 1)
            else:
                full_coefficients = None
            record = property_diagnostics(full_coefficients, 1, diagnostic_source['tangent'],
                reference_metric=diagnostic_source['model'].surfaces[reference].kinetic_metric,
                detail=diagnostic_source['detail'])
            record.update(property_kind='electric_dipole', source_surface=a, target_surface=b,
                units='electric dipole atomic units', expansion_frame=at,
                coordinate_frame='original common reference chart, frozen origin before reduction/recentering')
            frames[reference].diagnostics['reduction']['diagnostics']['properties'][section] = record
        transitions[pair] = (a, b, coefficients, 'source:'+section if imported_geometry is not None else at)
        if 'dephasing' in source.sections[section]:
            if a == b:
                source.error(section, 'dephasing', 'diagonal dipoles do not define cross-surface dephasing')
            rate = source.quantity(section, 'dephasing', 'energy', shape=())
            if rate < 0:
                source.error(section, 'dephasing', 'dephasing must be nonnegative')
            rates.append(PropagationDephasing(a, b, float(rate), symmetric=True))
    return transitions, rates


def _surface_population_rates(source):
    """Bind optional population survival independently of harmonic surfaces."""
    rates = []
    for section, values in source.sections.items():
        if not section.startswith('surface.') or 'population_decay' not in values:
            continue
        rate = float(source.quantity(section, 'population_decay', 'energy', shape=()))
        if not np.isfinite(rate) or rate < 0:
            source.error(section, 'population_decay', 'population_decay must be finite and nonnegative')
        # Projected transforms distinguish an explicit zero from an absent rate.
        state = section.split('.', 1)[1]
        rates.append(PropagationDephasing(state, state, rate))
    return rates


def _resolve_pathways(source, parsed, amplitude, frames, transitions, reference, rates):
    """Resolve each vertex from adjacent states, preserving compiler coefficients."""
    properties, paths, signatures, seen, required_fields = {}, [], [], set(), set()

    def resolve(a, b, label, slot):
        if a not in frames or b not in frames:
            source.error('pathways', label, 'path names an undeclared electronic surface')
        transition = transitions.get(frozenset((a, b)))
        if transition is None:
            source.error('pathways', label, f'missing transition for {a}/{b}')
        first, second, coefficients, at = transition
        reverse = (a, b) != (first, second)
        values = {degree: value.conj() if reverse else value for degree, value in coefficients.items()}
        for value in values.values():
            value.setflags(write=False)
        # Optical slots belong to vertices, not property names or field names.
        key = 'mu_' + semantic_digest((a, b, slot))[:20]
        properties[key] = PropertyBlock('electric_dipole', a, b, (f'opt{slot}',),
            values, reference, units='au', convention_metadata={'hermitian': True, 'expansion_at': at})
        return key

    for name, spec in parsed:
        if not amplitude and (spec.steps[0].before != (reference, reference)):
            source.error('pathways', name, 'ordinary responses require one common initial electronic population and its vibrational vacuum')
        steps, counts = [], {}
        for index, step in enumerate(spec.steps):
            use = step.use
            if amplitude:
                a, b, side = step.before.surface, step.after.surface, None
                if len(use.fields) > 1:
                    source.error('pathways', name, 'mu has at most one applied electric field')
            else:
                if use.observation is None and (len(use.fields) != 1 or use.fields[0].sign is None):
                    source.error('pathways', name, 'driven response vertices need exactly one signed field+ or field-')
                if use.observation is not None and use.fields:
                    source.error('pathways', name, 'field-free observation cannot consume a classical field')
                changed = (step.before[0] != step.after[0], step.before[1] != step.after[1])
                if changed == (True, False):
                    a, b, side = step.before[0], step.after[0], 'ket'
                elif changed == (False, True):
                    a, b, side = step.after[1], step.before[1], 'bra'
                else:
                    source.error('pathways', name, 'both sides change in one vertex' if all(changed) else
                                 'diagonal commutator expansion is not validated; an unchanged state does not select one branch')
            key = resolve(a, b, name, index)
            steps.append(replace(step, use=PropertyUse(key, use.fields, side, use.observation)))
            for field in use.fields:
                if not re.fullmatch(_NAME, field.name):
                    source.error('pathways', name, 'invalid physical field identifier')
                required_fields.add(field.name)
                counts[field.name] = counts.get(field.name, 0) + (field.sign or 1)
        readout = None
        if spec.readout is not None:
            if spec.readout.fields:
                source.error('pathways', name, 'readout mu does not consume a driving field in v2.0')
            a, b = spec.steps[-1].after
            readout = PropertyUse(resolve(a, b, name, len(steps)), observation=spec.readout.observation)
        resolved = replace(spec, steps=tuple(steps), readout=readout,
                           mode='amplitude' if amplitude else 'exact')
        if resolved.semantic_hash in seen:
            source.error('pathways', name, 'duplicate physical history would double-count a response')
        seen.add(resolved.semantic_hash)
        paths.append((name, resolved))
        signature = tuple(sorted((field, count) for field, count in counts.items() if count))
        signatures.append(signature)
    dynamics = DynamicsSpec(tuple(rates))
    from .spectroscopy.prepare import zero_pathway_property
    zero_properties = {name for name, block in properties.items() if block.is_identically_zero}
    for name, spec in paths:
        if zero_pathway_property(spec, properties, zero_properties) is not None:
            continue  # An exact zero has no propagation or decay requirement.
        if amplitude:
            # Amplitudes resolve rates relative to the initial state during
            # preparation. A finite time interval needs no implicit lifetime.
            continue
        for step in spec.steps:
            try:
                dynamics.decay_rate(*step.after, require_coherence=True)
            except CalculationBundleError as exc:
                source.error('pathways', name, str(exc))
    return properties, paths, signatures, required_fields, dynamics


def load_calculation_ini(path, *, reduction_diagnostic_detail=False):
    """Parse all v2.0 keys and resolve Cartesian, transition, and path semantics."""
    source = _Input(path)
    calculation = source.keys('calculation', {'pathway', 'acquisition'}, {'acquisition'})
    if 'pathways' not in source.sections:
        source.error('pathways', '', 'automatic interaction lowering produced no pathways')
    texts = {'pathway': calculation['pathway']} if 'pathway' in calculation else source.sections['pathways']
    acquisition = calculation['acquisition']
    if acquisition not in {'A', '|A|2', 'P', 'E', '|E|2', 'Abs', 'dI', 'C'}:
        source.error('calculation', 'acquisition', 'unsupported acquisition; use A, |A|2, P, E, |E|2, Abs, or dI without modifiers')
    parsed = []
    for name, text in texts.items():
        section = 'calculation' if 'pathway' in calculation else 'pathways'
        if not re.fullmatch(_NAME, name):
            source.error(section, name, 'invalid pathway identifier')
        try:
            spec = _canonical_event_path(source, text,
                {name for group in source.event_groups for name, _ in group
                 if name not in source.observations},
                getattr(source, 'pathway_terminals', {}).get(name))
        except ValueError as exc:
            source.error(section, name, str(exc))
        parsed.append((name, spec))
    closures = {spec.closure for _, spec in parsed}
    if len(closures) > 1:
        source.error('pathways', '', 'amplitude and response closures cannot be mixed')
    amplitude = source.endpoint_names is not None
    if amplitude and acquisition not in {'A', '|A|2'}:
        source.error('calculation', 'acquisition', 'projected amplitudes require A or |A|2')
    if not amplitude and acquisition in {'A', '|A|2'}:
        source.error('calculation', 'acquisition', 'response closure requires P, E, |E|2, Abs, or dI')
    initial = parsed[0][1].steps[0].before if parsed else (source.initial_state, source.initial_state)
    reference = initial.surface if amplitude and parsed else source.initial_state if amplitude else initial[0]
    frames, root, model_surfaces = _molecular_surfaces(source, reference, diagnostic_detail=reduction_diagnostic_detail)
    ref = frames[reference]
    transitions, rates = _molecular_transitions(source, frames, root, reference)
    rates.extend(_surface_population_rates(source))
    properties, paths, signatures, required_fields, dynamics = _resolve_pathways(
        source, parsed, amplitude, frames, transitions, reference, rates)
    model = MolecularModel(model_surfaces, properties, source.path,
        semantic_digest(_numeric_identity({'surfaces': {n: dict(s.arrays) for n,s in model_surfaces.items()},
                         'properties': {n: {'source': p.source_surface, 'target': p.target_surface,
                             'slots': p.optical_tensor_slots,
                             'coefficients': {str(k):v for k,v in p.polynomial_coefficients.items()},
                             'reference': p.coordinate_reference} for n,p in properties.items()}})))
    if source.reduction_spec is not None:
        from .molecular.reduction.diagnostics import physical_metadata
        reduction = frames[reference].diagnostics['reduction']
        model = replace(model, reduction_metadata=reduction,
            semantic_hash=semantic_digest((model.semantic_hash, physical_metadata(reduction))))
    required_fields = {name for group in source.event_groups for name, _ in group
                       if name not in source.observations}
    experiment, carrier_axes = _experiment(source, required_fields, amplitude)
    uses_signal_reference = getattr(getattr(source, 'signal_expression', None), 'reference', None) is not None
    if acquisition != 'dI' and not uses_signal_reference and experiment.detector.local_oscillator is not None:
        source.error('experiment', 'detector.local_oscillator', 'a declared detector LO is consumed only by dI in v2.0')
    axes = list(carrier_axes)
    for key in source.sections.get('coordinates', {}):
        mode, values = source.axis('coordinates', key)
        if key=='detector_time':
            coordinate,label=ObservationTime(),'detector_time'
        elif key == 'detector':
            if mode != 'frequency':
                source.error('coordinates', key, 'detector coordinate requires response frequency output')
            coordinate, label = FrequencyCoordinate(ObservationTime()), 'detector_frequency'
        else:
            match = re.fullmatch(rf'({_NAME})\s*->\s*({_NAME})', key)
            if not match or any(field not in experiment.fields and field not in source.observations for field in match.groups()):
                source.error('coordinates', key, 'expected a difference of declared physical fields: A -> B')
            a, b = match.groups()
            if a == b:
                source.error('coordinates', key, 'a pulse-center coordinate requires distinct physical fields')
            def event_coordinate(name):
                return EventTime(name) if name in source.observations else FieldTime(name)
            coordinate = DifferenceCoordinate(event_coordinate(b), event_coordinate(a))
            if mode == 'frequency':
                coordinate = FrequencyCoordinate(coordinate)
            label = f'{a}_to_{b}'
        public_name = (source.terminal_observation if key == 'detector' else
                       '-'.join(reversed(re.split(r'\s*->\s*', key))))
        axes.append(AxisRequest(coordinate, 'transform' if mode == 'frequency' else mode,
            float(values) if values.shape == () else tuple(values),
            'hartree' if mode == 'frequency' else 'au', label,
            lineshape=source.coordinate_lineshapes.get(public_name)))
    # Validate declared relations even for exact-zero pathway sectors. This
    # checks consistency, not whether unspecified interaction times need pins.
    from .spectroscopy.event_time_binding import validate_time_differences
    try:validate_time_differences(axes)
    except ValueError as exc:source.error('coordinates', '', str(exc))
    # Connectivity of distinct finite-pulse centers, modulo one common gauge.
    finite = {n for n,f in experiment.fields.items() if f.profile == 'gaussian'}
    adjacency = {n: set() for n in experiment.fields}
    for axis in axes:
        c = (axis.coordinate.source if isinstance(axis.coordinate, FrequencyCoordinate)
             else axis.coordinate)
        if isinstance(c, DifferenceCoordinate) and isinstance(c.left, FieldTime) and isinstance(c.right, FieldTime):
            if c.left.field in adjacency and c.right.field in adjacency:
                adjacency[c.left.field].add(c.right.field)
                adjacency[c.right.field].add(c.left.field)
    visited, pending = set(), list(finite)[:1]
    while pending:
        n = pending.pop()
        if n not in visited:
            visited.add(n); pending.extend(adjacency[n])
    if finite and not finite.issubset(visited) and not source.observations:
        source.error('coordinates', '', 'distinct finite pulses require connected relative center delays; coincidence is not assumed')
    # Preserve distinct physical input channels even when their net optical
    # signatures cancel to the same value. Identical occurrence multisets can
    # still interfere across their allowed chronological histories.
    occurrence_words=[tuple(sorted((f.name,f.sign) for step in path.steps for f in step.use.fields)) for _,path in paths]
    declared_words=[tuple(sorted((name,sign) for name,sign in channel if name not in source.observations)) for channel in source.event_groups]
    def net(word):
        counts={}
        for name,sign in word:counts[name]=counts.get(name,0)+sign
        return tuple(sorted((name,count) for name,count in counts.items() if count))
    variants={signature:{word for word in declared_words if net(word)==signature} for signature in map(net,declared_words)}
    if source.observations:
        signatures=[word if len(variants[signature])>1 else signature for signature,word in zip(signatures,occurrence_words,strict=True)]
    channel_signatures=list(dict.fromkeys(signatures))
    for word in declared_words:
        signature=word if source.observations and len(variants[net(word)])>1 else net(word)
        if signature not in channel_signatures:channel_signatures.append(signature)
    groups = tuple((signature, tuple(i for i,s in enumerate(signatures) if s == signature))
                   for signature in channel_signatures)
    for signature, indices in groups:
        attributes = {(path.closure, len(path.steps),
                       path.steps[0].before) for i in indices for _,path in (paths[i],)}
        if indices and len(attributes) != 1:
            source.error('pathways', '', f'signature {signature} contains incompatible initial or response-order contracts')
    if acquisition in {'E', '|E|2', 'Abs', 'dI'} and len(groups) != 1:
        source.error('calculation', 'acquisition', 'this measurement requires one compatible optical channel; use P for separate complex channels')
    if acquisition == 'Abs' and any(len(spec.steps) != 1 for _,spec in paths):
        source.error('calculation', 'acquisition', 'Abs is a linear field-polarization absorption operation, not a nonlinear absorptive reconstruction')
    if acquisition == 'dI':
        lo = experiment.detector.local_oscillator
        if lo is None or groups[0][0] != ((lo, 1),):
            source.error('experiment', 'detector.local_oscillator', 'dI needs a declared LO matching the reduced +1 physical field signature')
        if not np.allclose(experiment.fields[lo].wavevector, experiment.detector.wavevector, atol=1e-14, rtol=0):
            source.error('experiment', 'detector.local_oscillator', 'heterodyne LO and detector must define the same outgoing propagation mode')
    boundaries, broadening, band_grid = (_amplitudes(source, len(ref.frequencies))
                                        if amplitude else ({}, None, None))
    numerics = _numerics(source, amplitude)
    if source.molecular_cache is not None:
        cache_path=Path(source.molecular_cache)
        if cache_path.suffix != '.npz':source.error('numerics','molecular_cache','molecular cache must be an NPZ file')
        numerics['molecular_cache']=str((source.path.parent/cache_path).resolve())
    transformed_labels={a.label for a in axes if isinstance(a.coordinate,FrequencyCoordinate)}
    for label in numerics.get('delay_domains',{}):
        if label not in transformed_labels:
            source.error('numerics','',f'source-time domain {label} has no declared Fourier delay coordinate')
    out = source.keys('output', {'file', 'format'})
    output_format = out.get('format', 'csv')
    if output_format not in {'csv', 'npz'}:
        source.error('output', 'format', 'output format must be csv or npz')
    output = Path(out.get('file', f'result.{output_format}'))
    if output.suffix.lower() == '.md':
        source.error('output', 'file', '.md is reserved for the mandatory pathway companion')
    if not output.is_absolute():
        output = source.path.parent / output
    if numerics.get('molecular_cache')==str(output.resolve()):
        source.error('numerics','molecular_cache','molecular cache and measured output must use different files')
    provenance = {'specification': SPECIFICATION_ID, 'preset': source.preset,
        'terminal_observation': source.terminal_observation, 'endpoint_names': source.endpoint_names,
        'single_terminal_frequency_convention':source.single_terminal_frequency_convention,
        'initial_surface': reference,
        'nuclear_system': source.nuclear_provenance, 'parameter_provenance': source.parameter_provenance,
        'structural_identity': source.structural_identity,
        'source_ini': source.text,
        'output_coordinate_order': getattr(source, 'output_coordinate_order', ()),
        'array_sha256': source.references, 'units': source.units,
        'input_locations': {f'{section}.{key}': line for (section,key),line in source.locations.items()},
        'source_python_sha256': _source_hash(),
        'science_identity': semantic_digest(_numeric_identity({'specification':SPECIFICATION_ID,'model': model.semantic_hash, 'dynamics': dynamics.semantic_hash,
            'experiment': experiment.semantic_hash, 'paths': [s.semantic_hash for _,s in paths],
            'axes': [a.as_dict() for a in axes], 'boundaries': boundaries,
            'boundary_cases': getattr(source,'boundary_cases',()),
            'acquisition': acquisition, 'broadening': broadening, 'band_grid': band_grid,
            'numerics': {k:v for k,v in numerics.items() if k not in {'workers','molecular_cache'}}}))}
    if source.parameter_axes:
        provenance['parameter_axes'] = [a.as_dict() for a in source.parameter_axes]
        provenance['science_identity'] = semantic_digest((provenance['science_identity'], provenance['parameter_axes']))
    if source.reduction_spec is not None:
        provenance['molecular_reduction'] = dict(model.reduction_metadata)
    if source.observations:
        provenance['science_identity'] = semantic_digest(_numeric_identity((
            provenance['science_identity'], source.initial_state, source.event_groups,
            [(tuple(sorted(edge)), {str(k): v for k, v in item[2].items()})
             for edge, item in sorted(transitions.items(), key=lambda item: sorted(item[0]))])))
        provenance['observation_events'] = tuple(sorted(source.observations))
        provenance['declared_state_graph'] = sorted(tuple(sorted(edge)) for edge in transitions)
    expression = getattr(source, 'signal_expression', None)
    projections = getattr(source, 'observation_polarizations', ())
    if expression is not None or projections:
        from .acquisition.signals import signal_text
        provenance['signal'] = signal_text(expression) if expression is not None else 'C'
        provenance['observation_polarizations'] = {
            n: [[float(z.real), float(z.imag)] for z in vector] for n, vector in projections}
        from .acquisition.signals import (Expectation, Operator, SignalTransform,
            quantum_result)
        result = quantum_result(expression) if expression is not None else None
        changes_observable = (isinstance(result, Expectation) and
            (Operator.E in result.operators or isinstance(expression, SignalTransform)))
        if projections or changes_observable:
            provenance['science_identity'] = semantic_digest(_numeric_identity((
                provenance['science_identity'], provenance['signal'], projections)))
    if source.observations:
        provenance['correlation_frame'] = 'laboratory'
        provenance['orientation_average'] = (('quadratic SO(3)' if isinstance(expression,SignalTransform) and expression.operation=='abs2' else 'coherent SO(3)') if experiment.orientation_distribution == 'isotropic' else 'none')
        if experiment.orientation_distribution == 'isotropic':
            provenance['science_identity'] = semantic_digest((provenance['science_identity'], provenance['orientation_average']))
    provenance['output_declared'] = 'file' in source.sections['output']
    request = Request(boundaries, tuple(axes), provenance='strict INI v2.0')
    symbolic_pathways = []
    for name, spec in paths:
        try:
            compiled = spec.compile(model, None if source.observations and not amplitude else experiment, request,
                                    boundaries=boundaries)
            if not amplitude:
                symbolic_pathways.append(compiled.symbolic_ir.channels[0].pathways[0])
            if not amplitude and len(compiled.symbolic_ir.channels[0].pathways) != 1:
                source.error('pathways', name, 'state sequence does not select one exact commutator history')
        except (ValueError, SpectroscopyError) as exc:
            source.error('pathways', name, str(exc))
    known_paths = {name for name, _ in paths} | {str(p.pathway_id) for p in symbolic_pathways}
    for selector in numerics.get('quadrature', {}):
        if selector.startswith('pathway.'):
            identity = selector.split('.', 2)[1]
            if identity not in known_paths:
                source.error('numerics', 'quadrature.'+selector, 'unknown pathway selector; available: '+', '.join(sorted(known_paths)))
    if source.polarizations:
        provenance['science_identity'] = semantic_digest((provenance['science_identity'], source.polarizations))
    return IniCalculation(source.path, tuple(paths), model, dynamics, experiment,
        tuple(axes), boundaries, acquisition, numerics, broadening, band_grid,
        groups, provenance, {n:dict(f.diagnostics, frequencies_au=model_surfaces[n].arrays['frequencies'].tolist())
                            for n,f in frames.items()}, output, output_format,
        (() if amplitude or source.single_terminal_response else tuple(sorted(source.observations))), tuple(symbolic_pathways), source.event_groups,
        expression, projections,
        getattr(source,'boundary_cases',()), source.parameter_axes, source.polarizations)


def _experiment(source, required_fields, amplitude):
    values = source.sections['experiment']
    suffixes = {'frequency', 'profile', 'width', 'polarization', 'direction', 'phase', 'amplitude'}
    names = []
    for key in values:
        if key == 'orientation' or key in {'detector.polarization', 'detector.direction', 'detector.local_oscillator'}:
            continue
        parts = key.split('.')
        if len(parts) != 2 or not re.fullmatch(_NAME, parts[0]) or parts[0] == 'detector' or parts[1] not in suffixes:
            source.error('experiment', key, 'unknown field/detector key in v2.0')
        if parts[0] not in names:
            names.append(parts[0])
    lo = values.get('detector.local_oscillator')
    if lo is not None and lo not in names:
        source.error('experiment', 'detector.local_oscillator', 'reference must name a declared field')
    if set(names) != required_fields | ({lo} if lo else set()):
        source.error('experiment', '', f'missing or unused fields; required={sorted(required_fields)}, declared={sorted(names)}')
    orientation = values.get('orientation', 'isotropic')
    if orientation not in {'isotropic', 'oriented'}:
        source.error('experiment', 'orientation', 'orientation must be isotropic or oriented')
    fields, axes = {}, []
    for name in names:
        for suffix in ('frequency', 'polarization', 'direction'):
            if f'{name}.{suffix}' not in values:
                source.error('experiment', f'{name}.{suffix}', 'required field setting is missing')
        key = f'{name}.frequency'
        raw_frequency = values[key]
        if str(raw_frequency).strip().startswith('scan('):
            source.error('experiment', key,
                         'scan() is reserved for coordinates.*; optical carriers are fixed scalars in v2.0')
        frequency = source.quantity('experiment', key, 'carrier',
                                    expression=raw_frequency)
        if frequency.ndim > 1 or np.any(frequency <= 0):
            source.error('experiment', f'{name}.frequency', 'carrier must be a positive scalar')
        if frequency.ndim == 1:
            source.error('experiment', f'{name}.frequency',
                         'optical carrier frequency must be a scalar in v2.0')
        profile = values.get(f'{name}.profile', 'monochromatic' if amplitude else None)
        if f'{name}.profile' in values and profile not in {'gaussian', 'impulsive', 'monochromatic'}:
            source.error('experiment', f'{name}.profile', 'field profile must be gaussian, impulsive, or monochromatic')
        if profile not in {'monochromatic', 'gaussian', 'impulsive'}:
            source.error('experiment', f'{name}.profile', 'field profile must be Gaussian, impulsive or CW')
        if profile != 'gaussian' and f'{name}.width' in values:
            source.error('experiment', f'{name}.width', 'width is consumed only by a Gaussian pulse')
        width = float(source.quantity('experiment', f'{name}.width', 'time', shape=())) if profile == 'gaussian' else None
        if width is not None and width <= 0:
            source.error('experiment', f'{name}.width', 'Gaussian amplitude sigma must be positive')
        pol = values[f'{name}.polarization']
        if pol not in {'X', 'Y', 'Z', 'R', 'L'}:
            source.error('experiment', f'{name}.polarization', 'incoming polarization must be X/Y/Z/R/L')
        try:
            direction = direction_vector(values[f'{name}.direction'])
            polarization = polarization_state(pol, direction)
        except ValueError as exc:
            source.error('experiment', f'{name}.polarization', str(exc))
        phase = float(source.quantity('experiment', f'{name}.phase', 'phase', shape=(), default='0'))
        strength = complex(source.quantity('experiment', f'{name}.amplitude', 'number', shape=(), default='1',complex_ok=True))
        fields[name] = Field(float(frequency.flat[0]), center=0. if name == names[0] else None,
            polarization=polarization, wavevector=direction, phase=phase,
            amplitude=strength, profile=profile, width=width)
    if 'detector.polarization' not in values:
        source.error('experiment', 'detector.polarization',
                     'acquisition readout polarization is required')
    if values['detector.polarization'] not in {'X', 'Y', 'Z', 'R', 'L', 'U', 'free'}:
        source.error('experiment', 'detector.polarization', 'detector polarization must be X/Y/Z/R/L/U')
    try:
        direction = direction_vector(values.get('detector.direction'))
        from .spectroscopy.optical_polarization import PolarizationState
        polarization = (PolarizationState('free') if values['detector.polarization']=='free' else polarization_state(values['detector.polarization'], direction, role='detector'))
    except ValueError as exc:
        source.error('experiment', 'detector.polarization', str(exc))
    return Experiment(fields, detector=Detector(polarization, direction, local_oscillator=lo,geometry={'observation_polarizations':dict(source.observation_polarizations)}),
        orientation_distribution=orientation), axes


def _amplitudes(source, modes):
    from .vibrational_selectors import occupation_classes, occupation_pairs
    start,finish=source.endpoint_names
    try:
        initials=occupation_classes(source.sections['amplitudes'][start])
        finals=occupation_classes(source.sections['amplitudes'][finish])
        cases={}
        for surface,i in initials:
            if surface is not None and surface!=source.initial_state:
                raise ValueError('initial electronic qualifier contradicts initial projector')
            for final,f in finals:
                for before,after in occupation_pairs(i,f,modes):
                    key=(before,final)
                    rows=cases.setdefault(key,[])
                    if after not in rows:rows.append(after)
    except ValueError as exc:source.error('experiment','interactions.amplitudes',str(exc))
    source.boundary_cases=tuple((before,final,tuple(rows)) for (before,final),rows in cases.items())
    broadening=None;grid=None
    values=source.sections['amplitudes']
    if 'broadening' in values:
        import re
        match=re.fullmatch(r'lorentzian\(hwhm=(.+)\)',values['broadening'])
        width=float(source.quantity('amplitudes','broadening','energy',shape=(),expression=match[1]))
        if width<=0:source.error('experiment','signal.broadening.hwhm','HWHM must be positive')
        broadening=('lorentzian',width)
        grid=source.quantity('amplitudes','spectrum','energy',scan_ok=True)
    first=source.boundary_cases[0]
    return {start:first[0],finish:first[2]},broadening,grid


def _numerics(source, amplitude):
    domain_keys={key for key in source.sections.get('numerics',{}) if re.fullmatch(r'delay_domain\.'+_NAME+'-'+_NAME,key)}
    quadrature_keys={key for key in source.sections.get('numerics',{}) if key.startswith('quadrature.')}
    values = source.keys('numerics', {'integration', 'estimation_tolerance', 'time_max', 'time_points', 'source_order', 'observation_domain', 'workers', 'backend'} | domain_keys | quadrature_keys)
    mode = values.get('integration', 'auto')
    if mode not in {'auto', 'fixed'}:
        source.error('numerics', 'integration', 'integration must be auto or fixed; runtime adaptivity is retired')
    workers = source.quantity('numerics', 'workers', 'number', shape=(), default='1')
    if workers < 1 or workers != int(workers):
        source.error('numerics', 'workers', 'workers must be a positive integer')
    from .auto_phase_safe_gaussian import PUBLIC_BACKENDS
    backend = values.get('backend', 'auto')
    if backend not in PUBLIC_BACKENDS:
        source.error('numerics', 'backend', f'backend must be one of {PUBLIC_BACKENDS}')
    result = {'integration': mode, 'workers': int(workers), 'backend': backend}
    domains={}
    for key in domain_keys:
        endpoints=source.interval_quantity('numerics',key)
        if endpoints[0]>=endpoints[1]:source.error('numerics',key,'source-time domain must have increasing endpoints')
        left,right=key.split('.',1)[1].split('-')
        domains[f'{right}_to_{left}']=tuple(float(v) for v in endpoints)
    if domains:result['delay_domains']=domains
    if 'observation_domain' in values and not amplitude:
        source.error('numerics','observation_domain','named observations use delay_domain.OBS2-OBS1 for their physical transform domain')
    tol = source.quantity('numerics', 'estimation_tolerance', 'number', shape=(), default='1e-3')
    if not 0 < tol < 1:
        source.error('numerics', 'estimation_tolerance', 'estimation_tolerance must be strictly between zero and one')
    if quadrature_keys:
        if {'source_order','time_max','time_points','observation_domain'} & values.keys():
            source.error('numerics','','coordinate quadrature cannot be combined with source_order or stationary time grids')
        from .quadrature_input import parse_quadrature
        result.update(quadrature=parse_quadrature(source),estimation_tolerance=float(tol),delay_domains=domains)
        return result
    if 'source_order' in values:
        if {'time_max','time_points'} & values.keys():source.error('numerics','source_order','source orders and stationary time grids are distinct numerical rules and cannot be combined')
        order=source.quantity('numerics','source_order','number',shape=())
        if order<2 or order!=int(order):source.error('numerics','source_order','source_order must be an integer >= 2')
        result.update(source_order=int(order),estimation_tolerance=float(tol),delay_domains=domains,
            observation_window=tuple(source.interval_quantity('numerics','observation_domain')) if 'observation_domain' in values else ())
        return result
    if 'observation_domain' in values:source.error('numerics','observation_domain','an explicit finite-field observation source domain requires source_order')
    if mode == 'fixed':
        if 'estimation_tolerance' in values:
            source.error('numerics', 'estimation_tolerance', 'estimation_tolerance is not consumed by a fixed declared grid')
        limit = source.quantity('numerics', 'time_max', 'time', shape=())
        points = source.quantity('numerics', 'time_points', 'number', shape=())
        if limit <= 0 or points < 2 or points != int(points):
            source.error('numerics', 'time_points', 'fixed rule requires positive time_max and integer time_points > 1')
        result.update(time_max=float(limit), time_points=int(points))
        if not amplitude:result['estimation_tolerance']=1e-8
    else:
        if {'time_max', 'time_points'} & values.keys():
            source.error('numerics', 'integration', 'automatic rules do not consume fixed-grid settings')
        result['estimation_tolerance'] = float(tol)
    return result



def _source_hash():
    """Pin Python source at input preparation, separately from scientific identity."""
    digest = hashlib.sha256()
    package = Path(__file__).parent
    for file in sorted(package.rglob('*.py')):
        digest.update(str(file.relative_to(package)).encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()
