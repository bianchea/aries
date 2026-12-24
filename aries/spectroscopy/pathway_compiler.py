"""Semantic compiler for public WMEL-like spectroscopy pathway strings.

The parser contains no numerical spectroscopy implementation. Response
strings lower directly to the shared :class:`SpectroscopyDefinition` compiler
input. Amplitude strings lower to a typed
projected-operator chain with distinct closure semantics.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
import itertools
import json
from typing import Mapping

import numpy as np

from .compiler import compile_spectroscopy
from .coupling_laws import resolve_coupling_law
from .response_definition import (
    ChannelDefinition, FieldOccurrence, InitialStateDefinition,
    InteractionOccurrence, OperatorDefinition, SpectroscopyDefinition)
from .molecular_model import MolecularModel
from .pathway_parser import (
    parse_electronic_pair, parse_pathway,
    property_use as _property_use,
)
from .pathway_syntax import (
    AmplitudeInterval, FieldUse, PathwayAmbiguityError, PathwaySpec, PathwaySyntaxError,
    ProjectedAmplitudePlan, PropertyUse,
)
from .requests import (
    DifferenceCoordinate, ObservationTime, Request,
)
from .schema import (FieldComponent, ReadoutKind, SchemaError, SignalContract,
                     SignalKind)
from .signatures import SignedFieldSignature, parse_channel_expression


class CompiledSpectroscopy:
    """Common behavior for the two disjoint compiled closure forms."""

    def explain(self, *, as_text=False):
        data = explain_compiled_pathway(self)
        if not as_text:
            return data
        return json.dumps(data, indent=2, default=str)


@dataclass(frozen=True)
class CompiledResponse(CompiledSpectroscopy):
    spec: PathwaySpec
    request: Request
    definition: SpectroscopyDefinition
    symbolic_ir: object
    sign_assignments: tuple[tuple[int, ...], ...] = ()
    amplitude_plan = None
    closure_kind = "response"

    @property
    def native_quantity_kind(self):
        from ..core import QuantityKind
        return QuantityKind.RESPONSE_FUNCTION

    def bind(self, model: MolecularModel, experiment):
        """Enter the molecule/experiment binding layer."""
        from .binding import bind_response
        return bind_response(
            self.symbolic_ir, definition=self.definition,
            molecule=model.as_calculation_input(),
            experiment=experiment.as_definition(self))

    def compile_molecular_kernel(self, model: MolecularModel):
        raise SchemaError(
            "Liouville responses are executed through the bound response plan")


@dataclass(frozen=True)
class CompiledAmplitude(CompiledSpectroscopy):
    spec: PathwaySpec
    request: Request
    amplitude_plan: ProjectedAmplitudePlan
    sign_assignments: tuple[tuple[int, ...], ...] = ()
    definition = None
    symbolic_ir = None
    closure_kind = "amplitude"

    @property
    def native_quantity_kind(self):
        from ..core import QuantityKind
        return QuantityKind.PROJECTED_AMPLITUDE

    def bind(self, model: MolecularModel, experiment):
        raise SchemaError(
            "projected amplitude plans use projected execution binding")

    def compile_molecular_kernel(self, model: MolecularModel):
        """Lower the complete declared amplitude graph, retaining shared outputs."""
        from .direct_gaussian import direct_compile_projected_outputs
        return direct_compile_projected_outputs(self.amplitude_plan, model)


@dataclass(frozen=True)
class GeneratedCompiledResponse:
    definition: SpectroscopyDefinition
    symbolic_ir: object
    request: Request

    def explain(self, *, as_text=False):
        result = {
            "closure": "local polarization trace",
            "syntax_mode": "generated_response",
            "channels": [{
                "name": channel.name,
                "inferred_signature": channel.derived_frequency_signature,
                "histories": [{
                    "pathway_id": path.pathway_id,
                    "branches": [action.branch for action in path.actions],
                    "states": list(path.state_pair_history),
                } for path in channel.pathways],
            } for channel in self.symbolic_ir.channels],
            "request": self.request.as_dict(),
        }
        return json.dumps(result, indent=2) if as_text else result


def _coupling(block, field_count):
    return resolve_coupling_law(block, field_count).name


def _sign_solutions(uses, blocks, target, *, amplitude=False, preferred=None):
    """Frontend sign inference, frozen for existing declarations.

    Explicit signs, coupling-law constraints and channel signatures constrain
    solutions. For unspecified signs,
    amplitudes prefer positive components; response connectivity leaving the
    initial manifold prefers positive and returning prefers negative. These
    conveniences resolve the frontend IR only; execution consumes resolved
    field components and never repeats these inference rules.
    """
    occurrences = [(vi, fi, field) for vi, use in enumerate(uses)
                   for fi, field in enumerate(use.fields)]
    unknown = [index for index, (_, _, field) in enumerate(occurrences)
               if field.sign is None]
    solutions = []
    for values in itertools.product((-1, 1), repeat=len(unknown)):
        signs, cursor = [], 0
        for _, _, field in occurrences:
            if field.sign is None:
                signs.append(values[cursor])
                cursor += 1
            else:
                signs.append(field.sign)
        if preferred and any(index in preferred and occurrences[index][2].sign is None
                             and signs[index] != preferred[index]
                             for index in range(len(signs))):
            continue
        valid = True
        offset = 0
        for use, block in zip(uses, blocks):
            group = signs[offset:offset + len(use.fields)]
            offset += len(use.fields)
            law = (resolve_coupling_law(block, len(use.fields))
                   if use.fields else None)
            if law is not None and not law.accepts(group):
                valid = False
        if not valid:
            continue
        actual = Counter()
        for sign, (_, _, field) in zip(signs, occurrences):
            actual[field.name] += sign
        actual = {key: value for key, value in actual.items() if value}
        if target and actual != dict(target):
            continue
        if not target and amplitude:
            # Incident legs default to positive frequency unless explicitly
            # overridden; outgoing free tensor slots are not field occurrences.
            if any(sign < 0 and field.sign is None
                   for sign, (_, _, field) in zip(signs, occurrences)):
                continue
        solutions.append(tuple(signs))
    return tuple(dict.fromkeys(solutions))


class PathwayCompiler:
    """Resolve one immutable syntax tree into the existing generic backend IR."""

    def __init__(self, spec, *, channel=None, signal_kind="P", reference=None):
        self.spec = spec
        self.channel = dict(channel or {})
        self.signal_kind = signal_kind
        self.reference = reference

    def __getattr__(self, name):
        return getattr(self.spec, name)

    def compile(self, model: MolecularModel, experiment=None,
                request=None, *, boundaries=None):
        if request is None:
            request = Request()
        elif not isinstance(request, Request):
            raise TypeError("pathway compilation requires a Request")
        blocks = [model.property(step.use.property_name) for step in self.steps]
        if self.readout is not None:
            readout_block = model.property(self.readout.property_name)
            sign_uses = [step.use for step in self.steps] + [self.readout]
            sign_blocks = blocks + [readout_block]
        else:
            readout_block = None
            sign_uses, sign_blocks = [step.use for step in self.steps], blocks
        preferred = {}
        if self.closure == "response" and not self.channel:
            offset = 0
            initial_surfaces = set(self.steps[0].before)
            for step, block in zip(self.steps, blocks):
                if block.source_surface != block.target_surface:
                    sign = 1 if block.source_surface in initial_surfaces else -1
                    preferred.update({offset + index: sign
                                      for index in range(len(step.use.fields))})
                offset += len(step.use.fields)
        signs = _sign_solutions(sign_uses, sign_blocks,
                                self.channel,
                                amplitude=self.closure == "amplitude",
                                preferred=preferred)
        if not signs:
            raise SchemaError("no field-sign assignment satisfies coupling and channel")
        if self.mode == "exact" and len(signs) != 1:
            raise PathwayAmbiguityError(
                "exact path has multiple field-sign assignments; use +, -, or *")
        if experiment is not None:
            required = {field.name for use in sign_uses for field in use.fields}
            missing = required - set(experiment.bindings)
            if missing:
                raise SchemaError("experiment is missing field binding(s): " +
                                  ", ".join(sorted(missing)))
        if self.closure == "amplitude":
            return self._compile_amplitude(model, request, boundaries or {}, signs)
        compiled = self._compile_response(model, request, blocks, readout_block, signs)
        if experiment is not None:
            compiled.bind(model, experiment)
        return compiled

    def _compile_amplitude(self, model, request, boundaries, signs):
        states = (self.steps[0].before,) + tuple(step.after for step in self.steps)
        for step, block in zip(self.steps,
                               (model.property(s.use.property_name) for s in self.steps)):
            if (block.source_surface, block.target_surface) != (
                    step.before.surface, step.after.surface):
                raise SchemaError(
                    f"property {step.use.property_name!r} is "
                    f"{block.source_surface}->{block.target_surface}, not "
                    f"{step.before.surface}->{step.after.surface}")
        bound = {}
        for state in (states[0], states[-1]):
            if state.boundary not in boundaries:
                raise SchemaError(f"missing vibrational boundary {state.boundary!r}")
        initial_value = boundaries[states[0].boundary]
        if (isinstance(initial_value, (tuple, list)) and initial_value and
                isinstance(initial_value[0], (tuple, list, np.ndarray))):
            raise SchemaError(
                "multi-output projected amplitudes require one fixed initial boundary")
        final_value = boundaries[states[-1].boundary]
        if (isinstance(final_value, (tuple, list)) and final_value and
                isinstance(final_value[0], (tuple, list, np.ndarray))):
            output_assignments = tuple(tuple(item) for item in final_value)
            if not output_assignments:
                raise SchemaError("projected output assignment list cannot be empty")
        else:
            output_assignments = (tuple(final_value),)
        bound[states[0].boundary] = tuple(initial_value)
        bound[states[-1].boundary] = output_assignments[0]
        intervals = tuple(
            AmplitudeInterval(state, states[0])
            for index, state in enumerate(states[1:-1], 1))
        plan = ProjectedAmplitudePlan(
            states=states,
            properties=tuple(s.use for s in self.steps),
            intervals=intervals,
            boundaries=bound,
            output_assignments=output_assignments)
        return CompiledAmplitude(
            self.spec, request, plan, sign_assignments=signs)

    def _compile_response(self, model, request, blocks, readout_block, signs):
        if len(signs) != 1:
            raise PathwayAmbiguityError(
                "constrained response has multiple field-sign assignments; "
                "use an explicit field component or generated-response API")
        flat_signs = iter(signs[0])
        interactions = []
        operator_defs = {}
        has_observations = self.spec.has_observations
        field_occurrences = Counter()
        for index, (step, block) in enumerate(zip(self.steps, blocks), 1):
            factors = tuple(FieldOccurrence(
                field.name, (FieldComponent.POSITIVE if next(flat_signs) > 0
                             else FieldComponent.NEGATIVE))
                for field in step.use.fields)
            observation = step.use.observation
            coupling = ('dipole_observation' if observation is not None
                        else _coupling(block, len(factors)))
            if observation is not None and step.use.side == 'bra':
                raise SchemaError("right/bra observation insertions are not supported")
            convention = block.convention_metadata.get("tensor_convention", "ordered")
            permutation_rule = block.convention_metadata.get(
                "field_slot_permutation_convention", "declared")
            if permutation_rule not in {"declared", "all"}:
                raise SchemaError("field-slot permutation convention must be declared or all")
            if convention == "permutation_summed" and permutation_rule == "all":
                raise SchemaError(
                    "a permutation_summed property cannot also generate all field permutations")
            metadata = {"tensor_convention": convention,
                        "field_slot_permutation_convention": permutation_rule}
            permutations = ((tuple(range(len(factors))),) if
                            permutation_rule == "declared" else
                            tuple(itertools.permutations(range(len(factors)))))
            if observation is not None:
                component = 'positive' if observation.sign == 1 else 'negative' if observation.sign == -1 else 'full'
                metadata['observation_component'] = component
                occurrence_id, role = observation.name, observation.name
                frequency_component = FieldComponent.NEGATIVE if observation.sign == -1 else FieldComponent.POSITIVE
            else:
                role = factors[0].field_role
                field_occurrences[role] += 1
                occurrence_id = (f"{role}[{field_occurrences[role]}]" if has_observations
                                 else f"v{index}")
                frequency_component = factors[0].component
            interactions.append(InteractionOccurrence(
                occurrence_id, role, frequency_component,
                step.use.property_name, factors, coupling, metadata, permutations))
            operator_defs[step.use.property_name] = OperatorDefinition(
                step.use.property_name, block.property_kind,
                ((block.source_surface, block.target_surface),),
                optical_tensor_slots=block.optical_tensor_slots,
                coordinate_reference=block.coordinate_reference,
                optical_frequency_arguments=block.optical_frequency_arguments,
                units=block.units, convention_metadata=block.convention_metadata)
        readout_factors = tuple(FieldOccurrence(
            field.name, (FieldComponent.POSITIVE if next(flat_signs) > 0
                         else FieldComponent.NEGATIVE))
            for field in self.readout.fields)
        operator_defs[self.readout.property_name] = OperatorDefinition(
            self.readout.property_name, readout_block.property_kind,
            ((readout_block.source_surface, readout_block.target_surface),),
            optical_tensor_slots=readout_block.optical_tensor_slots,
            coordinate_reference=readout_block.coordinate_reference,
            optical_frequency_arguments=readout_block.optical_frequency_arguments,
            units=readout_block.units,
            convention_metadata=readout_block.convention_metadata)
        final = self.steps[-1].after
        if (readout_block.source_surface, readout_block.target_surface) != final:
            raise SchemaError(
                f"readout {self.readout.property_name!r} does not close "
                f"|{final[0]}><{final[1]}|")
        state_history = (self.steps[0].before,) + tuple(s.after for s in self.steps)
        forced = tuple(step.use.side for step in self.steps)
        counts = Counter()
        for factor in tuple(f for action in interactions for f in action.field_factors) + readout_factors:
            counts[factor.field_role] += 1 if factor.component is FieldComponent.POSITIVE else -1
        channel_terms = tuple(sorted((value, key) for key, value in counts.items() if value))
        signature = SignedFieldSignature(channel_terms)
        signal_kind = (SignalKind.FIELD_CHANGE if self.signal_kind == "dI"
                       else SignalKind.POLARIZATION)
        signal = SignalContract(signal_kind, ReadoutKind.POLARIZATION,
                                self.reference)
        all_fields = tuple(dict.fromkeys(
            factor.field_role for item in interactions for factor in item.field_factors))
        readout_names = tuple(f.field_role for f in readout_factors)
        all_fields = tuple(dict.fromkeys(all_fields + readout_names))
        channel = ChannelDefinition(
            "main", tuple(interactions), "signal", final[0], final[1],
            self.signal_kind, (self.signal_kind,),
            self.readout.property_name, signature.canonical,
            self.reference, signature.canonical,
            ReadoutKind.POLARIZATION.value, signal, signature,
            signature.canonical, (), 1 + 0j,
            readout_factors,
            (_coupling(readout_block, len(readout_factors))
             if readout_factors else None),
            (final,), "declared", {}, state_history, forced)
        if self.readout.observation is not None:
            observation = self.readout.observation
            channel = replace(channel, readout_coupling_metadata={
                'event': observation.name, 'time_symbol': observation.name + '.t',
                'component': observation.sign})
        surfaces = tuple(dict.fromkeys(x for pair in state_history for x in pair))
        digest = self.spec.semantic_hash
        definition = SpectroscopyDefinition(
            3, "dsl_" + digest[:12], "public pathway DSL", "main",
            "dipole_linear", "coherent", all_fields,
            ((self.reference,) if self.reference and
             self.reference not in all_fields else ()),
            tuple(operator_defs), surfaces,
            InitialStateDefinition(*state_history[0]), {"main": channel},
            source_hash=digest, semantic_declaration_hash=digest,
            operator_definitions=operator_defs,
            required_manifolds=surfaces,
            surface_energies={name: float(surface.arrays['energy'])
                              for name, surface in model.surfaces.items()
                              if 'energy' in surface.arrays})
        ir = compile_spectroscopy(definition)
        # This frontend constructs exactly one ChannelDefinition ("main").
        if not ir.channels[0].pathways:
            raise SchemaError("explicit electronic state sequence is incompatible")
        if self.mode == "exact" and len(ir.channels[0].pathways) != 1:
            raise PathwayAmbiguityError(
                "exact path is Liouville-side ambiguous; write --K or --B")
        return CompiledResponse(
            self.spec, request, definition, ir, sign_assignments=signs)

def explain_compiled_pathway(compiled):
    """Format molecular semantics without reconstructing a compiler."""
    spec = compiled.spec
    common = {
        "closure": ("projected amplitude" if spec.closure == "amplitude"
                    else "local polarization trace"),
        "syntax_mode": spec.mode,
        "request": compiled.request.as_dict(),
        "experimental_coordinates": {
            "pulse_delays": [axis.coordinate.as_dict()
                             for axis in compiled.request.axes
                             if isinstance(axis.coordinate,
                                           DifferenceCoordinate)],
            "observation": any(
                isinstance(axis.coordinate, ObservationTime)
                for axis in compiled.request.axes),
        },
    }
    if isinstance(compiled, CompiledAmplitude):
        plan = compiled.amplitude_plan
        common.update({
            "explicit_state_sequence": [asdict(item) for item in plan.states],
            "actions": [asdict(item) for item in plan.properties],
            "propagation_intervals": [
                {"coordinate": f"t{i}",
                 "active_state": asdict(interval.active_state),
                 "reference_state": asdict(interval.reference_state)}
                for i, interval in enumerate(plan.intervals, 1)],
            "interaction_count": len(plan.properties),
            "applied_field_degree": sum(len(x.fields) for x in plan.properties),
        })
        return common
    # The public pathway frontend establishes a single-channel invariant.
    channel = compiled.symbolic_ir.channels[0]
    common.update({
        "explicit_state_sequence": list(
            compiled.definition.channel().explicit_state_history),
        "generated_histories": [{
            "pathway_id": path.pathway_id,
            "branches": [action.branch for action in path.actions],
            "states": list(path.state_pair_history),
            "prefactor": str(path.liouville_prefactor),
        } for path in channel.pathways],
        "actions": [{
            "vertex": index + 1,
            "property": action.operator_role,
            "block": [action.from_surface_role, action.to_surface_role],
            "side": action.branch,
            "signed_fields": list(action.field_factors),
            "property_permutation_convention":
                action.property_tensor_convention,
            "coupling_permutation_convention":
                action.coupling_permutation_convention,
        } for index, action in enumerate(channel.pathways[0].actions)],
        "propagation_intervals": [{
            "coordinate": f"t{i}", "surface_pair": pair}
            for i, pair in enumerate(channel.pathways[0].hamiltonian_sequence, 1)],
        "readout": {
            "property": compiled.definition.channel().readout_operator_role,
            "signed_fields": list(channel.readout_field_factors),
        },
        "interaction_count": channel.interaction_count,
        "applied_field_degree": channel.applied_field_degree,
        "orientation_averaging_level": "coherent polarization",
    })
    return common

def compile_pathway(spec, model, experiment=None, request=None, *, boundaries=None,
                    channel=None, signal_kind="P", reference=None):
    return PathwayCompiler(
        spec, channel=channel, signal_kind=signal_kind, reference=reference,
    ).compile(model, experiment, request, boundaries=boundaries)


@dataclass(frozen=True)
class GeneratedResponseSpec:
    """Alternative pathway frontend producing the shared symbolic response IR."""

    initial: tuple[str, str]
    interactions: tuple[PropertyUse, ...]
    readout: PropertyUse
    channel: Mapping[str, int]

    def compile(self, model: MolecularModel, experiment=None, request=None):
        if request is None:
            request = Request()
        elif not isinstance(request, Request):
            raise TypeError("response generation requires a Request")
        blocks = [model.property(use.property_name) for use in self.interactions]
        readout_block = model.property(self.readout.property_name)
        uses = list(self.interactions) + [self.readout]
        sign_solutions = _sign_solutions(
            uses, blocks + [readout_block], self.channel)
        if not sign_solutions:
            raise SchemaError("no generated field-sign assignment satisfies channel")
        operator_defs = {}
        for use, block in zip(uses, blocks + [readout_block]):
            operator_defs[use.property_name] = OperatorDefinition(
                use.property_name, block.property_kind,
                ((block.source_surface, block.target_surface),),
                optical_tensor_slots=block.optical_tensor_slots,
                coordinate_reference=block.coordinate_reference,
                optical_frequency_arguments=block.optical_frequency_arguments,
                units=block.units, convention_metadata=block.convention_metadata)
        final = (readout_block.source_surface, readout_block.target_surface)
        signature = SignedFieldSignature(tuple(sorted(
            (value, key) for key, value in self.channel.items())))
        channels = {}
        all_fields = []
        for solution_index, solution in enumerate(sign_solutions, 1):
            cursor = iter(solution)
            occurrences = []
            for index, (use, block) in enumerate(zip(self.interactions, blocks), 1):
                factors = tuple(FieldOccurrence(
                    field.name, FieldComponent.POSITIVE if next(cursor) > 0
                    else FieldComponent.NEGATIVE) for field in use.fields)
                all_fields.extend(x.field_role for x in factors)
                occurrences.append(InteractionOccurrence(
                    f"v{index}", factors[0].field_role, factors[0].component,
                    use.property_name, factors, _coupling(block, len(factors)),
                    {"tensor_convention": block.convention_metadata.get(
                        "tensor_convention", "ordered"),
                     "field_slot_permutation_convention": block.convention_metadata.get(
                         "field_slot_permutation_convention", "declared")},
                    (tuple(itertools.permutations(range(len(factors))))
                     if block.convention_metadata.get(
                         "field_slot_permutation_convention", "declared") == "all"
                     else (tuple(range(len(factors))),))))
            readout_factors = tuple(FieldOccurrence(
                field.name, FieldComponent.POSITIVE if next(cursor) > 0
                else FieldComponent.NEGATIVE) for field in self.readout.fields)
            all_fields.extend(x.field_role for x in readout_factors)
            name = f"sign_{solution_index}"
            channels[name] = ChannelDefinition(
                name, tuple(occurrences), "signal", final[0], final[1], "P",
                ("P",), self.readout.property_name, signature.canonical, None,
                signature.canonical, ReadoutKind.POLARIZATION.value,
                SignalContract(SignalKind.POLARIZATION,
                               ReadoutKind.POLARIZATION),
                signature, signature.canonical, readout_field_factors=readout_factors,
                readout_coupling_law=(_coupling(readout_block, len(readout_factors))
                                      if readout_factors else None),
                allowed_final_state_pairs=(final,), chronology="declared")
        payload = json.dumps({"initial": self.initial,
                              "interactions": [x.property_name for x in self.interactions],
                              "readout": self.readout.property_name,
                              "channel": dict(self.channel)}, sort_keys=True)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        surfaces = tuple(dict.fromkeys(
            self.initial + tuple(x for block in blocks + [readout_block]
                                 for x in (block.source_surface,
                                           block.target_surface))))
        definition = SpectroscopyDefinition(
            3, "generated_" + digest[:12], "generated response", next(iter(channels)),
            "dipole_linear", "coherent",
            tuple(dict.fromkeys(all_fields)), (), tuple(operator_defs), surfaces,
            InitialStateDefinition(*self.initial), channels,
            source_hash=digest, semantic_declaration_hash=digest,
            operator_definitions=operator_defs,
            required_manifolds=surfaces)
        ir = compile_spectroscopy(definition)
        return GeneratedCompiledResponse(definition, ir, request)


class Response:
    @staticmethod
    def generate(*, initial, interactions, readout, channel=""):
        pair = parse_electronic_pair(initial)
        uses = tuple(_property_use(item) for item in interactions)
        return GeneratedResponseSpec(
            pair, uses, _property_use(readout),
            parse_channel_expression(channel))


__all__ = (
    "PathwaySpec", "CompiledSpectroscopy", "CompiledResponse",
    "CompiledAmplitude", "ProjectedAmplitudePlan",
    "PathwaySyntaxError", "PathwayAmbiguityError",
    "FieldUse", "PropertyUse", "parse_pathway", "parse_channel_expression",
    "Response", "GeneratedResponseSpec", "GeneratedCompiledResponse",
    "compile_pathway",
)
