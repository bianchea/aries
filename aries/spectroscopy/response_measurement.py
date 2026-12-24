"""Bind a resolved Acquisition to typed input/output and optical data."""

from typing import NamedTuple

from ..acquisition.base import Acquisition, OpticalContext
from ..execution.coherent import CoherentGroup
from dataclasses import replace

import numpy as np

from .schema import SignalKind
from .planning import DirectTimePolicy
from ..core import DataStage, Domain, QuantityKind, ScalarType


class PreparedAcquisition(NamedTuple):
    """One resolved observable and its immutable optical/group bindings."""

    acquisition: Acquisition
    fields: tuple
    optics: OpticalContext
    group: CoherentGroup


def detected_reference_field(plan, channel):
    """Project a declared reference field into the analyzed detector mode."""
    experiment = channel.pathways[0].experiment
    field = experiment.fields[channel.reference_field_role]
    if getattr(experiment, "response_optical_contraction", None) is None:
        return field
    analyzer = plan.bound_program.experiment.geometry["detector_polarization"]
    factor = np.vdot(analyzer, field.polarization)
    from ..fields import FieldKind
    if field.kind == FieldKind.SAMPLED:
        return replace(field,
            positive_component=np.asarray(field.positive_component) * factor,
            negative_component=(None if field.negative_component is None else
                np.asarray(field.negative_component) * factor.conjugate()))
    return replace(field, amplitude=field.amplitude * factor)


def response_acquisition(plan, channel, measurement_axes, *, bound_channel=None,
                         pathway_resolved=False, pathway_members=None):
    """Prepare typed quantity specs and the resolved Acquisition call inputs."""
    from ..results.datasets import quantity_spec as _quantity
    from ..errors import ResponseExecutionError
    from ..acquisition import resolve_acquisition

    bound_program = plan.bound_program
    signal_kind = SignalKind(channel.signal_kind)
    if signal_kind not in {SignalKind.POLARIZATION, SignalKind.FIELD_CHANGE}:
        raise ResponseExecutionError(
            f"signal {signal_kind.value!r} requires a non-finite-pulse execution adapter")
    response_id = f"response:{channel.name}"
    response_spec = _quantity(response_id, QuantityKind.RESPONSE_FUNCTION,
        DataStage.RESPONSE, axes=measurement_axes, values=np.asarray(0j))
    if pathway_resolved:
        response_spec = replace(response_spec,
                                axes=tuple(measurement_axes) + ("pathway",))
    kind = channel.detector
    temporal = plan.temporal_plan

    if kind == "Abs":
        from .planning import ResponseWeighting
        policy = plan.numerical_policy.temporal
        if not isinstance(policy, DirectTimePolicy) or not policy.frequencies:
            raise ResponseExecutionError(
                "intrinsic linear absorption requires an explicit causal direct_time "
                "grid and positive output frequencies; finite-pulse absorbed energy "
                "is not implemented")
        if any(value <= 0 for value in policy.frequencies):
            raise ResponseExecutionError("linear absorption requires positive angular frequencies")
        declared_ops = bound_program.definition.channel(channel.name).axis_operations
        if any(item.operation == "fourier" for item in declared_ops):
            raise ResponseExecutionError(
                "linear absorption uses frequencies frozen in direct_time; do not add a second Fourier operation")
        symbolic_paths = (() if bound_channel is None else bound_channel.symbolic.pathways)
        if not symbolic_paths or any(len(path.actions) != 1 for path in symbolic_paths):
            raise ResponseExecutionError("linear absorption requires a first-order causal response")
        if any(any(component != "positive" for _role, component in action.field_factors)
               for path in symbolic_paths for action in path.actions):
            raise ResponseExecutionError(
                "linear absorption currently supports the positive-frequency rotating-wave response only")
        if plan.response_weighting is not ResponseWeighting.BARE:
            raise ResponseExecutionError("intrinsic linear absorption requires a bare causal response")

    if kind in {"E", "|E|2", "Abs"} or (
            kind in {"I", "dI"} and temporal and temporal.frequencies):
        if kind in {"E", "|E|2", "I", "dI"} and not (temporal and temporal.frequencies):
            raise ResponseExecutionError(
                "frequency-domain optical acquisition requires frequency observation coordinates")
        frequencies = np.asarray(temporal.frequencies)
        output_kind = (QuantityKind.ABSORPTION_CROSS_SECTION if kind == "Abs" else
                       QuantityKind.EMITTED_FIELD if kind == "E" else
                       QuantityKind.SCALAR_OBSERVABLE)
        output_spec = _quantity(f"observable:{channel.name}", output_kind,
            DataStage.MEASUREMENT, axes=measurement_axes,
            units="m^2" if kind == "Abs" else "au",
            values=np.asarray(0j if kind == "E" else 0.0))
        if temporal.frequencies or kind == "Abs":
            output_spec = replace(output_spec, domain=Domain.FREQUENCY,
                scalar_type=ScalarType.REAL if kind == "Abs" else output_spec.scalar_type)
    elif signal_kind is SignalKind.FIELD_CHANGE or (
            kind == "I" and channel.reference_field_role):
        if kind not in {"I", "dI"}:
            raise ResponseExecutionError("field-change signal requires I[field] or dI[field]")
        frequencies = np.asarray(())
        output_spec = _quantity(f"observable:{channel.name}",
            QuantityKind.SCALAR_OBSERVABLE, DataStage.MEASUREMENT,
            axes=measurement_axes, values=np.asarray(0.0))
    elif kind == "I":
        frequencies = np.asarray(())
        output_spec = _quantity(f"observable:{channel.name}",
            QuantityKind.SCALAR_OBSERVABLE, DataStage.MEASUREMENT,
            axes=measurement_axes, values=np.asarray(0.0))
    elif kind == "P":
        frequencies = np.asarray(())
        output_spec = _quantity(f"observable:{channel.name}", QuantityKind.POLARIZATION,
            DataStage.MEASUREMENT, axes=measurement_axes, values=np.asarray(0j))
    else:
        raise ResponseExecutionError(f"unsupported response acquisition {kind!r}")

    role = channel.reference_field_role
    field = detected_reference_field(plan, channel) if role else None
    support = (bound_program.experiment.fields[
        bound_program.experiment.bindings[role]].support if role else ())
    local_oscillator = None
    if field is not None and kind in {"I", "dI"} and not frequencies.size:
        from ..fields import FieldComponent
        observation = bound_program.experiment.observation_time
        if isinstance(plan.numerical_policy.temporal, DirectTimePolicy):
            observation = np.asarray(plan.numerical_policy.temporal.times, float)
        local_oscillator = field.evaluate(observation, FieldComponent.POSITIVE)
        channel_def = bound_program.definition.channels[channel.name]
        from .carrier_expression import evaluate_carrier_expression
        frequencies = np.asarray([evaluate_carrier_expression(
            channel_def.carrier_expression, {
                field_role: bound_program.experiment.fields[field_name]
                for field_role, field_name in bound_program.experiment.bindings.items()
            })])

    if field is not None and local_oscillator is None and frequencies.size:
        from ..fields.spectra import positive_field_spectrum
        interval_orders = (getattr(temporal, "orders", ()) or getattr(
            getattr(temporal, "transformed_observation", None), "interval_orders", ()))
        order = max((item for item in interval_orders if item is not None), default=24)
        local_oscillator = positive_field_spectrum(
            field, frequencies, support,
            window=tuple(getattr(temporal, "observation_window", ()) or ()),
            order=order)

    if pathway_members is None:
        pathway_members = (() if bound_channel is None else
                           bound_channel.symbolic.pathways)
    pathway_members = tuple(pathway_members)
    optics = OpticalContext(
        input_id=response_id, output_spec=output_spec, frequency=frequencies,
        local_oscillator=local_oscillator,
        transformed_response_kind=(QuantityKind.POLARIZABILITY if kind == "Abs" else None))
    acquisition = resolve_acquisition(
        kind, field_count=1 if role is not None else 0)
    group = CoherentGroup(
        history_ids=tuple(path.pathway_id for path in pathway_members),
        pathway_axis=-1 if pathway_resolved else None,
        assembled=not pathway_resolved)
    return response_spec, PreparedAcquisition(
        acquisition, (() if field is None else (field,)), optics, group)


def resolved_output_context(optics, response, *, reference=None):
    """Bind materialized axes to the immutable, already selected observable."""
    input_id = response.tensors.metadata.get('measurement_input', optics.input_id)
    source = response.quantities[input_id]
    return replace(optics, input_id=input_id,
        output_spec=replace(optics.output_spec, axes=source.axes, domain=source.domain),
        **({'local_oscillator': reference} if reference is not None else {}))
