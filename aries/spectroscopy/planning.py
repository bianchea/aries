"""Numerical-policy binding and deterministic response execution plans."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import numpy as np

from ..finite_pulse import (FinitePulseExperiment, HistoryLedger,
                            NestedGaussPolicy, generate_nested_gauss_history)
from ..execution.semantic_plan import (
    MeasurementPlan, MolecularKernelPlan, PresentationPlan,
    ResponseAssemblyPlan, ResponseTransformPlan, RetentionPolicy,
    SchedulingPlan, SemanticExecutionPlan, stage_identity)
from ..execution.optimizer import ExactFusionOptimizer
from ..temporal.geometry import SupportGaussLegendrePolicy


def lower_numerics(numerics):
    """Lower passive bundle numerics into the response execution policy."""
    values = numerics.values
    allowed = {"relative_tolerance", "temporal", "gaussian_backend",
               "workers", "diagnostics", "checkpoint"}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(
            "unsupported numerical option(s): " + ", ".join(sorted(unknown)))
    raw_temporal = values.get("temporal", {})
    if not isinstance(raw_temporal, Mapping):
        raise ValueError("numerics.temporal must be an object")
    temporal = dict(raw_temporal)
    if "convergence" in temporal:
        raise ValueError(
            "Runtime-adaptive temporal convergence is no longer supported. "
            "Remove temporal.convergence and specify an explicit temporal rule "
            "or supported automatic a priori temporal resolution.")
    kind = temporal.get("kind")
    if kind == 'support_gauss_legendre':
        if 'relative_tolerance' in values:
            raise ValueError('support_gauss_legendre uses explicit orders; relative_tolerance is not consumed')
        _reject_unknown_temporal(temporal, {'kind', 'order_mode', 'orders', 'observation_window',
                                         'frequencies', 'relative_interval_orders', 'field_origin_order',
                                         'full_gaussian_domain', 'delay_domains', 'tail_tolerance', 'quadrature', 'quadrature_fixed'})
        order_mode = temporal.get('order_mode', 'fixed')
        if order_mode not in {'fixed', 'auto'}:
            raise ValueError("support_gauss_legendre order_mode must be 'fixed' or 'auto'")
        if order_mode == 'fixed' and 'orders' not in temporal and 'relative_interval_orders' not in temporal:
            raise ValueError('support_gauss_legendre requires explicit quadrature orders')
        if order_mode == 'auto' and ('orders' in temporal or 'relative_interval_orders' in temporal):
            raise ValueError('automatic support quadrature does not accept placeholder orders')
        policy = SupportGaussLegendrePolicy(tuple(temporal.get('orders', ())),
            observation_window=tuple(temporal.get('observation_window', ())),
            frequencies=tuple(temporal.get('frequencies', ())),
            relative_interval_orders=tuple(temporal.get('relative_interval_orders', ())),
            field_origin_order=temporal.get('field_origin_order',32 if order_mode == 'auto' else 24),
            order_mode=order_mode)
    elif kind == "nested_gauss":
        if "relative_tolerance" in values:
            raise ValueError("relative_tolerance is not consumed by explicit nested rules; "
                             "compare independent declared calculations for convergence")
        allowed_temporal = {
            "kind", "orders", "coordinate_system", "support_policy",
        }
        _reject_unknown_temporal(temporal, allowed_temporal)
        orders = tuple(temporal.get("orders", ()))
        if not orders:
            raise ValueError("nested_gauss numerics require explicit orders")
        policy = NestedGaussPolicy(orders)
        coordinate_system = temporal.get("coordinate_system")
        support_policy = temporal.get("support_policy")
        if coordinate_system is not None or support_policy is not None:
            policy = NestedGaussPolicy(
                orders,
                coordinate_system=coordinate_system or
                policy.coordinate_system,
                support_policy=support_policy or policy.support_policy)
    elif kind == "direct_time":
        _reject_unknown_temporal(temporal, {"kind", "times", "frequencies"})
        if "relative_tolerance" in values:
            raise ValueError(
                "relative_tolerance is not consumed by direct_time numerics")
        policy = DirectTimePolicy(
            tuple(temporal.get("times", ())),
            tuple(temporal.get("frequencies", ())))
    elif kind == "multi_axis_scan":
        _reject_unknown_temporal(
            temporal, {"kind", "transform_backend", "zero_padding",
                       "order_mode", "interval_bounds", "tolerance", "source_order",
                       "quadrature", "quadrature_fixed"})
        if "relative_tolerance" in values:
            raise ValueError(
                "relative_tolerance is not consumed by multi_axis_scan numerics")
        order_mode = temporal.get("order_mode", "explicit")
        policy = MultiAxisScanPolicy(
            temporal.get("transform_backend", "fft" if order_mode == "explicit" else "quadrature"),
            temporal.get("zero_padding"),
            order_mode,
            tuple(None if item is None else tuple(item)
                  for item in temporal.get("interval_bounds", ())),
            float(temporal.get("tolerance", 1e-8)),temporal.get("source_order"))
    else:
        raise ValueError(
            "response execution requires numerics.temporal.kind to be "
            "support_gauss_legendre, nested_gauss, direct_time, or multi_axis_scan")
    diagnostics = str(values.get("diagnostics", "summary"))
    if diagnostics not in {"summary", "debug"}:
        raise ValueError("numerics.diagnostics must be 'summary' or 'debug'")
    return NumericalPolicy(
        policy, gaussian_backend=str(values.get("gaussian_backend", "auto")),
        workers=int(values.get("workers", 1)),
        checkpoint=values.get("checkpoint"),
        diagnostics=diagnostics)


def _reject_unknown_temporal(values, allowed, *, section="temporal"):
    unknown = set(values) - set(allowed)
    if unknown:
        raise ValueError(
            f"unsupported {section} option(s): " + ", ".join(sorted(unknown)))


@dataclass(frozen=True)
class DirectTimePolicy:
    """Declared direct-time rule in atomic units.

    ``times`` are source-time samples in atomic time units. ``frequencies``
    are angular-frequency samples in atomic units and define the one-sided
    ``exp(+i omega t)`` contraction; they are not an observation-time grid.
    This policy freezes both grids and does not imply automatic window or
    quadrature convergence.
    """

    times: tuple[float, ...]
    frequencies: tuple[float, ...] = ()

    def __post_init__(self):
        times = tuple(float(value) for value in self.times)
        frequencies = tuple(float(value) for value in self.frequencies)
        if len(times) < 1 or any(not np.isfinite(value) for value in times):
            raise ValueError("direct time policy requires finite sample times")
        if len(times) > 1 and any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("direct sample times must be strictly increasing")
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "frequencies", frequencies)

    @property
    def identity(self):
        return hashlib.sha256(json.dumps({
            "domain": "direct_time", "times": self.times,
            "frequencies": self.frequencies,
        }, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class MultiAxisScanPolicy:
    """Numerical policy for explicit FFT scans or automatic interval quadrature.

    Explicit mode preserves source-time samples and the historical FFT.
    Automatic mode takes physical frequency axes from the request and finite
    interval bounds from ``interval_bounds``; it resolves nodes during prepare.
    """

    transform_backend: str = "fft"
    zero_padding: int | None = None
    order_mode: str = "explicit"
    interval_bounds: tuple[tuple[float, float] | None, ...] = ()
    tolerance: float = 1e-8
    source_order: int | None = None

    def __post_init__(self):
        if self.source_order is not None and (self.source_order<2 or int(self.source_order)!=self.source_order):
            raise ValueError('source_order must be an integer >= 2')
        if self.source_order is not None and self.order_mode!='auto':
            raise ValueError('source_order selects quadrature and cannot accompany explicit FFT source samples')
        if self.order_mode not in {"explicit", "auto"}:
            raise ValueError("multi_axis_scan order_mode must be 'explicit' or 'auto'")
        expected_backend = "fft" if self.order_mode == "explicit" else "quadrature"
        if self.transform_backend != expected_backend:
            raise ValueError(f"multi_axis_scan {self.order_mode} mode requires "
                             f"transform_backend={expected_backend!r}")
        if self.zero_padding is not None and self.zero_padding < 0:
            raise ValueError("zero_padding must be nonnegative")
        bounds = tuple(None if item is None else tuple(float(x) for x in item)
                       for item in self.interval_bounds)
        if self.order_mode == "auto":
            if not bounds or any(item is not None and
                    (len(item) != 2 or not np.isfinite(item).all() or item[0] >= item[1])
                    for item in bounds):
                raise ValueError("automatic multi_axis_scan requires finite increasing interval_bounds")
            if not any(item is not None for item in bounds):
                raise ValueError("automatic multi_axis_scan requires at least one transformed interval bound")
            if self.zero_padding is not None:
                raise ValueError("zero_padding applies only to explicit FFT scans")
            if not np.isfinite(self.tolerance) or self.tolerance <= 0:
                raise ValueError("automatic temporal tolerance must be positive and finite")
        elif bounds:
            raise ValueError("interval_bounds are only valid for automatic multi_axis_scan")
        object.__setattr__(self, "interval_bounds", bounds)

    @property
    def identity(self):
        return hashlib.sha256(json.dumps({
            "domain": "multi_axis_scan",
            **({"source_order":self.source_order} if self.source_order is not None else {}),
            "transform_backend": self.transform_backend,
            "zero_padding": self.zero_padding,
            "order_mode": self.order_mode,
            "interval_bounds": self.interval_bounds,
            "tolerance": self.tolerance,
        }, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class NumericalPolicy:
    temporal: NestedGaussPolicy | DirectTimePolicy | MultiAxisScanPolicy | SupportGaussLegendrePolicy
    gaussian_backend: str = "auto"
    workers: int = 1
    checkpoint: str | None = None
    diagnostics: str = "summary"
    retention: RetentionPolicy = RetentionPolicy()

    def __post_init__(self):
        if self.workers < 1:
            raise ValueError("workers must be positive")


@dataclass(frozen=True)
class PlannedPathway:
    channel: str
    pathway_id: str
    ledger: HistoryLedger


class ResponseWeighting(str, Enum):
    BARE = "bare"
    APPLIED_FIELDS = "applied_fields"


@dataclass(frozen=True)
class ExecutionPlan:
    bound_program: object
    numerical_policy: NumericalPolicy
    pathways: tuple[PlannedPathway, ...]
    plan_hash: str
    execution_domain: str = "finite_pulse_multitime"
    semantic_plan: SemanticExecutionPlan | None = None
    lowered_plan: object | None = None
    lowered_executable: object | None = None
    dynamics: object | None = None
    response_weighting: ResponseWeighting = ResponseWeighting.BARE
    temporal_plan: object | None = None
    temporal_resolution_diagnostics: object | None = None
    resolved_temporal_plan: object | None = None
    field_contraction: object | None = None
    integral_plan: object | None = None


def _semantic_execution_plan(bound_program, numerics, domain, dynamics=None, weighting=ResponseWeighting.BARE):
    definition = bound_program.definition
    declarations = tuple(definition.postprocessing)
    from ..postprocessing.contracts import PostProcessingStage

    transform_declarations = tuple(
        item for item in declarations
        if item.stage is PostProcessingStage.RESPONSE_TRANSFORM)
    measurement_declarations = tuple(
        item for item in declarations
        if item.stage is PostProcessingStage.POST_DETECTION)
    transform_ops = tuple(item.operation for item in transform_declarations)
    measurement_ops = tuple(item.operation for item in measurement_declarations)
    presentation_ops = ()
    channel_components = tuple(
        f"{channel.symbolic.name}:{len(channel.symbolic.pathways)}"
        for channel in bound_program.channels)
    fields = {
        channel.symbolic.name: {
            slot: dict(field.values)
            for slot, field in channel.fields_by_slot.items()}
        for channel in bound_program.channels}
    kernel = MolecularKernelPlan(
        stage_identity("kernel", {
            "molecule": bound_program.molecule_hash,
            "ir": bound_program.symbolic_ir.ir_hash,
            "bound_readout_parameters": {key: value for key, value in
                bound_program.experiment.parameters.items() if key != "response_weighting"}}),
        channel_components)
    assembly = ResponseAssemblyPlan(
        stage_identity("response_assembly", {
            "kernel": kernel.identity, "fields": fields, "weighting": weighting.value,
            "scans": bound_program.experiment.scans,
            "temporal": numerics.temporal.identity,
            "dynamics": dynamics.semantic_hash if dynamics else None}),
        ("HistoryResponseMap", "FieldWeighting", "QuadratureAccumulation"))
    transforms = ResponseTransformPlan(
        stage_identity("response_transform", {
            "assembly": assembly.identity,
            "declarations": [(item.name, item.operation, dict(item.parameters))
                             for item in transform_declarations]}),
        transform_ops)
    measurement = MeasurementPlan(
        stage_identity("measurement", {
            "transforms": transforms.identity,
            "signals": [(item.symbolic.name, item.symbolic.signal_kind)
                        for item in bound_program.channels],
            "geometry": dict(bound_program.experiment.geometry)}),
        tuple(item.symbolic.signal_kind for item in bound_program.channels)
        + measurement_ops)
    presentation = PresentationPlan(
        stage_identity("presentation", {
            "measurement": measurement.identity,
            "declarations": []}),
        presentation_ops)
    scheduling = SchedulingPlan(
        stage_identity("scheduling", {"workers": numerics.workers}),
        numerics.workers, 1)
    return SemanticExecutionPlan(kernel, assembly, transforms, measurement,
                                 presentation, scheduling, numerics.retention)


def infer_execution_domain(bound_program, temporal=None):
    """Choose a numerical domain from closure topology and requested axes.

    This planner receives only a bound Liouville response.  Projected
    amplitudes have a separate closure-level evaluator and never pass through
    this response-domain selection.
    """
    channels = tuple(item.symbolic for item in bound_program.channels)
    if not channels:
        raise ValueError("a response execution plan requires at least one channel")
    if isinstance(temporal, (DirectTimePolicy, MultiAxisScanPolicy)):
        return "response_coordinate_grid"
    if isinstance(temporal, SupportGaussLegendrePolicy):
        return 'support_response'
    if isinstance(temporal, NestedGaussPolicy):
        if all(item.interaction_count >= 1
               for item in channels):
            return "finite_pulse_multitime"
    raise TypeError(
        "response execution requires finite-pulse, direct-time, or "
        "multi-axis numerical sampling compatible with the requested topology")


def plan_execution(bound_program, numerics: NumericalPolicy, *, dynamics=None, response_weighting=None,
                   temporal_plan=None, temporal_resolution_diagnostics=None):
    if response_weighting is None:
        raise ValueError("response weighting must be resolved before planning")
    weighting = ResponseWeighting(response_weighting)
    domain = infer_execution_domain(bound_program, numerics.temporal)
    if domain == 'support_response':
        if temporal_plan is None:
            raise ValueError('support quadrature requires a resolved temporal plan')
        if numerics.checkpoint is not None:
            raise ValueError(
                'support_gauss_legendre does not yet support checkpoint/restart')
    planned = []
    experiment = bound_program.experiment
    if domain == "finite_pulse_multitime":
        if not isinstance(numerics.temporal, NestedGaussPolicy):
            raise TypeError("finite-pulse execution requires NestedGaussPolicy")
        for channel in bound_program.channels:
            for pathway in channel.symbolic.pathways:
                supports = []
                for action in pathway.actions:
                    factor_supports = tuple(
                        channel.fields_by_slot[role].support
                        for role, _component in action.field_factors)
                    support = (max(item[0] for item in factor_supports),
                               min(item[1] for item in factor_supports))
                    if support[0] > support[1]:
                        raise ValueError(
                            f"vertex {action.occurrence_id!r} field factors have no overlap")
                    supports.append(support)
                supports = tuple(supports)
                finite = FinitePulseExperiment(
                    experiment.observation_time,
                    min(item[0] for item in supports),
                    max(item[1] for item in supports),
                    {"name": experiment.name, "hash": experiment.semantic_hash},
                    {"hash": bound_program.molecule_hash},
                    {slot: dict(field.values)
                     for slot, field in channel.fields_by_slot.items()},
                    bound_program.symbolic_ir.ir_hash,
                    channel.symbolic.signal_kind,
                    supports)
                planned.append(PlannedPathway(
                    channel.symbolic.name, pathway.pathway_id,
                    generate_nested_gauss_history(finite, numerics.temporal)))
    elif domain not in {"response_coordinate_grid", 'support_response'}:
        raise TypeError(f"unsupported execution domain {domain!r}")
    semantic_plan = _semantic_execution_plan(bound_program, numerics, domain, dynamics, weighting)
    requested_fusions = [("HistoryResponseMap", "response", "integration")]
    # Bound polarization contractions are semantically experimental/measurement
    # quantities but may be evaluated by the requested-only Gaussian plan.
    if any(field.values.get("polarization") is not None
           for channel in bound_program.channels
           for field in channel.fields_by_slot.values()):
        requested_fusions.append(
            ("PolarizationContraction", "measurement", "molecular_kernel"))
    lowered_plan = ExactFusionOptimizer().lower(semantic_plan, requested_fusions)
    payload = {
        "bound": bound_program.bound_hash,
        "temporal": numerics.temporal.identity,
        "backend": numerics.gaussian_backend,
        # workers affect scheduling, not the scientific plan identity
        "domain": domain,
        'temporal_plan': None if temporal_plan is None else temporal_plan.scientific_value(),
        "pathways": [(item.channel, item.pathway_id, item.ledger.identity)
                     for item in planned],
        "semantic_plan": semantic_plan.identity,
        "lowered_plan": lowered_plan.identity,
    }
    # Scalar readouts keep their established scientific identity. A true
    # Cartesian readout uses independent occurrence slots and coherent SO(3)
    # averaging, rather than the historical interaction-only scalarization.
    if any(bound_program.operators_by_role[
            bound_program.definition.channel(channel.symbolic.name).readout_operator_role
            ].values.get("output_indices") for channel in bound_program.channels):
        payload["cartesian_readout_contract"] = "independent-slots/coherent-orientation-v1"
    from .._semantic_identity import semantic_digest
    digest = semantic_digest(payload)
    return ExecutionPlan(bound_program, numerics, tuple(planned), digest, domain,
                         semantic_plan, lowered_plan, dynamics=dynamics, response_weighting=weighting,
                         temporal_plan=temporal_plan,
                         temporal_resolution_diagnostics=temporal_resolution_diagnostics)
