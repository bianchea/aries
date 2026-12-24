"""Immutable affine temporal problems and resolved numerical rules.

Coordinate labels are descriptive. Numerical meaning comes from operations,
slopes, bounds and values. Worker scheduling never belongs in these records.
"""
from dataclasses import dataclass, field
from typing import Protocol
import numpy as np
from .._semantic_identity import semantic_digest


@dataclass(frozen=True)
class AffineTemporalMap:
    """Physical event times ``t = offsets + slopes @ q``.

    Rows are events in chronological order; columns are independent coordinates.
    A column of ones is a global translation only when its duration differences
    vanish. Arrays are stored as tuples for stable serialization and hashing.
    """
    offsets: tuple[float, ...]
    slopes: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        offsets = tuple(float(x) for x in self.offsets)
        slopes = tuple(tuple(float(x) for x in row) for row in self.slopes)
        a = np.asarray(slopes, float)
        if a.ndim != 2 or len(offsets) != len(a) or not np.isfinite(a).all() or not np.isfinite(offsets).all():
            raise ValueError('affine temporal map requires finite rectangular event slopes')
        object.__setattr__(self, 'offsets', offsets)
        object.__setattr__(self, 'slopes', slopes)

    def event_times(self, coordinates):
        """Evaluate event times; leading dimensions of coordinates are preserved."""
        return np.asarray(coordinates) @ np.asarray(self.slopes).T + self.offsets

    @property
    def duration_slopes(self):
        """Adjacent event differences, independent of common absolute origin."""
        return np.diff(np.asarray(self.slopes), axis=0)

    @property
    def global_origins(self):
        a = np.asarray(self.slopes)
        return tuple(int(i) for i in np.flatnonzero(np.all(a == 1., axis=0)))


@dataclass(frozen=True)
class Coordinate:
    """One independent coordinate inferred from declared mathematical operations.

    Transformed coordinates carry a Fourier sign and physical frequency range.
    Fixed/retained coordinates carry physical values, never a quadrature order.
    """
    label: str
    role: str
    bounds: tuple[float, float] | tuple = ()
    values: tuple[float, ...] = ()
    transform_sign: int = 1
    frequency_range: tuple[float, float] | tuple = ()
    output_label: str | None = None

    def __post_init__(self):
        if self.role not in {'transformed', 'integrated', 'retained', 'fixed', 'global_origin'}:
            raise ValueError(f'unknown temporal coordinate role {self.role!r}')
        if self.transform_sign not in (-1, 1):
            raise ValueError('Fourier sign must be -1 or +1')
        for name in ('bounds', 'frequency_range', 'values'):
            object.__setattr__(self, name, tuple(float(x) for x in getattr(self, name)))
        for name in ('bounds', 'frequency_range'):
            x = getattr(self, name)
            valid=(np.isfinite(x).all() if name=='frequency_range' else not np.isnan(x).any())
            if x and (len(x) != 2 or not valid or x[0] > x[1]):
                raise ValueError(f'{name} must have finite ordered endpoints')
        if not np.isfinite(self.values).all():
            raise ValueError('coordinate values must be finite')
        if self.role == 'fixed' and len(self.values) != 1:
            raise ValueError('fixed coordinate needs exactly one physical value')
        if self.role == 'retained' and not self.values:
            raise ValueError('retained coordinate needs physical samples')
        if self.role in {'transformed', 'integrated'} and (not self.bounds or self.bounds[0] == self.bounds[1]):
            raise ValueError(f'{self.role} coordinate {self.label} has no finite integration bounds')
        if self.role == 'transformed' and not self.frequency_range:
            raise ValueError(f'transformed coordinate {self.label} has no frequency range')

    def scientific_value(self):
        """Labels do not change the temporal mathematics."""
        result={key: value for key, value in vars(self).items()
                if key not in {'label', 'output_label'}}
        if any(not np.isfinite(x) for x in self.bounds):
            result['bounds']=tuple(x if np.isfinite(x) else '+infinity' if x>0 else '-infinity'
                                   for x in self.bounds)
        return result


@dataclass(frozen=True)
class Interval:
    """One private integration interval, with mathematical localization only.

    ``bounds`` are the numerical enclosure; ``original_bounds`` retain the
    physical measure. Breakpoints must cover known narrow features. No other
    coordinate, quantum history or field belongs to this description.
    """
    label: str
    bounds: tuple
    original_bounds: tuple = ()
    breakpoints: tuple = ()
    localization_scale: float | None = None
    localization_center: float | None = None
    role: str = 'integrated'
    tail_omitted: bool = False

    def __post_init__(self):
        for name in ('bounds', 'original_bounds', 'breakpoints'):
            object.__setattr__(self, name, tuple(float(x) for x in getattr(self, name)))
        if len(self.bounds) != 2 or np.isnan(self.bounds).any() or self.bounds[0] > self.bounds[1]:
            raise ValueError('interval requires ordered bounds')
        if self.localization_scale is not None and (not np.isfinite(self.localization_scale) or self.localization_scale <= 0):
            raise ValueError('localization scale must be positive and finite')


@dataclass(frozen=True)
class TemporalProblem:
    """Affine event geometry, operations and explicit resolution dependencies.

    ``dependencies[j]`` lists coordinates whose rules are needed before j.
    Physical integration windows are inputs, separate from numerical orders.
    """
    coordinates: tuple[Coordinate, ...]
    event_map: AffineTemporalMap
    dependencies: tuple[tuple[int, ...], ...] = ()
    stationary: bool = True
    support_plan: object | None = None
    empty_domain: bool = False
    transform_slopes: tuple[tuple[float, ...], ...] = ()
    ordered_event_coordinates: tuple[int, ...] = ()
    event_supports: tuple[tuple[float, float], ...] = ()
    # Transforms of retained source coordinates are separate from the source
    # sampling rule. Each record is (coordinate index, sign, omega_min,
    # omega_max); output-bin density is intentionally absent.
    retained_transforms: tuple[tuple[int, int, float, float], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, 'coordinates', tuple(self.coordinates))
        supports = tuple(tuple(float(v) for v in b) for b in self.event_supports)
        if supports and (len(supports) not in {len(self.coordinates), len(self.coordinates)-1}
                         or any(len(b) != 2 or not np.isfinite(b).all() or b[0] > b[1] for b in supports)
                         or not np.array_equal(self.event_map.slopes, np.eye(len(self.coordinates)))
                         or any(self.event_map.offsets)):
            raise ValueError('absolute ordered supports require finite affine event coordinates')
        object.__setattr__(self, 'event_supports', supports)
        transforms = tuple(tuple(float(v) for v in item)
                           for item in self.retained_transforms)
        for item in transforms:
            if (len(item) != 4 or int(item[0]) != item[0] or
                    int(item[1]) != item[1] or int(item[1]) not in (-1, 1) or
                    not np.isfinite(item).all() or item[2] > item[3]):
                raise ValueError('retained transforms need coordinate, sign and finite frequency endpoints')
            index = int(item[0])
            if index < 0 or index >= len(self.coordinates) or self.coordinates[index].role != 'retained':
                raise ValueError('retained transform must reference a retained temporal coordinate')
        object.__setattr__(self, 'retained_transforms', transforms)
        n = len(self.coordinates)
        order = tuple(self.ordered_event_coordinates)
        if order and (order != tuple(range(n)) or
                      self.coordinates[-1].role != 'fixed' or
                      any(c.role != 'integrated' for c in self.coordinates[:-1]) or
                      not np.array_equal(self.event_map.slopes, np.eye(n)) or
                      any(self.event_map.offsets)):
            raise ValueError('ordered event domain requires chronological events ending at a fixed event')
        object.__setattr__(self, 'ordered_event_coordinates', order)
        if np.asarray(self.event_map.slopes).shape[1] != n:
            raise ValueError('event map and coordinate count differ')
        if not self.dependencies:
            object.__setattr__(self, 'dependencies', ((),)*n)
        else:
            object.__setattr__(self, 'dependencies', tuple(tuple(d) for d in self.dependencies))
        if len(self.dependencies) != n:
            raise ValueError('one dependency list is required per coordinate')
        for j, deps in enumerate(self.dependencies):
            if any(i < 0 or i >= n or i == j for i in deps):
                raise ValueError('invalid temporal coordinate dependency')
        for j, c in enumerate(self.coordinates):
            if c.role == 'global_origin' and j not in self.event_map.global_origins:
                raise ValueError('global origin must translate every event equally')
        targets = tuple(j for j, c in enumerate(self.coordinates) if c.role == 'transformed')
        if not self.transform_slopes:
            object.__setattr__(self, 'transform_slopes', tuple(
                tuple(float(i == j) for i in range(n)) for j in targets))
        else:
            slopes = tuple(tuple(float(v) for v in row) for row in self.transform_slopes)
            if len(slopes) != len(targets) or any(len(row) != n or not np.isfinite(row).all() for row in slopes):
                raise ValueError('transform slopes must match transformed operations and coordinates')
            object.__setattr__(self, 'transform_slopes', slopes)
        self.resolution_order()

    def transform_phase_interval(self, coordinate):
        """Affine Fourier phase range along one independent coordinate.

        An observation-time transform may depend on several durations and the
        origin. A transform of an independent duration has a unit slope vector.
        Physical frequency endpoints, never output-bin counts, determine this
        interval. Different declared transforms simply contribute additively.
        """
        from .phase import experimental_phase_range
        terms=[];ranges={}
        operations=(c for c in self.coordinates if c.role=='transformed')
        for operation,slopes in zip(operations,self.transform_slopes):
            name=operation.output_label or operation.label
            span=operation.frequency_range
            if name in ranges and ranges[name]!=span:raise ValueError('shared experimental frequency ranges differ')
            ranges[name]=span;terms.append((name,operation.transform_sign*slopes[coordinate]))
        return experimental_phase_range(0.,terms,ranges)

    def resolution_order(self):
        pending = set(range(len(self.coordinates)))
        result = []
        while pending:
            ready = sorted(j for j in pending if not pending.intersection(self.dependencies[j]))
            if not ready:
                raise ValueError('cyclic temporal coordinate dependencies')
            result.extend(ready)
            pending.difference_update(ready)
        return tuple(result)

    @property
    def identity(self):
        return semantic_digest({'coordinates': tuple(c.scientific_value() for c in self.coordinates),
                                'event_map': self.event_map, 'dependencies': self.dependencies,
                                'stationary': self.stationary,
                                'empty_domain': self.empty_domain,
                                'transform_slopes': self.transform_slopes,
                                'retained_transforms': self.retained_transforms,
                                **({'event_supports': self.event_supports} if self.event_supports else {}),
                                **({'ordered_event_coordinates': self.ordered_event_coordinates}
                                   if self.ordered_event_coordinates else {}),
                                'support_geometry': None if self.support_plan is None else {
                                    'event_windows': self.support_plan.transformed_observation.event_windows,
                                    'origin_order': self.support_plan.transformed_observation.field_origin_order}})


class BandwidthProvider(Protocol):
    """Cheap backend description of conditional temporal difficulty.

    Providers return ``CoordinateDifficulty`` covering the physical conditional
    domain without evaluating the expensive molecular response. The description
    separates exact carriers, residual phase limits and amplitude importance.
    A structurally constant weight may use the phase-only fast path. The older
    ``phase_interval`` interface is accepted only with an explicit weight or a
    structurally constant integrand declaration.
    """
    def describe_coordinate(self, problem, coordinate, resolved_rules): ...


@dataclass(frozen=True)
class CoordinateRule:
    """One frozen source quadrature rule and compact resolution provenance."""
    order: int | None = None
    carrier: float = 0.
    residual_interval: tuple[float, float] = (0., 0.)
    kappa_max: float = 0.
    phase_order: int | None = None
    defects: tuple[tuple[int, float], ...] = ()
    amplitude_representation: str = ''
    conditional_context_count: int = 1
    backend_identity: str = ''
    segment_orders: tuple[int, ...] = ()
    segment_methods: tuple[str, ...] = ()
    nodes: tuple[float, ...] = ()
    weights: tuple[float, ...] = ()
    carriers: tuple[float, ...] = ()
    # Explanations are recorded by the selecting owner, never inferred from nodes.
    method: str = field(default='', compare=False, metadata={'scientific_identity': False})
    selection: str = field(default='', compare=False, metadata={'scientific_identity': False})
    reason: str = field(default='', compare=False, metadata={'scientific_identity': False})
    segment_bounds: tuple = field(default=(), compare=False, metadata={'scientific_identity': False})
    mapping_parameters: tuple = field(default=(), compare=False, metadata={'scientific_identity': False})
    error_scope: str = field(default='', compare=False, metadata={'scientific_identity': False})
    estimator_status: str = field(default='available', compare=False, metadata={'scientific_identity': False})
    estimator_note: str = field(default='', compare=False, metadata={'scientific_identity': False})


@dataclass(frozen=True)
class ResolvedTemporalPlan:
    """Frozen temporal mathematics consumed by execution, with no scheduling.

    Every integrated/transformed coordinate has a concrete quadrature rule.
    Identity includes tolerance and rules; labels, workers and timing are absent.
    """
    problem: TemporalProblem
    rules: tuple[CoordinateRule, ...]
    tolerance: float
    support_plan: object | None = None
    support_diagnostics: object | None = field(default=None, compare=False, hash=False, repr=False)
    policy_identity: str = ''
    node_blocks: tuple = field(default=(), compare=False, hash=False, repr=False)
    origin_rule: object | None = field(default=None, compare=False, hash=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, 'rules', tuple(self.rules))
        if len(self.rules) != len(self.problem.coordinates) or self.tolerance <= 0:
            raise ValueError('resolved rules must match the temporal problem')
        for c, r in zip(self.problem.coordinates, self.rules):
            if c.role in {'integrated', 'transformed'} and (r.order is None or r.order < 1):
                raise ValueError(f'coordinate {c.label} has no resolved quadrature')

    @property
    def identity(self):
        return semantic_digest({'problem': self.problem.identity, 'rules': self.rules,
                                'tolerance': self.tolerance, 'policy': self.policy_identity})


@dataclass(frozen=True)
class CoordinateDifficulty:
    """Backend-neutral phase and cheap amplitude coverage for one coordinate.

    ``weight`` evaluates a residual conditional surrogate on arbitrary physical
    probes, returning [probe, context] values. If ``encodes_residual_phase`` is
    true, the surrogate already contains weighted molecular residual phases;
    multiplying phase extrema again would double-count them. The exact affine
    carrier remains separate and enters only the transform kernel.

    ``residual_interval`` encloses the complete residual frequency content.
    ``phase_shift_interval`` encloses additional linear phases not represented
    by an encoded weight. The weighted defect tests that entire shift interval;
    unencoded weights instead use the complete residual interval once.

    This is empirical numerical metadata, not a spectral-error certificate.
    ``scientific_identity`` fingerprints the backend assumptions and inputs.
    """
    residual_interval: tuple[float, float]
    carrier: float
    weight: object | None = None
    encodes_residual_phase: bool = False
    constant_weight: bool = False
    context_count: int = 1
    representation: str = ''
    scientific_identity: str = ''
    phase_shift_interval: tuple[float, float] = (0., 0.)
    integration_breaks: tuple[float, ...] = ()
    context_points: tuple = ()
    estimator_status: str = field(default='available', compare=False, metadata={'scientific_identity': False})
    localization_scale: float | None = None

    def __post_init__(self):
        if self.localization_scale is not None and (not np.isfinite(self.localization_scale) or self.localization_scale<=0):
            raise ValueError('localization scale must be finite and positive')
        breaks = tuple(float(value) for value in self.integration_breaks)
        if not np.isfinite(breaks).all() or any(b<=a for a,b in zip(breaks,breaks[1:])):
            raise ValueError('integration breaks must be finite and strictly increasing')
        object.__setattr__(self,'integration_breaks',breaks)
        low, high = self.residual_interval
        if not np.isfinite((low, high, self.carrier)).all() or low > high:
            raise ValueError('backend returned an invalid phase/amplitude interval')
        if self.context_count < 1:
            raise ValueError('amplitude coverage needs at least one conditional context')
        a, b = self.phase_shift_interval
        if not np.isfinite((a, b)).all() or a > b:
            raise ValueError('unencoded phase-shift interval must be finite and ordered')


@dataclass(frozen=True)
class SupportIntegrand:
    """Prebound Gaussian weight and cheap phase data for clipped supports.

    Each Gaussian factor is (width, center, carrier, phase, amplitude, sign).
    Optional characterization fields are not consulted by initial planning.
    Ordinary binding supplies only scalar optical data and physical decay.
    """
    field_key: tuple
    monomials: tuple
    readout_factors: tuple
    readout_prefactor: complex
    vertex_prefactors: tuple
    interval_dephasing: tuple
    phase_keys: tuple = ()
    carriers: tuple = ()
    bandwidth: object = field(default=None, compare=False, hash=False, repr=False)


@dataclass(frozen=True)
class GaussianFactor:
    argument: AffineTemporalMap
    width: float
    carrier: float = 0.
    coefficient: complex = 1.

    def __post_init__(self):
        if len(self.argument.offsets)!=1 or not np.isfinite(self.width) or self.width<=0:
            raise ValueError('scalar Gaussian requires one affine argument and a positive finite width')


@dataclass(frozen=True)
class ExponentialFactor:
    argument: AffineTemporalMap
    rate: complex
    experimental_phase: bool = True

    def __post_init__(self):
        if len(self.argument.offsets)!=1 or not np.isfinite(self.rate):
            raise ValueError('scalar exponential requires one affine argument and finite rate')


@dataclass(frozen=True)
class DeltaFactor:
    argument: AffineTemporalMap
    coefficient: complex = 1.

    def __post_init__(self):
        if len(self.argument.offsets)!=1:
            raise ValueError('a scalar delta factor requires one affine equation')


@dataclass(frozen=True)
class FourierWindowFactor:
    """Real acquisition window on one physical affine Fourier argument."""
    argument: AffineTemporalMap
    kind: str
    hwhm: float

    def __post_init__(self):
        if (len(self.argument.offsets) != 1 or self.kind not in {'lorentzian', 'gaussian'}
                or not np.isfinite(self.hwhm) or self.hwhm <= 0):
            raise ValueError('Fourier window needs one affine argument and a positive finite HWHM')


@dataclass(frozen=True)
class QuadraticFactor:
    precision: tuple
    linear: tuple
    constant: complex = 0.
    # Independently reduced experimental coefficient; empty means all of linear.
    experimental_linear: tuple = ()


@dataclass(frozen=True)
class TemporalHarmonic:
    """Coefficient at a specified event-time section, with exp(-i omega T).

    This is a harmonic coefficient, not a sampled Dirac spectral distribution.
    The reference map uses the coordinate chart at extraction (after any
    recorded fixed/delta substitutions).
    """
    frequency: float
    reference: AffineTemporalMap
    reference_time: float = 0.
    output_index: tuple = ()

    def __post_init__(self):
        if not np.isfinite((self.frequency,self.reference_time)).all() or len(self.reference.offsets)!=1:
            raise ValueError('harmonic needs a finite frequency/time and one affine time reference')
        if self.frequency==0:object.__setattr__(self,'frequency',0.)
        object.__setattr__(self,'output_index',tuple(self.output_index))

    def factor(self, time):
        return np.exp(-1j*self.frequency*(np.asarray(time)-self.reference_time))

    def as_dict(self):
        return dict(frequency=self.frequency,reference_offsets=self.reference.offsets,
                    reference_slopes=self.reference.slopes,reference_time=self.reference_time,
                    output_index=self.output_index)


@dataclass(frozen=True)
class TemporalPreparationStep:
    """Small immutable mathematical provenance; never a second numerical plan.

    A substitution maps output coordinates into input coordinates. For scalar
    marginalization it is absent: no point substitution represents an integral.
    """
    kind: str
    input_problem: TemporalProblem
    output_problem: TemporalProblem
    substitution: AffineTemporalMap | None = None
    exact: bool = True
    details: tuple = ()


@dataclass(frozen=True)
class TemporalIntegral:
    """One affine integral; the adjacent event map is the molecular argument.

    Numerical source coordinates have finite bounds supplied by physical tail
    information. Transforms and retained outputs use Coordinate's dispositions.
    Scalar factors describe dependencies in this same coordinate basis.
    """
    problem: TemporalProblem
    factors: tuple = ()
    coefficient: complex = 1.
    constraints: tuple = ()
    fourier_offsets: tuple = ()
    scalar_kernel: object | None = None
    output_axes: tuple = ()
    frequency_precision: tuple = ()
    tail_estimates: tuple = ()
    reductions: tuple = ()
    # An explicit coefficient request permits quotienting a full-line common
    # translation. Without it, an integrated absolute-time axis is a measure.
    stationary_reference: int | None = None
    harmonics: tuple[TemporalHarmonic, ...] = ()
    preparation_history: tuple[TemporalPreparationStep, ...] = field(
        default=(), compare=False, repr=False, metadata={'scientific_identity': False})
    # Descriptive source records supplied by a binder. Never executed or used
    # for reductions/rule selection; the mathematical problem remains above.
    source_provenance: tuple = field(default=(), compare=False, repr=False,
        metadata={'scientific_identity': False})

    def __post_init__(self):
        object.__setattr__(self,'factors',tuple(self.factors))
        object.__setattr__(self,'constraints',tuple(self.constraints))
        object.__setattr__(self,'harmonics',tuple(self.harmonics))
        if self.stationary_reference is not None and (not isinstance(self.stationary_reference,int)
                or not 0<=self.stationary_reference<len(self.problem.event_map.offsets)):
            raise ValueError('stationary reference must identify an event in the affine map')

    @property
    def identity(self):
        bound=lambda x:x if np.isfinite(x) else '+infinity' if x>0 else '-infinity'
        constraints=tuple((a,bound(lo),bound(hi)) for a,lo,hi in self.constraints)
        kernel=None if self.scalar_kernel is None else self.scalar_kernel.as_dict()
        if kernel is not None and kernel.get('output_axes'):
            kernel=dict(kernel,output_axes=tuple(values for _,values in kernel['output_axes']))
        content=(self.problem.identity,self.factors,self.coefficient,
                                constraints,self.fourier_offsets,
                                kernel,tuple(values for _,values in self.output_axes),self.frequency_precision,
                                tuple(probability for _,probability in self.tail_estimates))
        return semantic_digest(content if self.stationary_reference is None and not self.harmonics else
                               (*content,self.stationary_reference,self.harmonics))


@dataclass(frozen=True)
class IntegralPlan:
    integral: TemporalIntegral
    resolved: ResolvedTemporalPlan
    inner_coordinates: tuple
    inner_events: tuple
    operations: tuple
    estimated_rows: int
    constraints: tuple = ()
    parameter_cases: tuple = ()
    parameter_axes: tuple = ()
    original_integral: TemporalIntegral | None = field(default=None, compare=False, repr=False,
        metadata={'scientific_identity': False})

    @property
    def identity(self):
        original=(self.integral.identity,self.resolved.identity,self.inner_coordinates,self.constraints)
        return semantic_digest(original if not self.parameter_cases else
            (*original,tuple((indices,p.identity) for indices,p in self.parameter_cases),self.parameter_axes))


@dataclass(frozen=True)
class IntegralBlock:
    coordinates: np.ndarray
    events: np.ndarray
    molecular_intervals: np.ndarray
    weights: np.ndarray
    parameter_case: int | None = None
