"""Independent scalar checks for approximate, preparation-only resolution."""
from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.special import roots_legendre
from aries.gaussian.resolution_surrogate import IndependentFCHistory, SurrogateUnavailable
from aries.temporal.weighted_estimator import estimate_order, EstimationLimit


def inputs(ket=('e',), bra=('g',), *, strength=.8, energy=.12, omega=.007):
    class Surface:
        def __init__(self, shift, energy):
            self.shift, self.energy = shift, energy
        def arrays(self, count):
            return np.array([omega]), np.array([self.shift]), self.energy
    term = NS(coordinate_factors=(), coefficient_factors=(), scale=1.)
    source = NS(initial_ket_surface='g', initial_bra_surface='g',
                initial_boundary=NS(kind='pure_product'),
                intervals=tuple(NS(ket_surface=k, bra_surface=b) for k, b in zip(ket, bra)),
                interactions=(NS(expansion_terms=(term,)),), readouts=())
    return NS(source_path=source, n_modes=1, zero_coefficients=frozenset(),
              surfaces={'g': Surface(0., 0.), 'e': Surface(np.sqrt(2 * strength / omega), energy)})


def test_fc_surrogate_matches_exact_displaced_oscillator():
    model = IndependentFCHistory(inputs())
    times = np.linspace(0, 5000, 301)
    expected = np.exp(-.12j * times - .8 * (1 - np.exp(-.007j * times)))
    np.testing.assert_allclose(model(times[:, None]), expected, atol=4e-13, rtol=4e-13)


def test_fc_surrogate_keeps_complete_branch_history():
    q = np.random.default_rng(32).uniform(0, 2000, (70, 3))
    ket, bra = ('e', 'g', 'e'), ('g', 'g', 'g')
    forward = IndependentFCHistory(inputs(ket, bra))(q)
    reverse = IndependentFCHistory(inputs(bra, ket))(q)
    same = IndependentFCHistory(inputs(ket, ket))(q)
    np.testing.assert_allclose(reverse, forward.conj(), atol=3e-13)
    np.testing.assert_allclose(same, 1., atol=3e-13)


def test_fc_surrogate_approximates_pure_ht_and_declines_unknown_boundary():
    data = inputs()
    data.source_path.initial_boundary.kind = 'thermal'
    with pytest.raises(SurrogateUnavailable):
        IndependentFCHistory(data)
    data = inputs()
    data.source_path.interactions[0].expansion_terms[0].coordinate_factors = ('q',)
    np.testing.assert_allclose(IndependentFCHistory(data)(np.array([[0.]])), 1.)


@pytest.mark.parametrize('tolerance', [1e-4, 1e-5])
def test_selected_rule_matches_independent_gaussian_integrals(tolerance):
    frequencies = np.linspace(-18., 25., 17)
    contexts = np.array([[.4, 0.], [2., 0.], [5.1, 0.]])
    def evaluate(rows):
        center, time = rows.T
        return np.exp(-.5 * ((time - center) / .22)**2 - .3 * time)[:, None] * np.exp(1j * time[:, None] * frequencies)
    result = estimate_order((0., 8.), contexts, 1, evaluate, tolerance)
    x, w = roots_legendre(result.order)
    t = 4 * (1 + x)
    for center in contexts[:, 0]:
        rows = np.column_stack((np.full(len(t), center), t))
        actual = 4 * w @ evaluate(rows)
        reference = quad_vec(lambda z: np.exp(-.5 * ((z-center)/.22)**2 - .3*z + 1j*frequencies*z),
                             0., 8., epsabs=1e-12, epsrel=1e-12)[0]
        assert np.max(abs(actual-reference)) < tolerance * .22


def test_zeros_and_exhausted_budgets_do_not_establish_resolution():
    with pytest.raises(EstimationLimit, match='all-zero'):
        estimate_order((0., 1.), [[0.]], 0, lambda q: np.zeros(len(q)), 1e-4)
    with pytest.raises(EstimationLimit, match='budget'):
        estimate_order((0., 1.), [[0.]], 0, lambda q: np.ones(len(q)), 1e-4, row_budget=10)


def test_rotating_frame_calibration_uses_combined_phase():
    def probe(detuning):
        return estimate_order((0., 40.), [[0.]], 0,
            lambda q: np.exp(-.2*q[:, 0] + 1j*detuning*q[:, 0]), 1e-5)
    assert probe(.3).order < probe(15.).order


def test_tighter_tolerance_and_longer_undamped_range_require_resolution():
    f = lambda q: np.exp(7j*q[:, 0])
    loose = estimate_order((0., 5.), [[0.]], 0, f, 1e-3)
    tight = estimate_order((0., 5.), [[0.]], 0, f, 1e-6)
    long = estimate_order((0., 15.), [[0.]], 0, f, 1e-6)
    assert loose.order <= tight.order < long.order


def test_inactive_spectator_modes_do_not_increase_the_estimated_order():
    data = inputs()
    active = IndependentFCHistory(data)
    data.n_modes = 40
    for name, surface in data.surfaces.items():
        shift, energy = surface.shift, surface.energy
        surface.arrays = lambda count, shift=shift, energy=energy: (
            np.full(count, .007), np.r_[shift, np.zeros(count-1)], energy)
    spectators = IndependentFCHistory(data)
    times = np.linspace(0., 2000., 201)[:, None]
    np.testing.assert_allclose(active(times), spectators(times), atol=3e-12)
    def choose(model):
        return estimate_order((0., 2000.), [[0.]], 0,
            lambda q: model(q) * np.exp((-.002 + .12j) * q[:, 0]), 1e-4)
    assert choose(active).order == choose(spectators).order


def test_stronger_dephasing_shortens_the_estimated_decay_window():
    def choose(gamma):
        return estimate_order((0., np.log(1000.)/gamma), [[0.]], 0,
            lambda q: np.exp((-gamma+2j)*q[:, 0]), 1e-4)
    assert choose(.5).order < choose(.2).order


def test_estimated_rules_execute_once_but_explicit_verification_still_refines():
    from aries.temporal import prepare, assess, iter_blocks, accumulate
    from aries.temporal.model import Coordinate, TemporalProblem, AffineTemporalMap, TemporalIntegral, CoordinateRule
    from aries.temporal.convergence import needs_assessment
    problem = TemporalProblem((Coordinate('duration', 'integrated', bounds=(0., 1.)),),
                              AffineTemporalMap((0., 0.), ((0.,), (1.,))))
    plan = prepare(TemporalIntegral(problem), fixed_rules={0: CoordinateRule(8, estimator_status='estimated')}, tolerance=1e-5)
    assert not needs_assessment(plan)
    calls = []
    def evaluate(current):
        out = np.zeros(1, complex)
        for block in iter_blocks(current):
            accumulate(current, block, np.exp(20j*block.molecular_intervals[:, 0]), out)
        calls.append(current.estimated_rows)
        return out, dict(source_rows=current.estimated_rows)
    _, _, evidence, _ = assess(plan, evaluate)
    assert len(calls) == 1 and evidence.status == 'a_priori_estimate'
    calls.clear()
    value, _, evidence, _ = assess(plan, evaluate, verify=True)
    assert len(calls) > 1 and evidence.status == 'empirical_convergence'
    np.testing.assert_allclose(value, np.expm1(20j)/(20j), atol=1e-7)


def test_complex_cancellation_uses_moment_not_unsigned_envelope():
    frequency = 31.5
    result = estimate_order((0., 20.), [[0.]], 0,
        lambda q: np.exp((-.1+1j*frequency)*q[:, 0]), 1e-5)
    x, w = roots_legendre(result.order)
    actual = 10 * w @ np.exp((-.1+1j*frequency)*10*(1+x))
    reference = np.expm1((-.1+1j*frequency)*20)/(-.1+1j*frequency)
    assert abs(actual-reference)/abs(reference) < 1e-5


def test_adapter_ignores_output_bin_density_and_records_planning_budget(monkeypatch):
    from aries.spectroscopy.temporal_estimator import estimate_rectangular_plan
    from aries.spectroscopy import temporal_binding
    from aries.temporal.model import Coordinate, TemporalProblem
    from aries.temporal.inference import chronological_event_map
    from aries.temporal.convergence import planning_budget, planning_record
    monkeypatch.setattr(temporal_binding, 'bind_bandwidth_inputs', lambda path: inputs())
    path = NS(experiment=NS(interval_dephasing=(.002,)))
    def problem(bins):
        return TemporalProblem((Coordinate('duration', 'transformed', bounds=(0., 2000.),
                    values=tuple(np.linspace(.11,.13,bins)), frequency_range=(.11,.13)),
                    Coordinate('origin', 'global_origin')), chronological_event_map(1))
    with planning_budget():
        first, _ = estimate_rectangular_plan(problem(3), None, [path], tolerance=1e-4)
        assert planning_record()['operations']['weighted_fc_optical']['probes'] > 0
    with planning_budget():
        second, _ = estimate_rectangular_plan(problem(301), None, [path], tolerance=1e-4)
    assert first.rules[0].nodes == second.rules[0].nodes
    assert first.rules[0].estimator_status == 'estimated'
    assert first.rules[0].conditional_context_count == 1


def test_adapter_reports_exhausted_budget_without_switching_rules(monkeypatch):
    from aries.spectroscopy.temporal_estimator import estimate_rectangular_plan
    from aries.spectroscopy import temporal_binding
    from aries.temporal.model import Coordinate, TemporalProblem
    from aries.temporal.inference import chronological_event_map
    from aries.temporal.convergence import planning_budget, planning_record
    monkeypatch.setattr(temporal_binding, 'bind_bandwidth_inputs', lambda path: inputs())
    monkeypatch.setenv('ARIES_TEMPORAL_ESTIMATOR_PROBES', '1')
    path = NS(experiment=NS(interval_dephasing=(.002,)))
    problem = TemporalProblem((Coordinate('duration', 'integrated', bounds=(0., 20.)),
                               Coordinate('origin', 'global_origin')), chronological_event_map(1))
    with planning_budget():
        with pytest.raises(EstimationLimit, match='Automatic quadrature failed for duration'):
            estimate_rectangular_plan(problem, None, [path], tolerance=1e-4)
        work = planning_record()['operations']['weighted_fc_optical']
        assert work['probes'] == 0 and work['skipped'] == 1


def test_fixed_impulse_adapter_matches_independent_poisson_spectrum(monkeypatch):
    from scipy.special import gammaln
    from aries.spectroscopy.temporal_estimator import estimate_fixed_impulse_plan
    from aries.spectroscopy import temporal_binding
    from aries.temporal.phase import AffineImpulseContraction
    from aries.temporal.model import AffineTemporalMap
    from aries.temporal.convergence import planning_budget
    monkeypatch.setattr(temporal_binding, 'bind_bandwidth_inputs', lambda path: inputs())
    optical = AffineImpulseContraction(AffineTemporalMap((0.,), ((),)), 0., (), (), (1.,),
        (('frequency', (.11, .13)),), (), (), ((0., 2000.),), ((),), contact_factor=.5)
    path = NS(experiment=NS(interval_dephasing=(.002,)))
    with planning_budget():
        plan, diagnostic = estimate_fixed_impulse_plan(optical, [path], tolerance=1e-4)
    assert diagnostic['strategy'] == 'weighted_fixed_impulse'
    assert len(plan.rules) == 1 and plan.rules[0].estimator_status == 'estimated'
    t = np.asarray(plan.rules[0].nodes)
    weights = np.asarray(plan.rules[0].weights)
    frequencies = np.linspace(.11, .13, 51)  # withheld interior frequencies
    molecular = np.exp(-.12j*t - .8*(1-np.exp(-.007j*t)) - .002*t)
    actual = optical.weights(t[:, None], frequencies) @ (weights*molecular)
    quanta = np.arange(35)
    probability = np.exp(-.8 + quanta*np.log(.8) - gammaln(quanta+1))
    z = -.002 + 1j*(frequencies[:, None] - .12 - .007*quanta)
    reference = .5 * (np.expm1(2000*z)/z) @ probability
    assert np.max(abs(actual-reference))/np.max(abs(reference)) < 1e-4


def test_long_phase_search_is_bounded_and_checks_the_padded_rule():
    sampled = []
    def evaluate(rows):
        sampled.append(len(rows))
        return np.exp(1800j * rows[:, 0])
    estimate = estimate_order((0., 1.), [[0.]], 0, evaluate, 1e-5)
    assert estimate.order in sampled
    assert estimate.surrogate_rows == sum(sampled) < 16000
    x, w = roots_legendre(estimate.order)
    exact = np.expm1(1800j) / 1800j
    actual = .5 * w @ np.exp(900j * (1 + x))
    assert abs(actual - exact) < 1e-5 * abs(exact)


def test_quiet_context_can_still_determine_the_order():
    contexts = np.array([[0., j] for j in range(6)])
    def evaluate(rows):
        x, j = rows.T
        return np.where(j == 5, .2*np.exp(130j*x), 1.)
    estimate = estimate_order((0., 1.), contexts, 0, evaluate, 1e-5)
    x, w = roots_legendre(estimate.order)
    actual = .1 * w @ np.exp(65j * (1 + x))
    assert abs(actual - .2*np.expm1(130j)/130j) < 1e-5


def test_fc_contour_cancels_common_propagation_and_combines_signed_times():
    model = IndependentFCHistory(inputs(('g','e','e','g'), ('g','g','e','g')))
    rows = np.random.default_rng(92).uniform(0, 100000, (260, 4))
    t = rows[:, 1]
    expected = np.exp(-.12j*t - .8*(1 - np.exp(-.007j*t)))
    np.testing.assert_allclose(model(rows), expected, atol=1e-11, rtol=1e-11)


def test_weight_screening_respects_weak_signals_and_vanishing_fc():
    from aries.spectroscopy.temporal_estimator import _weighted_fc
    seen = []
    def model(rows):
        seen.extend(rows[:, 0])
        return (rows[:, 0] > 0).astype(complex)
    rows = np.arange(4.)[:, None]
    weights = np.array([[1., 0.], [1e-20, 1e-19], [0., 0.], [0., 0.]])
    actual = _weighted_fc(model, rows, np.zeros(1), weights)
    np.testing.assert_array_equal(actual, weights * (rows > 0))
    assert seen == [0., 1.]
    with pytest.raises(EstimationLimit, match="nonfinite"):
        _weighted_fc(model, rows, np.zeros(1), weights + np.inf)


def test_batched_displaced_history_matches_individual_fc_samples():
    data = inputs(('e', 'g', 'e'), ('g', 'g', 'g'))
    shift = data.surfaces['e'].shift
    data.surfaces['e'].arrays = lambda n: (np.array([.0085]), np.array([shift]), .12)
    model = IndependentFCHistory(data)
    rows = np.column_stack((np.linspace(0, 34000, 137), np.full(137, 320.), np.full(137, 2700.)))
    individual = np.array([model(q[None, :])[0] for q in rows])
    np.testing.assert_allclose(model(rows), individual, rtol=2e-11, atol=2e-11)


def test_multisurface_cross_term_and_coherence():
    data = inputs(('e', 'f'), ('g', 'g'))
    data.surfaces['f'] = type(data.surfaces['e'])(-6., .19)
    t = np.array([[10., 33.], [204., 402.], [0., 0.]])
    u = np.sqrt(.8)
    v = -6 * np.sqrt(.007/2)
    a, b = t.T
    z = lambda t: np.expm1(-.007j*t)
    expected = np.exp(-1j*(.12*a + .19*b) + u*(u-v)*z(a) + v*(v-u)*z(b) + u*v*z(a+b))
    np.testing.assert_allclose(IndependentFCHistory(data)(t), expected, atol=1e-13)
    data.source_path.initial_bra_surface = 'e'
    np.testing.assert_allclose(IndependentFCHistory(data)(t[-1:]), np.exp(-.4))


def test_cached_correlation_matches_direct_sum_at_signed_times():
    data = inputs()
    data.n_modes = 40
    omega = np.linspace(.001, .015, 40)
    for surface in data.surfaces.values():
        surface.arrays = lambda n,s=surface: (omega, np.full(n, s.shift/6), s.energy)
    t = np.linspace(-10000., 10000., 701)
    actual = IndependentFCHistory(data)(t[:, None])
    expected = np.exp(-.12j*t + np.expm1(-1j*t[:, None]*omega) @ (
        .5*omega*(data.surfaces['e'].shift/6)**2))
    np.testing.assert_allclose(actual, expected, rtol=0., atol=3e-6)


def test_uncalibrated_plan_does_not_trigger_a_second_molecular_run():
    from aries.temporal import prepare, assess
    from aries.temporal.model import Coordinate, TemporalProblem, AffineTemporalMap, TemporalIntegral
    p = TemporalProblem((Coordinate('q', 'integrated', bounds=(0., 1.)),),
                        AffineTemporalMap((0., 0.), ((0.,), (1.,))))
    plan = prepare(TemporalIntegral(p), tolerance=1e-3)
    calls = []
    def evaluate(source):
        calls.append(source.identity)
        return np.ones(1), {'source_rows': source.estimated_rows}
    _, frozen, evidence, _ = assess(plan, evaluate)
    assert frozen is plan and calls == [plan.identity]
    assert not evidence.comparisons and evidence.status == 'a_priori_estimate'


def test_four_transformed_durations_are_estimated(monkeypatch):
    from aries.spectroscopy import temporal_binding
    from aries.spectroscopy.temporal_estimator import estimate_rectangular_plan
    from aries.temporal.inference import chronological_event_map
    from aries.temporal.model import Coordinate, TemporalProblem
    data = inputs(('e',)*4, ('g',)*4)
    monkeypatch.setattr(temporal_binding, 'bind_bandwidth_inputs', lambda path: data)
    axes = tuple(Coordinate(f't{i}', 'transformed', bounds=(0., 10.),
                            values=(.1, .14), frequency_range=(.1, .14)) for i in range(4))
    problem = TemporalProblem(axes + (Coordinate('origin', 'global_origin'),),
                              chronological_event_map(4))
    path = NS(experiment=NS(interval_dephasing=(.002,)*4))
    plan, _ = estimate_rectangular_plan(problem, None, [path], tolerance=1e-3)
    assert all(r.order > 0 and r.estimator_status == 'estimated' for r in plan.rules[:4])


def test_field_free_history_without_origin_uses_weighted_calibration(monkeypatch):
    from aries.spectroscopy import temporal_binding
    from aries.temporal.model import Coordinate, TemporalProblem, AffineTemporalMap
    monkeypatch.setattr(temporal_binding, 'bind_bandwidth_inputs', lambda path: inputs())
    problem = TemporalProblem((Coordinate('delay', 'transformed', bounds=(0., 2000.),
        values=(.11, .13), frequency_range=(.11, .13)),),
        AffineTemporalMap((0., 0.), ((0.,), (1.,))))
    path = NS(experiment=NS(interval_dephasing=(.002,)))
    plan = temporal_binding.resolve_event_frequencies(problem, (path,), tolerance=1e-3)
    assert plan.rules[0].estimator_status == 'estimated'
    assert len(plan.rules) == 1


def test_single_interval_curvature_against_number_basis():
    from scipy.linalg import eigh
    data = inputs(strength=.3, energy=.1, omega=.008)
    shift = data.surfaces['e'].shift
    data.surfaces['e'].arrays = lambda n: (np.array([.012]), np.array([shift]), .1)
    a = np.diag(np.sqrt(np.arange(1, 45)), 1)
    q = (a + a.T) / np.sqrt(2*.008)
    p = 1j * (a.T - a) * np.sqrt(.008/2)
    x = q - shift*np.eye(len(q))
    energy, states = eigh((p@p + .012**2 * (x@x))/2)
    t = np.linspace(0., 1500., 51)[:, None]
    expected = np.exp(-1j*t*(.1 + energy - .004)) @ abs(states[0])**2
    np.testing.assert_allclose(IndependentFCHistory(data)(t), expected, atol=1e-11, rtol=0.)


def test_projected_phase_uses_displacement_and_final_state_range():
    from aries.spectroscopy.temporal_binding import MolecularPhase
    data = inputs(strength=2.)
    ground = NS(surface='g')
    plan = NS(states=(ground, NS(surface='e'), ground),
              intervals=(NS(active_state=NS(surface='e')),))
    def band(width):
        provider = MolecularPhase.projected(plan, data, {'projection_width': width})
        return provider.describe_direction(np.ones(1))
    assert band(0.).carrier == pytest.approx(-.1235)
    assert band(0.).residual_interval[1] > .007
    assert band(.3).residual_interval == pytest.approx((-.3, .3))


def test_gaussian_window_combines_pulse_separation_and_decay():
    from aries.spectroscopy.temporal_estimator import _damped_gaussian_domain
    from aries.temporal.model import AffineTemporalMap, Coordinate, TemporalProblem
    from aries.temporal.optical import AffineGaussianOpticalContraction

    problem = TemporalProblem(tuple(Coordinate(str(j), 'integrated', bounds=(0, 10000))
                                    for j in range(2)),
                              AffineTemporalMap((0., 0., 0.), ((0., 0.), (1., 0.), (1., 1.))))
    optical = AffineGaussianOpticalContraction(
        widths=(10., 10.), centers=AffineTemporalMap((0., 50.), ((), ())),
        signed_carriers=(0., 0.), coefficients=(1., 1.))
    rates = np.array([0., .2])
    narrowed = _damped_gaussian_domain(problem, optical, rates, 1e-3)
    pulse, decay = [c.bounds[1] for c in narrowed.coordinates]
    assert 50 < pulse < 200
    assert 0 < decay < 200
    assert np.exp(-.2 * decay) < 1e-6
    assert np.exp(-((pulse - 50) / 20)**2) < 1e-6
    assert problem.coordinates[0].bounds == (0., 10000.)
    undamped = _damped_gaussian_domain(problem, optical, rates * 0, 1e-3)
    assert undamped.coordinates[1].bounds == (0., 10000.)
