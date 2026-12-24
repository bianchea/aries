"""Analytical Fourier–Laplace transforms for damped oscillations."""
import numpy as np
import pytest
from aries import temporal
from aries.temporal.model import (Coordinate, AffineTemporalMap, TemporalProblem,
    TemporalIntegral, ExponentialFactor, CoordinateDifficulty)


def integral(gamma, frequencies=(0.,), *, lower=0.):
    p=TemporalProblem((Coordinate('q','transformed',bounds=(lower,np.inf),values=frequencies,
        frequency_range=(min(frequencies),max(frequencies))),),AffineTemporalMap((0.,0.),((0.,),(1.,))))
    return TemporalIntegral(p,(ExponentialFactor(AffineTemporalMap((0.,),((1.,),)),gamma),))


def contract(plan,evaluator):
    output=None;rows=0
    for block in temporal.iter_blocks(plan):
        values=evaluator(block.molecular_intervals[:,0]);rows+=len(values)
        if output is None:
            count=np.prod([len(v) for _,v in plan.integral.output_axes]) if plan.integral.output_axes else np.prod([len(c.values) for c in plan.integral.problem.coordinates if c.role in {'retained','transformed'}])
            output=np.zeros((int(count),*values.shape[1:]),complex)
        temporal.accumulate(plan,block,values,output)
    return output,rows


@pytest.mark.parametrize('gamma',[.001,.2,20.])
@pytest.mark.parametrize('energy',[-1.,0.,2.])
@pytest.mark.parametrize('tolerance', [1e-6, 1e-8])
def test_generic_fourier_laplace(gamma,energy,tolerance):
    frequencies=(energy-.1,energy,energy+.3)
    plan=temporal.prepare(integral(gamma,frequencies),{0:CoordinateDifficulty((-energy,-energy),0.,constant_weight=True)},tolerance=tolerance)
    got,rows=contract(plan,lambda t:np.exp(-1j*energy*t))
    expected=1/(gamma-1j*(np.array(frequencies)-energy))
    assert np.linalg.norm(got-expected) <= tolerance * np.linalg.norm(expected)
    if tolerance == 1e-8:
        np.testing.assert_allclose(got,expected,rtol=1e-6,atol=1e-9)
    assert rows==plan.resolved.rules[0].order


def test_opaque_complex_tensor_and_polynomial():
    gamma=.3;omega=(.1,.4)
    plan=temporal.prepare(integral(gamma,omega),{0:CoordinateDifficulty((-.7,.2),0.,constant_weight=True)},tolerance=1e-7)
    got,_=contract(plan,lambda t:np.column_stack((np.exp(-.7j*t)+.2j*np.exp(.2j*t),t**2*np.exp(-.7j*t))))
    z=gamma-1j*(np.array(omega)-.7)
    expected=np.column_stack((1/z+.2j/(gamma-1j*(np.array(omega)+.2)),2/z**3))
    np.testing.assert_allclose(got,expected,rtol=1e-6,atol=1e-7)


def test_conditional_causal_lower_bound_and_nonunit_duration():
    # tau = 2q-r, hence the causal lower bound is q=r/2, not zero.
    from aries.temporal.integral import affine_difficulty
    from types import SimpleNamespace
    p=TemporalProblem((Coordinate('q','integrated',bounds=(0.,np.inf)),
        Coordinate('r','retained',values=(0.,.7,2.))),
        AffineTemporalMap((0.,0.),((0.,0.),(2.,-1.))))
    gamma=.4;energy=.3
    raw=TemporalIntegral(p,(ExponentialFactor(AffineTemporalMap((0.,),((2.,-1.),)),gamma),))
    provider=SimpleNamespace(interval_decay=(),describe_coordinate=lambda p,j,r:
        affine_difficulty(p,((-energy,-energy),),(0.,))[j])
    plan=temporal.prepare(raw,provider,tolerance=1e-6)
    assert plan.integral.coefficient == pytest.approx(.5)  # dq = d(tau)/2
    assert np.isfinite(plan.integral.problem.coordinates[0].bounds[1])
    got,_=contract(plan,lambda t:np.exp(-1j*energy*t))
    np.testing.assert_allclose(got,1/(2*(gamma+1j*energy)),rtol=1e-6,atol=1e-8)


def test_large_retained_shift_does_not_empty_the_half_line():
    p=TemporalProblem((Coordinate('q','integrated',bounds=(0.,np.inf)),
        Coordinate('delay','retained',values=(1e6,2e6))),
        AffineTemporalMap((0.,0.),((0.,0.),(1.,-1.))))
    raw=TemporalIntegral(p,(ExponentialFactor(AffineTemporalMap((0.,),((1.,-1.),)),.4),))
    plan=temporal.prepare(raw,{0:CoordinateDifficulty((-.3,-.3),0.,constant_weight=True)},tolerance=1e-6)
    got,_=contract(plan,lambda t:np.exp(-.3j*t))
    assert got is not None
    np.testing.assert_allclose(got,1/(.4+.3j),rtol=1e-6,atol=1e-8)
    np.testing.assert_array_equal(plan.integral.problem.event_map.duration_slopes[:, :len(p.event_map.offsets)-1], np.eye(len(p.event_map.offsets)-1))


def test_shifted_coupled_half_lines_keep_retained_measure_and_causality():
    p=TemporalProblem((Coordinate('q','integrated',bounds=(0.,np.inf)),
        Coordinate('s','integrated',bounds=(0.,np.inf)),
        Coordinate('delay','retained',values=(1e6,2e6))),
        AffineTemporalMap((0.,0.,0.),((0.,0.,0.),(1.,0.,-1.),(1.,1.,-1.))))
    a=AffineTemporalMap((0.,),((1.,0.,-1.),));b=AffineTemporalMap((0.,),((0.,1.,0.),))
    raw=TemporalIntegral(p,(ExponentialFactor(a,.4),ExponentialFactor(b,.7)))
    difficulty={0:CoordinateDifficulty((-.3,-.3),0.,constant_weight=True),
                1:CoordinateDifficulty((-.2,-.2),0.,constant_weight=True)}
    plan=temporal.prepare(raw,difficulty,tolerance=1e-6)
    out=np.zeros(2,complex)
    for block in temporal.iter_blocks(plan):
        assert np.all(block.molecular_intervals>=0)
        temporal.accumulate(plan,block,np.exp(-1j*block.molecular_intervals@np.array([.3,.2])),out)
    np.testing.assert_allclose(out,1/(.4+.3j)/(.7+.2j),rtol=1e-6,atol=1e-8)


def test_shifted_half_line_fourier_retains_physical_source_phase():
    frequencies=(.2,.4);delays=(1e6,2e6)
    p=TemporalProblem((Coordinate('q','transformed',bounds=(0.,np.inf),values=frequencies,
        frequency_range=(min(frequencies),max(frequencies))),
        Coordinate('delay','retained',values=delays)),
        AffineTemporalMap((0.,0.),((0.,0.),(1.,-1.))))
    raw=TemporalIntegral(p,(ExponentialFactor(AffineTemporalMap((0.,),((1.,-1.),)),.4),))
    plan=temporal.prepare(raw,{0:CoordinateDifficulty((-.3,-.3),0.,constant_weight=True)},tolerance=1e-6)
    got,_=contract(plan,lambda t:np.exp(-.3j*t))
    expected=np.array([[np.exp(1j*w*r)/(.4+1j*(.3-w)) for r in delays] for w in frequencies])
    np.testing.assert_allclose(got.reshape(2,2),expected,rtol=1e-6,atol=1e-8)


def test_skew_causal_cone_resolves_physical_durations():
    # tau=(q-r,2r-q); neither original coordinate is an independent positive
    # molecular interval, while det(d tau / d(q,r))=1.
    p=TemporalProblem((Coordinate('q','integrated',bounds=(0.,np.inf)),
        Coordinate('r','integrated',bounds=(0.,np.inf))),
        AffineTemporalMap((0.,0.,0.),((0.,0.),(1.,-1.),(0.,1.))))
    a=AffineTemporalMap((0.,),((1.,-1.),));b=AffineTemporalMap((0.,),((-1.,2.),))
    raw=TemporalIntegral(p,(ExponentialFactor(a,.4),ExponentialFactor(b,.7)))
    difficulty={0:CoordinateDifficulty((-.1,-.1),0.,constant_weight=True),
                1:CoordinateDifficulty((-.1,-.1),0.,constant_weight=True)}
    plan=temporal.prepare(raw,difficulty,tolerance=1e-6);out=np.zeros(1,complex)
    for block in temporal.iter_blocks(plan):
        temporal.accumulate(plan,block,np.exp(-1j*block.molecular_intervals@np.array([.3,.2])),out)
    np.testing.assert_allclose(out,1/(.4+.3j)/(.7+.2j),rtol=1e-6,atol=1e-8)
    np.testing.assert_array_equal(plan.integral.problem.event_map.duration_slopes[:, :len(p.event_map.offsets)-1], np.eye(len(p.event_map.offsets)-1))


def test_joint_slow_decay_is_not_truncated_at_the_first_interval_rate():
    # Gamma1=.4, Gamma2=.02. The earliest absolute source-time coordinate is
    # their sum, so cutting it at L/Gamma1 would lose the slow second interval.
    p=TemporalProblem((Coordinate('q','integrated',bounds=(0.,np.inf)),
        Coordinate('r','integrated',bounds=(0.,np.inf))),
        AffineTemporalMap((0.,0.,0.),((0.,0.),(1.,-1.),(1.,0.))))
    raw=TemporalIntegral(p,(ExponentialFactor(AffineTemporalMap((0.,),((1.,-1.),)),.4),
        ExponentialFactor(AffineTemporalMap((0.,),((0.,1.),)),.02)))
    difficulty={0:CoordinateDifficulty((-.3,-.3),0.,constant_weight=True),
                1:CoordinateDifficulty((.29,.29),0.,constant_weight=True)}
    plan=temporal.prepare(raw,difficulty,tolerance=1e-6);out=np.zeros(1,complex)
    for block in temporal.iter_blocks(plan):
        temporal.accumulate(plan,block,np.exp(-1j*block.molecular_intervals@np.array([.3,.01])),out)
    np.testing.assert_allclose(out,1/(.4+.3j)/(.02+.01j),rtol=1e-6,atol=1e-8)
def test_reference_phase_cancels_common_energy_origin(monkeypatch):
    from dataclasses import replace
    monkeypatch.setenv('ARIES_TEMPORAL_MEMORY_MIB', '16')
    source = integral(.001)
    def rows(origin):
        factor = replace(source.factors[0], rate=.001-1j*origin, experimental_phase=False)
        difficulty = CoordinateDifficulty((-.016, .016), -origin, constant_weight=True)
        return temporal.prepare(replace(source, factors=(factor,)), {0: difficulty},
                                tolerance=1e-3).estimated_rows
    assert rows(-1420.) == rows(0.)
