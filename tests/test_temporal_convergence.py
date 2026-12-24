"""Independent complex integrals exercise advisory planning and frozen refinement."""
from dataclasses import replace
import numpy as np
import pytest
from aries import temporal
from aries.temporal.model import Coordinate,AffineTemporalMap,TemporalProblem,TemporalIntegral,CoordinateDifficulty,CoordinateRule
from aries.temporal.convergence import ConvergenceLimit,needs_assessment,resource_estimate


def finite(difficulty=None,bounds=(0.,1.)):
    raw=TemporalIntegral(TemporalProblem((Coordinate('q','integrated',bounds=bounds),),
        AffineTemporalMap((0.,0.),((0.,),(1.,)))))
    return temporal.prepare(raw,difficulty,tolerance=1e-6)


def evaluator(function):
    def evaluate(plan):
        output=None;rows=0
        for block in temporal.iter_blocks(plan):
            value=np.asarray(function(block.molecular_intervals))
            if output is None:output=np.zeros((1,*value.shape[1:]),complex)
            temporal.accumulate(plan,block,value,output);rows+=len(value)
        return output,{'source_rows':rows,'molecular_evaluations':rows}
    return evaluate


@pytest.mark.parametrize('provider',[None,{0:CoordinateDifficulty((0.,0.),0.,weight=lambda x:np.zeros((len(x),2)))},
    {0:CoordinateDifficulty((0.,0.),0.,weight=lambda x:np.exp(-1e7*(x-.1234)**2))}])
def test_advisory_estimator_preserves_nonzero_complex_tensor(provider):
    plan=finite(provider);identity=plan.identity
    assert needs_assessment(plan)
    f=lambda rows:np.column_stack((np.exp(33j*rows[:,0]),1e-8*np.exp(79j*rows[:,0])))
    value,refined,evidence,_=temporal.assess(plan,evaluator(f),verify=True)
    expected=(np.exp(1j*np.array([33.,79.]))-1)/(1j*np.array([33.,79.]))*np.array([1.,1e-8])
    np.testing.assert_allclose(value[0],expected,rtol=1e-6,atol=1e-22)
    assert plan.identity==identity and refined.identity!=identity
    assert evidence.status=='empirical_convergence'
    assert all(c['previous']!=c['refined'] for c in evidence.comparisons)


def test_optional_importance_is_not_evaluated_during_initialization():
    def bad(*args):pytest.fail('optional molecular importance evaluated during initialization')
    plan=finite({0:CoordinateDifficulty((0.,0.),0.,weight=bad)})
    assert plan.resolved.rules[0].estimator_status=='inconclusive'
    assert 'molecular convergence unverified' in plan.resolved.rules[0].estimator_note
    value,_,evidence,_=temporal.assess(plan,evaluator(lambda r:np.exp(1j*r[:,0])),verify=True)
    np.testing.assert_allclose(value,(np.exp(1j)-1)/1j,rtol=1e-9)
    assert evidence.certified_error is None


def test_coherent_cancellation_and_absolute_criterion():
    plans=(finite(),finite())
    def evaluate(frozen):
        a,sa=evaluator(lambda r:np.exp(11j*r[:,0]))(frozen[0])
        b,sb=evaluator(lambda r:-(1-1e-6)*np.exp(11j*r[:,0]))(frozen[1])
        return a+b,{'source_rows':sa['source_rows']+sb['source_rows']}
    value,_,evidence,_=temporal.assess(plans,evaluate,absolute_tolerance=1e-15,verify=True)
    np.testing.assert_allclose(value,1e-6*(np.exp(11j)-1)/11j,rtol=1e-6,atol=1e-15)
    assert evidence.absolute_tolerance==1e-15


def test_conditional_coordinates_refine_without_replacing_domain():
    # 0<r<q<1: integral exp(i*q)*r dr dq, independent polynomial antiderivative.
    problem=TemporalProblem((Coordinate('q','integrated',bounds=(0.,1.)),Coordinate('r','integrated',bounds=(0.,1.))),
        AffineTemporalMap((0.,0.,0.),((0.,0.),(0.,1.),(1.,0.))))
    plan=temporal.prepare(TemporalIntegral(problem),tolerance=1e-7)
    value,refined,evidence,_=temporal.assess(plan,evaluator(lambda r:np.exp(1j*r.sum(axis=1))*r[:,0]),verify=True)
    expected=.5*(np.exp(1j)*(1-2/1j-2)+2)
    # Independently scipy quad, not the production rule.
    from scipy.integrate import quad
    ref=quad(lambda q:.5*q*q*np.cos(q),0,1,epsabs=1e-13)[0]+1j*quad(lambda q:.5*q*q*np.sin(q),0,1,epsabs=1e-13)[0]
    np.testing.assert_allclose(value,ref,rtol=1e-8)
    assert refined.constraints==plan.constraints
    assert {c['coordinate'] for c in evidence.comparisons}=={0,1,'joint'}


def test_resource_limit_precedes_tensor_evaluation():
    plan=finite();called=[]
    with pytest.raises(ConvergenceLimit) as caught:
        temporal.assess(plan,lambda p:called.append(p),max_source_rows=1,verify=True)
    assert not called and caught.value.evidence.status=='resource_limit'
    assert caught.value.last_value is None


def test_cached_history_work_is_not_reserved_again_for_coherent_refinement():
    plans=(finite(),finite());cache={};visited=0
    def evaluate(frozen):
        nonlocal visited
        total=0j;rows=0
        for j,p in enumerate(frozen):
            key=(j,p.identity)
            if key not in cache:
                value,stats=evaluator(lambda r:np.exp(.1j*r[:,0]))(p)
                cache[key]=value;rows+=stats['source_rows']
            total+=cache[key]
        visited+=rows
        return total,dict(source_rows=rows,molecular_evaluations=rows)
    evaluate.estimate_work=lambda frozen:dict(source_rows=sum(p.estimated_rows
        for j,p in enumerate(frozen) if (j,p.identity) not in cache))
    value,_,evidence,_=temporal.assess(plans,evaluate,max_source_rows=80,verify=True)
    np.testing.assert_allclose(value,2*np.expm1(.1j)/.1j,rtol=1e-12)
    assert evidence.status=='empirical_convergence' and visited==40  # GL8 + nonnested GL12, two histories


def test_last_tensor_survives_refinement_budget():
    plan=finite()
    with pytest.raises(ConvergenceLimit) as caught:
        temporal.assess(plan,evaluator(lambda r:np.exp(83j*r[:,0])),max_source_rows=plan.estimated_rows,verify=True)
    assert caught.value.last_value is not None
    assert caught.value.evidence.status=='resource_limit'


def test_fixed_rule_identity_and_explicit_verification():
    raw=finite().original_integral
    plan=temporal.prepare(raw,fixed_rules={0:CoordinateRule(8)})
    assert not needs_assessment(plan)
    _,same,evidence,_=temporal.assess(plan,evaluator(lambda r:r[:,0]))
    assert same is plan and evidence.comparisons==()
    _,new,evidence,_=temporal.assess(plan,evaluator(lambda r:r[:,0]),verify=True)
    assert evidence.comparisons[0]['previous']!=evidence.comparisons[0]['refined']
    assert evidence.status=='empirical_convergence'


def test_streaming_has_no_product_allocation():
    from aries.temporal.nodes import freeze_axis_rules
    p=TemporalProblem(tuple(Coordinate(str(j),'integrated',bounds=(0.,1.)) for j in range(7)),
        AffineTemporalMap(tuple(0. for _ in range(8)),tuple(tuple(float(k<j) for k in range(7)) for j in range(8))))
    from aries.temporal.model import ResolvedTemporalPlan
    plan=ResolvedTemporalPlan(p,(CoordinateRule(32),)*7,1e-6)
    frozen=freeze_axis_rules(plan)
    assert not frozen.node_blocks and all(len(r.nodes)==32 for r in frozen.rules)


def test_shared_measure_cannot_upgrade_inconclusive_molecular_evidence():
    from tests.test_laplace import integral,contract
    from aries.temporal.integral import retained_plan
    cases=tuple(((j,),temporal.prepare(integral(g,(.1,.4)),tolerance=1e-6)) for j,g in enumerate((.3,.6)))
    family=retained_plan(cases,(Coordinate('gamma','retained',values=(.3,.6)),),
        (('gamma',(.3,.6)),('q',(.1,.4))))
    assert needs_assessment(family)
    value,_,evidence,_=temporal.assess(family,lambda p:(contract(p,lambda t:np.exp(-2j*t))[0],{'source_rows':p.estimated_rows}),verify=True)
    reference=np.array([[1/(g-1j*(w-2)) for w in (.1,.4)] for g in (.3,.6)])
    np.testing.assert_allclose(value.reshape(2,2),reference,rtol=1e-6)
    assert evidence.status=='empirical_convergence'




def test_component_absolute_criteria_are_explicit_and_serializable():
    import json
    plan=finite()
    value,_,evidence,_=temporal.assess(plan,evaluator(lambda r:np.column_stack((np.exp(33j*r[:,0]),np.zeros(len(r))))),
        absolute_tolerance=(1e-12,1e-14),verify=True)
    assert evidence.absolute_tolerance==(1e-12,1e-14)
    json.dumps(evidence.as_dict())
    assert value[0,1]==0


def test_explicit_source_budget_is_shared_with_tensor_assessment(monkeypatch):
    plan=finite()
    callback=evaluator(lambda r:np.ones(len(r)))
    monkeypatch.setenv('ARIES_TEMPORAL_MAX_SOURCE_ROWS','8')
    with pytest.raises(ConvergenceLimit,match='budget'):
        temporal.assess(plan,callback,verify=True)
    monkeypatch.setenv('ARIES_TEMPORAL_MAX_SOURCE_ROWS','1000')
    value,_,evidence,_=temporal.assess(plan,callback,verify=True)
    np.testing.assert_allclose(value,1.)
    assert evidence.status=='empirical_convergence'
