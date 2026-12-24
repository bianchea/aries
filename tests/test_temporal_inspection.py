"""Independent affine checks and inspection of real frozen numerical contracts."""
from dataclasses import replace
import json
import numpy as np
import pytest
from aries.temporal.model import (Coordinate,AffineTemporalMap,TemporalProblem,TemporalIntegral,
    CoordinateRule,CoordinateDifficulty,GaussianFactor,DeltaFactor,ExponentialFactor)
from aries.temporal import prepare,iter_blocks,accumulate
from aries.results.inspection import describe_plan,problem_record,render,inspect_calculation,dependency_graph


def test_random_coupled_affine_relationships():
    rng=np.random.default_rng(731)
    for _ in range(25):
        origin=rng.normal(size=3)
        B=np.vstack((origin,origin+np.cumsum(rng.uniform(.1,1.,size=(3,3)),axis=0)))
        a=np.r_[0.,np.cumsum(rng.uniform(.1,1.,size=3))]
        p=TemporalProblem(tuple(Coordinate(f'q{i}','retained',values=(.1,.3)) for i in range(3)),
            AffineTemporalMap(tuple(a),tuple(map(tuple,B))))
        record=problem_record(p);q=rng.uniform(.1,.3,size=(7,3))
        times=a+q@B.T
        np.testing.assert_allclose(q@np.array(record['affine_event_map']['slopes']).T+
            record['affine_event_map']['offsets'],times)
        np.testing.assert_allclose(q@np.array(record['molecular_duration_map']['slopes']).T+
            record['molecular_duration_map']['offsets'],np.diff(times),atol=2e-15)


def test_exact_substitution_history_and_identity_are_read_only():
    coords=(Coordinate('x','integrated',bounds=(0.,2.)),Coordinate('pin','fixed',values=(.2,)),
            Coordinate('origin','global_origin'))
    p=TemporalProblem(coords,AffineTemporalMap((0.,0.),((0.,0.,1.),(1.,1.,1.))))
    raw=TemporalIntegral(p,(DeltaFactor(AffineTemporalMap((-.7,),((1.,1.,0.),))),
        ExponentialFactor(AffineTemporalMap((0.,),((0.,0.,1.),)),.3j)))
    plan=prepare(raw);identity=plan.identity
    rec=describe_plan(plan,detail=True)
    assert [s['kind'] for s in rec['coordinate_transformations']]==[
        'fixed_substitution','delta_elimination','stationary_harmonic_factorization']
    assert rec['original_coordinate_count']==3 and rec['remaining_coordinate_count']==0
    for step in rec['coordinate_transformations']:
        t=step['substitution'];u=np.zeros(len(step['output_coordinates']))
        q=np.array(t['offsets'])+np.array(t['slopes'])@u
        before=step['input_problem']['affine_event_map'];after=step['output_problem']['affine_event_map']
        np.testing.assert_allclose(np.array(before['offsets'])+np.array(before['slopes'])@q,
            np.array(after['offsets'])+np.array(after['slopes'])@u)
    assert plan.identity==identity
    # New diagnostic-only fields do not change scientific identity.
    modified=replace(plan,original_integral=None)
    assert modified.identity==identity
    renamed=replace(raw,problem=replace(p,coordinates=tuple(replace(c,label='renamed'+str(i)) for i,c in enumerate(coords))))
    assert prepare(renamed).identity==identity


def test_gaussian_marginal_is_not_reported_as_point_substitution():
    p=TemporalProblem((Coordinate('s','global_origin'),),AffineTemporalMap((0.,1.),((1.,),(1.,))))
    plan=prepare(TemporalIntegral(p,(GaussianFactor(AffineTemporalMap((-.3,),((1.,),)),.4),)))
    r=describe_plan(plan,detail=True)
    assert r['coordinate_transformations'][-1]['kind']=='gaussian_schur_complement'
    assert r['coordinate_transformations'][-1]['substitution'] is None
    assert r['original_coordinate_count']==1 and r['remaining_coordinate_count']==0
    assert sum(b.weights.sum() for b in iter_blocks(plan))==pytest.approx(.4*np.sqrt(2*np.pi))


def test_methods_are_owned_by_resolver_not_inferred_from_spacing():
    p=TemporalProblem((Coordinate('x','transformed',bounds=(0.,1.),values=(.1,.4),frequency_range=(.1,.4)),),
        AffineTemporalMap((0.,1.),((0.,),(1.,))))
    from aries.temporal.resolution import resolve_temporal_plan
    trap=resolve_temporal_plan(p,explicit_nodes={0:[0.,.1,.7,1.]},materialize=False)
    rec=describe_plan(trap)
    assert rec['quadrature_rules'][0]['method']=='trapezoidal'
    assert rec['quadrature_rules'][0]['fourier_contraction']=='direct_weighted_contraction'
    d={0:CoordinateDifficulty((-.2,.5),.1,constant_weight=True)}
    auto=prepare(TemporalIntegral(p),d)
    r=describe_plan(auto)['quadrature_rules'][0]
    assert r['method']=='gauss_legendre' and r['selection']=='automatic'
    from aries.temporal.integral import retained_plan
    renamed=replace(auto.resolved.rules[0],reason='different prose',method='presentation label')
    assert replace(auto.resolved,rules=(renamed,)).identity==auto.resolved.identity


def test_segmented_rules_and_retained_no_measure():
    p=TemporalProblem((Coordinate('x','integrated',bounds=(0.,1.)),Coordinate('delay','retained',values=(0.,.2))),
        AffineTemporalMap((0.,1.),((0.,0.),(1.,1.))))
    d={0:CoordinateDifficulty((0.,0.),0.,constant_weight=True,integration_breaks=(.3,.7))}
    plan=prepare(TemporalIntegral(p),d)
    r=describe_plan(plan)['quadrature_rules']
    assert r[0]['method']=='segmented_gauss_legendre'
    assert len(r[0]['segments']['orders'])==3
    assert r[1]['method']=='no_integration' and r[1]['order'] is None


def test_node_export_streams_bounded_source_rows(tmp_path):
    from aries.results.inspection import export_nodes
    p=TemporalProblem((Coordinate('x','integrated',bounds=(0.,1.)),),AffineTemporalMap((0.,1.),((0.,),(1.,))))
    plan=prepare(TemporalIntegral(p),fixed_rules={0:CoordinateRule(520)})
    dest=tmp_path/'nodes.jsonl';export_nodes([((0,),plan)],dest)
    blocks=[json.loads(line) for line in dest.read_text().splitlines()]
    assert len(blocks)==3 and sum(len(b['weights']) for b in blocks)==520
    assert all(len(b['weights'])<=256 for b in blocks)


def test_laplace_reduction_is_not_gauss_laguerre():
    p=TemporalProblem((Coordinate('x','integrated',bounds=(.2,np.inf)),),
        AffineTemporalMap((0.,1.),((0.,),(0.,))))
    plan=prepare(TemporalIntegral(p,(ExponentialFactor(AffineTemporalMap((0.,),((1.,),)),.4+.7j),)))
    r=describe_plan(plan)
    assert r['original_coordinate_table'][0]['treatment']=='analytic_laplace'
    assert r['analytically_eliminated_coordinate_count']==1
    assert r['numerical_dimensions']==0 and not r['quadrature_rules']


def test_nonunit_delta_jacobian_is_reported_and_executed():
    p=TemporalProblem((Coordinate('x','integrated',bounds=(0.,1.)),),
        AffineTemporalMap((0.,0.),((0.,),(1.,))))
    plan=prepare(TemporalIntegral(p,(DeltaFactor(AffineTemporalMap((-.6,),((2.,),))),)))
    r=describe_plan(plan,detail=True)
    assert dict(r['coordinate_transformations'][0]['details'])['jacobian']==.5
    assert sum(b.weights.sum() for b in iter_blocks(plan))==pytest.approx(.5)
    assert r['reduced_problem']['molecular_duration_map']['offsets']==pytest.approx([.3])


def test_two_coordinate_schur_group_keeps_true_joint_semantics():
    p=TemporalProblem((Coordinate('s','global_origin'),Coordinate('u','global_origin')),
        AffineTemporalMap((0.,1.),((1.,1.),(1.,1.))))
    from aries.temporal.model import QuadraticFactor
    Q=np.array([[2.,.3],[.3,1.4]])
    plan=prepare(TemporalIntegral(p,(QuadraticFactor(tuple(map(tuple,Q)),(0.,0.)),)))
    r=describe_plan(plan,detail=True)
    group,=r['coordinate_transformations']
    assert group['kind']=='gaussian_schur_complement' and group['substitution'] is None
    assert group['input_coordinates']==['s','u'] and group['output_coordinates']==[]
    assert sum(b.weights.sum() for b in iter_blocks(plan))==pytest.approx(2*np.pi/np.sqrt(np.linalg.det(Q)),abs=2e-14)


def test_export_respects_stored_nonrectangular_nodes(tmp_path):
    from aries.temporal.model import ResolvedTemporalPlan
    from aries.temporal.nodes import TemporalNodes
    from aries.results.inspection import export_nodes
    p=TemporalProblem((Coordinate('x','integrated',bounds=(0.,1.)),),AffineTemporalMap((0.,0.),((0.,),(1.,))))
    q=np.array([[.1],[.4],[.9]]);w=np.array([.2,.5,.3])
    source=TemporalNodes(q,q,w)
    resolved=ResolvedTemporalPlan(p,(CoordinateRule(2),),1e-8,node_blocks=(source,))
    path=tmp_path/'stored.jsonl';export_nodes([((0,),resolved)],path)
    records=[json.loads(s) for s in path.read_text().splitlines()]
    np.testing.assert_array_equal(records[0]['coordinates'],q)
    np.testing.assert_array_equal(records[0]['weights'],w)
