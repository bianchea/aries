"""General graph dependencies and exact outgoing-branch reuse."""
import numpy as np
from aries.gaussian import block_chain as bc
from aries.internal_gaussian_kernel import _harmonic_branch_dependencies


def test_dependencies_follow_graph_and_not_interval_names():
    nodes=('a','b','c','d')
    edges=(('a','b','launch'),('b','c','hold'),('c','d','read'))
    labels,eligible=_harmonic_branch_dependencies(nodes,edges)
    assert labels[:2]==('launch','read')
    assert eligible==frozenset((0,1,3))
    mapping={'launch':'omega','hold':'alpha','read':'zeta'}
    renamed=tuple((a,b,mapping[t]) for a,b,t in edges)
    order,other=_harmonic_branch_dependencies(nodes,renamed)
    assert order==tuple(mapping[t] for t in labels) and other==eligible
    # A non-chain graph declines this optimization; no numerical model change.
    assert _harmonic_branch_dependencies(nodes,(('a','b','x'),('a','c','y'),('a','d','z')))==((),None)
    assert _harmonic_branch_dependencies(('a',),())==((),None)


def test_prepared_schur_message_is_exact_and_reused_only_with_same_rhs():
    rng=np.random.default_rng(72);m=4
    X=rng.normal(size=(m,m));Y=rng.normal(size=(m,m))
    A=X.T@X+3*np.eye(m)+1j*(Y+Y.T)
    B=rng.normal(size=(m,m))+1j*rng.normal(size=(m,m))
    rhs=rng.normal(size=(m,2))+1j*rng.normal(size=(m,2));combined=np.c_[B,rhs]
    cache=bc._PivotCache()
    first=cache.eliminate(A,combined,1e-12,m)
    second=cache.eliminate(A,combined,1e-12,m)
    assert second[2]['branch_reused'] and first[4] is second[4]
    expected=np.linalg.solve(A,combined)
    np.testing.assert_allclose(first[4][0],B.T@expected[:,:m],rtol=2e-14,atol=2e-14)
    np.testing.assert_allclose(first[4][1],B.T@expected[:,m:],rtol=2e-14,atol=2e-14)
    different=cache.eliminate(A,np.c_[2*B,rhs],1e-12,m)
    assert not different[2].get('branch_reused',False)
    np.testing.assert_allclose(different[4][0],4*first[4][0],rtol=2e-14,atol=2e-14)
    assert len(cache.entries)<=cache.max_entries


def test_shuffled_batch_restores_full_tensor_order(tmp_path):
    from tests.helpers.canonical_calculation import canonical_third_order_ensemble
    m=6;J=np.eye(m);a=.43;J[:2,:2]=[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]
    rng=np.random.default_rng(775)
    ensemble,_=canonical_third_order_ensemble(tmp_path,mode_count=m,duschinsky=J,
        ht_gradient=.02*(rng.normal(size=(3,m))+1j*rng.normal(size=(3,m))))
    grid=np.array(np.meshgrid([.11,.23],[.31,.37],[.43,.59,.71],indexing='ij')).reshape(3,-1).T
    grid=grid[rng.permutation(len(grid))]
    rows=[dict(zip(('t1','t2','t3'),r)) for r in grid]
    for history in (0,4):
        k=ensemble.pathways[history].experiment.molecular_kernel;k.runtime_context.gaussian_backend='block_chain'
        reference=[k.evaluate(row) for row in rows]
        actual=k.evaluate_batch(rows)
        for key in actual:
            np.testing.assert_allclose(actual[key],np.stack([x[key] for x in reference]),rtol=3e-10,atol=3e-13)
