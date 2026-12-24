"""Complete compact batching: exact moments, phase, per-tuple safety and fallback."""
import numpy as np
import pytest
from aries.gaussian import block_chain as bc
from aries.auto_phase_safe_gaussian import SelectedCovariance


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('selection', ['mean','columns','full','projected'])
def test_batched_chain_uses_same_solver_as_scalar_and_dense(reverse,selection):
    rng=np.random.default_rng(818);b,q,m=3,4,5
    w=bc.BlockChainWorkspace(q,m,True,b)
    w.diagonal[:]=3+rng.random((b,q,m))+1j*rng.normal(size=(b,q,m))
    w.source[:]=rng.normal(size=(b,q,m))+1j*rng.normal(size=(b,q,m))
    for j in range(q-1):w.off_diagonal[j,j+1]=.1*(rng.normal(size=(b,m))+1j*rng.normal(size=(b,m)))
    D=rng.normal(size=(b,q*m,2))+1j*rng.normal(size=(b,q*m,2))
    kw=dict(mean={},columns={'covariance_columns':(0,9,17)},full={'return_covariance':True},projected={'covariance_rhs':D})[selection]
    order=tuple(reversed(range(q))) if reverse else tuple(range(q))
    result=bc.solve_block_chain(w,order,**kw)
    for i in range(b):
        scalar=bc.BlockChainWorkspace(q,m,True);scalar.diagonal[:]=w.diagonal[i];scalar.source[:]=w.source[i]
        scalar.off_diagonal.update({edge:array[i] for edge,array in w.off_diagonal.items()})
        skw=dict(kw)
        if 'covariance_rhs' in skw:skw['covariance_rhs']=D[i]
        ref=bc.solve_block_chain(scalar,order,**skw)
        A,source=bc.reconstruct_global(scalar)
        np.testing.assert_allclose(result.mean[i],np.linalg.solve(A,source),rtol=2e-14,atol=2e-15)
        np.testing.assert_allclose(result.mean[i],ref.mean,rtol=2e-14,atol=2e-15)
        np.testing.assert_allclose(result.logdet[i],ref.logdet,rtol=2e-14,atol=2e-15)
        if result.covariance is not None:np.testing.assert_allclose(result.covariance[i],ref.covariance,rtol=2e-14,atol=2e-15)
    assert np.all(result.solve_residual<1e-14)


def test_bad_tuple_cannot_hide_in_batch_and_phase_is_unwrapped():
    w=bc.BlockChainWorkspace(1,186,True,3);w.diagonal[:]=3+5j
    result=bc.solve_block_chain(w,(0,))
    assert np.all(result.logdet.imag>50*np.pi)
    w.diagonal[1,0,0]=-1
    with pytest.raises(bc.BlockChainNumericalError,match='ACCRETIVITY'):bc.solve_block_chain(w,(0,))
    w.diagonal[1,0,0]=1e-14
    with pytest.raises(bc.BlockChainNumericalError,match='CONDITIONING'):bc.solve_block_chain(w,(0,),accretivity_threshold=0)


def test_batched_selected_covariance_keeps_ordinary_transpose():
    rng=np.random.default_rng(12);A=rng.normal(size=(3,6,6))+1j*rng.normal(size=(3,6,6));A=A+A.swapaxes(-1,-2)
    selected=SelectedCovariance(A[:,:,:2],(0,1),('left','middle','right'),2)
    np.testing.assert_array_equal(selected.block('left','right'),A[:,:2,4:])
    np.testing.assert_array_equal(selected[1:].block('right','left'),A[1:,4:,:2])


@pytest.mark.parametrize('kind', ['fc','ht','pure_ht','mixed'])
def test_full_molecular_batch_tensor_and_fallback(tmp_path,kind):
    from tests.helpers.canonical_calculation import canonical_third_order_ensemble
    rng=np.random.default_rng(581);m=6;J=np.eye(m)
    if kind=='mixed':
        a=.43;J[:2,:2]=[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]
    kwargs=dict(mode_count=m,duschinsky=J,ground_frequency=np.linspace(.8,1.2,m),excited_frequency=np.linspace(1.,1.7,m),
                ht_gradient=np.zeros((3,m)) if kind=='fc' else .02*(rng.normal(size=(3,m))+1j*rng.normal(size=(3,m))))
    ensemble,_=canonical_third_order_ensemble(tmp_path,**kwargs)
    for history in (0,4):
        k=ensemble.pathways[history].experiment.molecular_kernel;ctx=k.runtime_context
        ctx.gaussian_backend='block_chain'
        if kind=='pure_ht':
            # Same existing fixture convention used by the independent-mode tests.
            for key,value in ctx.coefficients.items():
                if np.shape(value)==(3,):ctx.coefficients[key]=np.zeros_like(value)
            ctx.coefficients=dict(ctx.coefficients)
        rows=[{'t1':.11+i*.017,'t2':.23+i*.011,'t3':.37+i*.023} for i in range(35)]
        expected=[k.evaluate(row) for row in rows]
        ctx.block_chain_diagnostics.clear();actual=k.evaluate_batch(rows)
        for key in actual:
            reference=np.stack([x[key] for x in expected])
            np.testing.assert_allclose(actual[key],reference,rtol=3e-10,atol=3e-13)
            assert np.linalg.norm(reference)>0
        diagnostic=ctx.block_chain_diagnostics
        assert len(diagnostic)==len(rows)
        if kind!='mixed':
            assert all(d.get('batched_mode_diagonal') for d in diagnostic)
            assert max(d['batch_size'] for d in diagnostic)<=32
            if kind!='fc':assert all(d['rhs_count']<1+d['projected_direction_count'] for d in diagnostic)
        else:assert not any(d.get('batched_mode_diagonal') for d in diagnostic)


def test_zero_time_alias_retains_scalar_identity_semantics(tmp_path):
    from tests.helpers.canonical_calculation import canonical_third_order_ensemble
    ens,_=canonical_third_order_ensemble(tmp_path,mode_count=6)
    k=ens.pathways[0].experiment.molecular_kernel;k.runtime_context.gaussian_backend='block_chain'
    rows=[{'t1':.11,'t2':.23,'t3':t} for t in (0.,.37,.39)]
    expected=[k.evaluate(row) for row in rows];actual=k.evaluate_batch(rows)
    for key in actual:np.testing.assert_allclose(actual[key],np.stack([x[key] for x in expected]),rtol=3e-10,atol=3e-13)
