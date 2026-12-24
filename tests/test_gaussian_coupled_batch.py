"""Exact coupled factor batching, contiguous assembly and general fallback."""
import numpy as np
import pytest
from unittest.mock import patch
from aries.gaussian import block_chain as bc
from aries.internal_gaussian_kernel import GaussianFactor


@pytest.mark.parametrize('compact_boundary', [False, True])
def test_full_node_and_partial_scatter_match_dense_reference(compact_boundary):
    rng=np.random.default_rng(17);m=3;q=3
    # Reversed node layout checks ordinary transpose rather than conjugation.
    A=rng.normal(size=(6,6))+1j*rng.normal(size=(6,6));A=(A+A.T)/2
    B=np.diag([2+1j,3+.4j,4+.3j])
    if compact_boundary:B=bc.ModeDiagonalMatrix(np.diag(B)[None,None,:])
    factors=[GaussianFactor(tuple(range(6,9))+tuple(range(3,6)),A,rng.normal(size=6)),
             GaussianFactor(tuple(range(3)),B,np.ones(3)),
             GaussianFactor((4,0),np.array([[2,1+.3j],[1+.3j,2]]),np.array([.2,.3]))]
    w,c,order,edges=bc.direct_block_assembly(factors,range(q),m)
    actual,b=bc.reconstruct_global(w);expected=np.zeros((q*m,q*m),complex);source=np.zeros(q*m,complex)
    for f in factors:
        ix=np.array(f.variables);expected[np.ix_(ix,ix)]+=np.asarray(f.A);source[ix]+=f.b
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(b,source)
    assert set(edges)=={(0,1),(1,2)}


def test_contiguous_assembly_retains_symmetry_gate():
    bad=np.eye(4,dtype=complex);bad[0,2]=1j
    with pytest.raises(ValueError,match='COMPLEX_SYMMETRY_GATE'):
        bc.direct_block_assembly([GaussianFactor(tuple(range(4)),bad,np.zeros(4))],range(2),2)


@pytest.mark.parametrize('pure_ht', [False,True])
def test_coupled_batch_generates_uncached_factors_and_reuses_them(tmp_path,pure_ht):
    import aries.internal_gaussian_kernel as g
    from tests.helpers.canonical_calculation import canonical_third_order_ensemble
    m=6;angle=.43;J=np.eye(m);J[:2,:2]=[[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]
    rng=np.random.default_rng(582)
    ens,_=canonical_third_order_ensemble(tmp_path,mode_count=m,duschinsky=J,
        ground_frequency=np.linspace(.8,1.2,m),excited_frequency=np.linspace(1.,1.7,m),
        ht_gradient=.02*(rng.normal(size=(3,m))+1j*rng.normal(size=(3,m))))
    for history in (0,4):
        k=ens.pathways[history].experiment.molecular_kernel;ctx=k.runtime_context;ctx.gaussian_backend='block_chain'
        if pure_ht:
            ctx.coefficients={key:np.zeros_like(value) if np.shape(value)==(3,) else value for key,value in ctx.coefficients.items()}
        rows=[dict(t1=.11+i*.017,t2=.23+(i%3)*.011,t3=.37+i*.023) for i in range(19)]
        reference=[k.evaluate(row) for row in rows];ctx.propagation_factor_cache.clear()
        # No scalar factor construction on this eligible nonzero batch.
        with patch.object(g,'harmonic_propagation_factor',side_effect=AssertionError('scalar factor construction')):
            actual=k.evaluate_batch(rows)
        for key in actual:
            np.testing.assert_allclose(actual[key],np.stack([x[key] for x in reference]),rtol=3e-10,atol=3e-13)
            assert np.linalg.norm(actual[key])>0
        # A warm repeat must use the existing immutable factor cache.
        with patch.object(g,'_harmonic_propagation_arrays_batch',side_effect=AssertionError('factor rebuilt')):
            warm=k.evaluate_batch(rows)
        for key in actual:np.testing.assert_array_equal(actual[key],warm[key])
        # Custom providers decline without interpreting or invoking them.
        with patch.object(ctx,'propagation_factor_provider',object()):
            assert k.compiled_kernel._evaluate_harmonic_factor_batch(ctx,rows) is None
