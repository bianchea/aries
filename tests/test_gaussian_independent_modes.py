"""Exact independent-mode arithmetic within G4, including polynomial outputs."""
from types import SimpleNamespace
import numpy as np
import pytest
from aries.gaussian import block_chain as bc


def workspace(m=9):
    rng = np.random.default_rng(404)
    w = bc.BlockChainWorkspace(4, m)
    for j in range(w.q):
        w.diagonal[j] = np.diag(3+j+rng.random(m)+1j*rng.normal(size=m))
        w.source[j] = rng.normal(size=m)+1j*rng.normal(size=m)
    for j in range(w.q-1):
        w.off_diagonal[j, j+1] = np.diag(.1*(rng.normal(size=m)+1j*rng.normal(size=m)))
    return w


@pytest.mark.parametrize('selection', ['mean', 'full', 'columns', 'projected'])
def test_diagonal_chain_matches_dense_and_original_g4(selection, monkeypatch):
    w = workspace()
    A, b = bc.reconstruct_global(w)
    rng = np.random.default_rng(53)
    D = rng.normal(size=(len(A), 5))+1j*rng.normal(size=(len(A), 5))
    kwargs = dict(mean={}, full={'return_covariance':True},
        columns={'covariance_columns':(1, 17, 31)}, projected={'covariance_rhs':D})[selection]
    # Reversed traversal also checks physical node and RHS indexing.
    result = bc.solve_block_chain(w, tuple(reversed(range(w.q))), **kwargs)
    assert all(p['pivot_solver']=='diagonal' for p in result.pivots)
    monkeypatch.setattr(bc, '_is_diagonal', lambda _: False)
    baseline = bc.solve_block_chain(w, tuple(reversed(range(w.q))), **kwargs)
    np.testing.assert_allclose(result.mean, np.linalg.solve(A,b), rtol=3e-14, atol=2e-15)
    np.testing.assert_allclose(result.mean, baseline.mean, rtol=3e-14, atol=2e-15)
    np.testing.assert_allclose(result.logdet, baseline.logdet, rtol=3e-14, atol=2e-14)
    if result.covariance is not None:
        np.testing.assert_allclose(result.covariance, baseline.covariance, rtol=3e-14, atol=2e-15)
    if selection == 'projected':
        np.testing.assert_allclose(D.T@result.covariance, D.T@np.linalg.solve(A,D), rtol=3e-14, atol=2e-14)
    assert result.solve_residual < 1e-14


def test_no_dense_factorization_or_phase_wrapping(monkeypatch):
    w = workspace(186)
    w.diagonal[:] = np.diag(np.full(186, 3+5j))
    def forbidden(*a, **kw):
        raise AssertionError('dense pivot used for independent modes')
    monkeypatch.setattr(bc, '_pivot', forbidden)
    result = bc.solve_block_chain(w, range(w.q))
    assert result.logdet.imag > 100*np.pi
    assert result.solve_residual < 1e-14


def test_even_tiny_real_coupling_keeps_coupled_solver():
    w = workspace()
    w.off_diagonal[1,2][0,1] = 1e-30
    result = bc.solve_block_chain(w, range(w.q))
    assert all(p['pivot_solver']!='diagonal' for p in result.pivots)


@pytest.mark.parametrize('value, threshold, gate', [
    (-1, 1e-12, 'ACCRETIVITY'), (1e-14, 1e-12, 'ACCRETIVITY'),
    (1e-14, 0, 'CONDITIONING')])
def test_original_whole_block_safety_gates(value, threshold, gate):
    w = workspace()
    # Isolate the tested pivot so reverse elimination cannot shift it.
    w.off_diagonal[0,1][0,0] = 0
    w.diagonal[0,0,0] = value
    with pytest.raises(bc.BlockChainNumericalError, match=gate):
        bc.solve_block_chain(w, range(w.q), accretivity_threshold=threshold)


def test_diagonal_surface_matrix_functions_skip_eigendecomposition(monkeypatch):
    from aries.internal_gaussian_kernel import _cached_eigendecomposition, _matrix_function_from_eigendecomposition
    def forbidden(*a, **kw):raise AssertionError('dense decomposition')
    monkeypatch.setattr(np.linalg, 'eig', forbidden)
    monkeypatch.setattr(np.linalg, 'inv', forbidden)
    ctx = SimpleNamespace(matrix_eigendecomposition_cache={})
    values = np.array([1., 2., 2., 4.])
    decomposition = _cached_eigendecomposition(ctx, 'diagonal', np.diag(values))
    actual, _ = _matrix_function_from_eigendecomposition(decomposition, lambda x: np.exp(1j*x))
    np.testing.assert_array_equal(actual, np.diag(np.exp(1j*values)))


@pytest.mark.parametrize('mixed', [False, True])
def test_full_molecular_fc_ht_pure_ht_and_mixing(tmp_path, mixed):
    from tests.helpers.canonical_calculation import canonical_third_order_ensemble
    rng = np.random.default_rng(734)
    n = 6
    J = np.eye(n)
    if mixed:
        a = .43
        J[:2,:2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    ensemble, _ = canonical_third_order_ensemble(tmp_path, mode_count=n, duschinsky=J,
        ground_frequency=np.linspace(.8,1.2,n), excited_frequency=np.linspace(1.,1.7,n),
        ht_gradient=.02*(rng.normal(size=(3,n))+1j*rng.normal(size=(3,n))))
    for index in (0,4):
        kernel = ensemble.pathways[index].experiment.molecular_kernel
        ctx = kernel.runtime_context
        original = ctx.coefficients
        for kind in ('fc', 'ht', 'pure_ht'):
            ctx.coefficients = {k: np.zeros_like(v) if
                (kind=='fc' and k.endswith('degree_1')) or
                (kind=='pure_ht' and k.endswith('degree_0')) else v for k,v in original.items()}
            for values in ((.21,.42,.73), (.34,.17,1.19)):
                times = dict(zip(('t1','t2','t3'), values))
                ctx.gaussian_backend='dense'; reference=kernel.evaluate(times)
                ctx.gaussian_backend='block_chain'; actual=kernel.evaluate(times)
                diag=ctx.block_chain_diagnostics[-1]
                assert all((p=='diagonal') == (not mixed) for p in diag['pivot_solvers'])
                assert diag['pivot_real_safety_eigen_calls'] == (sum(
                    not pivot.get('factorization_reused', False) for pivot in diag['pivots']) if mixed else 0)
                if mixed:
                    assert diag['pivot_real_safety_eigen_calls'] + diag['pivot_cache_hits'] == len(diag['pivots'])
                for name in reference:
                    np.testing.assert_allclose(actual[name], reference[name], rtol=3e-10, atol=1e-13)
                assert any(np.any(v!=0) for v in actual.values())


@pytest.mark.parametrize('selection', ['mean', 'full', 'columns', 'projected'])
def test_compact_workspace_preserves_scaling_and_covariance(selection):
    from aries.internal_gaussian_kernel import GaussianFactor
    w=workspace(7);m=w.modes
    factors=[]
    for i in range(w.q):
        factors.append(GaussianFactor(tuple(range(i*m,(i+1)*m)),
            bc.ModeDiagonalMatrix(np.diag(w.diagonal[i])[None,None,:]),w.source[i]))
    for (i,j),block in w.off_diagonal.items():
        local=np.zeros((2,2,m),complex);local[0,1]=local[1,0]=np.diag(block)
        # Reverse local node order to exercise physical indexing.
        factors.append(GaussianFactor(tuple(range(j*m,(j+1)*m))+tuple(range(i*m,(i+1)*m)),
            bc.ModeDiagonalMatrix(local),np.zeros(2*m)))
    compact,_,order,_=bc.direct_block_assembly(factors,range(w.q),m)
    assert compact.mode_diagonal and compact.diagonal.shape==(w.q,m)
    rng=np.random.default_rng(128)
    scales=tuple(rng.uniform(.2,2,m) for _ in range(w.q))
    scaling=bc.GaussianCoordinateScaling(scales,0)
    scaling.scale_workspace(w);scaling.scale_workspace(compact)
    A,b=bc.reconstruct_global(w);compact_A,compact_b=bc.reconstruct_global(compact)
    np.testing.assert_array_equal(compact_A,A);np.testing.assert_array_equal(compact_b,b)
    D=rng.normal(size=(len(A),3))+1j*rng.normal(size=(len(A),3))
    kwargs=dict(mean={},full={'return_covariance':True},columns={'covariance_columns':(2,9)},
        projected={'covariance_rhs':D})[selection]
    actual=bc.solve_block_chain(compact,order,**kwargs)
    reference=bc.solve_block_chain(w,order,**kwargs)
    np.testing.assert_allclose(actual.mean,reference.mean,rtol=1e-14,atol=1e-15)
    np.testing.assert_allclose(actual.logdet,reference.logdet,atol=1e-14)
    if actual.covariance is not None:
        np.testing.assert_allclose(actual.covariance,reference.covariance,rtol=1e-14,atol=1e-15)
    assert actual.block_storage_bytes < reference.block_storage_bytes
    # Existing global assembly remains a valid fallback for compact factors.
    from aries.internal_gaussian_kernel import GaussianAssembler
    original_A,_,_=GaussianAssembler(tuple(range(w.q)),m).assemble(factors)
    reference_A,_=bc.reconstruct_global(workspace(7))
    np.testing.assert_array_equal(original_A,reference_A)


def test_warm_production_never_materializes_compact_factors(tmp_path,monkeypatch):
    from tests.helpers.canonical_calculation import canonical_third_order_ensemble
    ensemble,_=canonical_third_order_ensemble(tmp_path,mode_count=24,
        ht_gradient=np.arange(72).reshape(3,24)*.0001)
    k=ensemble.pathways[4].experiment.molecular_kernel
    k.runtime_context.gaussian_backend='block_chain'
    k.evaluate({'t1':.11,'t2':.23,'t3':.37})
    def forbidden(*a,**kw):raise AssertionError('compact factor densified')
    monkeypatch.setattr(bc.ModeDiagonalMatrix,'__array__',forbidden)
    monkeypatch.setattr(bc,'_pivot',forbidden)
    k.evaluate({'t1':.13,'t2':.29,'t3':.43})
    d=k.runtime_context.block_chain_diagnostics[-1]
    assert d['mode_diagonal_storage'] and d['projected_covariance']
    assert d['solve_residual']<1e-12


def test_compact_storage_is_linear_and_checks_each_edge():
    from aries.internal_gaussian_kernel import GaussianFactor
    sizes=[]
    for m in (24,48,96):
        blocks=np.zeros((2,2,m),complex)
        blocks[0,0]=3;blocks[1,1]=4;blocks[0,1]=blocks[1,0]=.1j
        factor=GaussianFactor(tuple(range(2*m)),bc.ModeDiagonalMatrix(blocks),np.zeros(2*m))
        w,_,order,_=bc.direct_block_assembly((x for x in (factor,)),range(2),m)
        result=bc.solve_block_chain(w,order,covariance_rhs=np.ones((2*m,3)))
        sizes.append(result.block_storage_bytes)
    assert sizes[1]==2*sizes[0] and sizes[2]==2*sizes[1]
    # Large diagonal values must not hide asymmetry of a small edge block.
    blocks[0,0]=blocks[1,1]=1e12
    blocks[1,0]=.2j
    bad=GaussianFactor(tuple(range(2*m)),bc.ModeDiagonalMatrix(blocks),np.zeros(2*m))
    with pytest.raises(ValueError,match='COMPLEX_SYMMETRY_GATE'):
        bc.direct_block_assembly((bad,),range(2),m)
