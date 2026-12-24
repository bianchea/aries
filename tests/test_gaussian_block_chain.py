import numpy as np
import pytest

from aries.gaussian.block_chain import (
    BlockChainIneligible, BlockChainNumericalError, BlockChainWorkspace, reconstruct_global,
    solve_block_chain)


def _workspace(m=3):
    rng = np.random.default_rng(77)
    q = 4
    w = BlockChainWorkspace(q, m)
    for k in range(q):
        X = rng.normal(size=(m, m))
        S = (X + X.T) / 2
        w.diagonal[k] = np.eye(m) * (3.0 + k) + 1j * S
        w.source[k] = rng.normal(size=m) + 1j * rng.normal(size=m)
    for k in range(q-1):
        B = .08 * (rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m)))
        w.off_diagonal[k, k+1] = B
    return w


def test_g4_multi_rhs_matches_global_solve_and_logdet():
    w = _workspace()
    A, b = reconstruct_global(w)
    result = solve_block_chain(w, range(w.q), True)
    assert result.solve_residual < 1e-12
    assert np.linalg.norm(result.mean-np.linalg.solve(A,b))/np.linalg.norm(np.linalg.solve(A,b)) < 1e-11
    assert np.linalg.norm(result.covariance-np.linalg.inv(A))/np.linalg.norm(np.linalg.inv(A)) < 1e-11
    sign, logabs = np.linalg.slogdet(A)
    assert abs(result.logdet.real - logabs) < 1e-11
    assert abs(np.angle(np.exp(1j * (result.logdet.imag - np.angle(sign))))) < 1e-11


def test_g4_phase_is_history_order_independent():
    matrices = []
    for shift in (0., .03, .09):
        w = _workspace()
        w.diagonal.imag[:] += shift
        matrices.append(w)
    forward = [solve_block_chain(w, range(w.q), False).logdet
               for w in matrices]
    reverse = [solve_block_chain(w, range(w.q), False).logdet
               for w in reversed(matrices)][::-1]
    assert np.max(np.abs(np.asarray(forward) - np.asarray(reverse))) < 1e-13


def test_g4_rejects_non_spd_pivot_without_regularization():
    w = _workspace()
    w.diagonal[0].real[:] = 0
    with pytest.raises(BlockChainNumericalError,match="PIVOT_ACCRETIVITY_GATE"):
        solve_block_chain(w,range(w.q),False)


@pytest.mark.parametrize('projected', [False, True])
def test_g4_reverse_order_recovers_accretive_chain_without_relaxing_gates(projected):
    # The first pivot is accretive but too nearly imaginary for the relative
    # safety gate. Eliminating from the other end increases its real Schur part.
    w = BlockChainWorkspace(2, 2)
    w.diagonal[0] = np.eye(2) + 1e13j*np.array([[1., .1], [.1, 1.]])
    w.diagonal[1] = np.eye(2)
    w.off_diagonal[0, 1] = 100j*np.eye(2)
    w.source[:] = [[1+.5j, .2-.3j], [.7+1j, -.1+.2j]]
    A, b = reconstruct_global(w)
    directions = np.array([[1, .2j], [.3j, 2], [.5, -.7j], [1j, .2]])
    result = solve_block_chain(w, iter(range(w.q)), not projected,
                               covariance_rhs=directions if projected else None)
    np.testing.assert_allclose(result.mean, np.linalg.solve(A, b), rtol=1e-12, atol=1e-25)
    expected = np.linalg.solve(A, directions) if projected else np.linalg.inv(A)
    np.testing.assert_allclose(result.covariance, expected, rtol=1e-12, atol=1e-25)
    assert abs(result.logdet-np.log(np.linalg.eigvals(A)).sum()) < 1e-12
    assert result.solve_residual < 1e-12
    assert result.timings['elimination_fallback_order'] == 'reverse'
    assert result.timings['failed_order_seconds'] >= 0


def test_g4_rejects_defective_edge_symmetry():
    w = _workspace()
    w.off_diagonal.pop((1, 2))
    with pytest.raises((BlockChainIneligible,KeyError)):
        solve_block_chain(w,range(w.q),False)


def test_production_dispatch_matches_g0_and_zero_reduces_chain(tmp_path):
    from tests.helpers.canonical_calculation import canonical_third_order_ensemble

    ensemble, _terms = canonical_third_order_ensemble(
        tmp_path, name="block_chain_dispatch", profile="impulsive")
    kernel = ensemble.pathways[0].experiment.molecular_kernel
    times = {"t1": 0.11, "t2": 0.23, "t3": 0.37}
    context = kernel.runtime_context
    context.gaussian_dispatch_provenance.detailed = True
    context.gaussian_backend = "dense"
    dense = kernel.evaluate(times)
    context.gaussian_backend = "block_chain"
    block_chain = kernel.evaluate(times)
    assert dense.keys() == block_chain.keys()
    for name in dense:
        np.testing.assert_allclose(block_chain[name], dense[name],
                                   rtol=1e-11, atol=1e-13)
    assert context.gaussian_dispatch_provenance.records[-1][
        "selected_backend"] == "block_chain"

    zero = dict(times)
    zero["t3"] = 0.0
    context.gaussian_backend = "dense"
    dense_zero = kernel.evaluate(zero)
    context.gaussian_backend = "block_chain"
    block_zero = kernel.evaluate(zero)
    for name in dense_zero:
        np.testing.assert_allclose(block_zero[name], dense_zero[name],rtol=1e-12,atol=1e-13)
    event = next(item for item in reversed(context.gaussian_backend_trace) if "route" in item)
    assert event["route"] == "EXACT_ZERO_IDENTITY"
    assert event["selected_backend"] == "block_chain"
    assert event["exact_zero"] is True
