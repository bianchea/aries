"""Independent analytic and normalized Haar references for proper rotations."""
import pickle

import numpy as np
import pytest

from aries.so3_isotropic import SO3Projector, IsotropicAverageError, contract_oriented
from aries.spectroscopy.optical_contraction import CartesianResponseContraction
from tests.helpers.so3_reference import _explicit_average, _random, _rotation


def epsilon():
    result = np.zeros((3, 3, 3))
    result[0, 1, 2] = result[1, 2, 0] = result[2, 0, 1] = 1
    result[0, 2, 1] = result[2, 1, 0] = result[1, 0, 2] = -1
    return result


@pytest.mark.parametrize('rank', range(1, 9))
def test_complex_random_tensor_against_independent_haar(rank):
    tensor, vectors = _random(rank)
    vectors = [v / np.linalg.norm(v) for v in vectors]
    projector = SO3Projector(rank)
    actual = projector.average(tensor, vectors)
    expected = _explicit_average(tensor, vectors)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=2e-14)
    batched = np.stack((tensor, 1j*tensor)).reshape((1, 2)+(3,)*rank)
    np.testing.assert_allclose(projector.average(batched, vectors), [[actual, 1j*actual]],
                               rtol=3e-14, atol=2e-14)
    permutation = tuple(reversed(range(rank)))
    np.testing.assert_allclose(projector.average(tensor.transpose(permutation), vectors[::-1]),
                               actual, rtol=3e-13, atol=2e-14)
    contract = CartesianResponseContraction(tuple(map(str, range(rank))), tuple(vectors), 'isotropic')
    np.testing.assert_allclose(contract.apply(batched), [[actual, 1j*actual]], rtol=3e-14, atol=2e-14)


def test_scalar_and_vector_projectors():
    tensor = np.array([[1+2j, -3j]])
    projector = SO3Projector(0)
    np.testing.assert_array_equal(projector.average(tensor, []), tensor)
    np.testing.assert_array_equal(projector.average_tensor(tensor), tensor)
    np.testing.assert_array_equal(contract_oriented(tensor, []), tensor)
    np.testing.assert_array_equal(SO3Projector(1).average_tensor(np.ones((2, 3))), np.zeros((2, 3)))


def test_exact_pseudoscalar_proper_rotation_and_phase():
    tensor = np.zeros((3,)*3); tensor[0, 1, 2] = 1
    projector = SO3Projector(3)
    assert projector.average(tensor, np.eye(3)) == pytest.approx(1/6, abs=3e-16)
    np.testing.assert_allclose(projector.average_tensor(tensor), epsilon()/6, atol=3e-16)
    assert projector.average(tensor, [(0,0,1)]*3) == 0
    rotation = _rotation()
    rotated = np.einsum('ia,jb,kc,abc->ijk', rotation, rotation, rotation, tensor)
    phase = np.exp(.47j)
    np.testing.assert_allclose(projector.average(phase*rotated, np.eye(3)), phase/6, atol=3e-16)
    # Inversion is not a proper rotation: a pseudoscalar changes sign.
    assert projector.average(-tensor, np.eye(3)) == pytest.approx(-1/6)


@pytest.mark.parametrize('rank', [2, 3, 4, 5, 6, 7, 8])
def test_representative_invariant_is_unchanged(rank):
    invariant = np.eye(3) if rank % 2 == 0 else epsilon()
    while invariant.ndim < rank:
        invariant = np.multiply.outer(invariant, np.eye(3))
    projector = SO3Projector(rank)
    np.testing.assert_allclose(projector.average_tensor(invariant), invariant, atol=3e-14)
    _, vectors = _random(rank)
    vectors = [v/np.linalg.norm(v) for v in vectors]
    np.testing.assert_allclose(projector.average(invariant, vectors),
                               contract_oriented(invariant, vectors), atol=3e-14)
    if rank in (5, 7, 8):
        assert projector.invariant_dimension < projector.candidate_count
    assert not projector.gram.flags.writeable
    assert not projector.gram_pseudoinverse.flags.writeable


@pytest.mark.parametrize('rank', [2, 4])
def test_release_parity_with_previous_full_invariant_formula(rank):
    tensor, vectors = _random(rank)
    if rank == 2:
        expected = np.trace(tensor)*np.dot(*vectors)/3
    else:
        a,b,c,d = vectors
        laboratory = np.array([np.dot(a,b)*np.dot(c,d), np.dot(a,c)*np.dot(b,d),
                               np.dot(a,d)*np.dot(b,c)])
        molecular = np.array([np.einsum('aabb', tensor), np.einsum('abab', tensor),
                              np.einsum('abba', tensor)])
        expected = laboratory @ (np.array([[4,-1,-1],[-1,4,-1],[-1,-1,4]])/30) @ molecular
    np.testing.assert_allclose(SO3Projector(rank).average(tensor, vectors), expected,
                               rtol=2e-14, atol=2e-14)


def test_resource_limits_before_basis_allocation(monkeypatch):
    import aries.so3_isotropic as mathematical
    monkeypatch.setattr(mathematical, 'invariant_basis', lambda *a: pytest.fail('oversized basis'))
    with pytest.raises(IsotropicAverageError, match='rank 9 produces 1260.*limit is 256'):
        SO3Projector(9)
    with pytest.raises(IsotropicAverageError, match='limit is 1'):
        SO3Projector(4, max_candidates=1)


def test_prepared_weights_no_runtime_gram_or_laboratory_work(monkeypatch):
    tensor, vectors = _random(4)
    contract = CartesianResponseContraction(('a','b','c','d'), tuple(vectors), 'isotropic')
    expected = contract.apply(tensor)
    restored = pickle.loads(pickle.dumps(contract))
    import aries.so3_isotropic as mathematical
    monkeypatch.setattr(mathematical, '_gram_and_projector', lambda *a: pytest.fail('runtime Gram'))
    monkeypatch.setattr(SO3Projector, 'invariant_weights', lambda *a: pytest.fail('runtime laboratory weights'))
    np.testing.assert_array_equal(contract.apply(tensor), expected)
    np.testing.assert_array_equal(restored.apply(tensor), expected)


@pytest.mark.parametrize('rank', [3, 5, 7])
def test_unanalysed_vector_uses_prepared_basis_projections(rank):
    tensor, vectors = _random(rank)
    contract = CartesianResponseContraction(tuple(map(str,range(rank))), (None,*vectors[1:]), 'isotropic')
    actual = contract.apply(tensor)
    expected = [_explicit_average(tensor, [axis,*vectors[1:]]) for axis in np.eye(3)]
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=2e-14)


@pytest.mark.parametrize('rank', [3, 5, 6, 7, 8])
def test_general_molecular_invariance_and_laboratory_covariance(rank):
    tensor, vectors = _random(rank)
    vectors = [v/np.linalg.norm(v) for v in vectors]
    rotation = _rotation()
    changed = tensor
    for axis in range(rank):
        changed = np.moveaxis(np.tensordot(rotation, changed, axes=(1,axis)), 0, axis)
    projector = SO3Projector(rank)
    expected = projector.average(tensor, vectors)
    np.testing.assert_allclose(projector.average(changed, vectors), expected, rtol=3e-13, atol=2e-14)
    np.testing.assert_allclose(projector.average(tensor, [rotation@v for v in vectors]),
                               expected, rtol=3e-13, atol=2e-14)
    np.testing.assert_allclose(contract_oriented(changed, [rotation@v for v in vectors]),
                               contract_oriented(tensor, vectors), rtol=3e-13, atol=2e-14)


@pytest.mark.parametrize('rank', [-1, 1.5, True])
def test_invalid_rank_is_rejected(rank):
    SO3Projector(1)  # Warm the key that would otherwise collide with True.
    with pytest.raises(IsotropicAverageError, match='nonnegative integer'):
        SO3Projector(rank)


def test_invalid_tensors_and_vectors():
    projector = SO3Projector(2)
    with pytest.raises(IsotropicAverageError, match='trailing optical axes'):
        projector.molecular_invariants(np.zeros((2,3)))
    with pytest.raises(IsotropicAverageError, match='finite numeric'):
        projector.molecular_invariants(np.full((3,3), np.nan))
    with pytest.raises(IsotropicAverageError, match='Cartesian vectors'):
        projector.invariant_weights(np.zeros((3,3)))
    with pytest.raises(IsotropicAverageError, match='finite values'):
        projector.invariant_weights(np.full((2,3), np.inf))
