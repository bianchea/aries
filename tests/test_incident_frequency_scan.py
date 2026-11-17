import numpy as np
import pytest

from aries.temperature.incident_scan import (
    build_branch_phases,
    contract_time_pairs,
    pair_phase_vector,
    pair_phases,
    validate_branch_phases,
)


def test_shared_incident_pair_phases_match_direct_time_difference_formula():
    shifts = np.array([0.0, 0.0013, -0.0007])
    times = np.array([4.0, 13.0, 29.0])
    branches = build_branch_phases(shifts, times)
    tiled = pair_phases(branches, slice(0, 2), slice(1, 3))
    expected = np.exp(
        1j
        * shifts[:, np.newaxis, np.newaxis]
        * (
            times[np.newaxis, :2, np.newaxis]
            - times[np.newaxis, np.newaxis, 1:]
        )
    )

    np.testing.assert_allclose(tiled, expected, rtol=1.0e-15, atol=1.0e-15)
    for left in range(times.size):
        for right in range(times.size):
            np.testing.assert_allclose(
                pair_phase_vector(shifts, times[left], times[right]),
                np.exp(1j * shifts * (times[left] - times[right])),
            )


def test_shared_incident_contraction_preserves_leading_kernel_axes():
    rng = np.random.default_rng(51)
    values = rng.normal(size=(5, 2, 3)) + 1j * rng.normal(size=(5, 2, 3))
    phases = np.exp(
        1j
        * np.array([0.0, 0.2])[:, np.newaxis, np.newaxis]
        * rng.normal(size=(1, 2, 3))
    )
    actual = contract_time_pairs(values, phases)
    expected = np.stack(
        [np.sum(values * phase, axis=(-2, -1)) for phase in phases]
    )

    assert actual.shape == (2, 5)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(
        contract_time_pairs(values),
        np.sum(values, axis=(-2, -1)),
    )


def test_shared_incident_phase_validation_rejects_incompatible_shapes():
    with pytest.raises(ValueError, match="non-empty one-dimensional"):
        build_branch_phases([], [1.0])
    with pytest.raises(ValueError, match="branch times"):
        build_branch_phases([0.0], [])
    with pytest.raises(ValueError, match="shape"):
        validate_branch_phases(np.ones((2, 3)), n_time=4)
    with pytest.raises(ValueError, match="shape"):
        contract_time_pairs(np.ones((2, 3)), np.ones((2, 3, 2)))
