"""Chronological intervals in the production affine time representation."""
import numpy as np
import pytest
from aries.temporal.model import AffineTemporalMap
from aries.response.compiled import event_times_to_intervals


@pytest.mark.parametrize("order", [1, 2, 3, 5])
def test_intervals_round_trip_and_are_origin_independent(order):
    intervals = np.random.default_rng(order).uniform(size=(12, order))
    intervals[0] = 0
    slopes = np.tril(np.ones((order + 1, order)), -1)
    for origin in (0., -3.2, 5.):
        chart = AffineTemporalMap((origin,) * (order + 1), slopes)
        times = chart.event_times(intervals)
        assert np.all(np.diff(times, axis=1) >= 0)
        np.testing.assert_allclose(np.diff(times, axis=1), intervals, atol=1e-14)
        np.testing.assert_array_equal(chart.duration_slopes, np.eye(order))
        recovered = event_times_to_intervals(times[:, :-1] - times[:, -1:], 0.)
        np.testing.assert_allclose(recovered, intervals, atol=1e-14)
