"""Composition of native response transforms and measurements."""
from dataclasses import replace
import numpy as np
import pytest

from aries.response.transforms import ApplyPhase, ChannelLinearCombination
from aries.spectroscopy.response_transforms import measure_real_parts
from tests.helpers.native_response import response_data


def test_phase_then_measurement_keeps_input_and_metadata():
    x = np.array([1+2j, 3-1j])
    source = response_data({"x": x}, metadata={"source": "test"})
    target = replace(source.quantities["x"], quantity_id="y")
    rotated = ApplyPhase("x", target, np.pi/4).apply(source)
    measured = measure_real_parts(rotated, (("y", "z"),))
    np.testing.assert_allclose(measured.variables["z"], (np.exp(1j*np.pi/4)*x).real)
    assert rotated.tensors.metadata["source"] == "test"
    assert "y" not in source.variables
    np.testing.assert_array_equal(rotated.variables["x"], x)


def test_branching_and_coherent_merge():
    x = np.ones((2, 2), complex)
    response = response_data({"x": x})
    spec = response.quantities["x"]
    for key, phase in (("a", 0.), ("b", np.pi/2)):
        response = ApplyPhase("x", replace(spec, quantity_id=key), phase).apply(response)
    merged = ChannelLinearCombination(("a", "b"), (2., 1.), replace(spec, quantity_id="sum")).apply(response)
    np.testing.assert_allclose(merged.variables["sum"], (2+1j)*x)


def test_missing_input():
    response = response_data({"x": np.ones(2, complex)})
    with pytest.raises(KeyError, match="missing"):
        ApplyPhase("missing", response.quantities["x"], 0.).apply(response)


def test_incompatible_channels():
    response = response_data({"x": np.ones(2, complex), "y": np.ones(3, complex)})
    spec = replace(response.quantities["x"], quantity_id="sum")
    with pytest.raises(ValueError, match="matching shapes"):
        ChannelLinearCombination(("x", "y"), (1., 1.), spec).apply(response)
    with pytest.raises(ValueError, match="count mismatch"):
        ChannelLinearCombination(("x", "y"), (1.,), spec).apply(response)


def test_deterministic_transform_identity():
    target = response_data({"y": np.ones(1, complex)}).quantities["y"]
    op = ApplyPhase("x", target, .25)
    assert op.identity == ApplyPhase("x", target, .25).identity
    assert op.identity != ApplyPhase("x", replace(target, quantity_id="z"), .25).identity
