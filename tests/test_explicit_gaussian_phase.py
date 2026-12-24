"""Sign continuation is an opt-in numerical rule for ordered Gaussian samples."""
import math
import numpy as np
import pytest
from aries.internal_gaussian_kernel import (GaussianPhaseTracker, RuntimeContext,
    AmplitudePathSpec, PropagationSpec, OutputSpec, GaussianFactor, compile_kernel)


def test_generic_graph_continuation_is_explicit():
    path=AmplitudePathSpec(nodes=('n',),propagations=(
        PropagationSpec('p','n','n','A','tau'),),output=OutputSpec('amplitude',()))
    times=np.array([0.,.1,.2,.3])
    def factors(edge,context):
        time=context.time_value(edge.time_label)
        branch=int(round(time*10))%2
        return (GaussianFactor(context.node_indices('n'),np.eye(1),np.zeros(1),
                               1j*(time+branch*math.pi)),)
    ordinary=RuntimeContext(n_modes=1,propagation_factor_provider=factors)
    assert ordinary.phase_tracking is False
    continued=RuntimeContext(n_modes=1,propagation_factor_provider=factors,phase_tracking=True)
    kernel=compile_kernel(path)
    raw=kernel.evaluate_grid(ordinary,{'tau':times})['amplitude']
    value=kernel.evaluate_grid(continued,{'tau':times})['amplitude']
    expected=np.sqrt(2*math.pi)*np.exp(1j*times)
    np.testing.assert_allclose(value,expected,atol=2e-14)
    np.testing.assert_allclose(raw,expected*np.array([1,-1,1,-1]),atol=2e-14)
    # Independent tuples never inherit a sequential continuation.
    np.testing.assert_allclose(kernel.evaluate_batch(continued,[{'tau':t} for t in times])['amplitude'],raw,atol=2e-14)


def test_continuation_wraps_phase_without_changing_magnitude():
    tracker=GaussianPhaseTracker()
    phases=np.linspace(2.9,3.7,17)
    values=2*np.exp(1j*phases)*(-1.)**np.arange(len(phases))
    corrected=np.array([value*tracker.correction(value) for value in values])
    np.testing.assert_allclose(corrected,2*np.exp(1j*phases),atol=2e-14)
    before=tracker.phase
    for value in (0,complex(float('nan'),0),complex(float('inf'),0)):
        assert tracker.correction(value)==1
        assert tracker.phase==before
    with pytest.raises(ValueError,match='threshold'):
        GaussianPhaseTracker(.1)
