"""Numerical invariants shared by amplitudes, correlations and scans."""
import numpy as np
import pytest

from aries.execution.blocks import integrate_blocks
from aries.execution.histories import assess_histories
from aries.execution.molecular import molecular_workers
from aries.temporal import prepare
from aries.temporal.model import (AffineTemporalMap, Coordinate, CoordinateDifficulty,
                                  ExponentialFactor, TemporalIntegral, TemporalProblem)


@pytest.mark.parametrize("reuse", [False, True])
def test_coherent_history_reuse_preserves_cancellation(reuse):
    problem = TemporalProblem((Coordinate("q", "integrated", bounds=(0., 1.)),),
                              AffineTemporalMap((0., 0.), ((0.,), (1.,))))
    plan = prepare(TemporalIntegral(problem), tolerance=1e-6)

    def evaluate(index, frozen):
        output = np.zeros(1, complex)
        scale = (1., -.999)[index]

        def sample(block, unique, inverse):
            return scale * np.exp(11j * unique[:, 0])[inverse]

        rows, _ = integrate_blocks(frozen, sample, output, block_size=7)
        return output, {"source_rows": rows}

    result, _, _, work = assess_histories((plan, plan), evaluate,
                                          verify=True, reuse=reuse, absolute_tolerance=1e-14)
    np.testing.assert_allclose(result, .001 * np.expm1(11j) / 11j, rtol=1e-6)
    assert any(w.get("reused_history_integrals", 0) for w in work) == bool(reuse)


def test_laplace_wings_with_weak_decay():
    gamma = .001
    frequencies = (-.1, 0., .3)
    problem = TemporalProblem((Coordinate("q", "transformed", bounds=(0., np.inf),
                              values=frequencies, frequency_range=(-.1, .3)),),
                              AffineTemporalMap((0., 0.), ((0.,), (1.,))))
    raw = TemporalIntegral(problem, (ExponentialFactor(AffineTemporalMap((0.,), ((1.,),)), gamma),))
    plan = prepare(raw, {0: CoordinateDifficulty((0., 0.), 0., constant_weight=True)}, tolerance=1e-6)
    output = np.zeros(3, complex)
    integrate_blocks(plan, lambda block, unique, inverse: np.ones(len(inverse), complex), output)
    np.testing.assert_allclose(output, 1 / (gamma - 1j * np.asarray(frequencies)), rtol=1e-6)


def test_borrowed_pool_is_never_closed_on_error():
    class Pool:
        def shutdown(self):
            pytest.fail("the caller owns this pool")
    owner = Pool()
    with pytest.raises(RuntimeError, match="failed task"):
        with molecular_workers((object(),), 2, owner) as shared:
            assert shared is owner
            raise RuntimeError("failed task")
