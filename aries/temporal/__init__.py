"""Temporal mathematics, independent of spectroscopy names and scheduling.

Preparation resolves tolerance; execution only consumes frozen rules.
"""
from .geometry import (TemporalPlan, SupportGaussLegendrePolicy,
                       relative_nodes)


__all__ = ("TemporalPlan", "SupportGaussLegendrePolicy",
           "relative_nodes")

from .model import AffineTemporalMap, ResolvedTemporalPlan, TemporalProblem, TemporalHarmonic
from .inference import infer_temporal_problem
from .nodes import generate_nodes


from .resolution import resolve_temporal_plan


__all__ += ('AffineTemporalMap', 'TemporalProblem', 'ResolvedTemporalPlan', 'TemporalHarmonic',
            'infer_temporal_problem', 'resolve_temporal_plan', 'generate_nodes')

from .integral import (TemporalIntegral, GaussianFactor, ExponentialFactor,
                       DeltaFactor, prepare, iter_blocks, accumulate)

__all__ += ('TemporalIntegral','GaussianFactor','ExponentialFactor','DeltaFactor',
            'prepare','iter_blocks','accumulate')

from .convergence import assess, refine, NumericalEvidence, ConvergenceLimit
__all__ += ('assess','refine','NumericalEvidence','ConvergenceLimit')
