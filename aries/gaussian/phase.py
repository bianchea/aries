"""Continuous phase tracking across sampled times."""

import math
import numpy as np


class GaussianPhaseTracker:
    """Explicit sign continuation of a square-root normalization sequence.

    Select the adjacent branch modulo pi nearest the previous phase when a
    jump exceeds the threshold. This requires ordered, sufficiently dense
    samples of one coordinate; independent tuples must not use continuation.
    Zero/nonfinite values do not advance the phase. Activation is opt-in.
    """

    def __init__(self, threshold=math.pi / 2.0):
        self.threshold = float(threshold)
        if not math.pi / 2 <= self.threshold <= math.pi:
            raise ValueError("phase continuation threshold must lie in [pi/2, pi]")
        self.phase = None

    def correction(self, normalization):
        normalization = complex(normalization)
        if (
            normalization == 0.0
            or not np.isfinite(normalization.real)
            or not np.isfinite(normalization.imag)
        ):
            return 1.0 + 0.0j

        new_phase = float(np.angle(normalization))
        correction = 1.0 + 0.0j
        if self.phase is None:
            self.phase = new_phase
            return correction

        # Adjacent square-root branches differ by pi. Unwrap that ambiguity
        # relative to the last accepted phase, without changing the magnitude.
        delta = new_phase - self.phase
        if abs(delta) > self.threshold:
            jumps = int(np.floor(delta / math.pi + 0.5))
            correction = complex((-1) ** jumps)
            new_phase -= jumps * math.pi
        self.phase = new_phase
        return correction


def _phase_tracker_for(runtime_context, n_time_axes):
    if not runtime_context.phase_tracking or n_time_axes != 1:
        return None
    return GaussianPhaseTracker(runtime_context.phase_tracking_threshold)
