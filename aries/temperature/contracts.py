"""Validation for prepared finite-temperature input data."""

import numpy as np


_REQUIRED_STATE_KEYS = (
    "omega_initial",
    "omega_target",
    "J",
    "K",
    "energy_diff",
    "dip",
)


def validate_prepared_states(states):
    """Fail early when a cooked-state boundary contract is incomplete."""

    if not states:
        raise ValueError("No cooked input data available")
    for index, state in enumerate(states):
        missing = [key for key in _REQUIRED_STATE_KEYS if key not in state]
        if missing:
            raise ValueError(
                "prepared electronic state %d is missing: %s"
                % (index, ", ".join(missing))
            )
        omega = np.asarray(state["omega_initial"])
        if omega.ndim != 1 or omega.size == 0:
            raise ValueError("omega_initial must be a non-empty one-dimensional array")
        if np.asarray(state["omega_target"]).shape != omega.shape:
            raise ValueError("omega_target must have one value per initial mode")
        if np.asarray(state["J"]).shape != (omega.size, omega.size):
            raise ValueError("J must be a square mode-by-mode matrix")
        if np.asarray(state["K"]).shape != omega.shape:
            raise ValueError("K must have one value per mode")


__all__ = [
    "validate_prepared_states",
]
