"""Base interface for physical optical acquisitions."""


class Acquisition:
    n_fields = 0

    def evaluate(self, pathways, fields, optics):
        raise NotImplementedError


from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class OpticalContext:
    """Resolved quantity binding and optical data, without pathway registries."""
    input_id: str
    output_spec: object
    frequency: object = ()
    local_oscillator: object = None
    positive_propagation_constant: float = 1.0
    transformed_response_kind: object = None

    def __post_init__(self):
        for name in ('frequency', 'local_oscillator'):
            value = getattr(self, name)
            if value is not None:
                array = np.array(value, copy=True)
                array.setflags(write=False)
                object.__setattr__(self, name, array)
