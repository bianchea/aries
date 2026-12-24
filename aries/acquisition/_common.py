"""Small numerical helpers shared by physical Acquisition classes."""

from __future__ import annotations

import numpy as np

from ..core import QuantityKind
from ..results import measured_response as observable
from ..optical_math import (absorption_cross_section, emitted_field, heterodyne)


def response_values(response, optics):
    quantity_id = optics.input_id
    spec = response.quantities[quantity_id]
    if spec.kind not in (QuantityKind.POLARIZATION, QuantityKind.RESPONSE_FUNCTION,
                          QuantityKind.POLARIZABILITY, QuantityKind.EMITTED_FIELD):
        raise ValueError(f"acquisition requires a response quantity, got {spec.kind.value}")
    return np.asarray(response.variables[quantity_id])
