"""Assembly of immutable, preparation-resolved coherent response groups."""
from dataclasses import dataclass, replace
import numpy as np
from ..core import LabeledTensorSet
from ..results import ResponseDataset


@dataclass(frozen=True)
class CoherentGroup:
    history_ids: tuple = ()
    variable_ids: tuple = ()
    pathway_axis: str | int | None = None
    assembled: bool = True

    def __post_init__(self):
        if len(set(self.history_ids)) != len(self.history_ids):
            raise ValueError('prepared coherent pathway group contains duplicate histories')
        if len(set(self.variable_ids)) != len(self.variable_ids):
            raise ValueError('prepared coherent pathway variables contain duplicate identifiers')


def assemble_response(response, input_id, group):
    """Validate and assemble exactly one declared representation, once."""
    actual = tuple(response.tensors.metadata.get('coherent_pathway_group', ()))
    if group.history_ids and actual != group.history_ids:
        raise ValueError('response coherent pathway membership does not match the prepared Acquisition group')
    spec = response.quantities[input_id]
    if group.assembled:
        if 'pathway' in spec.axes:
            raise ValueError('assembled response cannot retain an unresolved pathway axis')
        return response
    if group.pathway_axis is not None:
        axis = group.pathway_axis
        values = np.asarray(response.variables[input_id])
        if isinstance(axis, str):
            if axis not in spec.axes:
                raise ValueError(f'prepared response is missing pathway axis {axis!r}')
            axis = spec.axes.index(axis)
        elif not -values.ndim <= axis < values.ndim:
            raise ValueError('prepared response pathway axis is out of range')
        axis %= values.ndim
        if group.history_ids and values.shape[axis] != len(group.history_ids):
            raise ValueError('prepared pathway axis does not match coherent group membership')
        values = np.sum(values, axis=axis)
        spec = replace(spec, axes=spec.axes[:axis]+spec.axes[axis+1:])
    else:
        if not group.variable_ids:
            raise ValueError('response has no complete prepared pathway group')
        missing = tuple(v for v in group.variable_ids if v not in response.variables)
        if missing:
            raise ValueError(f'incomplete prepared pathway group; missing {missing!r}')
        if 'pathway' in spec.axes:
            raise ValueError('pathway contributions cannot be supplied both as variables and an axis')
        if any(response.quantities[v].axes != spec.axes for v in group.variable_ids):
            raise ValueError('prepared pathway contributions have incompatible axes')
        arrays = [np.asarray(response.variables[v]) for v in group.variable_ids]
        if any(v.shape != arrays[0].shape for v in arrays[1:]):
            raise ValueError('prepared pathway contributions have incompatible shapes')
        values = np.sum(arrays, axis=0)
    return ResponseDataset(LabeledTensorSet(response.coordinates,
        {**response.variables, input_id: values}, {**response.quantities, input_id: spec},
        response.tensors.metadata), response.provenance)
