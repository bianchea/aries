"""Conservative molecular-kernel reuse across compiled pathways.

Finite-pulse pathways often differ only in which pulse is attached to an
otherwise identical Liouville interaction.  The pulse values must remain
pathway specific, but the Gaussian molecular contraction for a fixed physical
history can then be evaluated once and reused.  This module deliberately keys
reuse from the inputs consumed by the compiled Gaussian evaluator rather than
from pathway names or numerically sampled agreement.

The helper is intentionally small: it does not group or coherently sum
pathways, and it does not change their coefficients.  It only avoids repeated
evaluation of an identical prefactored molecular kernel.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import Mapping, Sequence

import numpy as np

from .response.compiled import PathwayKernelOracle, event_times_to_intervals


def _freeze(value):
    """Return an exact, hashable representation of static numerical data."""
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return ("array", array.shape, array.dtype.str, array.tobytes())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Enum):
        return (type(value).__module__, type(value).__qualname__, value.value)
    if is_dataclass(value):
        return (
            type(value).__module__, type(value).__qualname__,
            tuple((item.name, _freeze(getattr(value, item.name)))
                  for item in fields(value)))
    if isinstance(value, Mapping):
        return tuple(sorted(
            ((_freeze(key), _freeze(item)) for key, item in value.items()),
            key=repr))
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (str, bytes, int, float, complex, bool, type(None))):
        return value
    raise TypeError(
        "molecular reuse identity contains unsupported static value "
        f"{type(value).__module__}.{type(value).__qualname__}")


def _provider_identity(provider):
    # Default providers are represented by None.  Custom provider reuse is
    # permitted only for the *same callable object*, never merely for two
    # callables that happen to share a name.
    return None if provider is None else ("callable-object", id(provider))


def molecular_kernel_reuse_key(pathway):
    """Return a conservative exact key for event-history molecular reuse.

    Temporal field identifiers/actions are intentionally absent: their scalar
    pulse values are applied outside the prefactored molecular callback.  Any
    polarization that actually contracts a response Cartesian axis is included
    explicitly.  Gaussian paths, algebra, surface data, coefficient arrays,
    numerical branch settings, and custom providers are all part of the key.
    """
    experiment = pathway.experiment
    molecular = experiment.molecular_kernel
    kernel = molecular.compiled_kernel
    runtime = molecular.runtime_context

    # Interaction field_refs/field_action are temporal dressing metadata.  The
    # compiled Gaussian contraction consumes the remaining interaction data via
    # algebra_terms.  Keeping the latter in full prevents accidental reuse
    # across different transition operators, conjugations, or prefactors.
    interactions = tuple((
        item.interaction_id,
        item.node,
        item.operator_ref,
        _freeze(item.expansion_terms),
        _freeze(item.surface_transition),
        _freeze(item.branch),
        bool(item.conjugate),
    ) for item in kernel.path.interactions)

    output_indices = tuple(experiment.output_indices)
    polarization_contractions = []
    from .fields import FieldComponent
    bindings = getattr(experiment, 'optical_field_bindings', None)
    if bindings is None:
        bindings = tuple((binding, index) for _time, binding, index
                         in experiment.interaction_bindings)
    for binding, index_label in bindings:
        if index_label is not None and index_label in output_indices:
            vector = np.asarray(experiment.fields[binding.field_id].polarization, complex)
            if binding.component == FieldComponent.NEGATIVE:
                vector = vector.conj()
            polarization_contractions.append((index_label, tuple(complex(x) for x in vector)))

    key = (
        "compiled-prefactored-molecular-kernel-reuse/v1",
        _freeze(kernel.path.nodes),
        _freeze(kernel.path.propagations),
        _freeze(kernel.path.boundaries),
        interactions,
        _freeze(kernel.path.propagation_insertions),
        _freeze(kernel.path.output),
        _freeze(kernel.path.approximation),
        _freeze(kernel.integration),
        _freeze(kernel.algebra_terms),
        str(experiment.molecular_response.output_id),
        output_indices,
        tuple(polarization_contractions),
        int(runtime.n_modes),
        _freeze(runtime.surfaces),
        _freeze(runtime.coefficients),
        _freeze(runtime.parameters),
        _freeze(runtime.boundary_gaussian_data),
        _freeze(runtime.propagation_gaussian_data),
        _provider_identity(runtime.boundary_factor_provider),
        _provider_identity(runtime.propagation_factor_provider),
        bool(runtime.phase_tracking),
        float(runtime.phase_tracking_threshold),
        bool(runtime.stable_harmonic_prefactor),
    )

    # This cache stores optically contracted values, not raw molecular tensors.
    # Analyzer, orientation and signed Jones vectors must therefore participate
    # in identity. Scalar-property keys are byte-for-byte unchanged.
    contraction = getattr(experiment, "response_optical_contraction", None)
    if hasattr(experiment, 'response_settings'):
        return key + ('polarization_settings', _freeze(experiment.response_settings))
    return key if contraction is None else key + (_freeze(contraction),)


def pathway_molecular_reuse_groups(pathways: Sequence[object]):
    """Group pathways in stable input order by exact molecular reuse key."""
    grouped = OrderedDict()
    for pathway in pathways:
        grouped.setdefault(molecular_kernel_reuse_key(pathway), []).append(
            pathway)
    return tuple(tuple(group) for group in grouped.values())


@dataclass(frozen=True)
class SharedPathwayBatchResult:
    """Pathway-resolved values plus transparent reuse accounting."""

    pathway_values: Mapping[str, np.ndarray]
    pathway_count: int
    molecular_group_count: int
    molecular_batch_evaluations: int
    avoided_molecular_batch_evaluations: int

class PreparedSharedPathwayBatch:
    """Prepared identical-history evaluator with reuse groups compiled once."""
    def __init__(self, pathways):
        self.pathways=tuple(pathways)
        if not self.pathways:raise ValueError("at least one pathway is required")
        self.groups=pathway_molecular_reuse_groups(self.pathways)
    def evaluate(self, coordinates, observation):
        coordinates=np.asarray(coordinates,dtype=float)
        values={}
        for group in self.groups:
            evaluated=PathwayKernelOracle(group[0].experiment, observation).evaluate_batch(coordinates)[:,0]
            evaluated.setflags(write=False)
            for pathway in group:values[pathway.pathway_id]=evaluated
        return SharedPathwayBatchResult(values,len(self.pathways),len(self.groups),len(self.groups),len(self.pathways)-len(self.groups))


class SharedPathwayGridCache:
    """History-major adapter for scalar pathway tensor callbacks.

    One request for any pathway evaluates all pathways at the missing physical
    indices, using one molecular batch per exact reuse group.  The resulting
    full weighted entries are cached in dense flat arrays.  This lets existing
    scalar block drivers run unchanged while realizing cross-pathway reuse;
    on the 16-pathway ``96*40*32`` response grid the complex cache is about 30 MiB.

    Exact tuple-array equality is checked for every fill.  Thus a manifest hash
    or pathway label can never cause reuse across different physical grids.
    """

    def __init__(self, pathways, blocks, observation, shape=None):
        self.pathways = tuple(pathways)
        if not self.pathways:
            raise ValueError("at least one pathway is required")
        self.pathway_ids = tuple(x.pathway_id for x in self.pathways)
        if len(set(self.pathway_ids)) != len(self.pathway_ids):
            raise ValueError("pathway ids must be unique")
        self.blocks = {key: blocks[key] for key in self.pathway_ids}
        block_shapes = {tuple(self.blocks[key].shape)
                        for key in self.pathway_ids}
        if len(block_shapes) != 1:
            raise ValueError("shared pathway grids must have identical shapes")
        block_shape = next(iter(block_shapes))
        self.shape = tuple(block_shape if shape is None else shape)
        if self.shape != block_shape:
            raise ValueError("declared grid shape differs from lazy blocks")
        self.observation = float(observation)
        self._path_index = {
            pathway_id: index
            for index, pathway_id in enumerate(self.pathway_ids)}
        self._groups = pathway_molecular_reuse_groups(self.pathways)
        self._values = np.empty(
            (len(self.pathways), int(np.prod(self.shape))), complex)
        self._filled = np.zeros(int(np.prod(self.shape)), dtype=bool)
        self.requested_components = 0
        self.produced_components = 0
        self.unique_physical_histories = 0
        self.molecular_batch_evaluations = 0
        self.fill_calls = 0

    @property
    def cache_bytes(self):
        return int(self._values.nbytes+self._filled.nbytes)

    @property
    def molecular_group_count(self):
        return len(self._groups)

    @property
    def cache_hits(self):
        return int(self.requested_components-self.unique_physical_histories)

    def _normalize_indices(self, indices):
        indices = np.asarray(indices)
        if indices.ndim != 2 or indices.shape[1] != len(self.shape):
            raise ValueError(
                f"physical indices must have shape (N,{len(self.shape)})")
        if not np.issubdtype(indices.dtype, np.integer):
            if not np.all(indices == np.asarray(indices, dtype=np.int64)):
                raise ValueError("physical indices must be exact integers")
        indices = np.asarray(indices, dtype=np.int64)
        if any(np.any(indices[:, axis] < 0) or
               np.any(indices[:, axis] >= extent)
               for axis, extent in enumerate(self.shape)):
            raise IndexError("physical grid index outside shared block")
        return indices

    def _fill(self, flat_indices):
        flat_indices = np.unique(np.asarray(flat_indices, dtype=np.int64))
        missing = flat_indices[~self._filled[flat_indices]]
        if not missing.size:
            return
        physical = np.column_stack(np.unravel_index(missing, self.shape))
        data_by_id = {}
        common_tuples = None
        for pathway_id in self.pathway_ids:
            data = self.blocks[pathway_id].batch_data(physical)
            tuples = np.asarray(data["tuples"], dtype=float)
            if common_tuples is None:
                common_tuples = tuples
            elif not np.array_equal(tuples, common_tuples):
                raise ValueError(
                    "pathway blocks do not share the exact physical tuple grid")
            data_by_id[pathway_id] = data
        coordinates = event_times_to_intervals(common_tuples, self.observation)

        molecular_by_id = {}
        for group in self._groups:
            molecular = PathwayKernelOracle(
                group[0].experiment, self.observation).evaluate_batch(coordinates)[:, 0]
            for pathway in group:
                molecular_by_id[pathway.pathway_id] = molecular
        for pathway_id, row in self._path_index.items():
            data = data_by_id[pathway_id]
            self._values[row, missing] = (
                molecular_by_id[pathway_id]
                * np.asarray(data["field_prefactor"], complex)
                * np.asarray(data["quadrature_weight"], complex))
        self._filled[missing] = True
        self.unique_physical_histories += int(missing.size)
        self.produced_components += int(missing.size*len(self.pathways))
        self.molecular_batch_evaluations += len(self._groups)
        self.fill_calls += 1

    def evaluate_many(self, pathway_id, indices):
        """Return one pathway's full weighted values at physical indices."""
        if pathway_id not in self._path_index:
            raise KeyError(f"unknown pathway id {pathway_id!r}")
        indices = self._normalize_indices(indices)
        flat = np.ravel_multi_index(indices.T, self.shape)
        self._fill(flat)
        self.requested_components += int(flat.size)
        return self._values[self._path_index[pathway_id], flat].copy()

    def callback(self, pathway_id):
        """Return an ``indices -> values`` scalar-tensor batch callback."""
        return lambda indices: self.evaluate_many(pathway_id, indices)


def evaluate_prefactored_pathways_shared(pathways, coordinates, observation):
    """Evaluate common ``(batch,d)`` interval coordinates with exact reuse."""
    pathways = tuple(pathways)
    if not pathways:
        raise ValueError("at least one pathway is required")
    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.ndim != 2:
        raise ValueError("coordinates must have shape (batch,d)")
    groups = pathway_molecular_reuse_groups(pathways)
    values = {}
    for group in groups:
        evaluated = PathwayKernelOracle(
            group[0].experiment, observation).evaluate_batch(coordinates)[:, 0]
        evaluated.setflags(write=False)
        for pathway in group:
            values[pathway.pathway_id] = evaluated
    return SharedPathwayBatchResult(values, len(pathways), len(groups), len(groups),
                                    len(pathways)-len(groups))


def evaluate_weighted_pathways_shared(
        pathways, coordinates, observation, field_prefactors, quadrature_weights):
    """Return weighted entries while sharing only exact molecular work."""
    result = evaluate_prefactored_pathways_shared(pathways, coordinates, observation)
    weighted = {}
    expected_shape = (np.asarray(coordinates).shape[0],)
    for pathway in pathways:
        pathway_id = pathway.pathway_id
        field = np.asarray(field_prefactors[pathway_id], dtype=complex)
        weight = np.asarray(quadrature_weights[pathway_id], dtype=complex)
        if field.shape != expected_shape or weight.shape != expected_shape:
            raise ValueError("field prefactors and quadrature weights must have shape (N,)")
        weighted[pathway_id] = result.pathway_values[pathway_id]*field*weight
    return weighted, result


__all__ = [
    "SharedPathwayBatchResult",
    "PreparedSharedPathwayBatch",
    "SharedPathwayGridCache",
    "evaluate_prefactored_pathways_shared",
    "evaluate_weighted_pathways_shared",
    "molecular_kernel_reuse_key",
    "pathway_molecular_reuse_groups",
]
