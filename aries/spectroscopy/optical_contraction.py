"""Compiled Cartesian optical contractions and configuration resolution.

All functions operate after the molecular Gaussian calculation.  The module
depends only on polarization states and syntax-level measurement values; it
does not parse pathways or compile molecular histories.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np

from .optical_polarization import OpticalSpecificationError, direction_vector
from ..so3_isotropic import SO3Projector, IsotropicAverageError
from .acquisition_syntax import MeasurementPatch


@dataclass(frozen=True)
class CartesianResponseContraction:
    """Frozen optical geometry for a molecular tensor's independent axes.

    ``indices`` follows the Gaussian tensor's actual axis order. Each Jones
    vector already represents its compiled frequency component (negative
    components are conjugated); the readout vector is the analyzer conjugate.
    ``None`` retains a readout vector rather than pretending it is scalar.
    Isotropic coherent averaging uses prepared proper-SO(3) invariant weights,
    bounded by the projector resource limit. Oriented
    contraction supports arbitrary rank within NumPy's tensor limits.
    """
    indices: tuple[str, ...]
    vectors: tuple[tuple[complex, ...] | None, ...]
    orientation: str

    def __post_init__(self):
        indices = tuple(self.indices)
        vectors = tuple(None if vector is None else tuple(complex(x) for x in vector)
                        for vector in self.vectors)
        if len(set(indices)) != len(indices) or len(vectors) != len(indices):
            raise OpticalSpecificationError('Cartesian response axes must be independent and have one optical binding each')
        if any(vector is not None and (len(vector) != 3 or not np.all(np.isfinite(vector)))
               for vector in vectors):
            raise OpticalSpecificationError('Cartesian response Jones vectors must have three finite components')
        if sum(vector is None for vector in vectors) > 1:
            raise OpticalSpecificationError('Cartesian response permits at most one unanalysed readout axis')
        if self.orientation not in {'oriented', 'isotropic'}:
            raise OpticalSpecificationError('Cartesian response orientation must be oriented or isotropic')
        object.__setattr__(self, 'indices', indices)
        object.__setattr__(self, 'vectors', vectors)
        if self.orientation == 'isotropic':
            try:
                projector = SO3Projector(len(indices))
                if None not in vectors:
                    weights = projector.invariant_weights(vectors)
                else:
                    axis = vectors.index(None)
                    projections = []
                    for basis in np.eye(3):
                        resolved = list(vectors)
                        resolved[axis] = basis
                        projections.append(projector.invariant_weights(resolved))
                    weights = np.stack(projections, axis=-1)
            except IsotropicAverageError as error:
                raise OpticalSpecificationError(str(error)) from error
            weights.setflags(write=False)
            # Derived preparation caches are not scientific identity fields.
            # Identity is fully determined by the frozen slots and Jones vectors.
            object.__setattr__(self, '_projector', projector)
            object.__setattr__(self, '_weights', weights)

    @property
    def output_indices(self):
        return tuple(label for label, vector in zip(self.indices, self.vectors) if vector is None)

    def as_dict(self):
        return {"indices": self.indices, "orientation": self.orientation,
                "vectors": [None if v is None else [[z.real, z.imag] for z in v]
                            for v in self.vectors],
                "retained_indices": self.output_indices}

    def apply(self, tensor):
        """Contract trailing Cartesian axes, preserving leading batch axes."""
        tensor = np.asarray(tensor, complex)
        rank = len(self.indices)
        if tensor.ndim < rank or (rank and tensor.shape[-rank:] != (3,)*rank):
            raise OpticalSpecificationError(f'Cartesian response tensor must end in {(3,)*rank} for slots {self.indices}')
        if self.orientation == 'oriented':
            arguments = [tensor, [Ellipsis, *range(rank)]]
            retained = []
            for axis, vector in enumerate(self.vectors):
                if vector is None:
                    retained.append(axis)
                else:
                    arguments.extend((np.asarray(vector), [axis]))
            return np.einsum(*arguments, [Ellipsis, *retained], optimize=True)
        # Gram construction and laboratory contraction happen only in preparation.
        # Retained readout uses three columns of the same invariant weights.
        return self._projector.molecular_invariants(tensor) @ self._weights


def bind_cartesian_response(indices, readout_indices, bindings, fields, geometry):
    """Resolve typed response slots to compiled components and detector geometry.

    Labels identify axes, never spectroscopy semantics. Scalar molecular
    properties need no Cartesian contraction. Free vector readout is available
    through the contraction itself; the current scalar execution ABI rejects
    unanalysed/incoherent detector configurations during preparation.
    """
    if not indices:
        return None
    from ..fields import FieldComponent
    vectors = {}
    for binding, label in bindings:
        if label is None:
            continue
        if label in vectors:
            raise OpticalSpecificationError(f'Cartesian slot {label} is bound by multiple optical vertices')
        vector = np.asarray(fields[binding.field_id].polarization, complex)
        vectors[label] = tuple(vector.conj() if binding.component == FieldComponent.NEGATIVE else vector)
    if not readout_indices:
        # An expert scalar readout is an already projected response contract,
        # not a complete molecular-frame dipole tensor. Preserve that contract;
        # do not manufacture a Cartesian readout or an orientational average.
        if set(indices) != set(vectors):
            raise OpticalSpecificationError('scalar readout leaves unresolved interaction Cartesian slots')
        return None
    free = tuple(label for label in readout_indices if label not in vectors)
    if len(free) != 1 or set(indices) != set(vectors) | set(free):
        raise OpticalSpecificationError('Cartesian response needs independent bound interaction slots and one independent readout slot')
    analyzer = geometry.get('detector_polarization')
    if analyzer is None:
        raise OpticalSpecificationError('scalar Cartesian response execution requires a coherent detector Jones vector; unanalysed or incoherent readout needs a vector detection contract')
    vectors[free[0]] = tuple(np.asarray(analyzer, complex).conj())
    return CartesianResponseContraction(tuple(indices), tuple(vectors[label] for label in indices),
                                        geometry.get('orientation_distribution'))

def evaluate_measurement_combination(combination, evaluator):
    """Evaluate and then combine complete acquisitions, never amplitudes."""
    total = None
    results = []
    for term in combination.terms:
        measured = evaluator(term.patch)
        if isinstance(measured, dict):
            keys = frozenset(measured)
            if not keys <= {"quadratic_strength_au", "differential_cross_section"}:
                raise ValueError("unsupported structured acquisition result fields")
            if total is not None:
                if not isinstance(total, dict) or keys != frozenset(total):
                    raise ValueError("measurement terms returned incompatible result fields")
            value = {key: term.coefficient * np.asarray(measured[key])
                     for key in keys}
            total = value if total is None else {
                key: total[key] + value[key] for key in keys}
        else:
            if total is not None and isinstance(total, dict):
                raise ValueError("measurement terms returned incompatible result types")
            measured = np.asarray(measured)
            value = term.coefficient * measured
            total = value if total is None else total + value
        results.append((term.coefficient, term.patch, measured))
    return total, tuple(results)


def apply_measurement_patch(experiment, patch: MeasurementPatch):
    """Resolve an acquisition patch against one canonical Experiment."""
    from .spontaneous_scattering import configuration_states, resolve_polarization

    fields = dict(experiment.fields)
    symbols = dict(patch.field_polarizations)
    for field_role, direction in patch.field_directions.items():
        field_name = experiment.bindings.get(field_role, field_role)
        if field_name not in fields:
            raise OpticalSpecificationError(f"unknown field {field_role!r}")
        field = fields[field_name]
        if field_role not in symbols and field.polarization is not None:
            symbols[field_role] = field.polarization.symbol
        if isinstance(direction, str):
            direction = direction_vector(direction)
        fields[field_name] = replace(field, wavevector=direction)

    resolved_patch = replace(patch, field_polarizations=symbols)
    changed = replace(experiment, fields=fields)
    _, detector_state, frame = configuration_states(
        resolved_patch, detector=experiment.detector, experiment=changed)
    for field_role, symbol in symbols.items():
        field_name = experiment.bindings.get(field_role, field_role)
        if field_name not in fields:
            raise OpticalSpecificationError(f"unknown field {field_role!r}")
        field = fields[field_name]
        direction = field.wavevector
        if patch.incident_direction is not None:
            direction = patch.incident_direction
        if direction is None and field.polarization is not None:
            direction = field.polarization.direction
        if direction is None:
            direction = frame["incident_direction"]
        if isinstance(direction, str):
            direction = direction_vector(direction)
        state = resolve_polarization(
            symbol, direction, e_perp=frame["plane_normal"], role="input",
            collinear=frame["plane_normal"] is None)
        fields[field_name] = replace(field, wavevector=direction, polarization=state)

    detector = experiment.detector
    detector = replace(
        detector, polarization=detector_state,
        wavevector=frame["scattered_direction"],
        mode=(detector.mode if detector_state is None else
              "unanalysed" if detector_state.symbol == "U" else "analysed"),
        geometry={**detector.geometry, **frame})
    return replace(experiment, fields=fields, detector=detector)


__all__ = (
    "evaluate_measurement_combination", "apply_measurement_patch",
)
