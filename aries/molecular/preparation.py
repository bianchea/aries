"""Lower a projected quadratic model into the existing harmonic-frame contract.

Input adapters supply local Cartesian property pullbacks. All physical
projection and diagonalization is owned by molecular.reduction.
"""
from dataclasses import dataclass
import numpy as np
from .frames import HarmonicFrame
from ..setting import inspect_print
from .reduction import reduce_harmonic_model
from .reduction.properties import ComposedCoordinateMap


@dataclass(frozen=True)
class ProjectedHarmonicFrame(HarmonicFrame):
    duschinsky: np.ndarray
    displacement: np.ndarray
    property_offset: np.ndarray
    property_modes: np.ndarray
    property_coordinate_map: ComposedCoordinateMap | None = None
    property_rebase_matrix: np.ndarray | None = None
    property_rebase_offset: np.ndarray | None = None
    # Preparation-only references; discarded with frames after property import.
    diagnostic_source: dict | None = None

    def __post_init__(self):
        super().__post_init__()
        for name in ('duschinsky', 'displacement', 'property_offset', 'property_modes', 'property_rebase_matrix', 'property_rebase_offset'):
            if getattr(self,name) is None:continue
            a = np.array(getattr(self, name), copy=True)
            a.setflags(write=False)
            object.__setattr__(self, name, a)


def finalize_projected_frames(model, spec, local, root, *, coordinate_map=None, diagnostic_detail=False):
    """local[name] describes x-x_expansion = offset + map Q_original."""
    native_modes = {name: (a['native_frequencies'], a['native_map']) for name, a in local.items()
                    if 'native_frequencies' in a}
    result = reduce_harmonic_model(model, spec, coordinate_map=coordinate_map,
        diagnostic_detail=diagnostic_detail, native_modes=native_modes)
    metadata = dict(result.metadata)
    metadata['surfaces'] = {name: dict(info) for name, info in metadata['surfaces'].items()}
    metadata['warnings'] = list(metadata['warnings'])
    for name, a in local.items():
        distance = float(np.max(abs(a['geometry']-local[model.reference]['geometry'])))
        metadata['surfaces'][name]['reference_geometry_distance_bohr'] = distance
        if distance > .5:
            metadata['warnings'].append(f'surface {name}: reference geometry differs from local expansion by {distance:.6g} bohr; harmonic extrapolation validity is not established')
    frames = {}
    for name, surface in result.surfaces.items():
        a = local[name]
        modes = a['map'] @ result.basis
        offset = a['offset'] + a['map'] @ result.offset
        property_map=None;rebase_matrix=None;rebase_offset=None
        if coordinate_map is not None:
            S=coordinate_map.tangent_basis;K=coordinate_map.coordinate_curvature
            rebase_matrix=S.T@result.basis
            rebase_offset=S.T@result.offset
            # Keep both quadratic maps factored. Values and Jacobians include
            # their complete composition; properties truncate only at their
            # declared Taylor order, before the stationary-point rebase.
            property_map=ComposedCoordinateMap(a['coordinate_polynomial'],{1:S,2:K/2})
            offset,jacobian=property_map.value_and_jacobian(rebase_offset)
            modes=jacobian@rebase_matrix
        qstar = np.linalg.solve(surface.duschinsky, surface.displacement)
        delta=(offset + modes @ qstar if property_map is None else
               property_map.evaluate(rebase_offset + rebase_matrix @ qstar))
        minimum = a['geometry'] + delta.reshape(-1, 3)
        diagnostics = dict(a.get('diagnostics', {}), reduction=metadata,
            reference_status='constrained_harmonic_minimum',
            max_local_displacement_bohr=float(np.max(abs(minimum-a['geometry']))))
        frames[name] = ProjectedHarmonicFrame(surface.frequencies, root[:,None]*modes,
            minimum, surface.energy, a['rotation'], a['geometry'], diagnostics,
            surface.duschinsky, surface.displacement, offset, modes, property_map, rebase_matrix, rebase_offset,
            dict(model=model, tangent=np.asarray(result.metadata['active_basis']), local=a,
                 detail=diagnostic_detail))
    inspect_print(f'Molecular reduction: constrained subspace {result.metadata["original_modes"]} -> '
                  f'{result.metadata["retained_modes"]} modes; reference {model.reference}; '
                  f'excluded original modes {result.metadata["excluded_original_indices_1based"]}')
    if coordinate_map is not None:
        inspect_print('Geometric exclusions: '+', '.join(a['expression'] for a in metadata.get('geometric_coordinates',()))+
            f"; rank {metadata['constraint_rank']}; second-order residual {metadata['second_order_constraint_residual']:.3g}")
    return frames, root
