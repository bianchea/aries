"""Frozen shared internal chart for strict-INI harmonic surfaces and properties.

The common chart is built before any propagation. Its endpoint maps are general
invertible linear maps; neither normal-mode overlaps nor J are orthogonalized.
"""
from dataclasses import dataclass
import numpy as np
from ..cartesian_harmonic import HarmonicFrame, align_cartesian_geometry, AMU_TO_ELECTRON_MASS
from .pipeline import build_internal_coordinate_result
from .state_model import build_state_model
from .topology import Topology, build_common_topology
from .geometric_adapter import GeometricPrimitiveAdapter, endpoint_primitives, primitive_key
from .optimization import chart_constraints, normalized_metric_eigenvalues


@dataclass(frozen=True)
class InternalHarmonicFrame(HarmonicFrame):
    duschinsky: np.ndarray
    displacement: np.ndarray
    property_offset: np.ndarray
    property_modes: np.ndarray

    def __post_init__(self):
        super().__post_init__()
        for name in ('duschinsky', 'displacement', 'property_offset', 'property_modes'):
            a = np.array(getattr(self, name), copy=True)
            a.setflags(write=False)
            object.__setattr__(self, name, a)


def preprocess_internal_surfaces(surfaces, masses, reference, atomic_numbers, *,
                                 coordinate_policy='conventional', chart_reference='initial', reduction_spec=None, diagnostic_detail=False):
    """Return general-engine frames, retaining temperature's local chart model.

    All electronic surfaces share one primitive pool and one frozen basis C.
    The optional optimization uses the initial/chart-reference endpoint pair;
    every additional endpoint and its interpolation path is also validated.
    Property maps are local Cartesian pullbacks at their expansion surface,
    expressed in the stationary initial normal coordinates used by the engine.
    """
    from geometric.molecule import Elements
    masses = np.asarray(masses, float)
    root = np.repeat(np.sqrt(masses * AMU_TO_ELECTRON_MASS), 3)
    if reference not in surfaces:
        raise ValueError('initial surface must be declared')
    symbols = tuple(Elements[int(z)] for z in atomic_numbers)
    others = [name for name in surfaces if name != reference]
    if chart_reference == 'initial':
        chart_reference = reference
    elif chart_reference == 'target':
        if len(others) != 1:
            raise ValueError("coordinates.internal.reference = target requires exactly two surfaces; use a surface name")
        chart_reference = others[0]
    if chart_reference not in surfaces:
        raise ValueError('coordinates.internal.reference must be initial, target, or a declared surface name')
    pair_target = chart_reference if chart_reference != reference else (others[0] if others else reference)
    center = np.asarray(surfaces[reference]['geometry'], float)
    center = center - np.average(center, axis=0, weights=masses)
    aligned = {}
    for name, data in surfaces.items():
        x, rotation = align_cartesian_geometry(data['geometry'], center, masses)
        R = np.kron(np.eye(len(masses)), rotation.T)
        aligned[name] = dict(x=x, rotation=rotation,
                             gradient=R @ np.asarray(data['gradient']).ravel(),
                             hessian=None if data['hessian'] is None else R @ data['hessian'] @ R.T)
    initial = aligned[reference]
    bonds = set()
    for a in aligned.values():
        bonds.update(build_common_topology(symbols, initial['x'], a['x']).bonds)
    topology = Topology(symbols, tuple(sorted(bonds)))
    primitives = {}
    for a in aligned.values():
        for p in endpoint_primitives(topology, a['x']):
            primitives.setdefault(primitive_key(p), p)
    requested=()
    if reduction_spec is not None and reduction_spec.geometric:
        from .constraints import resolve_primitives
        requested=resolve_primitives(topology,reduction_spec.geometric,initial['x'])
        for p in requested:primitives.setdefault(primitive_key(p),p)
    adapter = GeometricPrimitiveAdapter(topology, [primitives[k] for k in sorted(primitives)])
    target = aligned[pair_target]
    built = build_internal_coordinate_result(symbols, masses, initial['x'], target['x'],
        initial['hessian'], target['hessian'], gradient_initial=initial['gradient'],
        gradient_target=target['gradient'], align=False, primitive_adapter=adapter,
        reference_state='initial' if chart_reference == reference else 'target',
        coordinate_policy=coordinate_policy)
    C = built.C
    models = {reference: built.model_initial, pair_target: built.model_target}
    for name, a in aligned.items():
        if name not in models:
            models[name] = build_state_model(adapter, a['x'], C, masses, a['hessian'], a['gradient'], reference=models[reference])
    # Additional states must not silently invalidate a chart optimized for a pair.
    metrics = []
    for a in aligned.values():
        for t in np.linspace(0, 1, 5):
            x = (1-t)*initial['x'] + t*a['x']
            adapter.values(x)
            B = adapter.wilson_B(x)
            metrics.append((B / root**2) @ B.T)
    B = adapter.wilson_B(aligned[chart_reference]['x'])
    reference_metric = C.T @ ((B / root**2) @ B.T) @ C
    margins, _ = chart_constraints(C, metrics, reference_metric, .05, None, with_gradients=False)
    if np.min(margins) <= 0:
        raise ValueError('shared internal chart violates metric bounds for an electronic surface')
    eigenvalues = normalized_metric_eigenvalues(C, metrics, reference_metric)
    if reduction_spec is not None:
        from ..molecular.quadratic import QuadraticModel, QuadraticSurface
        from ..molecular.preparation import finalize_projected_frames
        ref = models[reference]
        quadratics, local = {}, {}
        for name, model in models.items():
            a = aligned[name]
            difference = C.T @ adapter.difference(initial['x'], a['x'])
            quadratics[name] = QuadraticSurface(
                float(surfaces[name]['energy'] + model.gradient@difference
                      + .5*difference@model.F@difference),
                ref.L.T@(model.gradient + model.F@difference),
                ref.L.T@model.F@ref.L,
                ref.L.T@np.linalg.solve(model.G, ref.L))
            native_map = np.linalg.solve(model.L, ref.L)
            local[name] = dict(geometry=a['x'], rotation=a['rotation'],
                native_frequencies=model.frequencies, native_map=native_map,
                # x-x_E = A_E (Delta_y_E + L_reference Q). Do not route
                # properties through L_E and then cancel it with L_E^-1.
                offset=model.cartesian_map @ difference,
                map=model.cartesian_map @ ref.L,
                diagnostics=dict(coordinates='internal', coordinate_policy=coordinate_policy,
                    chart_reference=chart_reference, frame='shared frozen internal chart',
                    minimum_metric_eigenvalue=float(np.min(eigenvalues)),
                    maximum_metric_eigenvalue=float(np.max(eigenvalues))))
        quadratic_model=QuadraticModel(quadratics, reference, ref.frequencies,
            dict(coordinates='internal', coordinate_policy=coordinate_policy,
                 chart_reference=chart_reference, origin='unshifted reference expansion geometry'))
        coordinate_map=None
        if requested:
            from .constraints import geometric_subspace,cartesian_chart_curvature
            from ..molecular.reduction import ReductionSpec
            coordinate_map=geometric_subspace(adapter,requested,initial['x'],C,ref,quadratic_model,reduction_spec)
            for name,model in models.items():
                # Polynomial Cartesian inverse map of the same DIC chart at
                # this property's expansion endpoint, pulled into reference Q.
                L=local[name]['map']
                A=model.cartesian_map
                X=cartesian_chart_curvature(adapter,aligned[name]['x'],C,L,A)
                difference=C.T@adapter.difference(initial['x'],aligned[name]['x'])
                origin=np.linalg.solve(ref.L,difference)
                offset=local[name]['offset']+.5*np.einsum('aij,i,j->a',X,origin,origin)
                linear=L+np.einsum('aij,j->ai',X,origin)
                local[name]['coordinate_polynomial']={0:offset,1:linear,2:X/2}
            reduction_spec=ReductionSpec(active_basis=coordinate_map.tangent_basis)
        return finalize_projected_frames(quadratic_model,reduction_spec,local,root,coordinate_map=coordinate_map,diagnostic_detail=diagnostic_detail)
    shifts = {}
    for name, model in models.items():
        w = model.frequencies
        if not len(w) or np.any(w <= 0) or np.any(w**2 <= max(1e-18, np.max(w**2)*1e-12)):
            raise ValueError(f'surface {name}: unstable or singular internal vibrational Hessian')
        shifts[name] = -(model.L.T @ model.gradient) / w**2
    ref = models[reference]
    reference_shift = ref.L @ shifts[reference]
    frames = {}
    for name, model in models.items():
        a = aligned[name]
        difference = C.T @ adapter.difference(initial['x'], a['x'])
        J = np.eye(len(ref.L)) if surfaces[name]['hessian'] is None else np.linalg.solve(model.L, ref.L)
        if not np.isfinite(np.linalg.cond(J)) or np.linalg.cond(J) > 1e12:
            raise ValueError(f'surface {name}: internal J is singular or ill-conditioned')
        raw_offset = np.linalg.solve(model.L, difference) + J @ shifts[reference]
        displacement = shifts[name] - raw_offset
        cart = model.cartesian_mode_vectors
        shift = shifts[name]
        minimum = a['x'] + (cart @ shift).reshape(-1, 3)
        relaxation = .5 * float((model.L.T @ model.gradient) @ shift)
        diagnostics = dict(coordinates='internal', coordinate_policy=coordinate_policy,
            chart_reference=chart_reference, frame='shared frozen internal chart',
            energy_at_reference_au=float(surfaces[name]['energy']), local_energy_shift_au=relaxation,
            max_local_displacement_bohr=float(np.max(abs(minimum-a['x']))),
            primitive_count=len(adapter.primitives), rank=len(model.frequencies),
            condition_number_J=float(np.linalg.cond(J)), abs_det_J=float(abs(np.linalg.det(J))),
            orthogonality_residual_J=float(np.linalg.norm(J.T@J-np.eye(len(J)))),
            minimum_metric_eigenvalue=float(np.min(eigenvalues)),
            maximum_metric_eigenvalue=float(np.max(eigenvalues)),
            warnings=['large local quadratic displacement; global PES validity is not established']
                     if np.max(abs(minimum-a['x'])) > .5 else [])
        frames[name] = InternalHarmonicFrame(model.frequencies, root[:,None]*cart,
            minimum, float(surfaces[name]['energy'])+relaxation, a['rotation'], a['x'], diagnostics,
            J, displacement,
            # The property origin is the input expansion geometry, whereas
            # displacement includes the surface's gradient-induced recentering.
            model.cartesian_map @ (difference + reference_shift),
            model.cartesian_map @ ref.L)
    return frames, root
