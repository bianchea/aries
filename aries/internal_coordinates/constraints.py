"""Physical internal-coordinate constraints in the existing full DIC chart.

The inverse DIC map has the mass-normal minimum-norm Cartesian curvature
X_QQ = -A sum_p C_pa s_p,xx[L_Q,L_Q]. Consequently a selected coordinate
has D_QQ = L_Q.T s_xx L_Q + s_x X_QQ. This uses the same inverse-map
convention as derivative_transform and does not subtract PES curvature twice.
"""
import numpy as np
from .geometric_adapter import GeometricPrimitiveAdapter
from ..molecular.reduction.constraints import build_constraint_subspace,apply_constrained_cutoff
from ..molecular.reduction.selection import select_subspace
from ..molecular.reduction.contracts import ReductionSpec


def resolve_primitives(topology, selectors, geometry):
    from geometric import internal
    classes={'distance':internal.Distance,'angle':internal.Angle,'dihedral':internal.Dihedral}
    out=[]
    for selector in selectors:
        if max(selector.atoms)>=topology.n_atoms:
            raise ValueError(f'{selector.label}: atom index exceeds {topology.n_atoms} atoms')
        p=classes[selector.kind](*selector.atoms)
        # Existing adapter validates coincident atoms and singular angles.
        a=GeometricPrimitiveAdapter(topology,[p]);a.values(geometry);a.wilson_B(geometry);a.second_derivatives(geometry)
        out.append(p)
    return tuple(out)


def cartesian_chart_curvature(adapter, geometry, C, cartesian_modes, inverse_map):
    DB=np.einsum('pa,pij->aij',C,adapter.second_derivatives(geometry))
    return -np.einsum('xa,ayz,yi,zj->xij',inverse_map,DB,cartesian_modes,cartesian_modes,optimize=True)


def geometric_subspace(adapter, primitives, geometry, C, reference, model, spec):
    """Combine original-mode rows and physical constraints, then apply cutoff."""
    # Use normal selector validation (including unresolved degeneracies) but
    # defer the cutoff until after the simultaneous geometric projection.
    _,retained=select_subspace(reference.frequencies,ReductionSpec(exclude=spec.exclude))
    excluded=[i for i in range(len(reference.frequencies)) if i not in retained]
    L=reference.cartesian_mode_vectors
    A=np.linalg.solve(reference.L.T,L.T).T
    X=cartesian_chart_curvature(adapter,geometry,C,L,A)
    selected=GeometricPrimitiveAdapter(adapter.topology,primitives)
    B=selected.wilson_B(geometry);DB=selected.second_derivatives(geometry)
    rows=B@L
    curvature=np.einsum('rab,ai,bj->rij',DB,L,L,optimize=True)
    curvature+=np.einsum('ra,aij->rij',B,X,optimize=True)
    # Physical primitives must annihilate infinitesimal rigid motion.
    rigid=np.column_stack([np.tile(np.eye(3)[:,i],len(geometry)) for i in range(3)]+[
        np.cross(np.broadcast_to(np.eye(3)[i],geometry.shape),geometry).ravel() for i in range(3)])
    rigid_residual=float(np.max(abs(B@rigid))/max(1.,float(np.max(abs(B)))))
    if rigid_residual>1e-8:raise ValueError('selected coordinate derivatives contain rigid-body motion')
    labels=[f'mode({i+1})' for i in excluded]+[g.label for g in spec.geometric]
    normal=np.eye(len(reference.frequencies))[excluded]
    total=np.concatenate([normal,rows])
    second=np.concatenate([np.zeros((len(excluded),len(reference.frequencies),len(reference.frequencies))),curvature])
    result=build_constraint_subspace(total,second,labels=labels)
    metadata=dict(result.metadata,geometric_coordinates=[dict(expression=g.label,kind=g.kind,
        atoms_1based=[i+1 for i in g.atoms],reference_value=float(v),units='bohr' if g.kind=='distance' else 'radian')
        for g,v in zip(spec.geometric,selected.values(geometry))],
        explicit_excluded_indices_1based=[i+1 for i in excluded],rigid_body_constraint_residual=rigid_residual,
        original_constraint_derivatives=total.tolist(),original_constraint_curvatures=second.tolist(),
        coordinate_map_taylor_order=2,
        property_convention='compose the local quadratic coordinate map; truncate to supplied property Taylor order before harmonic rebasing; no higher derivatives of the exact inverse coordinate map',
        kinetic_convention='constant induced tangent metric; no Laplace-Beltrami or quantum geometric potential')
    result=type(result)(result.tangent_basis,result.coordinate_curvature,metadata)
    return apply_constrained_cutoff(model,result,spec.exclude_below)
