"""Local second-order constraint maps in a canonical molecular chart.

No geometry library is needed here. Rows are normalized before rank analysis;
the normal correction is the unique minimum Euclidean-metric-norm solution.
"""
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
from scipy.linalg import svd
from ..quadratic import frozen_array
from .selection import select_subspace
from .contracts import ReductionSpec


@dataclass(frozen=True)
class ConstraintSubspace:
    tangent_basis: np.ndarray
    coordinate_curvature: np.ndarray
    metadata: dict
    explicit_tangent_basis: np.ndarray | None = None

    def __post_init__(self):
        S, K = frozen_array(self.tangent_basis), frozen_array(self.coordinate_curvature)
        if S.ndim != 2 or not 0 < S.shape[1] < S.shape[0] or K.shape != (S.shape[0], S.shape[1], S.shape[1]):
            raise ValueError('inconsistent constrained coordinate-map dimensions')
        if not np.allclose(S.T@S, np.eye(S.shape[1]), atol=1e-10) or not np.allclose(K,K.swapaxes(1,2),atol=1e-12):
            raise ValueError('constraint map requires orthonormal tangents and symmetric curvature')
        object.__setattr__(self,'tangent_basis',S)
        object.__setattr__(self,'coordinate_curvature',K)
        object.__setattr__(self,'metadata',MappingProxyType(dict(self.metadata)))
        if self.explicit_tangent_basis is not None:
            explicit = frozen_array(self.explicit_tangent_basis)
            if (explicit.ndim != 2 or explicit.shape[0] != S.shape[0]
                    or not np.allclose(explicit.T @ explicit, np.eye(explicit.shape[1]), atol=1e-10)):
                raise ValueError('explicit constraint tangent must be an orthonormal original-chart basis')
            object.__setattr__(self, 'explicit_tangent_basis', explicit)


def build_constraint_subspace(C, D, *, labels=(), rank_tolerance=1e-9):
    """Solve C S=0 and C K_ij=-S.T D S with no tangential curvature."""
    if not np.isfinite(rank_tolerance) or not 0 < rank_tolerance < 1:
        raise ValueError('constraint rank tolerance must lie strictly between zero and one')
    C, D = np.asarray(C,float), np.asarray(D,float)
    if C.ndim != 2 or D.shape != (C.shape[0],C.shape[1],C.shape[1]) or not C.shape[0]:
        raise ValueError('constraint derivatives have inconsistent dimensions')
    if not np.isfinite(C).all() or not np.isfinite(D).all():
        raise ValueError('constraint derivatives must be finite')
    if not np.allclose(D,D.swapaxes(1,2),atol=1e-12):
        raise ValueError('constraint curvatures must be symmetric')
    scales=np.linalg.norm(C,axis=1)
    if np.any(scales <= np.finfo(float).tiny):
        raise ValueError('constraint does not resolve a vibrational direction')
    rows=C/scales[:,None]
    u,s,vh=svd(rows,full_matrices=True)
    rank=int(np.count_nonzero(s > rank_tolerance*s[0]))
    if rank != len(C):
        raise ValueError(f'redundant or nearly dependent constraints {list(labels)}: rank {rank} of {len(C)}; singular values {s.tolist()}')
    if rank >= C.shape[1]:
        raise ValueError('constraints remove every vibrational degree of freedom')
    S=vh[rank:].T.copy()
    for v in S.T:
        if v[np.argmax(abs(v))]<0:v*=-1
    rhs=-np.einsum('ai,rab,bj->rij',S,D/scales[:,None,None],S)
    # Full row rank has been checked; this is an exact right solve, not a
    # truncated pseudoinverse or regularization of a physical Hessian.
    K=np.einsum('ar,rij->aij',vh[:rank].T@((u.T)/s[:,None]),rhs)
    residual=np.einsum('ra,aij->rij',rows,K)-rhs
    return ConstraintSubspace(S,K,dict(constraint_count=len(C),constraint_rank=rank,
        constraint_labels=list(labels),constraint_row_norms=scales.tolist(),
        constraint_singular_values=s.tolist(),constraint_residual=float(np.linalg.norm(rows@S)),
        tangent_metric_residual=float(np.linalg.norm(S.T@S-np.eye(S.shape[1]))),
        second_order_constraint_residual=float(np.linalg.norm(residual)),
        normal_gauge_residual=float(np.linalg.norm(np.einsum('ai,ajk->ijk',S,K)))))


def apply_constrained_cutoff(model, mapping, cutoff):
    """Select eigenmodes of the constrained reference Hessian, once, before lowering."""
    if cutoff is None:return mapping
    from .projection import _normal_modes
    a=model.surfaces[model.reference];S=mapping.tangent_basis;K=mapping.coordinate_curvature
    H=S.T@a.hessian@S+np.einsum('a,aij->ij',a.gradient,K)
    M=S.T@a.kinetic_metric@S
    w,V,_=_normal_modes(H,M,model.reference,allow_unstable=True)
    # Reference chart is canonical, so the generalized basis remains Euclidean
    # orthonormal. Do not apply this helper to a noncanonical kinetic chart.
    if not np.allclose(M,np.eye(len(M)),atol=1e-10):
        raise ValueError('geometric cutoff requires a canonical reference kinetic chart')
    T,retained=select_subspace(w,ReductionSpec(exclude_below=cutoff))
    V=V@T
    metadata=dict(mapping.metadata,constrained_reference_frequencies_au=w.tolist(),
        cutoff_stage='after explicit geometric and original-mode constraints',exclude_below_au=cutoff,
        cutoff_retained_constrained_indices_1based=[i+1 for i in retained])
    return ConstraintSubspace(S@V,np.einsum('aij,ik,jl->akl',K,V,V),metadata,
        mapping.explicit_tangent_basis if mapping.explicit_tangent_basis is not None else S)
