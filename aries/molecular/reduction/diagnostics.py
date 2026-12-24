"""Observational molecular diagnostics in the original common coordinate chart.

No propagation, selection, stationary-point inversion, or spectroscopy lives
here. Public records contain finite JSON values and explicit domain statuses.
"""
from itertools import product
import numpy as np
from scipy.linalg import eigh, solve, null_space

RTOL = 1e-12


def result(value, units='1', *, status='ok', reason=None):
    if isinstance(value, (np.ndarray, np.number, float, complex)) and not np.isfinite(value).all():
        return dict(status='undefined', value=None, units=units, reason='diagnostic numerical result is nonfinite')
    if isinstance(value, np.ndarray):value=value.tolist()
    if isinstance(value, np.generic):value=value.item()
    return dict(status=status, value=value, units=units, reason=reason)


def undefined(reason, units='1'):
    return result(None, units, status='undefined', reason=reason)


def positive_eigenvalues(matrix, name):
    a=np.asarray(matrix,float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not len(a):raise ValueError(f'{name}: nonempty square block required')
    if not np.isfinite(a).all():raise ValueError(f'{name}: nonfinite matrix')
    scale=np.linalg.norm(a,2)
    if np.linalg.norm(a-a.T,2)>RTOL*scale:raise ValueError(f'{name}: matrix is not symmetric')
    w,v=eigh((a+a.T)/2)
    if w[0]<=RTOL*max(abs(w)):raise ValueError(f'{name}: nonpositive or numerically unresolved positive curvature/metric')
    return w,v


def correspondence(J, index, *, reverse=False, coverage=.7):
    a=np.asarray(J,float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not 0<=index<a.shape[1]:raise ValueError('invalid correspondence shape/index')
    if not 0<coverage<=1:raise ValueError('coverage must lie in (0,1]')
    if not np.isfinite(a).all():return undefined('nonfinite coordinate map')
    if reverse:
        if np.linalg.cond(a)>1/RTOL:return undefined('inverse map is singular or ill-conditioned')
        a=solve(a,np.eye(len(a)))
    column=abs(a[:,index]);scale=np.max(column)
    if scale==0:return undefined('zero coefficient column')
    p=(column/scale)**2;p/=sum(p)
    order=np.argsort(-p,kind='stable');cum=np.cumsum(p[order]);cum[-1]=1.
    count=int(np.searchsorted(cum,coverage,side='left'))+1
    selected=order[:count]
    # Include unresolved ties at the coverage boundary, preserving manifolds.
    selected=order[p[order]>=p[selected[-1]]-RTOL*p[selected[-1]]]
    return result(dict(weights=p.tolist(),descending_indices_1based=(order+1).tolist(),
        cumulative=cum.tolist(),selected_indices_1based=(selected+1).tolist(),
        requested_coverage=coverage,attained_coverage=float(sum(p[selected]))))


def normalized_coupling(matrix, active, excluded, *, kinetic=False):
    h=np.asarray(matrix,float);A=np.asarray(active,float);B=np.asarray(excluded,float)
    if not A.shape[1] or not B.shape[1]:return result(None,status='not_applicable',reason='both subspaces must be nonempty')
    U=np.column_stack([A,B])
    if U.shape!=h.shape or not np.allclose(U.T@U,np.eye(len(U)),rtol=0,atol=1e-10):raise ValueError('complete orthonormal subspaces required')
    if not np.isfinite(h).all():return undefined('nonfinite matrix')
    if np.linalg.norm(h-h.T)>RTOL*np.linalg.norm(h):return undefined('nonsymmetric matrix')
    aa=A.T@h@A;bb=B.T@h@B;ab=A.T@h@B
    try:
        wa,va=positive_eigenvalues(aa,'active block');wb,vb=positive_eigenvalues(bb,'excluded block')
        if kinetic:positive_eigenvalues(h,'full kinetic metric')
    except ValueError as exc:return undefined(str(exc))
    whitened=(va.T@ab@vb)/np.sqrt(wa[:,None]*wb[None,:])
    value=float(np.linalg.norm(whitened,2))
    out=result(value);out['full_matrix_positive_definite']=bool(np.linalg.eigvalsh(h)[0]>RTOL*np.linalg.norm(h,2))
    return out


def excluded_relaxation(H, gradient, excluded):
    if gradient is None or not np.isfinite(gradient).all():return undefined('gradient unavailable or nonfinite','hartree')
    B=np.asarray(excluded);g=B.T@np.asarray(gradient);bb=B.T@H@B
    if not B.shape[1]:return result(None,'hartree',status='not_applicable',reason='no excluded subspace')
    try:positive_eigenvalues(bb,'excluded Hessian block')
    except ValueError as exc:return undefined(str(exc),'hartree')
    return result(float(.5*g@solve(bb,g,assume_a='pos')),'hartree')


def linear_ht(derivative, excluded):
    if derivative is None:return undefined('linear property derivative unavailable','property/Q')
    D=np.asarray(derivative);B=np.asarray(excluded)
    if D.shape[-1]!=B.shape[0] or not np.isfinite(D).all():return undefined('inconsistent or nonfinite property derivative','property/Q')
    return result(float(np.linalg.norm(D@B)),'property/Q')


def curvature_ratio(H, gradient, tangent, curvature):
    if gradient is None or curvature is None or not all(np.isfinite(a).all() for a in (H,gradient,tangent,curvature)):
        return undefined('gradient or coordinate curvature unavailable/nonfinite')
    S=np.asarray(tangent);K=np.asarray(curvature)
    correction=np.einsum('a,aij->ij',gradient,K);denom=np.linalg.norm(S.T@H@S)
    scale=max(np.linalg.norm(H),np.linalg.norm(correction))
    if denom<=RTOL*scale:return undefined('zero or numerically unresolved tangent-Hessian norm')
    return result(float(np.linalg.norm(correction)/denom))


def overlap_generator(wg, wa, J, d):
    """Verified real harmonic generating function; z=(excited,ground).

    Sum I_mn z_a**m z_g**n/sqrt(m! n!) = I00 exp(l.z+z.B.z/2).
    Native coordinates obey Qa=J Qg-d; flat-measure states include sqrt|det J|.
    """
    wg,wa,J,d=map(np.asarray,(wg,wa,J,d));n=len(wg)
    if wg.shape!=(n,) or wa.shape!=(n,) or J.shape!=(n,n) or d.shape!=(n,):raise ValueError('inconsistent overlap dimensions')
    if not all(np.isfinite(a).all() for a in (wg,wa,J,d)) or np.any(wg<=0) or np.any(wa<=0):raise ValueError('positive finite angular frequencies required')
    if np.linalg.cond(J)>1/RTOL:raise ValueError('singular or ill-conditioned coordinate map')
    Wg,Wa=np.diag(np.sqrt(wg)),np.diag(np.sqrt(wa))
    A=np.diag(wg)+J.T@np.diag(wa)@J;b=J.T@(wa*d)
    positive_eigenvalues(A,'overlap precision')
    D=np.column_stack([J.T@Wa,Wg]);X=solve(A,D,assume_a='pos');mu=solve(A,b,assume_a='pos')
    B=2*D.T@X-np.eye(2*n);ell=np.sqrt(2)*(D.T@mu-np.r_[Wa@d,np.zeros(n)])
    log00=n/2*np.log(2)+.5*np.linalg.slogdet(J)[1]+.25*np.sum(np.log(wg)+np.log(wa))-.5*np.linalg.slogdet(A)[1]-.5*d@(wa*d)+.5*b@mu
    return dict(matrix=B,linear=ell,overlap00=float(np.exp(log00)),C_a=B[:n,:n],C_g=B[n:,n:])



def _not_applicable(reason, units='1'):
    return result(None, units, status='not_applicable', reason=reason)


def physical_metadata(metadata):
    """Keep observational output out of the pre-existing model identity."""
    return {key: value for key, value in metadata.items() if key != 'diagnostics'}


def _orthogonal_basis(matrix):
    q, r = np.linalg.qr(matrix, mode='reduced')
    if np.linalg.cond(r) > 1 / RTOL:
        raise ValueError('diagnostic tangent basis is rank deficient')
    return q


def _partition_record(active, *, detail):
    excluded = null_space(active.T)
    weights = np.sum(excluded * excluded, axis=1)
    record = dict(retained_dimension=active.shape[1], excluded_dimension=excluded.shape[1],
                  original_chart_excluded_weights=weights.tolist(),
                  projector_trace=float(np.sum(weights)),
                  orthogonality_residual=float(np.linalg.norm(active.T @ excluded)))
    if detail:
        record.update(retained_basis=active.tolist(), excluded_basis=excluded.tolist())
    return excluded, record


def sharp_rosenstock(wg, wa, J):
    """Native-frame C_a only; no stationary displacement or 2N generator."""
    wg, wa, J = map(np.asarray, (wg, wa, J))
    n = len(wg)
    if wa.shape != (n,) or J.shape != (n, n):
        return undefined('inconsistent native oscillator dimensions')
    if not all(np.isfinite(x).all() for x in (wg, wa, J)) or np.any(wg <= 0) or np.any(wa <= 0):
        return undefined('positive finite original harmonic frequencies required')
    if np.linalg.cond(J) > 1 / RTOL:
        return undefined('singular or ill-conditioned native coordinate map')
    G = np.diag(wg) + J.T @ (wa[:, None] * J)
    try:
        positive_eigenvalues(G, 'overlap precision')
        X = solve(G, J.T * np.sqrt(wa), assume_a='pos')
    except (ValueError, np.linalg.LinAlgError) as exc:
        return undefined(str(exc))
    C = 2 * np.sqrt(wa)[:, None] * (J @ X) - np.eye(n)
    return result(C)


def _native_modes(surface, supplied):
    """Use prepared native ordering when available; otherwise a declared eigenbasis.

    The fallback diagonalizes H,M but NEVER divides a gradient by full curvature.
    """
    if supplied is not None:
        w, J = map(np.asarray, supplied)
        if (J.shape != surface.hessian.shape or w.shape != surface.gradient.shape
                or not np.isfinite(w).all() or np.any(w <= 0) or min(w*w) <= RTOL*max(w*w)
                or not np.isfinite(J).all() or np.linalg.cond(J) > 1 / RTOL):
            raise ValueError('original native modes are unstable, singular, or unavailable')
        return w, J, 'original prepared native modes'
    positive_eigenvalues(surface.kinetic_metric, 'original kinetic metric')
    w2, V = eigh(surface.hessian, surface.kinetic_metric)
    if w2[0] <= RTOL * max(abs(w2)):
        raise ValueError('original full harmonic surface is unstable or unresolved')
    for col in V.T:
        if col[np.argmax(abs(col))] < 0:
            col *= -1
    return np.sqrt(w2), solve(V, np.eye(len(V))), 'derived common-chart generalized eigenbasis'


def build_diagnostics(model, tangent, *, explicit_indices=(), cutoff_indices=(), coordinate_map=None,
                      native_modes=None, detail=False, explicit_basis=None):
    """Build once, before projection. Return summaries or detailed inspection data.

    General charts are whitened with the reference covariant kinetic metric.
    Basis-dependent force components are detailed-only; norms are invariant.
    """
    n = len(model.reference_frequencies)
    ref = model.surfaces[model.reference]
    try:
        wmetric, vmetric = positive_eigenvalues(ref.kinetic_metric, 'reference kinetic metric')
    except ValueError as exc:
        return dict(schema_version='aries-reduction-diagnostics/1', status='undefined',
                    reason=str(exc), surfaces={}, properties={})
    if np.allclose(ref.kinetic_metric, np.eye(n), rtol=0, atol=1e-12):
        T = W = np.eye(n)
    else:
        T = (vmetric / np.sqrt(wmetric)) @ vmetric.T  # Q = T x
        W = (vmetric * np.sqrt(wmetric)) @ vmetric.T
    A = _orthogonal_basis(W @ tangent)
    B, final = _partition_record(A, detail=detail)
    if not B.shape[1]:
        return dict(schema_version='aries-reduction-diagnostics/1',
                    status='not_applicable', reason='no excluded vibrational space',
                    partition=dict(final=final), surfaces={}, properties={})
    explicit_indices = tuple(sorted(set(explicit_indices)))
    cutoff_indices = tuple(sorted(set(cutoff_indices)))
    indices = sorted(set(explicit_indices) | set(cutoff_indices))
    geometric = coordinate_map is not None
    if geometric and coordinate_map.explicit_tangent_basis is not None:
        explicit_A = _orthogonal_basis(W @ coordinate_map.explicit_tangent_basis)
    elif geometric and 'original_constraint_derivatives' in coordinate_map.metadata:
        rows = np.asarray(coordinate_map.metadata['original_constraint_derivatives']) @ T
        explicit_A = null_space(rows / np.linalg.norm(rows, axis=1)[:, None])
    elif geometric:
        # Expert curved maps need not carry physical primitive definitions.
        # Without a cutoff the supplied tangent is exactly the explicit space.
        explicit_A = A
    else:
        explicit_A = (_orthogonal_basis(W @ explicit_basis) if explicit_basis is not None else
            null_space(np.eye(n)[list(explicit_indices)] @ T) if explicit_indices else np.eye(n))
    _, explicit = _partition_record(explicit_A, detail=detail)
    cutoff_weights = np.asarray(final['original_chart_excluded_weights']) - np.asarray(explicit['original_chart_excluded_weights'])
    record = dict(schema_version='aries-reduction-diagnostics/1', status='ok', reason=None,
                  detail=bool(detail), reference_surface=model.reference,
                  coordinate_convention='x = M_reference^(1/2) Q; norms in canonical x; covariant kinetic metric',
                  relative_positive_definiteness_tolerance=RTOL,
                  partition=dict(final=final, explicit=explicit,
                      cutoff_additional_rank=final['excluded_dimension']-explicit['excluded_dimension'],
                      cutoff_additional_original_chart_weights=cutoff_weights.tolist()),
                  surfaces={}, properties={},
                  interpretation='Model diagnostics, not spectral error estimates; no automatic exclusions.',
                  detail_command='aries inspect calculation.ini --section molecular_reduction --detail')
    # Selection identity survives even when optional correspondence is undefined.
    record['selection'] = dict(
        explicit_original_indices_1based=[i+1 for i in explicit_indices],
        cutoff_original_indices_1based=[i+1 for i in cutoff_indices],
        correspondence_original_indices_1based=[i+1 for i in indices],
        constrained_reference_cutoff_modes=[])
    if geometric and 'constrained_reference_frequencies_au' in coordinate_map.metadata:
        frequencies = coordinate_map.metadata['constrained_reference_frequencies_au']
        retained = set(coordinate_map.metadata['cutoff_retained_constrained_indices_1based'])
        record['selection']['constrained_reference_cutoff_modes'] = [
            dict(index_1based=i+1, frequency_au=float(w))
            for i, w in enumerate(frequencies) if i+1 not in retained]
    if geometric and coordinate_map.metadata.get('geometric_coordinates'):
        rows = np.asarray(coordinate_map.metadata['original_constraint_derivatives']) @ T
        count = len(coordinate_map.metadata['geometric_coordinates'])
        G = rows[-count:]
        GA = null_space(G / np.linalg.norm(G, axis=1)[:, None])
        _, geometry_partition = _partition_record(GA, detail=detail)
        record['geometric'] = dict(partition=geometry_partition,
            constraint_residual=coordinate_map.metadata['constraint_residual'],
            second_order_constraint_residual=coordinate_map.metadata['second_order_constraint_residual'],
            constraint_singular_values=coordinate_map.metadata['constraint_singular_values'],
            curvature_convention='final coordinate curvature with the original common-chart gradient')
    canonical_modes = (np.allclose(ref.kinetic_metric, np.eye(n), rtol=1e-9, atol=1e-12)
        and np.allclose(ref.hessian, np.diag(model.reference_frequencies * abs(model.reference_frequencies)), rtol=1e-9, atol=1e-12))
    for name, surface in model.surfaces.items():
        H = T.T @ surface.hessian @ T
        M = T.T @ surface.kinetic_metric @ T
        g = T.T @ surface.gradient
        info = dict(eta_H=normalized_coupling(H, A, B),
                    eta_M=normalized_coupling(M, A, B, kinetic=True),
                    excluded_gradient_norm=result(float(np.linalg.norm(B.T @ g)), 'hartree/Q'),
                    excluded_force_norm=result(float(np.linalg.norm(B.T @ g)), 'hartree/Q'),
                    excluded_relaxation_energy=excluded_relaxation(H, g, B),
                    force_convention='force = -gradient; active coordinates held at frozen origin for relaxation',
                    curvature_relative_norm=_not_applicable('no geometric constraint-curvature map'))
        if detail:
            info.update(excluded_gradient=result(B.T @ g, 'hartree/Q'),
                        excluded_force=result(-B.T @ g, 'hartree/Q'))
        if geometric:
            # Curvature is expressed in the existing final tangent parameter q;
            # canonicalize those parameters before taking Frobenius norms.
            R = A.T @ W @ tangent
            Rinv = solve(R, np.eye(len(R)))
            K = np.einsum('aij,ik,jl->akl', coordinate_map.coordinate_curvature, Rinv, Rinv)
            info['curvature_relative_norm'] = curvature_ratio(H, g, A, np.einsum('ab,bij->aij', W, K))
        try:
            if not canonical_modes:
                raise ValueError('original chart is not the declared canonical reference normal-mode basis')
            w, J, convention = _native_modes(surface, (native_modes or {}).get(name))
            info['native_basis_convention'] = convention
            # Individual modes in an unresolved native degeneracy have no unique
            # correspondence. C still describes the explicitly reported basis.
            ordered = np.sort(w)
            degenerate = bool(np.any(np.diff(ordered) <= 1e-8 * np.maximum(abs(ordered[:-1]), abs(ordered[1:]))))
            if degenerate:
                info['correspondence'] = undefined('unresolved native frequency degeneracy; individual-mode assignments are basis dependent')
            else:
                if detail:
                    forward = {str(i+1): dict(frequency_au=float(model.reference_frequencies[i]),
                        coverage_0_7=correspondence(J, i, coverage=.7),
                        coverage_0_9=correspondence(J, i, coverage=.9)) for i in indices}
                    inverse = solve(J, np.eye(n))
                    reverse = {str(i+1): dict(frequency_au=float(w[i]),
                        coverage_0_7=correspondence(inverse, i, coverage=.7),
                        coverage_0_9=correspondence(inverse, i, coverage=.9)) for i in range(n)}
                else:
                    forward = {}
                    for i in indices[:6]:
                        c = correspondence(J, i)['value']
                        order = c['descending_indices_1based'][:5]
                        forward[str(i+1)] = dict(frequency_au=float(model.reference_frequencies[i]),
                            largest_contributions=[dict(native_mode=k, weight=c['weights'][k-1]) for k in order],
                            coverage_0_7_indices=c['selected_indices_1based'],
                            coverage_0_9_indices=correspondence(J, i, coverage=.9)['value']['selected_indices_1based'])
                    reverse = None
                for key, entry in forward.items():
                    i = int(key)-1
                    entry['selection_sources'] = (["explicit"] if i in explicit_indices else []) + (["cutoff"] if i in cutoff_indices else [])
                # Report overlapping selections once under explicit modes, with both sources.
                explicit_forward = {k: v for k, v in forward.items() if int(k)-1 in explicit_indices}
                cutoff_forward = {k: v for k, v in forward.items() if int(k)-1 not in explicit_indices}
                info['correspondence'] = result(dict(variant='ARIES normalized squared coordinate coefficients; not iterative mode deletion',
                    explicit_original_modes=explicit_forward, cutoff_original_modes=cutoff_forward, reverse_native_modes=reverse,
                    reported_original_modes=len(forward), total_explicit_original_modes=len(explicit_indices),
                    total_cutoff_original_modes=len(cutoff_indices), total_correspondence_original_modes=len(indices)))
            if detail:
                info['native_frequencies_au'] = w.tolist()
                info['native_coordinate_map'] = J.tolist()
                C = sharp_rosenstock(model.reference_frequencies, w, J)
                info['sharp_rosenstock_C_a'] = C
                if C['status'] == 'ok':
                    c = np.asarray(C['value']);pairs = [(i,j) for i in range(n) for j in range(i+1,n)]
                    pairs.sort(key=lambda ij: -abs(c[ij]))
                    info['largest_C_offdiagonal'] = [dict(i_1based=i+1,j_1based=j+1,value=float(c[i,j])) for i,j in pairs[:12]]
        except (ValueError, np.linalg.LinAlgError) as exc:
            info['correspondence'] = undefined(str(exc))
            if detail:
                info['sharp_rosenstock_C_a'] = undefined(str(exc))
        record['surfaces'][name] = info
    return record


def property_diagnostics(coefficients, optical_rank, tangent, *, reference_metric=None,
                         detail=False, sector_limit=64, work_limit=2_000_000):
    """Ordered tensor norms, with bounded detailed sector enumeration.

    The total omitted norm uses a disjoint first-excluded-slot decomposition,
    never enumerates 2**degree sectors or subtracts nearly equal norms. Detailed sectors are bounded by both
    count and a conservative scalar multiply-work estimate. No tensor entries
    are dropped or thresholded.
    """
    n = tangent.shape[0]
    if tangent.shape[1] == n:
        return dict(status='not_applicable', reason='no excluded vibrational space', degrees={})
    T = W = np.eye(n)
    if reference_metric is not None and not np.allclose(reference_metric, np.eye(n), atol=1e-12, rtol=0):
        try:
            w, v = positive_eigenvalues(reference_metric, 'reference kinetic metric')
        except ValueError as exc:
            return dict(status='undefined', reason=str(exc), degrees={})
        T = (v / np.sqrt(w)) @ v.T; W = (v * np.sqrt(w)) @ v.T
    A = _orthogonal_basis(W @ tangent);B = null_space(A.T)
    if coefficients is None or not any(d > 0 for d in coefficients):
        return dict(status='undefined', reason='no nuclear property derivatives supplied', degrees={})
    def contract(tensor, maps):
        out = np.asarray(tensor)
        for slot, matrix in reversed(list(enumerate(maps))):
            axis = optical_rank + slot
            out = np.moveaxis(np.tensordot(out, matrix, axes=(axis, 0)), -1, axis)
        return out
    degrees = {}
    for degree, value in sorted(coefficients.items()):
        if not degree:continue
        tensor = np.asarray(value)
        units = f'property/Q^{degree}'
        if tensor.ndim != optical_rank+degree or tensor.shape[optical_rank:] != (n,)*degree or not np.isfinite(tensor).all():
            degrees[str(degree)] = dict(norm=undefined('inconsistent or nonfinite original property tensor', units));continue
        canonical = tensor if np.array_equal(T, np.eye(n)) else contract(tensor, [T]*degree)
        full_norm = float(np.linalg.norm(canonical))
        active = canonical
        excluded_norm = 0.
        for slot in range(degree):
            axis = optical_rank + slot
            omitted = np.tensordot(active, B, axes=(axis, 0))
            excluded_norm = float(np.hypot(excluded_norm, np.linalg.norm(omitted)))
            active = np.moveaxis(np.tensordot(active, A, axes=(axis, 0)), -1, axis)
        active_norm = float(np.linalg.norm(active))
        info = dict(total_norm=result(full_norm, units), all_active_norm=result(active_norm, units),
                    any_excluded_norm=result(excluded_norm, units),
                    excluded_fraction=result(excluded_norm/full_norm) if full_norm else undefined('zero total tensor norm'),
                    ordered_nuclear_slots=True)
        if degree == 1:
            info['linear_ht_excluded_norm'] = linear_ht(canonical, B)
        if detail:
            count = 2**degree
            estimate = count * max(1, canonical.size) * n * degree
            if count <= sector_limit and estimate <= work_limit:
                info['sectors'] = {''.join(pattern): result(float(np.linalg.norm(contract(canonical,
                    [A if char == 'A' else B for char in pattern]))), units)
                    for pattern in product('AB', repeat=degree)}
                info['sector_analysis'] = result('complete ordered sectors')
            else:
                info['sector_analysis'] = _not_applicable(
                    f'detailed sector budget exceeded ({count} sectors; {estimate} estimated multiply work); aggregate norm remains exact')
        degrees[str(degree)] = info
    return dict(status='ok', reason=None, degrees=degrees,
                convention='complete polynomial coefficients, not raw derivatives; optical axes retained; omitted norm is not an intensity')
