"""Exact constrained quadratic projection; no spectroscopy or propagator imports."""
import numpy as np
from scipy.linalg import eigh, solve
from .contracts import ReducedModel, ReducedSurface, ReductionSpec
from ..quadratic import QuadraticModel
from .selection import select_subspace


def _normal_modes(H, M, name, *, allow_unstable=False):
    # Relative threshold matches existing harmonic preparation. The absolute
    # curvature tolerance rejects singular physical models, never regularizes.
    metric = np.linalg.eigvalsh(M)
    if metric[0] <= 0 or metric[-1]/metric[0] > 1e12:
        raise ValueError(f'surface {name}: retained kinetic metric is singular or ill-conditioned')
    values, V = eigh(H, M)
    if not allow_unstable and values[0] <= max(1e-18, max(abs(values))*1e-12):
        raise ValueError(f'surface {name}: unstable or nearly singular retained harmonic subspace')
    for col in V.T:
        if col[np.argmax(abs(col))] < 0:
            col *= -1
    return np.sign(values)*np.sqrt(abs(values)), V, float(metric[-1]/metric[0])


def reduce_harmonic_model(model, spec, *, coordinate_map=None, diagnostic_detail=False, native_modes=None):
    """Restrict V and the kinetic metric, then lower to ordinary oscillators.

    Returned basis and offset mean Q_original = offset + basis Q_reduced.
    Excluded coordinates have no fluctuations, thermal factors, or ZPE.
    """
    if isinstance(model, ReducedModel):
        raise ValueError('model is already reduced; compose active bases explicitly before projection')
    if not isinstance(model, QuadraticModel):
        raise TypeError('harmonic projection requires a QuadraticModel')
    if 'reduction' in model.provenance or model.provenance.get('method') in ('constrained_subspace','local_second_order_constraint'):
        raise ValueError('model is already reduced; incompatible sequential reductions are not implicit')
    if spec.geometric and coordinate_map is None:
        raise ValueError('geometric selectors require internal-coordinate preparation')
    if coordinate_map is not None:
        if spec.active_basis is None or not np.array_equal(spec.active_basis,coordinate_map.tangent_basis):
            raise ValueError('coordinate map and active basis must agree')
    if spec.active_basis is None:
        reference = model.surfaces[model.reference]
        w = model.reference_frequencies
        if not (np.allclose(reference.kinetic_metric, np.eye(len(w)), rtol=1e-9, atol=1e-12)
                and np.allclose(reference.hessian, np.diag(w*abs(w)), rtol=1e-9, atol=1e-12)):
            raise ValueError('normal-mode selectors require a canonical reference normal chart; provide active_basis for a general quadratic chart')
    S, retained = select_subspace(model.reference_frequencies, spec)
    projected = {}
    for name, a in model.surfaces.items():
        H = S.T @ a.hessian @ S
        if coordinate_map is not None:
            H = H + np.einsum('a,aij->ij',a.gradient,coordinate_map.coordinate_curvature)
        M = S.T @ a.kinetic_metric @ S
        f = S.T @ a.gradient
        w, V, condition = _normal_modes((H+H.T)/2, (M+M.T)/2, name)
        qstar = -solve(H, f, assume_a='pos')
        energy = float(a.energy_at_origin + .5*f @ qstar)
        projected[name] = H, M, f, w, V, condition, qstar, energy
    ref = projected[model.reference]
    Vref, origin = ref[4], ref[6]
    # Preserve the user-visible original mode order and signs for ordinary
    # selections from an already canonical reference normal-mode chart.
    Hg, Mg = ref[:2]
    if retained is not None and np.array_equal(Mg, np.eye(len(Mg))) and np.array_equal(Hg, np.diag(np.diag(Hg))):
        Vref = np.eye(len(Mg))
    basis, offset = S @ Vref, S @ origin
    surfaces, diagnostics = {}, {}
    for name, (H, M, f, w, V, condition, qstar, energy) in projected.items():
        if name == model.reference:
            J, d = np.eye(len(H)), np.zeros(len(H))
            w = np.sqrt(np.diag(H)) if np.array_equal(Vref, np.eye(len(H))) else w
        else:
            J = solve(V, Vref)
            d = solve(V, qstar-origin)
        if not np.isfinite(np.linalg.cond(J)) or np.linalg.cond(J) > 1e12:
            raise ValueError(f'surface {name}: effective coordinate transformation is ill-conditioned')
        surfaces[name] = ReducedSurface(w, J, d, energy)
        a = model.surfaces[name]
        # Independently reconstruct the common-origin potential and metric.
        h0 = J.T @ np.diag(w*w) @ J
        f0 = -J.T @ (w*w*d)
        e0 = float(energy + .5*np.dot(w*d, w*d))
        expected_e0 = float(a.energy_at_origin + f @ origin + .5*origin @ H @ origin)
        frozen_native = J @ solve(Vref, -origin) - d
        frozen_e0 = float(energy + .5*np.dot(w*frozen_native, w*frozen_native))
        diagnostics[name] = dict(frequencies_au=w.tolist(), minimum_energy_au=energy,
            energy_at_frozen_origin_au=float(a.energy_at_origin),
            constrained_relaxation_au=energy-float(a.energy_at_origin),
            energy_at_recentered_origin_au=e0,
            reference_energy_residual_au=frozen_e0-float(a.energy_at_origin),
            recentered_energy_residual_au=e0-expected_e0,
            hessian_residual=float(np.linalg.norm(h0-Vref.T@H@Vref)),
            gradient_residual=float(np.linalg.norm(f0-Vref.T@(f+H@origin))),
            metric_residual=float(np.linalg.norm(J.T@J-Vref.T@M@Vref)),
            metric_condition=condition, condition_J=float(np.linalg.cond(J)),
            abs_det_J=float(abs(np.linalg.det(J))),
            orthogonality_residual=float(np.linalg.norm(J.T@J-np.eye(len(J)))),
            original_minimum_energy_au=model.provenance.get('original_minimum_energies_au', {}).get(name),
            minimum_energy_change_au=None if name not in model.provenance.get('original_minimum_energies_au', {}) else energy-model.provenance['original_minimum_energies_au'][name])
    n = len(model.reference_frequencies)
    metadata = dict(method='constrained_subspace', reference_surface=model.reference,
        original_modes=n, retained_modes=S.shape[1],
        retained_original_indices_1based=None if retained is None else [i+1 for i in retained],
        excluded_original_indices_1based=None if retained is None else [i+1 for i in range(n) if i not in retained],
        original_frequencies_au=model.reference_frequencies.tolist(),
        exclude_below_au=spec.exclude_below, explicit_excluded_indices_1based=[i+1 for i in spec.exclude],
        active_basis=S.tolist(), reference_offset=offset.tolist(), reference_basis=basis.tolist(),
        surfaces=diagnostics, convention='Q_original = offset + basis Q_reduced; potential energies exclude ZPE; excluded coordinates are frozen, not integrated out',
        warnings=['constrained harmonic extrapolation; excluded fluctuations and dynamical couplings are absent'],
        input_provenance=dict(model.provenance))
    if coordinate_map is not None:
        metadata.update(dict(coordinate_map.metadata))
        metadata['method']='local_second_order_constraint'
        metadata['coordinate_curvature']=coordinate_map.coordinate_curvature.tolist()
        metadata['convention']='Q = S q + K[q,q]/2 through second order at frozen reference; constant tangent kinetic metric; quadratic potential Taylor truncation; no excluded fluctuations or manual ZPE'
    from .diagnostics import build_diagnostics
    # The selector remains authoritative, including its degenerate-manifold
    # boundary handling. Arbitrary/curved bases have no original-mode cutoff IDs.
    cutoff_indices = ()
    if retained is not None and spec.exclude_below is not None:
        _, cutoff_retained = select_subspace(model.reference_frequencies,
            ReductionSpec(exclude_below=spec.exclude_below))
        cutoff_indices = tuple(i for i in range(n) if i not in cutoff_retained)
    metadata['diagnostics'] = build_diagnostics(model, S,
        explicit_indices=tuple(i-1 for i in metadata['explicit_excluded_indices_1based']),
        cutoff_indices=cutoff_indices,
        coordinate_map=coordinate_map, native_modes=native_modes, detail=diagnostic_detail,
        explicit_basis=S if spec.active_basis is not None and coordinate_map is None else None)
    return ReducedModel(surfaces, model.reference, basis, offset, metadata)
