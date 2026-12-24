"""Deterministic selection in the original reference normal-mode basis."""
import numpy as np

# Relative frequency tolerance for an unresolved numerical degeneracy. An
# absolute tolerance of 64 ulps at the model frequency scale also covers zero.
def select_subspace(frequencies, spec):
    w = np.asarray(frequencies, float)
    n = len(w)
    if spec.active_basis is not None:
        S = np.asarray(spec.active_basis)
        if S.ndim != 2 or S.shape[0] != n or not 0 < S.shape[1] <= n:
            raise ValueError('active_basis must have shape (original modes, retained modes)')
        if not np.isfinite(np.linalg.cond(S)) or np.linalg.cond(S) > 1e12:
            raise ValueError('active_basis is rank deficient or ill-conditioned')
        return S, None
    if any(i >= n for i in spec.exclude):
        raise ValueError(f'excluded mode index exceeds the {n} original reference modes')
    excluded = set(spec.exclude)
    if spec.exclude_below is not None:
        excluded.update(np.flatnonzero(w < spec.exclude_below).tolist())
    order = np.argsort(w, kind='stable')
    groups = []
    for i in order:
        tol = max(64*np.finfo(float).eps*max(abs(w)), 1e-8*abs(w[i]))
        if not groups or abs(w[i]-w[groups[-1][-1]]) > tol:
            groups.append([int(i)])
        else:
            groups[-1].append(int(i))
    for group in groups:
        chosen = excluded.intersection(group)
        if chosen and len(chosen) != len(group):
            # A frequency cutoff takes an entire unresolved manifold out.
            threshold_selected = spec.exclude_below is not None and any(w[i] < spec.exclude_below for i in group)
            if threshold_selected and not set(spec.exclude).intersection(group):
                excluded.update(group)
            else:
                raise ValueError(f'ambiguous partial selection of degenerate original modes {[i+1 for i in group]}; exclude the entire manifold or supply a fixed active_basis')
    retained = tuple(i for i in range(n) if i not in excluded)
    if not retained:
        raise ValueError('mode reduction cannot exclude every vibrational degree of freedom')
    return np.eye(n)[:, retained], retained
