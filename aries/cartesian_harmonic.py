"""Cartesian local quadratic surfaces in one mass-weighted Eckart frame.

The input energies exclude ZPE. The Gaussian propagator supplies ZPE exactly
once. Each endpoint uses its own rigid-motion complement, as in temperature_fixes.
The overlap of endpoint mode spaces need not be orthogonal. The canonical
Gaussian coordinate map retains that overlap rather than orthogonalizing it.
"""
import numpy as np

AMU_TO_ELECTRON_MASS = 1822.888486444298


from .molecular.frames import HarmonicFrame


def align_cartesian_geometry(geometry, centered_reference, masses):
    """Mass-weighted proper rotation into the existing common Eckart frame."""
    geometry=np.asarray(geometry,float)
    geometry=geometry-np.average(geometry,axis=0,weights=masses)
    u,_,vt=np.linalg.svd(geometry.T @ (masses[:,None]*centered_reference))
    rotation=u @ np.diag([1.,1.,np.linalg.det(u @ vt)]) @ vt
    return geometry @ rotation,rotation



def normal_modes_from_cartesian_hessian(hessian, geometry, masses):
    """Temperature-branch endpoint projection; return signed frequencies in au.

    Coordinates are atom-major bohr, masses amu, and Hessians Eh/bohr².
    Rigid-motion rank is inferred (five for a linear molecule, six otherwise).
    No Gaussian Vib-Modes/Vib-E2 data or common-endpoint projection is used.
    """
    geometry = np.asarray(geometry, float)
    masses = np.asarray(masses, float)
    hessian = np.asarray(hessian, float)
    if masses.ndim != 1 or not len(masses) or np.any(masses <= 0):
        raise ValueError('atomic masses must be a positive one-dimensional array')
    ncart = 3 * len(masses)
    if geometry.shape != (len(masses), 3) or hessian.shape != (ncart, ncart):
        raise ValueError('Cartesian geometry/Hessian shape does not match masses')
    if not all(np.isfinite(a).all() for a in (geometry, masses, hessian)):
        raise ValueError('geometry, masses, and Cartesian Hessian must be finite')
    if not np.allclose(hessian, hessian.T, atol=1e-12, rtol=1e-9):
        raise ValueError('Hessian is not symmetric (rtol=1e-9, atol=1e-12)')
    root = np.sqrt(masses * AMU_TO_ELECTRON_MASS)
    weighted = (hessian + hessian.T) / 2 / np.repeat(root, 3)[:, None] / np.repeat(root, 3)[None, :]
    centered = geometry - np.average(geometry, axis=0, weights=masses)
    rigid = np.zeros((ncart, 6))
    for j, axis in enumerate(np.eye(3)):
        rigid[:, j] = (root[:, None] * axis).ravel()
        rigid[:, 3+j] = (root[:, None] * np.cross(axis, centered)).ravel()
    u, singular, _ = np.linalg.svd(rigid, full_matrices=True)
    threshold = np.finfo(float).eps * max(rigid.shape) * singular[0]
    basis = u[:, np.count_nonzero(singular > threshold):]
    reduced = basis.T @ weighted @ basis
    values, vectors = np.linalg.eigh((reduced + reduced.T) / 2)
    modes = basis @ vectors
    for column in modes.T:
        if column[np.argmax(abs(column))] < 0:
            column *= -1
    return np.sign(values) * np.sqrt(abs(values)), modes


def relative_harmonic_map(initial, target, root):
    """Convert temperature's Q_initial = J Q_target + K to backend convention.

    The inverse, not the transpose, is required for endpoint mode spaces.
    Minima already include the projected-gradient stationary shifts.
    """
    overlap = initial.modes.T @ target.modes
    if overlap.shape[0] != overlap.shape[1] or np.linalg.cond(overlap) > 1e12:
        raise ValueError('endpoint vibrational spaces need a nonsingular, well-conditioned square overlap')
    offset = initial.modes.T @ (root * (target.minimum-initial.minimum).ravel())
    inverse = np.linalg.solve(overlap, np.eye(len(overlap)))
    return inverse, inverse @ offset


def preprocess_surfaces(surfaces, masses, reference):
    """Project stable Hessians, shift local minima, and align atomic frames.

    ``surfaces`` maps names to canonical energy/geometry/gradient/Hessian data.
    Atom ordering is preserved. Unstable/singular physical vibrational Hessians
    fail explicitly. No raw Cartesian inverse is taken.
    """
    masses = np.asarray(masses, float) * AMU_TO_ELECTRON_MASS
    root = np.repeat(np.sqrt(masses), 3)
    target = np.asarray(surfaces[reference]['geometry'], float)
    target = target - np.average(target, axis=0, weights=masses)
    frames = {}
    for name, data in surfaces.items():
        geometry,rotation=align_cartesian_geometry(data['geometry'],target,masses)
        transform = np.kron(np.eye(len(masses)), rotation.T)
        gradient = transform @ np.asarray(data['gradient']).ravel()
        if data['hessian'] is None:
            frequencies, modes = frames[reference].frequencies, frames[reference].modes
        else:
            hessian = transform @ data['hessian'] @ transform.T
            if not np.allclose(hessian, hessian.T, atol=1e-12, rtol=1e-9):
                raise ValueError(f'surface {name}: Hessian is not symmetric (rtol=1e-9, atol=1e-12)')
            hessian = (hessian + hessian.T) / 2
            frequencies, modes = normal_modes_from_cartesian_hessian(
                hessian, geometry, masses / AMU_TO_ELECTRON_MASS)
        if not len(frequencies) or np.any(frequencies <= 0):
            raise ValueError(f'surface {name}: unstable or singular projected vibrational Hessian')
        values = frequencies**2
        if np.any(values <= max(1e-18, np.max(values) * 1e-12)):
            raise ValueError(f'surface {name}: unstable or singular projected vibrational Hessian')
        projected = modes.T @ (gradient / root)
        shift = -projected / values
        minimum = geometry + (modes @ shift / root).reshape(-1, 3)
        energy_shift = -.5 * np.dot(projected, projected / values)
        rigid_gradient = gradient / root - modes @ projected
        diagnostics = {
            'reference_status': 'stationary_local_minimum' if np.max(abs(projected)) < 1e-10 else 'local_quadratic_minimum',
            'energy_at_reference_au': float(data['energy']),
            'local_energy_shift_au': float(energy_shift),
            'max_projected_gradient_au': float(np.max(abs(projected))),
            'discarded_rigid_gradient_norm': float(np.linalg.norm(rigid_gradient)),
            'max_local_displacement_bohr': float(np.max(abs(minimum - geometry))),
            'aligned_reference_rmsd_bohr': float(np.sqrt(np.mean((geometry-target)**2))),
            'hessian_symmetry_tolerances': {'rtol': 1e-9, 'atol': 1e-12},
            'frame': 'endpoint-local rigid-motion projection; aligned Cartesian frames',
            'warnings': (['large local quadratic displacement; global PES validity is not established']
                         if np.max(abs(minimum - geometry)) > .5 else []),
        }
        frames[name] = HarmonicFrame(np.sqrt(values), modes, minimum,
            float(data['energy'] + energy_shift), rotation, geometry, diagnostics)
    return frames, root


def prepare_projected_surfaces(surfaces, masses, reference, reduction_spec, *, diagnostic_detail=False):
    """Prepare raw endpoint quadratics without full stationary-point shifts."""
    from .molecular.quadratic import QuadraticSurface, QuadraticModel
    from .molecular.preparation import finalize_projected_frames
    masses = np.asarray(masses, float)
    root = np.repeat(np.sqrt(masses*AMU_TO_ELECTRON_MASS), 3)
    center = np.asarray(surfaces[reference]['geometry'], float)
    center = center-np.average(center,axis=0,weights=masses)
    aligned = {}
    for name, data in surfaces.items():
        x, R = align_cartesian_geometry(data['geometry'], center, masses)
        T = np.kron(np.eye(len(masses)), R.T)
        if data['hessian'] is None:
            w, L = aligned[reference]['frequencies'], aligned[reference]['modes']
        else:
            H = T @ data['hessian'] @ T.T
            w, L = normal_modes_from_cartesian_hessian(H, x, masses)
        aligned[name] = dict(geometry=x, rotation=R, frequencies=w, modes=L,
                            gradient=L.T @ (T @ np.asarray(data['gradient']).ravel()/root))
    ref = aligned[reference]
    quadratics, local = {}, {}
    for name, a in aligned.items():
        L = a['modes'];n=len(L.T)
        overlap = ref['modes'].T @ L
        if overlap.shape != (n,n) or np.linalg.cond(overlap)>1e12:
            raise ValueError(f'surface {name}: endpoint vibrational overlap is singular or ill-conditioned')
        J = np.eye(n) if name==reference or surfaces[name]['hessian'] is None else np.linalg.solve(overlap,np.eye(n))
        delta = ref['modes'].T @ (root*(a['geometry']-ref['geometry']).ravel())
        z = -J @ delta
        curvature = a['frequencies']*abs(a['frequencies'])
        g = a['gradient']
        quadratics[name] = QuadraticSurface(
            float(surfaces[name]['energy'] + g@z + .5*np.dot(z*curvature,z)),
            J.T@(g+curvature*z), J.T@(curvature[:,None]*J), J.T@J)
        local[name] = dict(geometry=a['geometry'], rotation=a['rotation'],
            native_frequencies=a['frequencies'], native_map=J,
            offset=(ref['geometry']-a['geometry']).ravel(), map=ref['modes']/root[:,None],
            diagnostics=dict(frame='endpoint-local Cartesian quadratic in common reference chart',
                             coordinates='cartesian'))
    model = QuadraticModel(quadratics, reference, ref['frequencies'],
                           dict(coordinates='cartesian', origin='unshifted reference expansion geometry'))
    return finalize_projected_frames(model, reduction_spec, local, root, diagnostic_detail=diagnostic_detail)
