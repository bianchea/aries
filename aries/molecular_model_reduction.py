"""Typed molecular-model adapter; all projection mathematics lives in molecular.

No Gaussian classes or dynamics are needed to reduce expert harmonic arrays.
"""
from dataclasses import replace
import hashlib
import json
import numpy as np
from scipy.linalg import eigh
from ._semantic_identity import semantic_digest
from .molecular import QuadraticSurface, QuadraticModel, reduce_harmonic_model
from .molecular.reduction import transform_polynomial


def _real(value, name):
    a = np.asarray(value)
    if np.iscomplexobj(a) and np.any(a.imag != 0):
        raise ValueError(f'{name}: harmonic reduction requires real physical potential data')
    a = np.asarray(a.real, float)
    if not np.isfinite(a).all():
        raise ValueError(f'{name}: harmonic data must be finite')
    return a


def reduce_model(model, spec, *, reference, diagnostic_detail=False):
    from .spectroscopy.molecular_model import SurfaceData
    if model.reduction_metadata:
        raise ValueError('model is already reduced; sequential reduction requires explicit subspace composition')
    if reference not in model.surfaces:
        raise ValueError('reduction requires an existing reference surface')
    if model._electronic_route() is not None:
        raise ValueError('reduce raw electronic adapters through Cartesian/internal strict INI preparation, or supply explicit harmonic surfaces; full electronic lowering may recenter excluded singular modes')
    ref = model.surfaces[reference]
    if 'duschinsky' in ref.arrays:
        raise ValueError('reduction reference must be a root harmonic chart, not a referenced Duschinsky surface')
    if 'frequencies' in ref.arrays:
        wref = _real(ref.arrays['frequencies'], reference)
        if wref.ndim != 1 or not len(wref):
            raise ValueError('reference frequencies must be a nonempty vector')
        U = np.eye(len(wref))
    elif 'omega_matrix' in ref.arrays:
        W = _real(ref.arrays['omega_matrix'], reference)
        if W.ndim != 2 or W.shape[0] != W.shape[1] or not np.allclose(W,W.T,rtol=1e-9,atol=1e-12):
            raise ValueError('reference omega_matrix must be real symmetric')
        wref, U = eigh(W)
        if np.any(wref <= 0):
            raise ValueError('dense frequency matrices must be positive definite; use raw quadratic API for unstable excluded directions')
        for col in U.T:
            if col[np.argmax(abs(col))]<0:col*=-1
    else:
        raise ValueError('reference surface requires frequencies or omega_matrix')
    n = len(wref);quadratic={};maps={};native_modes={}
    for name, surface in model.surfaces.items():
        a = surface.arrays
        d = np.broadcast_to(_real(a.get('displacement',0.),name),(n,))
        if 'omega_matrix' in a:
            W = _real(a['omega_matrix'],name)
            if W.shape != (n,n) or not np.allclose(W,W.T,rtol=1e-9,atol=1e-12):
                raise ValueError(f'surface {name}: omega_matrix must be symmetric and match reference dimension')
            if np.linalg.eigvalsh(W)[0] <= 0:
                raise ValueError(f'surface {name}: omega_matrix must be positive definite')
            Hnative = W@W
            J = np.eye(n)
        elif 'frequencies' in a:
            w = _real(a['frequencies'],name)
            if w.shape != (n,) or np.any(w <= 0):
                raise ValueError(f'surface {name}: harmonic frequencies must be positive and match reference dimension; use raw quadratic API for unstable excluded directions')
            Hnative = np.diag(w*w)
            J = _real(a.get('duschinsky',np.eye(n)),name)
            if 'duschinsky' in a and surface.metadata.get('reference') != reference:
                raise ValueError(f'surface {name}: reduction currently requires direct maps to reference {reference!r}')
        else:
            raise ValueError(f'surface {name}: normalize raw electronic data before harmonic reduction')
        if J.shape != (n,n) or np.linalg.slogdet(J)[0] == 0:
            raise ValueError(f'surface {name}: coordinate transformation must be square and nonsingular')
        energy=float(_real(a.get('energy',0.),name).reshape(-1)[0])
        A=J@U
        quadratic[name]=QuadraticSurface(energy+.5*d@Hnative@d,-A.T@Hnative@d,A.T@Hnative@A,A.T@A)
        maps[name]=(A,-d)
        if 'omega_matrix' in a:
            native_w, native_V = eigh(W)
            native_modes[name] = (native_w, native_V.T @ A)
        else:
            native_modes[name] = (w, A)
    result=reduce_harmonic_model(QuadraticModel(quadratic,reference,wref,
        dict(input_reference_normalization=U.tolist(), original_minimum_energies_au={name:float(np.asarray(a.arrays.get('energy',0.)).reshape(-1)[0]) for name,a in model.surfaces.items()})),spec, diagnostic_detail=diagnostic_detail, native_modes=native_modes)
    surfaces={}
    for name,a in result.surfaces.items():
        arrays=dict(frequencies=a.frequencies,displacement=a.displacement,energy=np.array(a.energy))
        meta=dict(model.surfaces[name].metadata)
        # Do not preserve stale native-coordinate labels on finalized surfaces.
        meta.pop('coordinate_basis',None)
        if name!=reference:
            arrays['duschinsky']=a.duschinsky
            meta.update(reference=reference,coordinate_structure='general_linear')
        else:meta.pop('reference',None)
        for arr in arrays.values():arr.setflags(write=False)
        surfaces[name]=SurfaceData(name,arrays,meta)
    from .molecular.reduction.diagnostics import property_diagnostics, physical_metadata
    properties={}
    for name,p in model.properties.items():
        if p.polynomial_coefficients is None:
            properties[name]=replace(p,coordinate_reference='reference')
            result.metadata['diagnostics']['properties'][name] = property_diagnostics(None,
                len(p.optical_tensor_slots), np.asarray(result.metadata['active_basis']), detail=diagnostic_detail)
            continue
        frame=p.coordinate_reference.removeprefix('normal:')
        for surface_name,a in model.surfaces.items():
            if a.metadata.get('coordinate_basis')==p.coordinate_reference:frame=surface_name;break
        if not frame or frame=='reference':A,z=U,np.zeros(n)
        elif frame == reference and 'omega_matrix' in ref.arrays:
            # Existing dense-root property data use the common coordinate
            # chart, not a displaced native eigenmode chart.
            A,z=U,np.zeros(n)
        elif frame in maps:
            if 'omega_matrix' in model.surfaces[frame].arrays and frame!=reference and p.maximum_polynomial_degree > 0:
                raise ValueError(f'property {name}: native dense-surface polynomial frame is ambiguous; express it in the common reference chart')
            A,z=maps[frame]
        else:raise ValueError(f'property {name}: unknown coordinate frame {p.coordinate_reference!r}')
        full_coefficients = transform_polynomial(p.polynomial_coefficients, A, z, len(p.optical_tensor_slots))
        diagnostic = property_diagnostics(full_coefficients, len(p.optical_tensor_slots),
            np.asarray(result.metadata['active_basis']), detail=diagnostic_detail)
        diagnostic.update(property_kind=p.property_kind, units=p.units,
            source_surface=p.source_surface, target_surface=p.target_surface,
            expansion_frame=p.coordinate_reference,
            coordinate_frame='original common reference chart, frozen origin before reduction/recentering')
        result.metadata['diagnostics']['properties'][name] = diagnostic
        coefficients=transform_polynomial(p.polynomial_coefficients,A@result.basis,z+A@result.offset,len(p.optical_tensor_slots))
        properties[name]=replace(p,polynomial_coefficients=coefficients,coordinate_reference='reference')
    # The input identity plus deterministic active-space data distinguish
    # physically identical arrays selected with different declared policies.
    digest=hashlib.sha256()
    digest.update(model.semantic_hash.encode())
    digest.update(json.dumps(physical_metadata(result.metadata),sort_keys=True,separators=(',',':')).encode())
    for name,a in sorted(surfaces.items()):
        digest.update(name.encode())
        for key,v in sorted(a.arrays.items()):digest.update(key.encode()+str(v.dtype).encode()+str(v.shape).encode()+v.tobytes())
    for name,p in sorted(properties.items()):
        digest.update(name.encode()+semantic_digest((p.property_kind,p.source_surface,p.target_surface,p.optical_tensor_slots,p.coordinate_reference,p.optical_frequency_arguments,p.units,p.polynomial_coefficients is None,dict(p.convention_metadata))).encode())
        for degree,a in sorted((p.polynomial_coefficients or {}).items()):digest.update(str(degree).encode()+str(np.asarray(a).dtype).encode()+str(np.shape(a)).encode()+np.asarray(a).tobytes())
    return replace(model,surfaces=surfaces,properties=properties,backend_arrays={},
                   reduction_metadata=dict(result.metadata),semantic_hash=digest.hexdigest())
