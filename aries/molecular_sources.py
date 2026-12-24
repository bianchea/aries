"""Strict INI physical source ingestion; no molecular dynamics or mode solver.

Explicit quantities override imported numbers. Nuclear identity/mass and root
conflicts are structural and never overridden. All arrays are pickle-free.
"""
from pathlib import Path
from io import BytesIO
import hashlib
import numpy as np
from .gaussian_fchk_parser import _read_fchk, _unpack_lower_triangle, _extract_electrans

SURFACE = {'energy':'hartree', 'geometry':'bohr', 'gradient':'hartree/bohr', 'hessian':'hartree/bohr^2'}


def _path(source, section, key, text, suffixes):
    if not isinstance(text,str) or not text.startswith('@'):
        source.error(section,key,'expected @relative physical source path')
    rel=Path(text[1:])
    if rel.is_absolute() or '..' in rel.parts or rel.suffix.lower() not in suffixes:
        source.error(section,key,'source must be a relative supported file without ..')
    path=(source.path.parent/rel).resolve()
    if not path.is_relative_to(source.path.parent):source.error(section,key,'source symlink escapes the INI directory')
    try:data=path.read_bytes()
    except OSError as exc:source.error(section,key,str(exc))
    source.references[str(rel)]=hashlib.sha256(data).hexdigest()
    return path,data


def _xyz(source,section,text):
    _,data=_path(source,section,'geometry',text,{'.xyz'})
    # No ambiguous periodic-table average masses: XYZ always requires explicit
    # isotope masses (or identity-matched masses from another molecular source).
    symbols=('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split()
    try:
        lines=data.decode().splitlines();n=int(lines[0]);rows=[x.split() for x in lines[2:] if x.strip()]
        if n<1 or len(rows)!=n or any(len(x)!=4 for x in rows):raise ValueError('XYZ atom count/rows are inconsistent')
        z=np.array([symbols.index(x[0])+1 for x in rows],int)
        geometry=np.array([[float(v) for v in x[1:]] for x in rows])
        if not np.isfinite(geometry).all():raise ValueError('nonfinite XYZ geometry')
    except (ValueError,IndexError,UnicodeError) as exc:source.error(section,'geometry',str(exc))
    return geometry,z


def _fchk(source,section,path,options):
    try:
        required = {'Number of atoms', 'Atomic numbers', 'Real atomic weights'}
        if section != 'molecule':
            required.update({'Current cartesian coordinates', 'SCF Energy', 'Total Energy',
                             'CIS Energy', 'Cartesian Gradient', 'Cartesian Force Constants',
                             'ETran scalars', 'ETran state values'})
        b = _read_fchk(str(path), required=required)
        n = int(b['Number of atoms'][0])
        z = np.asarray(b['Atomic numbers'], int)
        mass = np.asarray(b['Real atomic weights'], float)
        if z.shape != (n,) or mass.shape != (n,):
            raise ValueError('inconsistent FCHK nuclear arrays')
        if section == 'molecule':
            return {}, {}, z, mass, {'format': 'Gaussian FCHK'}
        xyz = np.asarray(b['Current cartesian coordinates'], float).reshape(n, 3)
        header = b.get('ETran scalars')
        if header is None:
            if 'CIS Energy' in b or 'ETran state values' in b:
                raise ValueError('missing ETran scalars for excited-state data')
            root = 0
        else:
            if len(header) < 6 or not 1 <= int(header[4]) <= int(header[0]):
                raise ValueError('invalid ETran selected root')
            root = int(header[4])
        quantities={};units={}
        if section.startswith('surface.'):
            if root:
                if 'CIS Energy' not in b:raise ValueError('excited surface requires matching ETran selected root and CIS Energy')
                energy=b['CIS Energy'][0]
            else:
                energy=b.get('SCF Energy',b.get('Total Energy',[None]))[0]
                if energy is None:raise ValueError('FCHK contains no surface energy')
            quantities={'energy':np.asarray(energy),'geometry':xyz}
            if 'Cartesian Gradient' in b:quantities['gradient']=np.asarray(b['Cartesian Gradient']).reshape(n,3)
            if 'Cartesian Force Constants' in b:quantities['hessian']=_unpack_lower_triangle(np.asarray(b['Cartesian Force Constants']),3*n)
            units={k:SURFACE[k] for k in quantities}
        else:
            if not root:
                raise ValueError('transition requires a selected excited state')
            if 'at' in options:
                raise ValueError('remove at for FCHK transitions, which include the property geometry')
            if options.get('source.gauge','length')!='length':raise ValueError('Strict INI v2 E1 uses length-gauge transition moments')
            moments=_extract_electrans(b,n,use_velocity_dipole=False)
            if moments is None:raise ValueError('missing selected-root electric dipole')
            quantities['electric_dipole']=moments['transition_dipole_length'];units['electric_dipole']='au'
            quantities['geometry']=xyz;units['geometry']='bohr'
            derivative=moments['transition_dipole_length_cart_derivative']
            if derivative is not None:
                quantities['electric_dipole.derivative.1']=derivative
                units['electric_dipole.derivative.1']='au/bohr'
        return quantities,units,z,mass,{'format':'Gaussian FCHK','root':root,'selected_root':root,'gauge':'length'}
    except (ValueError,KeyError,IndexError,TypeError) as exc:source.error(section,'source',str(exc))


def _npz(source,section,data):
    try:
        with np.load(BytesIO(data),allow_pickle=False) as a:
            if str(a['schema'].item())!='aries.molecular.v2':raise ValueError('source NPZ requires schema = aries.molecular.v2')
            expected=section.split('.')[1:]
            declared=[str(a[k].item()) for k in (('surface',) if len(expected)==1 else ('source_surface','target_surface'))]
            if expected!=declared:raise ValueError('NPZ electronic endpoint metadata disagrees with section')
            z=np.array(a['atomic_numbers'],copy=True);mass=np.array(a['masses'],copy=True)
            if str(a['masses.units'].item())!='amu':raise ValueError('NPZ masses.units must be amu')
            metadata={'schema','atomic_numbers','masses','masses.units'}|({'surface','electronic_root'} if section.startswith('surface.') else {'source_surface','target_surface','source_root','target_root','gauge'})
            keys=set(a.files);quantities={};units={}
            permitted=set(SURFACE) if section.startswith('surface.') else {'electric_dipole','geometry'}|{k for k in keys if k.startswith('electric_dipole.derivative.') and k.rsplit('.',1)[-1].isdigit() and int(k.rsplit('.',1)[-1])>0}
            for key in keys:
                if key.endswith('.units') and key[:-6] not in keys:raise ValueError(f'orphan NPZ units {key}')
                if key in metadata:continue
                if key.endswith('.units'):
                    if key[:-6] not in permitted:raise ValueError(f'unconsumed NPZ units {key}')
                    continue
                if key not in permitted:raise ValueError(f'unknown canonical NPZ member {key}')
                quantities[key]=np.array(a[key],copy=True);units[key]=str(a[key+'.units'].item())
            roots=('electronic_root',) if section.startswith('surface.') else ('source_root','target_root')
            identity={}
            for key in roots:
                value=a[key]
                if value.shape!=() or value.dtype.kind not in 'iu' or int(value)<0:raise ValueError(f'{key} must be a nonnegative integer scalar')
                identity[key]=int(value)
            if not section.startswith('surface.') and str(a['gauge'].item())!='length':raise ValueError('electric dipole source requires length gauge')
            return quantities,units,z,mass,dict(format='canonical NPZ',**identity)
    except (ValueError,KeyError,TypeError,OSError) as exc:source.error(section,'source',str(exc))


def resolve_molecular_sources(source,raw,states):
    raw={s:dict(v) for s,v in raw.items()};identities=[];records={};source.import_units={};source.transition_reference_geometries={}
    allowed_surface=set(SURFACE)|{'source','population_decay'}
    for section,values in raw.items():
        if section == 'molecule':
            unknown = set(values) - {'source', 'atomic_numbers', 'masses'}
            if unknown:
                source.error(section, sorted(unknown)[0], 'unknown molecular property')
        elif not section.startswith(('surface.','transition.')):
            continue
        if section != 'molecule':
            for key in values:
                if key in {'masses', 'atomic_numbers', 'coordinates'} or key.startswith(('coordinates.', 'modes.')):
                    source.error(section, key, 'declare shared molecular settings in [molecule]')
        if section.startswith('surface.') and section[8:] not in states:source.error(section,'','undeclared electronic surface')
        if section.startswith('surface.'):
            unknown=set(values)-allowed_surface
            if unknown:source.error(section,next(iter(unknown)),'unknown surface property')
        if section.startswith('transition.'):
            allowed={'source','source.gauge','electric_dipole','at','dephasing'}
            import re
            unknown={k for k in values if k not in allowed and not re.fullmatch(r'electric_dipole\.derivative\.[1-9][0-9]*',k)}
            if unknown:source.error(section,next(iter(unknown)),'unknown transition property')
        imported={};units={};z=None;mass=None
        if 'source' in values:
            suffixes = {'.fchk'} if section == 'molecule' else {'.fchk', '.npz'}
            path,data=_path(source,section,'source',values['source'],suffixes)
            if path.suffix.lower()=='.npz' and any(k.startswith('source.') for k in values):source.error(section,'source','NPZ roots/gauge are immutable schema metadata, not FCHK selector overrides')
            imported,units,z,mass,record=(_fchk(source,section,path,values) if path.suffix.lower()=='.fchk' else _npz(source,section,data))
            records[section]=record
        elif any(k.startswith('source.') for k in values):source.error(section,'source','source selectors require source')
        for key in tuple(values):
            if key=='source' or key.startswith('source.'):values.pop(key)
        if 'atomic_numbers' in values:
            source.sections=raw
            declared=source.quantity(section,'atomic_numbers','number')
            if declared.dtype.kind not in 'iuf' or np.any(declared!=np.floor(declared)):source.error(section,'atomic_numbers','expected atomic integers')
            if z is not None and not np.array_equal(z,declared):source.error(section,'atomic_numbers','source nuclear identity conflict')
            z=declared.astype(int);values.pop('atomic_numbers')
        if 'masses' in values:
            source.sections=raw;declared=source.quantity(section,'masses','masses')
            if mass is not None and not np.array_equal(mass,declared):source.error(section,'masses','isotope masses conflict with source')
            mass=declared;values.pop('masses')
        if 'geometry' in values and isinstance(values['geometry'],str) and values['geometry'].endswith('.xyz'):
            geometry,xyz_z=_xyz(source,section,values['geometry'])
            if z is not None and not np.array_equal(z,xyz_z):source.error(section,'geometry','XYZ nuclear order conflicts with source')
            z=xyz_z;values['geometry']=geometry;source.import_units[(section,'geometry')]='angstrom'
        if section.startswith('transition.') and 'geometry' in imported:
            from .calculation_ini import _UNITS
            unit=units.pop('geometry')
            if unit not in _UNITS['geometry'][1]:source.error(section,'source','transition geometry requires bohr or angstrom units')
            geometry=imported.pop('geometry')
            if np.asarray(geometry).dtype.kind not in 'iuf':source.error(section,'source','transition expansion geometry must be real')
            geometry=np.asarray(geometry)*_UNITS['geometry'][1][unit]
            if mass is None or geometry.shape!=(len(mass),3) or not np.isfinite(geometry).all():source.error(section,'source','invalid transition expansion geometry')
            source.transition_reference_geometries[section]=geometry
            records[section]['property_expansion_geometry_bohr']=geometry.tolist()
        for key,value in imported.items():
            if key not in values:values[key]=value;source.import_units[(section,key)]=units[key]
        if z is not None or mass is not None:identities.append((section,z,mass))
    masses=next((m for _,_,m in identities if m is not None),None)
    numbers=next((z for _,z,_ in identities if z is not None),None)
    if masses is None:source.error('surface.'+states[0],'masses','explicit isotope masses or a physical source supplying masses is required; XYZ has no isotope masses')
    if np.asarray(masses).dtype.kind not in 'iuf':source.error('surface.'+states[0],'masses','expected real numeric isotope masses')
    masses=np.asarray(masses,float)
    if masses.ndim!=1 or not len(masses) or np.any(masses<=0) or not np.isfinite(masses).all():source.error('surface.'+states[0],'masses','expected finite positive isotope masses')
    if numbers is None:source.error('surface.'+states[0],'atomic_numbers','nuclear identities are required from an explicit array, XYZ, FCHK or canonical NPZ')
    if np.asarray(numbers).shape!=masses.shape:source.error('surface.'+states[0],'masses',f'nuclear masses expected shape {np.asarray(numbers).shape}, got {masses.shape}')
    if np.asarray(numbers).dtype.kind not in 'iuf' or np.any(np.asarray(numbers)!=np.floor(numbers)):source.error('surface.'+states[0],'atomic_numbers','expected atomic integers')
    if np.any(np.asarray(numbers)<1) or np.any(np.asarray(numbers)>118):source.error('surface.'+states[0],'atomic_numbers','invalid atomic identities')
    for section,z,m in identities:
        if z is not None and not np.array_equal(z,numbers):source.error(section,'atomic_numbers','nuclear identity/order differs across molecular sources')
        if m is not None and not np.array_equal(m,masses):source.error(section,'masses','isotope masses differ across molecular sources')
    for section,record in records.items():
        if section.startswith('transition.'):
            _,left,right=section.split('.')
            roots=(record.get('source_root',0),record.get('target_root',record.get('root')))
            for label,root in zip((left,right),roots,strict=True):
                surface=records.get('surface.'+label,{})
                declared=surface.get('electronic_root',surface.get('root'))
                if declared is not None and declared!=root:source.error(section,'source','transition and surface electronic roots disagree')
    return raw,masses,dict(atomic_numbers=np.asarray(numbers,int).tolist(),masses_amu=masses.tolist(),sources=records,mass_convention='explicit isotope masses; never inferred from XYZ symbols')
