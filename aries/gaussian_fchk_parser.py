"""Gaussian FCHK blocks and ETran decoding reused from ARIES temperature_fixes.

The Strict INI importer consumes Cartesian force constants, not FCHK normal
modes. ETran decoding retains the selected-root, length-gauge convention.
"""
from __future__ import annotations

import re
from typing import Dict

import numpy as np


# Typed physical fields from temperature_fixes. Keep the general importer's
# explicit field selection, Fortran-D support, and duplicate/size checks.
_FCHK_TYPES = {
    'Number of atoms': 'I', 'Atomic numbers': 'I', 'Real atomic weights': 'R',
    'Current cartesian coordinates': 'R', 'Cartesian Gradient': 'R',
    'Cartesian Force Constants': 'R', 'SCF Energy': 'R', 'Total Energy': 'R',
    'CIS Energy': 'R', 'ETran scalars': 'I', 'ETran state values': 'R',
}


def _read_fchk(path, required=None):
    """Stream selected physical blocks without decoding unused orbital arrays.

    Based on the temperature FCHK reader, retaining strict general-import
    validation and Fortran D exponents. Character arrays are skipped as
    fixed-width records, so their contents cannot masquerade as field headers.
    """
    blocks = {}; seen = set()
    with open(path) as stream:
        for raw in stream:
            line = raw.rstrip()
            match = re.match(r'^(.+?)\s+([A-Z])\s+N=\s*(\d+)\s*$', line)
            if match:
                key, kind, count = match[1].strip(), match[2], int(match[3])
                keep = (required is None or key in required) and kind in {'I', 'R'}
                if key in seen and (required is None or key in required):
                    raise ValueError(f'Duplicate FCHK block {key}')
                seen.add(key)
                if (required is None or key in required) and key in _FCHK_TYPES and kind != _FCHK_TYPES[key]:
                    raise ValueError(f'FCHK field {key!r} has type {kind}; expected {_FCHK_TYPES[key]}')
                values = []; read = 0
                while read < count:
                    try:
                        record = next(stream)
                    except StopIteration:
                        raise ValueError(f'Truncated FCHK array {key}') from None
                    if kind in {'C', 'H'}:
                        read += max(1, (len(record.rstrip('\r\n')) + 11) // 12)
                        continue
                    parts = record.split()
                    if len(parts) > count-read:
                        raise ValueError(f'FCHK array {key} exceeds its declared size')
                    if keep:
                        cast = int if kind == 'I' else float
                        values.extend(cast(v.upper().replace('D', 'E')) for v in parts)
                    read += len(parts)
                if keep:
                    blocks[key] = values
                continue
            match = re.match(r'^(.+?)\s+([A-Z])\s+([^\s]+)\s*$', line)
            if match:
                key, kind = match[1].strip(), match[2]
                if required is not None and key not in required:
                    continue
                if key in _FCHK_TYPES and kind != _FCHK_TYPES[key]:
                    raise ValueError(f'FCHK field {key!r} has type {kind}; expected {_FCHK_TYPES[key]}')
                if kind not in {'I', 'R'}:
                    continue
                if key in seen:
                    raise ValueError(f'Duplicate FCHK block {key}')
                seen.add(key)
                cast = int if kind == 'I' else float
                blocks[key] = [cast(match[3].upper().replace('D', 'E'))]
    return blocks


def _unpack_lower_triangle(values: np.ndarray, size: int) -> np.ndarray:
    """Return a symmetric matrix from Gaussian lower-triangular packed values."""
    expected = size * (size + 1) // 2
    if values.size != expected:
        raise ValueError(
            f"Expected {expected} packed lower-triangle values for size {size}, "
            f"got {values.size}."
        )
    matrix = np.zeros((size, size), dtype=float)
    index = 0
    for row in range(size):
        for col in range(row + 1):
            matrix[row, col] = values[index]
            matrix[col, row] = values[index]
            index += 1
    return matrix


def _extract_electrans(blocks, natoms, use_velocity_dipole=False):
    """Decode the temperature-branch ETran layout for selected-root length E1.

    Missing Cartesian derivative records remain absent, not zero operators.
    This frontend does not introduce velocity-gauge, magnetic or E2 properties.
    """
    if use_velocity_dipole:raise ValueError('Strict INI E1 imports require length gauge')
    if 'ETran scalars' not in blocks or 'ETran state values' not in blocks:return None
    scalars=blocks['ETran scalars']
    if len(scalars)<6:raise ValueError('invalid ETran scalar header')
    nstates,ndata,nlr,_,root,_=map(int,scalars[:6])
    if not 1<=root<=nstates or ndata<4 or nlr<1:raise ValueError('invalid ETran selected root or record dimensions')
    values=np.asarray(blocks['ETran state values'],float)
    energy_index=(root-1)*ndata*nlr
    start=(root-1)*ndata
    if len(values)<max(start+4,energy_index+1):raise ValueError('missing selected-root electric dipole')
    energy0=blocks.get('SCF Energy',blocks.get('Total Energy'))
    if energy0 is None:raise ValueError('missing FCHK ground-state energy')
    dipole=values[start+1:start+4].copy()
    offset=nstates*ndata*nlr+3*ndata
    derivative=None
    if len(values)>=offset+3*natoms*ndata:
        derivative=np.stack([values[offset+j*ndata+1:offset+j*ndata+4] for j in range(3*natoms)],axis=1)
    return dict(excitation_energy=np.asarray(values[energy_index]-energy0[0]),
        transition_dipole_length=dipole,transition_dipole_length_cart_derivative=derivative)
