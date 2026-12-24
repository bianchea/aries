"""Packed molecular arrays retain the NPY frontend's science and validation."""
import hashlib
import re

import numpy as np
import pytest

from aries.calculation_ini import CalculationInputError, load_calculation_ini
from aries.calculation_execution import prepare_calculation_ini, execute_calculation_ini
from tests.helpers.strict_ini import _molecular_fixture, _molecule_ini, _rr_spectroscopy


def packed_inputs(tmp_path):
    data = _molecular_fixture(tmp_path)
    arrays = {path.stem: np.load(path, allow_pickle=False) for path in data.glob('*.npy')}
    np.savez_compressed(data / 'inputs.npz', **arrays)
    text = (_rr_spectroscopy().replace('f = 1, 1-1, 2, 1-2', 'f = 1') +
            '\n[numerics]\nintegration = fixed\ntime_max = 20 au\ntime_points = 32\n\n' +
            _molecule_ini())
    separate = tmp_path / 'separate.ini'
    separate.write_text(text)
    packed = tmp_path / 'packed.ini'
    packed.write_text(re.sub(r'@data/([\w]+)\.npy', r'@data/inputs.npz:\1', text))
    return separate, packed, arrays


def test_packed_arrays_preserve_scientific_identity_and_rr_results(tmp_path):
    separate, packed, _ = packed_inputs(tmp_path)
    a, b = load_calculation_ini(separate), load_calculation_ini(packed)
    assert a.provenance['science_identity'] == b.provenance['science_identity']
    assert a.model.semantic_hash == b.model.semantic_hash
    digest = hashlib.sha256((tmp_path / 'data/inputs.npz').read_bytes()).hexdigest()
    assert b.provenance['array_sha256']
    assert all(key.startswith('data/inputs.npz:') and value == digest
               for key, value in b.provenance['array_sha256'].items())
    old = execute_calculation_ini(prepare_calculation_ini(a))
    new = execute_calculation_ini(prepare_calculation_ini(b))
    for x, y in zip(old.datasets, new.datasets, strict=True):
        assert x.axes == y.axes
        assert x.units == y.units
        np.testing.assert_array_equal(x.values, y.values)


@pytest.mark.parametrize('reference, message', [
    ('@data/inputs.npz', 'require an array key'),
    ('@data/inputs.npz:', 'require an array key'),
    ('@data/inputs.npz:absent', 'array key.*not found'),
    ('@data/masses.npy:masses', 'NPY references do not accept'),
    ('@../inputs.npz:masses', 'relative.*without'),
    ('@/tmp/inputs.npz:masses', 'relative.*without'),
])
def test_invalid_archive_references_have_located_errors(tmp_path, reference, message):
    _, packed, _ = packed_inputs(tmp_path)
    packed.write_text(packed.read_text().replace('@data/inputs.npz:masses', reference))
    with pytest.raises(CalculationInputError, match=message) as caught:
        load_calculation_ini(packed)
    assert '[molecule].' in str(caught.value)


@pytest.mark.parametrize('value, message', [
    (np.ones(3), 'expected shape'),
    (np.full(4, np.nan), 'finite numeric'),
    (np.ones(4, complex), 'finite numeric real'),
    (np.array([object()] * 4, dtype=object), 'Object arrays cannot be loaded'),
])
def test_packed_arrays_keep_shape_dtype_and_pickle_validation(tmp_path, value, message):
    _, packed, arrays = packed_inputs(tmp_path)
    arrays['masses'] = value
    np.savez(tmp_path / 'data/inputs.npz', **arrays)
    with pytest.raises(CalculationInputError, match=message):
        load_calculation_ini(packed)


def test_archive_symlink_cannot_escape_input_directory(tmp_path):
    folder = tmp_path / 'input'
    folder.mkdir()
    _, packed, _ = packed_inputs(folder)
    archive = folder / 'data/inputs.npz'
    archive.rename(tmp_path / 'outside.npz')
    archive.symlink_to(tmp_path / 'outside.npz')
    with pytest.raises(CalculationInputError, match='symlink escapes'):
        load_calculation_ini(packed)


def test_mixed_npy_and_npz_with_nested_archive_key(tmp_path):
    separate, packed, arrays = packed_inputs(tmp_path)
    arrays['surface/g/hessian'] = arrays.pop('hessian_g')
    np.savez(tmp_path / 'data/inputs.npz', **arrays)
    packed.write_text(packed.read_text().replace('@data/inputs.npz:hessian_g',
        '@data/inputs.npz:surface/g/hessian').replace('@data/inputs.npz:masses', '@data/masses.npy'))
    assert (load_calculation_ini(separate).provenance['science_identity'] ==
            load_calculation_ini(packed).provenance['science_identity'])


@pytest.mark.parametrize('format', ['npy_in_npz', 'npz_in_npy', 'corrupt_zip', 'empty'])
def test_malformed_archives_keep_input_location_in_diagnostics(tmp_path, format):
    _, packed, _ = packed_inputs(tmp_path)
    archive = tmp_path / 'data/inputs.npz'
    if format == 'npy_in_npz':
        with archive.open('wb') as stream:
            np.save(stream, np.ones(4))
    elif format == 'npz_in_npy':
        target = tmp_path / 'data/masses.npy'
        with target.open('wb') as stream:
            np.savez(stream, masses=np.ones(4))
        packed.write_text(packed.read_text().replace('@data/inputs.npz:masses', '@data/masses.npy'))
    elif format == 'corrupt_zip':
        archive.write_bytes(b'PK\x03\x04')
    else:
        archive.write_bytes(b'')
    with pytest.raises(CalculationInputError) as caught:
        load_calculation_ini(packed)
    assert '[molecule].' in str(caught.value)


def test_shared_archive_is_read_once_per_load(tmp_path, monkeypatch):
    from pathlib import Path
    _, ini, _ = packed_inputs(tmp_path)
    archive = tmp_path / 'data/inputs.npz'
    reads = []
    read = Path.read_bytes

    def counted(path):
        if path == archive:
            reads.append(path)
        return read(path)

    monkeypatch.setattr(Path, 'read_bytes', counted)
    c = load_calculation_ini(ini)
    assert len(c.provenance['array_sha256']) > 1
    assert reads == [archive]


@pytest.mark.parametrize('destination', ['declared', 'override', 'hardlink', 'symlink'])
def test_output_cannot_replace_molecular_input(tmp_path, destination, capsys):
    from aries.cli import main
    _, ini, _ = packed_inputs(tmp_path)
    archive = tmp_path / 'data/inputs.npz'
    original = archive.read_bytes()
    target = tmp_path / 'output.npz'
    if destination == 'hardlink':
        target.hardlink_to(archive)
    elif destination == 'symlink':
        target.symlink_to(archive)
    else:
        target = archive
    ini.write_text(ini.read_text() + '\n[output]\nformat = npz\nfile = ' +
                   ('data/inputs.npz' if destination == 'declared' else 'result.npz') + '\n')
    args = [str(ini)] if destination == 'declared' else [str(ini), '--output', str(target)]
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert 'output would overwrite an input' in capsys.readouterr().err
    assert archive.read_bytes() == original
