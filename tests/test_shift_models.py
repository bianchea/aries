from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from aries.calculation_ini import CalculationInputError, load_calculation_ini
from aries.calculation_execution import prepare_calculation_ini, execute_calculation_ini
from aries.cartesian_harmonic import normal_modes_from_cartesian_hessian, AMU_TO_ELECTRON_MASS
from aries.internal_gaussian_kernel import CompiledKernel


@pytest.fixture
def model(tmp_path):
    examples = Path(__file__).resolve().parents[1] / 'examples'
    copytree(examples / 'data', tmp_path / 'data')
    with np.load(tmp_path / 'data/three_mode.npz') as data:
        arrays = dict(data)
    arrays['shifted'] = arrays['geometry'].copy()
    arrays['shifted'][1, 0] += 0.06
    np.save(tmp_path / 'shifted.npy', arrays['shifted'])
    template = (examples / 'absorption.ini').read_text()
    head, tail = template.split('[surface.e]')
    head = head.replace('gradient = @data/three_mode.npz:gradient_g hartree/bohr\n', '')
    tail = '[transition.g.e]' + tail.split('[transition.g.e]')[1]

    def make(surface, options='', extra=''):
        path = tmp_path / 'case.ini'
        text = head.replace('[molecule]', '[molecule]\n' + options)
        if extra:
            text = text.replace('states = g, e', 'states = g, e, f')
        path.write_text(text + '[surface.e]\nenergy = 0.11 hartree\n' + surface + '\n' + extra + tail)
        return path
    return make, arrays


VG = 'gradient = @data/three_mode.npz:gradient_e hartree/bohr\n'
AS = 'geometry = @shifted.npy bohr\n'
H = 'hessian = @data/three_mode.npz:hessian_e hartree/bohr^2\n'


@pytest.mark.parametrize('kind,fields', [('AS', AS), ('VG', VG),
                                         ('displaced gradient (reference Hessian)', AS + VG)])
@pytest.mark.parametrize('coordinates', ['cartesian', 'internal'])
def test_shift_spectrum_uses_compact_solver(model, monkeypatch, kind, fields, coordinates):
    make, _ = model
    path = make(fields, 'coordinates = ' + coordinates)
    c = load_calculation_ini(path)
    assert c.surface_diagnostics['e']['harmonic_model'] == kind
    e = c.model.surfaces['e'].arrays
    np.testing.assert_array_equal(e['frequencies'], c.model.surfaces['g'].arrays['frequencies'])
    assert 'duschinsky' not in e
    assert np.linalg.norm(e['displacement']) > 0
    if kind == 'AS':
        assert e['energy'] == 0.11
    batches = []
    original = CompiledKernel._evaluate_mode_diagonal_batch

    def trace(self, runtime, rows):
        result = original(self, runtime, rows)
        batches.append(result is not None)
        return result

    monkeypatch.setattr(CompiledKernel, '_evaluate_mode_diagonal_batch', trace)
    result = execute_calculation_ini(prepare_calculation_ini(c))
    assert batches and all(batches)
    path.write_text(path.read_text() + '\n[numerics]\nbackend = dense\n')
    dense = execute_calculation_ini(prepare_calculation_ini(path))
    np.testing.assert_allclose(result.datasets[0].values, dense.datasets[0].values,
                               rtol=1e-10, atol=1e-12*np.max(abs(dense.datasets[0].values)))


def test_vertical_gradient_relaxation(model):
    make, a = model
    c = load_calculation_ini(make(VG))
    w, L = normal_modes_from_cartesian_hessian(a['hessian_g'], a['geometry'], a['masses'])
    g = L.T @ (a['gradient_e'].ravel() / np.sqrt(np.repeat(a['masses'], 3)*AMU_TO_ELECTRON_MASS))
    e = c.model.surfaces['e'].arrays
    np.testing.assert_allclose(e['displacement'], -g / w**2, atol=1e-12)
    assert float(e['energy']) == pytest.approx(0.11 - 0.5*np.sum((g/w)**2), abs=1e-13)


@pytest.mark.parametrize('controls', ['', 'coordinates = internal\ncoordinates.internal.reference = e'])
def test_shift_with_excluded_mode(model, controls):
    make, _ = model
    c = load_calculation_ini(make(AS, controls + '\nmodes.exclude = 1'))
    e = c.model.surfaces['e'].arrays
    assert len(e['frequencies']) == 2 and 'duschinsky' not in e


def test_mixed_surfaces(model):
    make, _ = model
    f = '[surface.f]\nenergy = 0.22 hartree\n' + AS + H
    c = load_calculation_ini(make(VG, extra=f))
    assert 'duschinsky' not in c.model.surfaces['e'].arrays
    assert 'duschinsky' in c.model.surfaces['f'].arrays
    assert c.surface_diagnostics['f']['harmonic_model'] == 'AH'
    assert load_calculation_ini(make(VG+H)).surface_diagnostics['e']['harmonic_model'] == 'VH'


def test_missing_surface_data(model):
    make, _ = model
    c = load_calculation_ini(make(''))
    e = c.model.surfaces['e'].arrays
    np.testing.assert_array_equal(e['frequencies'], c.model.surfaces['g'].arrays['frequencies'])
    np.testing.assert_allclose(e['displacement'], 0, atol=1e-12)
    assert e['energy'] == 0.11
    assert 'duschinsky' not in e
    path = make(VG)
    path.write_text(path.read_text().replace('hessian = @data/three_mode.npz:hessian_g hartree/bohr^2', ''))
    with pytest.raises(CalculationInputError, match='hessian'):
        load_calculation_ini(path)


def test_mixed_pathways_choose_their_own_solver(model, monkeypatch):
    make, _ = model
    f = ('[surface.f]\nenergy = 0.13 hartree\n' + AS + H +
         '[transition.g.f]\nelectric_dipole = @data/three_mode.npz:mu au\ndephasing = 170 cm-1\n')
    path = make(VG, extra=f)
    visits = set()
    compact = set()
    evaluate = CompiledKernel.evaluate_batch
    diagonal = CompiledKernel._evaluate_mode_diagonal_batch

    def trace(self, runtime, rows):
        visits.update(p.surface for p in self.path.propagations)
        return evaluate(self, runtime, rows)

    def trace_diagonal(self, runtime, rows):
        result = diagonal(self, runtime, rows)
        if result is not None:
            compact.update(p.surface for p in self.path.propagations)
        return result

    monkeypatch.setattr(CompiledKernel, 'evaluate_batch', trace)
    monkeypatch.setattr(CompiledKernel, '_evaluate_mode_diagonal_batch', trace_diagonal)
    execute_calculation_ini(prepare_calculation_ini(path))
    assert {'e', 'f'} <= visits
    assert 'e' in compact and 'f' not in compact


def test_as_and_equivalent_vg(model, tmp_path):
    make, a = model
    shifted = load_calculation_ini(make(AS)).model.surfaces['e'].arrays
    # In a common harmonic basis the gradient at the origin is -omega² d.
    _, L = normal_modes_from_cartesian_hessian(a['hessian_g'], a['geometry'], a['masses'])
    root = np.sqrt(np.repeat(a['masses'], 3)*AMU_TO_ELECTRON_MASS)
    gradient = -root * (L @ (shifted['frequencies']**2 * shifted['displacement']))
    np.save(tmp_path / 'vg.npy', gradient.reshape(-1, 3))
    vertical_energy = 0.11 + 0.5*np.sum((shifted['frequencies']*shifted['displacement'])**2)
    path = make('gradient = @vg.npy hartree/bohr')
    path.write_text(path.read_text().replace('0.11 hartree', f'{vertical_energy} hartree'))
    vg = load_calculation_ini(path).model.surfaces['e'].arrays
    for key in ('energy', 'frequencies', 'displacement'):
        np.testing.assert_allclose(vg[key], shifted[key], atol=1e-12)


@pytest.mark.parametrize('coordinates', ['cartesian', 'internal'])
def test_displaced_gradient_from_checkpoint(model, tmp_path, coordinates):
    make, a = model
    options = 'coordinates = ' + coordinates
    residual = a['gradient_e'] * 1e-6
    np.save(tmp_path / 'residual.npy', residual)

    def array(name, kind, values):
        return f"{name} {kind} N= {values.size}\n" + " ".join(map(str, values.ravel().tolist())) + "\n"

    (tmp_path / 'opt.fchk').write_text(
        'Number of atoms I 3\nCIS Energy R 0.11\nETran scalars I N= 6\n2 4 1 2 1 0\n'
        + array('Atomic numbers', 'I', a['atomic_numbers'].astype(int))
        + array('Real atomic weights', 'R', a['masses'])
        + array('Current cartesian coordinates', 'R', a['shifted'])
        + array('Cartesian Gradient', 'R', residual))
    actual = load_calculation_ini(make('source = @opt.fchk', options)).model.surfaces['e'].arrays
    explicit = AS + 'gradient = @residual.npy hartree/bohr'
    expected = load_calculation_ini(make(explicit, options)).model.surfaces['e'].arrays
    uncorrected = load_calculation_ini(make(AS, options)).model.surfaces['e'].arrays
    delta = actual['displacement'] - uncorrected['displacement']
    assert np.linalg.norm(delta) > 1e-10
    relaxation = 0.5 * np.sum((actual['frequencies'] * delta)**2)
    assert actual['energy'] == pytest.approx(0.11 - relaxation, abs=1e-16)
    for key, value in expected.items():
        np.testing.assert_allclose(actual[key], value, atol=1e-14, rtol=1e-13)


def test_mixing_is_local_to_each_surface(model):
    make, _ = model
    f = '[surface.f]\nenergy = 0.22 hartree\n' + AS + H
    c = load_calculation_ini(make(AS + H + 'mode_mixing = false\n', extra=f))
    e, other = (c.model.surfaces[s].arrays for s in ('e', 'f'))
    assert 'duschinsky' not in e and 'duschinsky' in other
    np.testing.assert_allclose(e['frequencies'], other['frequencies'])
    with pytest.raises(CalculationInputError, match='requires a Hessian'):
        load_calculation_ini(make(VG + 'mode_mixing = true\n'))
    path = make(AS)
    path.write_text(path.read_text().replace('[surface.g]', '[surface.g]\nmode_mixing = false'))
    with pytest.raises(CalculationInputError, match='non-reference'):
        load_calculation_ini(path)


@pytest.mark.parametrize('fields', [VG, AS])
def test_equal_curvature_spectrum(model, tmp_path, fields):
    make, arrays = model
    # Uniform dilation preserves the rotational subspace at the second minimum.
    np.save(tmp_path / 'shifted.npy', 1.01 * arrays['geometry'])
    def spectrum(surface):
        return execute_calculation_ini(prepare_calculation_ini(make(surface))).datasets[0].values
    expected = spectrum(fields + H.replace('hessian_e', 'hessian_g'))
    assert np.linalg.norm(spectrum(fields) - expected) < 1e-10 * np.linalg.norm(expected)


def test_automatic_parts(model, tmp_path):
    from aries.calculation_parts import run_ini_part, merge_ini_parts
    make, _ = model
    c = load_calculation_ini(make(VG))
    files = [tmp_path / f'p{i}.npz' for i in (1, 2)]
    for i, path in enumerate(files, 1):
        run_ini_part(c, f'{i}/2', path)
    with pytest.raises(ValueError, match='coverage'):
        merge_ini_parts(c, files[:1])
    merged = merge_ini_parts(c, files).datasets[0].values
    full = execute_calculation_ini(prepare_calculation_ini(c)).datasets[0].values
    assert np.linalg.norm(merged - full) < 1e-12 * np.linalg.norm(full)


@pytest.mark.parametrize('coordinates', ['cartesian', 'internal'])
def test_residual_gradient_at_displaced_geometry(model, tmp_path, coordinates):
    make, arrays = model
    np.save(tmp_path / 'residual.npy', arrays['gradient_e'] * 1e-3)
    options = 'coordinates = ' + coordinates
    minimum = load_calculation_ini(make(AS + H, options)).model.surfaces['e'].arrays
    fields = AS + H + 'gradient = @residual.npy hartree/bohr\n'
    c = load_calculation_ini(make(fields, options))
    corrected = c.model.surfaces['e'].arrays
    assert c.surface_diagnostics['e']['harmonic_model'] == 'AH'
    assert corrected['energy'] < minimum['energy']
    assert np.linalg.norm(corrected['displacement'] - minimum['displacement']) > 1e-9
