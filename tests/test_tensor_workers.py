"""Projected molecular tensors use the same scheduler as ordinary responses."""
import numpy as np
from aries.calculation_execution import prepare_calculation_ini, execute_calculation_ini
from aries.spectroscopy.projected_amplitude_executor import evaluate_projected_amplitude
from tests.test_ini_npz_arrays import packed_inputs


def test_projected_workers_preserve_tensors_and_spectrum(tmp_path):
    path, _, _ = packed_inputs(tmp_path)
    serial = prepare_calculation_ini(path)
    path.write_text(path.read_text().replace('[numerics]', '[numerics]\nworkers = 2'))
    parallel = prepare_calculation_ini(path)
    rows = np.linspace(0, 20, 33)[::-1]
    context = serial.prepared[0].molecular_kernel.molecular_kernel.runtime_context
    requested_backend = context.gaussian_backend
    a = evaluate_projected_amplitude(serial.prepared[0], times=rows)
    assert context.gaussian_backend == requested_backend
    b = evaluate_projected_amplitude(parallel.prepared[0], times=rows)
    assert b.transform['worker_backend'] == 'process'
    assert b.transform['workers'] == 2
    np.testing.assert_allclose(a.tensors, b.tensors, rtol=1e-12, atol=1e-13)
    x = execute_calculation_ini(serial)
    y = execute_calculation_ini(parallel)
    for left, right in zip(x.datasets, y.datasets, strict=True):
        np.testing.assert_allclose(left.values, right.values, rtol=1e-12, atol=1e-13)


def test_finite_field_workers_are_forwarded(tmp_path):
    path, _, _ = packed_inputs(tmp_path)
    text = path.read_text().replace('laser.profile = cw',
        'laser.profile = gaussian\nlaser.width = 3 au\nlaser.amplitude = 1 au')
    text = text.replace('time_max = 20 au\ntime_points = 32', 'source_order = 16')
    text = text.replace('coordinates.readout = scan(0,3500,2) cm-1', 'coordinates.readout = 2 au')
    text = '\n'.join(line for line in text.splitlines() if not line.startswith('signal.broadening'))
    path.write_text(text.replace('abs2(A)', 'A').replace('[numerics]', '[numerics]\nworkers = 2'))
    item = prepare_calculation_ini(path).prepared[0]
    assert item.bundle.numerics.values['workers'] == 2
    actual = evaluate_projected_amplitude(item)
    assert actual.transform['workers'] == 2
    path.write_text(path.read_text().replace('workers = 2', 'workers = 1'))
    reference = evaluate_projected_amplitude(prepare_calculation_ini(path).prepared[0])
    np.testing.assert_allclose(actual.tensors, reference.tensors, rtol=1e-12, atol=1e-13)
