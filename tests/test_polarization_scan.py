"""Polarization averaging and detection against independently measured channels."""
import numpy as np
import pytest

from aries.calculation_execution import prepare_calculation_ini, execute_calculation_ini
from aries.calculation_ini import CalculationInputError
from tests.helpers.strict_ini import _molecular_fixture, _molecule_ini, _rr_spectroscopy


@pytest.fixture
def run(tmp_path):
    _molecular_fixture(tmp_path)
    path = tmp_path / 'case.ini'

    def calculate(text):
        path.write_text(text + '\n' + _molecule_ini())
        return execute_calculation_ini(prepare_calculation_ini(path))
    return calculate


def check(result, references, weights=None):
    assert result.provenance['molecular_evaluations'] == references[0].provenance['molecular_evaluations'] > 0
    for j, dataset in enumerate(result.datasets):
        parts = [r.datasets[j].values for r in references]
        if weights is None:
            assert dataset.axes[-1] == 'polarization'
            np.testing.assert_array_equal(dataset.coordinates['polarization'], np.arange(1,len(parts)+1))
            expected = np.stack(parts,axis=-1)
        else:
            expected = sum(w*p for w,p in zip(weights,parts,strict=True))
        assert np.any(expected)
        np.testing.assert_allclose(dataset.values, expected, rtol=2e-12, atol=1e-12)


def test_projected_intensity(run):
    text = _rr_spectroscopy().replace('readout.polarization = Y',
        'readout.direction = +Y\nreadout.polarization = {}').replace('laser.polarization = X','laser.polarization = R')
    text += '\n[numerics]\nintegration = fixed\ntime_max = 20 au\ntime_points = 8\n'
    check(run(text.format('U')), [run(text.format(a)) for a in 'XZ'], [1,1])


@pytest.fixture
def paired_input():
    return """[spectroscopy]
states = g, e
initial = |g><g|
interactions = (laser+, laser-, obs1+, obs2-), (laser-, laser+, obs1+, obs2-), (laser+, obs1+, laser-, obs2-)
interactions.pathways = auto
signal = (P,P)
laser.type = field
obs1.type = observation
obs2.type = observation
coordinates.obs2-obs1 = scan(-20000,-19996,1) cm-1
[experiment]
orientation = isotropic
obs1.polarization = {0}
obs1.direction = +Y
obs2.polarization = {0}
obs2.direction = +Y
laser.profile = cw
laser.frequency = 20000 cm-1
laser.polarization = R
laser.direction = +Z
[numerics]
integration = fixed
quadrature.laser[1].type = gauss_legendre
quadrature.laser[1].n_nodes = 3
quadrature.laser[1].domain = (-600,0) fs
quadrature.laser[2].type = gauss_legendre
quadrature.laser[2].n_nodes = 3
quadrature.laser[2].domain = (-300,3182.19) fs
quadrature.obs2-obs1.type = trapezoidal
quadrature.obs2-obs1.domain = (0,3182.19) fs
quadrature.obs2-obs1.n_nodes = 6
"""



def test_paired_observations(run, paired_input):
    text = paired_input
    check(run(text.format('U')), [run(text.format(a)) for a in 'XZ'], [1,1])
    with pytest.raises(CalculationInputError,match='same direction'):
        run(text.format('U').replace('obs2.direction = +Y','obs2.direction = +Z'))


def response(sequence, fields, analyzer, signal, delays=''):
    text = f"""[spectroscopy]
states = g, e
initial = |g><g|
interactions = {sequence}, readout+
interactions.pathways = auto
signal = {signal}
readout.type = observation
coordinates.readout = scan(0.09,0.092,0.001) hartree
{delays}
"""
    text += ''.join(f'{name}.type = field\n' for name in fields)
    text += f"""[experiment]
orientation = isotropic
readout.polarization = {analyzer}
readout.direction = +Z
"""
    for name, pol in fields.items():
        text += f"""{name}.profile = impulsive
{name}.frequency = 0.091 hartree
{name}.polarization = {pol}
{name}.direction = +Z
"""
    return text+'[numerics]\nintegration = fixed\nsource_order = 4\n'


def test_synchronized_columns_and_broadcast(run):
    def spectrum(b,c,d):
        return run(response('A-, B+, C+',dict(A='X',B=b,C=c),d,'P',
            'coordinates.B-A = scan(0,1,0.5) fs\ncoordinates.C-B = 5 fs'))
    check(spectrum('X,X,Y','X,Y,X','X,Y,Y'), [spectrum(*p) for p in ('XXX','XYY','YXY')])
    with pytest.raises(CalculationInputError, match='equal lengths'):
        spectrum('X,X,Y','X,Y','X')
    with pytest.raises(CalculationInputError, match='conjugate'):
        spectrum('U','X','X')


def test_absorption_averages_input(run):
    def spectrum(a):
        return run(response('A+',dict(A=a),a,'absorption(P)').replace('isotropic','fixed'))
    check(spectrum('U'),[spectrum(a) for a in 'XY'],[.5,.5])


def test_repeated_pump(run):
    def spectrum(a):
        return run(response('A+, A-, B+',dict(A=a,B='X'),'X','dI(E, B)',
            'coordinates.B-A = 1 fs').replace('impulsive','gaussian').replace(
            'A.frequency', 'A.width = 2 au\nA.frequency').replace('B.frequency','B.width = 2 au\nB.frequency'))
    check(spectrum('U'),[spectrum(a) for a in 'XY'],[.5,.5])

def test_stationary_duration_reduction(tmp_path, paired_input):
    from dataclasses import replace
    from aries.temporal.phase import scalar_factor_values
    from aries.temporal.reduction import independent_durations

    _molecular_fixture(tmp_path)
    path = tmp_path / 'stationary.ini'
    text = paired_input.format('U').replace('[experiment]', """[experiment]
coordinates.obs2-obs1.lineshape = lorentzian
coordinates.obs2-obs1.lineshape.hwhm = 20 cm-1""")
    molecule = _molecule_ini().replace('[surface.e]', '[surface.e]\npopulation_decay = 300 cm-1')
    path.write_text(text + molecule)
    fixed = prepare_calculation_ini(path)
    for plan in fixed.event_plan[-1]:
        assert [r.order for r in plan.resolved.rules] == [6,3,3]
        assert not any(step.kind == 'independent_durations' for step in plan.integral.preparation_history)

    path.write_text(text.split('[numerics]')[0] + molecule)
    plans = prepare_calculation_ini(path).event_plan[-1]
    assert len(plans) == 3
    rows = np.array([[1.,2.,3.], [37.,71.,89.]])
    for index, plan in enumerate(plans):
        integral = plan.integral
        steps = integral.preparation_history
        kinds = [s.kind for s in steps]
        assert kinds.index('independent_durations') < kinds.index('domain_localization')
        assert dict(plan.operations)['domain'] == 'rectangular'
        assert 'weighted_duration_estimate' in dict(plan.operations)
        np.testing.assert_array_equal(integral.problem.event_map.duration_slopes, np.eye(3))
        delay = rows[:,2] if index < 2 else rows[:,1] + rows[:,2]
        np.testing.assert_allclose(rows @ integral.problem.transform_slopes[0], delay)

        # Recover original field times and compare both the CW phases and line shape.
        original = plan.original_integral
        source = rows
        for step in reversed(steps):
            if step.substitution is not None:
                source = step.substitution.event_times(source)
        np.testing.assert_allclose(scalar_factor_values(integral.factors,rows),
                                   scalar_factor_values(original.factors,source))
        np.testing.assert_allclose(np.diff(original.problem.event_map.event_times(source),axis=1),rows)
        assert integral.coefficient == original.coefficient

        # A nonzero stationary frequency must not be discarded, even if tiny.
        before = steps[kinds.index('independent_durations')].input_problem
        harmonic = replace(integral.harmonics[0], frequency=1e-18)
        candidate = replace(integral, problem=before, harmonics=(harmonic,))
        assert independent_durations(candidate)[1] is None
