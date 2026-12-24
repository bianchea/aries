"""Independent Fourier checks for the isolated scalar line-shape windows."""
import numpy as np
import pytest
from scipy.special import roots_legendre

from aries.postprocessing.lineshape import fourier_lineshape_window


@pytest.mark.parametrize('kind', ['lorentzian', 'gaussian'])
def test_window_identity_symmetry_and_input_unchanged(kind):
    t = np.array([-2., -.1, 0., .1, 2.]);before = t.copy()
    w = fourier_lineshape_window(t, kind=kind, hwhm=.7)
    np.testing.assert_array_equal(t, before)
    np.testing.assert_array_equal(w, w[::-1])
    assert w[2] == 1 and np.all(w > 0) and np.all(w <= 1)
    np.testing.assert_array_equal(fourier_lineshape_window(t, kind=kind, hwhm=0), np.ones_like(t))


def test_lorentzian_causal_transform_preserves_complex_fourier_sign():
    gamma = .7;omega = np.array([-2.5, 0., 2.5])
    x, weights = roots_legendre(256);limit = 40/gamma
    t = (x+1)*limit/2;weights = weights*limit/2
    window = fourier_lineshape_window(t, kind='lorentzian', hwhm=gamma)
    actual = np.exp(1j*omega[:, None]*t)@(weights*window)
    np.testing.assert_allclose(actual, 1/(gamma-1j*omega), rtol=2e-12, atol=2e-13)


@pytest.mark.parametrize('kind', ['lorentzian', 'gaussian'])
def test_spectral_width_is_hwhm(kind):
    gamma = .7
    x, weights = roots_legendre(384)
    limit = 40/gamma if kind == 'lorentzian' else 12/gamma
    # Use symmetry with a separate causal panel; no nonsmooth cusp inside GL.
    t = (x+1)*limit/2;weights = weights*limit/2
    window = fourier_lineshape_window(t, kind=kind, hwhm=gamma)
    transform = 2*np.cos(np.array([0., gamma])[:, None]*t)@(weights*window)
    assert transform[1]/transform[0] == pytest.approx(.5, abs=2e-12)


@pytest.mark.parametrize('kwargs', [
    dict(kind='unknown', hwhm=1), dict(kind='gaussian', hwhm=-1),
    dict(kind='lorentzian', hwhm=np.nan), dict(kind='gaussian', hwhm=1j),
    dict(kind='gaussian', hwhm=[1]),
])
def test_invalid_line_shape_parameters(kwargs):
    with pytest.raises(ValueError):fourier_lineshape_window([0., 1.], **kwargs)


@pytest.mark.parametrize('times', [[0., np.inf], [0., np.nan], [0., 1j]])
def test_invalid_time_coordinates(times):
    with pytest.raises(ValueError):fourier_lineshape_window(times, kind='lorentzian', hwhm=1)
