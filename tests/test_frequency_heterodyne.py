import numpy as np
from scipy.integrate import trapezoid
import pytest

from aries.optical_math import emitted_field, heterodyne_cross_term, signed_intensity_change
from aries.temporal.transforms import fourier_axis


def test_frequency_heterodyne_factor_placement_and_sign():
    omega = np.asarray([2.0])
    polarization = np.asarray([-1j])
    emitted = emitted_field(polarization, omega)
    np.testing.assert_allclose(emitted, [2.0])
    cross = heterodyne_cross_term(np.asarray([3+0j]), emitted)
    np.testing.assert_allclose(cross, [6.0])
    np.testing.assert_allclose(signed_intensity_change(cross), [12.0])


def test_transform_uses_positive_i_omega_t_without_window():
    time = np.linspace(-2, 2, 4001)
    frequency = np.asarray([1.25])
    value = np.exp(-time*time)*np.exp(-1j*frequency[0]*time)
    transformed = fourier_axis(value, time, frequency)
    np.testing.assert_allclose(
        transformed, [trapezoid(np.exp(-time*time), time)],
        rtol=2e-13, atol=2e-13)


def test_negative_propagation_constant_fails_closed():
    with pytest.raises(ValueError):
        emitted_field([1], [1], positive_propagation_constant=-1)
