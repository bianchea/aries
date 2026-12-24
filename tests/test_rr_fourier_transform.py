"""One-sided Fourier transform equivalence and excitation profile tests."""
import numpy as np
from scipy.integrate import trapezoid
from tests.helpers.projected_reference import explicit_response, projected_response, raman_model

from tests.helpers.references.one_sided_fourier import one_sided_fourier


def _make_model(displacement=0.15):
    mu = [1., .8, .6]
    return raman_model([1.], [1.1], [displacement], mu, mu)


def _eval_tensor(experiment, times):
    result = []
    for t in times:
        v = experiment.molecular_kernel.evaluate({"tau": float(t)})
        result.append(np.asarray(v[experiment.molecular_kernel.compiled_kernel.path.output.output_id], dtype=complex))
    return np.stack(result)


def _trapezoid_transform(kernel, times, incident, damping):
    """Integrate the explicit graph directly with the trapezoidal rule."""
    raw = kernel.evaluate_grid({"tau": times})
    alpha_t = np.asarray(raw["alpha"], dtype=complex)
    weight = np.exp((1j * incident - damping) * times)
    weight = weight.reshape((-1,) + (1,) * (alpha_t.ndim - 1))
    return trapezoid(weight * alpha_t, times, axis=0)


class TestOneSidedFourierEquivalence:

    def test_transform_rayleigh_matches_trapezoid(self):
        model = _make_model(displacement=0.0)
        q = {'h': 0}
        times = np.linspace(0.01, 5.0, 256)
        incident = 1.2
        damping = 0.3

        cur_exp = explicit_response(model, {'h': 0})
        cur_alpha = _trapezoid_transform(cur_exp.molecular_kernel, times, incident, damping)

        gen_exp = projected_response(model, q)
        gen_t = _eval_tensor(gen_exp, times)
        gen_alpha = one_sided_fourier(gen_t, times, incident, sign=+1, damping=damping)

        np.testing.assert_allclose(gen_alpha, cur_alpha, rtol=1e-12, atol=1e-12)

    def test_transform_fundamental_matches_trapezoid(self):
        model = _make_model(displacement=0.30)
        q = {'h': 1}
        times = np.linspace(0.01, 5.0, 256)
        incident = 1.2
        damping = 0.3

        cur_exp = explicit_response(model, {'h': 1})
        cur_alpha = _trapezoid_transform(cur_exp.molecular_kernel, times, incident, damping)

        gen_exp = projected_response(model, q)
        gen_t = _eval_tensor(gen_exp, times)
        gen_alpha = one_sided_fourier(gen_t, times, incident, sign=+1, damping=damping)

        np.testing.assert_allclose(gen_alpha, cur_alpha, rtol=1e-12, atol=1e-12)

    def test_transform_overtone_matches_trapezoid(self):
        model = _make_model(displacement=0.30)
        q = {'h': 2}
        times = np.linspace(0.01, 5.0, 256)
        incident = 1.2
        damping = 0.3

        cur_exp = explicit_response(model, {'h': 2})
        cur_alpha = _trapezoid_transform(cur_exp.molecular_kernel, times, incident, damping)

        gen_exp = projected_response(model, q)
        gen_t = _eval_tensor(gen_exp, times)
        gen_alpha = one_sided_fourier(gen_t, times, incident, sign=+1, damping=damping)

        np.testing.assert_allclose(gen_alpha, cur_alpha, rtol=1e-12, atol=1e-12)

    def test_excitation_profile_rayleigh(self):
        """Compare full excitation profile for Rayleigh."""
        model = _make_model(displacement=0.0)
        q = {'h': 0}
        times = np.linspace(0.01, 5.0, 256)
        damping = 0.3
        frequencies = np.linspace(0.5, 2.0, 16)

        cur_exp = explicit_response(model, {'h': 0})

        gen_exp = projected_response(model, q)
        gen_t = _eval_tensor(gen_exp, times)

        for w in frequencies:
            cur_a = _trapezoid_transform(cur_exp.molecular_kernel, times, w, damping)
            gen_a = one_sided_fourier(gen_t, times, w, sign=+1, damping=damping)
            np.testing.assert_allclose(gen_a, cur_a, rtol=1e-12, atol=1e-12)

    def test_excitation_profile_fundamental(self):
        """Compare full excitation profile for fundamental."""
        model = _make_model(displacement=0.30)
        q = {'h': 1}
        times = np.linspace(0.01, 5.0, 256)
        damping = 0.3
        frequencies = np.linspace(0.5, 2.0, 16)

        cur_exp = explicit_response(model, {'h': 1})

        gen_exp = projected_response(model, q)
        gen_t = _eval_tensor(gen_exp, times)

        max_diff = 0.0
        worst_freq = 0.0
        for w in frequencies:
            cur_a = _trapezoid_transform(cur_exp.molecular_kernel, times, w, damping)
            gen_a = one_sided_fourier(gen_t, times, w, sign=+1, damping=damping)
            diff = np.max(np.abs(cur_a - gen_a))
            if diff > max_diff:
                max_diff = diff
                worst_freq = w
            np.testing.assert_allclose(gen_a, cur_a, rtol=1e-12, atol=1e-12)

        print(f"  Excitation profile max diff: {max_diff:.2e} at ω={worst_freq:.4f}")

    def test_vectorized_frequency_grid(self):
        """one_sided_fourier with a frequency array returns correct shape."""
        model = _make_model(displacement=0.0)
        q = {'h': 0}
        times = np.linspace(0.01, 5.0, 256)
        frequencies = np.linspace(0.5, 2.0, 16)

        gen_exp = projected_response(model, q)
        gen_t = _eval_tensor(gen_exp, times)

        gen_a_grid = one_sided_fourier(gen_t, times, frequencies, sign=+1, damping=0.3)
        assert gen_a_grid.shape == (16, 3, 3)
        assert gen_a_grid.dtype == complex

        # Compare with scalar loop
        for i, w in enumerate(frequencies):
            gen_a = one_sided_fourier(gen_t, times, w, sign=+1, damping=0.3)
            np.testing.assert_allclose(gen_a_grid[i], gen_a, rtol=1e-12, atol=1e-12)
