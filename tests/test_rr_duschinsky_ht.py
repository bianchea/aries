"""Duschinsky rotation and Herzberg-Teller equivalence proofs.

Combined into one file to share model-building infrastructure.
"""
import numpy as np
from tests.helpers.projected_reference import explicit_response, projected_response, raman_model



def _build_duschinsky_model(n_modes=2, displacement=None, omega_g=None,
                            omega_e=None, J=None, mu_in=None, mu_out=None,
                            mu_in_grad=None, mu_out_grad=None):
    if omega_g is None:
        omega_g = np.linspace(0.8, 1.2, n_modes)
    if omega_e is None:
        omega_e = omega_g * np.linspace(1.05, 1.25, n_modes)
    if displacement is None:
        displacement = np.array([0.15, -0.10][:n_modes])
    if J is None:
        # Generate a nontrivial orthogonal rotation
        rng = np.random.default_rng(42)
        A = rng.normal(size=(n_modes, n_modes))
        Q, _ = np.linalg.qr(A)
        J = Q
    if mu_in is None:
        mu_in = np.array([1.0, 0.8, 0.6], dtype=complex)
    if mu_out is None:
        mu_out = np.array([0.7, 0.5, 0.3], dtype=complex)
    return raman_model(omega_g, omega_e, displacement, mu_in, mu_out, J, mu_in_grad, mu_out_grad)


def _eval_tensor(experiment, times):
    result = []
    for t in times:
        v = experiment.molecular_kernel.evaluate({"tau": float(t)})
        result.append(np.asarray(v[experiment.molecular_kernel.compiled_kernel.path.output.output_id], dtype=complex))
    return np.stack(result)


# ---- Duschinsky tests ----

class TestDuschinskyEquivalence:

    def test_hot_combination_with_ht_and_dense_duschinsky(self):
        """Initial mode placement survives HT and mixed-mode propagation."""
        model = _build_duschinsky_model(
            n_modes=2, displacement=np.array([0.15, -0.10]),
            mu_in_grad=np.array([[0.08, -0.03], [0.02, 0.05], [-0.04, 0.06]]),
            mu_out_grad=np.array([[-0.03, 0.07], [0.06, -0.02], [0.01, 0.04]]))
        initial, final = {"h": 1}, {"h": 1, "w": 1}
        times = np.linspace(0.01, 2.0, 12)

        explicit = _eval_tensor(explicit_response(model, {'h': 1, 'w': 1}, {'h': 1}),
            times)
        generic = _eval_tensor(projected_response(model, final, initial), times)
        np.testing.assert_allclose(generic, explicit, rtol=1e-12, atol=1e-12)

        from_ground = _eval_tensor(projected_response(model, final), times)
        assert not np.allclose(generic, from_ground, rtol=1e-8, atol=1e-10)

    def test_duschinsky_fundamental(self):
        """0→1 with orthogonal Duschinsky rotation."""
        model = _build_duschinsky_model(n_modes=2,
                                        displacement=np.array([0.15, -0.10]))
        q = {'h': 1}
        times = np.linspace(0.01, 5.0, 16)

        cur = _eval_tensor(explicit_response(model, {'h': 1}), times)
        gen = _eval_tensor(projected_response(model, q), times)

        assert cur.shape == gen.shape
        np.testing.assert_allclose(gen, cur, rtol=1e-12, atol=1e-12)

    def test_duschinsky_overtone(self):
        """0→2 with Duschinsky."""
        model = _build_duschinsky_model(n_modes=2,
                                        displacement=np.array([0.25, -0.15]))
        q = {'h': 2}
        times = np.linspace(0.01, 5.0, 16)

        cur = _eval_tensor(explicit_response(model, {'h': 2}), times)
        gen = _eval_tensor(projected_response(model, q), times)

        np.testing.assert_allclose(gen, cur, rtol=1e-12, atol=1e-12)

    def test_duschinsky_combination(self):
        """0→1k1l with Duschinsky + mode mixing."""
        model = _build_duschinsky_model(n_modes=2,
                                        displacement=np.array([0.15, -0.12]))
        q = {'h': 1, 'w': 1}
        times = np.linspace(0.01, 5.0, 16)

        cur = _eval_tensor(explicit_response(model, {'h': 1, 'w': 1}), times)
        gen = _eval_tensor(projected_response(model, q), times)

        np.testing.assert_allclose(gen, cur, rtol=1e-12, atol=1e-12)

    def test_duschinsky_rayleigh(self):
        """Rayleigh with Duschinsky — verifies the basis is correct."""
        model = _build_duschinsky_model(n_modes=2)
        q = {'h': 0}
        times = np.linspace(0.01, 5.0, 16)

        cur = _eval_tensor(explicit_response(model, {'h': 0}), times)
        gen = _eval_tensor(projected_response(model, q), times)

        np.testing.assert_allclose(gen, cur, rtol=1e-12, atol=1e-12)

    def test_nonorthogonal_j_uses_same_generic_rr_compilation(self):
        """Projected RR accepts a square invertible affine J without adapters."""

        J = np.array([[1.15, 0.25], [-0.08, 0.92]])
        model = _build_duschinsky_model(
            n_modes=2, J=J,
            displacement=np.array([0.15, -0.10]))
        times = np.linspace(0.03, 2.0, 8)
        declared = _eval_tensor(explicit_response(model, {'h': 1}), times)
        generated = _eval_tensor(projected_response(model, {'h': 1}), times)
        assert np.all(np.isfinite(declared))
        np.testing.assert_allclose(generated, declared, rtol=1e-12, atol=1e-12)

    def test_duschinsky_4mode(self):
        """4-mode Duschinsky, fundamental — stress test for mode mixing."""
        model = _build_duschinsky_model(n_modes=4,
                                        displacement=np.array([0.1, -0.08, 0.12, -0.05]))
        q = {'h': 1}
        times = np.linspace(0.01, 5.0, 16)

        cur = _eval_tensor(explicit_response(model, {'h': 1}), times)
        gen = _eval_tensor(projected_response(model, q), times)

        np.testing.assert_allclose(gen, cur, rtol=1e-12, atol=1e-12)


# ---- HT tests ----

class TestHTEquivalence:

    def _ht_model(self, displacement=0.30, in_grad=True, out_grad=True):
        """Build model with HT on selected operators."""
        dipole = np.array([1.0, 0.4, 0.25], dtype=complex)
        dipole_grad = np.array([[0.08, -0.03, 0.05]], dtype=complex).T
        mu_in_grad = dipole_grad if in_grad else None
        mu_out_grad = dipole_grad if out_grad else None
        return _build_duschinsky_model(
            n_modes=1, displacement=np.array([displacement]),
            omega_g=np.array([1.0]), omega_e=np.array([1.1]),
            J=np.eye(1), mu_in=dipole, mu_out=dipole,
            mu_in_grad=mu_in_grad, mu_out_grad=mu_out_grad)

    def test_ht_incoming_only(self):
        """HT on incoming transition dipole only."""
        model = self._ht_model(in_grad=True, out_grad=False)
        q = {'h': 1}
        times = np.linspace(0.01, 5.0, 16)

        cur = _eval_tensor(explicit_response(model, {'h': 1}), times)
        gen = _eval_tensor(projected_response(model, q), times)

        np.testing.assert_allclose(gen, cur, rtol=1e-12, atol=1e-12)

    def test_ht_outgoing_only(self):
        """HT on outgoing (readout) dipole only — joint polynomial test."""
        model = self._ht_model(in_grad=False, out_grad=True)
        q = {'h': 1}
        times = np.linspace(0.01, 5.0, 16)

        cur = _eval_tensor(explicit_response(model, {'h': 1}), times)
        gen = _eval_tensor(projected_response(model, q), times)

        np.testing.assert_allclose(gen, cur, rtol=1e-12, atol=1e-12)

    def test_ht_both_operators(self):
        """HT on both incoming and outgoing dipoles."""
        model = self._ht_model(in_grad=True, out_grad=True)
        q = {'h': 1}
        times = np.linspace(0.01, 5.0, 16)

        cur = _eval_tensor(explicit_response(model, {'h': 1}), times)
        gen = _eval_tensor(projected_response(model, q), times)

        np.testing.assert_allclose(gen, cur, rtol=1e-12, atol=1e-12)

    def test_ht_combination_band(self):
        """HT on both + combination band (two-mode system)."""
        n_modes = 2
        dipole = np.array([1.0, 0.4, 0.25], dtype=complex)
        dipole_grad = np.array([[0.08, -0.03], [-0.02, 0.07], [0.03, 0.01]], dtype=complex)
        model = _build_duschinsky_model(
            n_modes=n_modes,
            displacement=np.array([0.15, -0.12]),
            omega_g=np.array([1.0, 0.8]),
            omega_e=np.array([1.15, 0.95]),
            J=np.eye(n_modes),
            mu_in=dipole, mu_out=dipole,
            mu_in_grad=dipole_grad, mu_out_grad=dipole_grad)
        q = {'h': 1, 'w': 1}
        times = np.linspace(0.01, 5.0, 16)

        cur = _eval_tensor(explicit_response(model, {'h': 1, 'w': 1}), times)
        gen = _eval_tensor(projected_response(model, q), times)

        np.testing.assert_allclose(gen, cur, rtol=1e-12, atol=1e-12)

    def test_ht_duschinsky_mixed(self):
        """HT + Duschinsky + combination band — full complexity test."""
        n_modes = 2
        rng = np.random.default_rng(123)
        A = rng.normal(size=(n_modes, n_modes))
        Q, _ = np.linalg.qr(A)
        dipole = np.array([1.0, 0.7, 0.4], dtype=complex)
        dipole_grad = np.array([[0.06, 0.04], [-0.03, 0.08], [0.05, -0.02]], dtype=complex)

        model = _build_duschinsky_model(
            n_modes=n_modes, J=Q,
            displacement=np.array([0.15, -0.10]),
            omega_g=np.array([1.0, 0.85]),
            omega_e=np.array([1.20, 1.05]),
            mu_in=dipole, mu_out=dipole,
            mu_in_grad=dipole_grad, mu_out_grad=dipole_grad)
        q = {'h': 1, 'w': 1}
        times = np.linspace(0.01, 5.0, 16)

        cur = _eval_tensor(explicit_response(model, {'h': 1, 'w': 1}), times)
        gen = _eval_tensor(projected_response(model, q), times)

        np.testing.assert_allclose(gen, cur, rtol=1e-12, atol=1e-12)


def test_linear_ht_ground_state_moment():
    """Only levels 0 and 1 contribute for identical oscillators and linear dipoles."""
    mu = np.array([1., .4, .25])
    grad = np.array([.08, -.03, .05])
    model = raman_model([1.], [1.], [0.], mu, mu,
                        mu_in_grad=grad[:, None], mu_out_grad=grad[:, None])
    times = np.array([.1, .6, 1.2])
    expected = (np.exp(-.7j * times[:, None, None]) * np.outer(mu, mu)
                + .5 * np.exp(-1.7j * times[:, None, None]) * np.outer(grad, grad))
    np.testing.assert_allclose(_eval_tensor(projected_response(model, {}), times),
                               expected, rtol=1e-12, atol=1e-12)
