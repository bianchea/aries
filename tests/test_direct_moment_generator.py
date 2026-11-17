import os
import tempfile

import numpy as np
import pytest

from aries.direct_moment_generator import evaluate_dense_direct_property
from aries.direct_moment_generator import DenseMomentEvaluator
from aries.intermediates import get_intermediates, prepare_intermediate_constants
from aries.constants import cm_1_to_au
from aries.property_contractor import PropertyContractor
from aries.resonance_raman import ResonanceRaman
from tests.vibronic_helpers import state_from_standard_arrays


def _sample_dense_data(n_vib, n_time=1, seed=0):
    rng = np.random.default_rng(seed)
    C = rng.normal(size=(n_vib, n_vib, n_time)) + 1j * rng.normal(size=(n_vib, n_vib, n_time))
    D = rng.normal(size=(n_vib, n_vib, n_time)) + 1j * rng.normal(size=(n_vib, n_vib, n_time))
    C = 0.5 * (C + np.swapaxes(C, 0, 1))
    D = 0.5 * (D + np.swapaxes(D, 0, 1))
    J = rng.normal(size=(n_vib, n_vib))
    return {
        "J": J,
        "prefactor": rng.normal(size=(n_time,)) + 1j * rng.normal(size=(n_time,)),
        "eta": rng.normal(size=(n_vib, n_time)) + 1j * rng.normal(size=(n_vib, n_time)),
        "K": rng.normal(size=(n_vib,)),
        "identity": rng.normal(size=(n_vib,)),
        "sqrt_omega_s0": rng.random(size=(n_vib,)) + 0.5,
        "exp_omega": rng.normal(size=(n_vib, n_time)) + 1j * rng.normal(size=(n_vib, n_time)),
        "C_inv": C,
        "D_inv": D,
        "dip": rng.normal(size=(3,)) + 1j * rng.normal(size=(3,)),
        "ddip": rng.normal(size=(3, n_vib)) + 1j * rng.normal(size=(3, n_vib)),
    }


def _full_symbolic_property(initial, final, n_vib, n_time, data, do_HT):
    pytest.importorskip("symengine")
    with tempfile.TemporaryDirectory() as tmp:
        old_cwd = os.getcwd()
        os.chdir(tmp)
        try:
            equation = PropertyContractor(
                initial, final, n_threads=1
            ).get_equation("dipole", "dipole", include_ht=do_HT)
            return equation.evaluate(**data)
        finally:
            os.chdir(old_cwd)


def test_symbolic_equation_cache_reuses_only_matching_equations_across_time_grids():
    cache = {}
    pytest.importorskip("symengine")
    contractor = PropertyContractor((), (1,), n_threads=1, cache=cache)
    fc = contractor.get_equation("dipole", "dipole")
    assert contractor.get_equation("dipole", "dipole") is fc
    assert contractor.get_equation("dipole", "dipole", include_ht=True) is not fc
    assert contractor.get_equation("dipole", "dipole_c") is not fc
    assert len(cache) == 3

    for n_time in (1, 2):
        data = _sample_dense_data(3, n_time=n_time, seed=30 + n_time)
        symbolic = fc.evaluate(**data)[:, :, 0]
        uncached = _full_symbolic_property((), (1,), 3, n_time, data, False)
        np.testing.assert_allclose(
            symbolic, uncached[:, :, 0], rtol=1e-11, atol=1e-11
        )


def _assert_direct_matches_full(initial, final, mode_indices, do_HT, seed):
    n_vib = 3
    n_time = 1
    data = _sample_dense_data(n_vib, n_time=n_time, seed=seed)

    full = _full_symbolic_property(initial, final, n_vib, n_time, data, do_HT)
    direct = evaluate_dense_direct_property(
        initial,
        final,
        mode_indices,
        data,
        do_HT=do_HT,
    )[:, :, 0]
    full_slice = full[(slice(None), slice(None), *mode_indices)]

    np.testing.assert_allclose(direct, full_slice, rtol=1e-11, atol=1e-11)


def _assert_direct_time_sum_matches_full(initial, final, mode_indices, do_HT, seed):
    n_vib = 3
    n_time = 2
    data = _sample_dense_data(n_vib, n_time=n_time, seed=seed)

    full = _full_symbolic_property(initial, final, n_vib, n_time, data, do_HT)
    direct = evaluate_dense_direct_property(
        initial,
        final,
        mode_indices,
        data,
        do_HT=do_HT,
    ).sum(axis=2)
    full_slice = full[(slice(None), slice(None), *mode_indices)]

    np.testing.assert_allclose(direct, full_slice, rtol=1e-11, atol=1e-11)


def test_dense_direct_fc_one_mode_matches_full_symbolic_with_nonidentity_j():
    _assert_direct_matches_full(
        (),
        (1,),
        (2,),
        do_HT=False,
        seed=1,
    )


def test_dense_direct_ht_one_mode_matches_full_symbolic_with_nonidentity_j():
    _assert_direct_matches_full(
        (1,),
        (2,),
        (1,),
        do_HT=True,
        seed=2,
    )


def test_dense_direct_ht_two_mode_matches_full_symbolic_with_nonidentity_j():
    _assert_direct_matches_full(
        (1, 0),
        (2, 1),
        (2, 0),
        do_HT=True,
        seed=3,
    )


def test_dense_direct_ht_two_mode_time_sum_matches_full_symbolic():
    _assert_direct_time_sum_matches_full(
        (1, 0),
        (2, 1),
        (2, 0),
        do_HT=True,
        seed=4,
    )


def test_dense_direct_batched_fundamentals_match_assigned_evaluator():
    data = _sample_dense_data(4, n_time=3, seed=5)
    evaluator = DenseMomentEvaluator(data)
    batched = evaluator.evaluate_assignments((), (1,), np.arange(4), do_HT=True)

    for mode in range(4):
        assigned = evaluator.evaluate_property((), (1,), (mode,), do_HT=True)
        np.testing.assert_allclose(
            batched[:, :, mode, :],
            assigned,
            rtol=1e-11,
            atol=1e-11,
        )


def test_dense_direct_generic_batch_matches_assigned_evaluator():
    data = _sample_dense_data(5, n_time=2, seed=6)
    evaluator = DenseMomentEvaluator(data)
    assignments = np.array([(0, 1), (2, 4), (3, 0)])
    batched = evaluator.evaluate_batch((1, 0), (2, 1), assignments, do_HT=True, batch_size=2)
    unified = evaluator.evaluate_assignments(
        (1, 0),
        (2, 1),
        assignments,
        do_HT=True,
        batch_size=2,
    )

    np.testing.assert_allclose(unified, batched, rtol=1e-11, atol=1e-11)

    for idx, modes in enumerate(assignments):
        assigned = evaluator.evaluate_property((1, 0), (2, 1), tuple(modes), do_HT=True)
        np.testing.assert_allclose(
            batched[:, :, idx, :],
            assigned,
            rtol=1e-11,
            atol=1e-11,
        )


def test_dense_direct_combination_pairs_match_assigned_evaluator():
    data = _sample_dense_data(5, n_time=2, seed=7)
    evaluator = DenseMomentEvaluator(data)
    assignments = np.array([(0, 1), (2, 4), (3, 0)])
    batched = evaluator.evaluate_assignments((0, 0), (1, 1), assignments, do_HT=True)

    for idx, modes in enumerate(assignments):
        assigned = evaluator.evaluate_property((0, 0), (1, 1), tuple(modes), do_HT=True)
        np.testing.assert_allclose(
            batched[:, :, idx, :],
            assigned,
            rtol=1e-11,
            atol=1e-11,
        )


def test_dense_direct_integrated_combination_pairs_match_time_sum():
    data = _sample_dense_data(5, n_time=3, seed=8)
    evaluator = DenseMomentEvaluator(data)
    assignments = np.array([(0, 1), (2, 4), (3, 0)])
    integrated = evaluator.evaluate_assignments(
        (0, 0),
        (1, 1),
        assignments,
        do_HT=True,
        integrate_time=True,
    )
    batched = evaluator.evaluate_assignments(
        (0, 0),
        (1, 1),
        assignments,
        do_HT=True,
    ).sum(axis=3)

    np.testing.assert_allclose(integrated, batched, rtol=1e-11, atol=1e-11)


def test_dense_direct_derivative_method_matches_recursive_integrated():
    data = _sample_dense_data(5, n_time=3, seed=9)
    evaluator = DenseMomentEvaluator(data)
    assignments = np.array([(0, 1), (2, 4), (3, 0)])
    derivative = evaluator.evaluate_assignments(
        (1, 0),
        (2, 1),
        assignments,
        do_HT=True,
        integrate_time=True,
        moment_method="derivative",
    )
    recursive = evaluator.evaluate_assignments(
        (1, 0),
        (2, 1),
        assignments,
        do_HT=True,
        integrate_time=True,
        moment_method="recursive",
    )

    np.testing.assert_allclose(derivative, recursive, rtol=1e-11, atol=1e-11)

    derivative_fc = evaluator.evaluate_assignments(
        (1, 0),
        (2, 1),
        assignments,
        do_HT=False,
        integrate_time=True,
        moment_method="derivative",
    )
    recursive_fc = evaluator.evaluate_assignments(
        (1, 0),
        (2, 1),
        assignments,
        do_HT=False,
        integrate_time=True,
        moment_method="recursive",
    )

    np.testing.assert_allclose(derivative_fc, recursive_fc, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("method", ["dp", "generating", "derivative"])
def test_dense_direct_env_moment_methods_match_recursive_integrated(monkeypatch, method):
    data = _sample_dense_data(5, n_time=3, seed=10)
    evaluator = DenseMomentEvaluator(data)
    assignments = np.array([(0,), (2,), (4,)])

    monkeypatch.setenv("ARIES_DIRECT_MOMENT_METHOD", method)
    selected = evaluator.evaluate_assignments(
        (),
        (1,),
        assignments,
        do_HT=True,
        integrate_time=True,
    )
    recursive = evaluator.evaluate_assignments(
        (),
        (1,),
        assignments,
        do_HT=True,
        integrate_time=True,
        moment_method="recursive",
    )

    np.testing.assert_allclose(selected, recursive, rtol=1e-11, atol=1e-11)


def test_dense_direct_property_response_matches_finite_difference_fc():
    data = _sample_dense_data(3, n_time=2, seed=11)
    delta = _sample_dense_data(3, n_time=2, seed=12)
    for key in list(delta):
        if key not in {"prefactor", "eta", "C_inv", "D_inv"}:
            delta.pop(key, None)
    evaluator = DenseMomentEvaluator(data)
    analytic = evaluator.evaluate_property_response(
        (0, 0),
        (1, 1),
        (0, 2),
        delta,
        do_HT=False,
    )

    step = 1.0e-6
    plus = data.copy()
    minus = data.copy()
    for key, value in delta.items():
        plus[key] = data[key] + step * value
        minus[key] = data[key] - step * value
    fd = (
        DenseMomentEvaluator(plus).evaluate_property((0, 0), (1, 1), (0, 2), do_HT=False)
        - DenseMomentEvaluator(minus).evaluate_property((0, 0), (1, 1), (0, 2), do_HT=False)
    ) / (2.0 * step)

    np.testing.assert_allclose(analytic, fd, rtol=1e-6, atol=1e-8)


def test_dense_direct_fundamental_response_batch_matches_generic():
    data = _sample_dense_data(5, n_time=3, seed=15)
    delta = _sample_dense_data(5, n_time=3, seed=16)
    for key in list(delta):
        if key not in {"prefactor", "eta", "C_inv", "D_inv"}:
            delta.pop(key, None)
    evaluator = DenseMomentEvaluator(data)
    assignments = np.array([(0,), (2,), (4,)])

    batched = evaluator.evaluate_assignments_response(
        (0,),
        (1,),
        assignments,
        delta,
        do_HT=True,
        integrate_time=True,
    )
    generic = evaluator._evaluate_assignments_response_generic(
        (0,),
        (1,),
        assignments,
        delta,
        do_HT=True,
        integrate_time=True,
    )

    np.testing.assert_allclose(batched, generic, rtol=1e-11, atol=1e-11)


def test_dense_direct_property_response_matches_finite_difference_ht():
    data = _sample_dense_data(3, n_time=2, seed=13)
    delta = _sample_dense_data(3, n_time=2, seed=14)
    for key in list(delta):
        if key not in {"prefactor", "eta", "C_inv", "D_inv"}:
            delta.pop(key, None)
    evaluator = DenseMomentEvaluator(data)
    analytic = evaluator.evaluate_property_response(
        (1, 0),
        (2, 1),
        (1, 2),
        delta,
        do_HT=True,
    )

    step = 1.0e-6
    plus = data.copy()
    minus = data.copy()
    for key, value in delta.items():
        plus[key] = data[key] + step * value
        minus[key] = data[key] - step * value
    fd = (
        DenseMomentEvaluator(plus).evaluate_property((1, 0), (2, 1), (1, 2), do_HT=True)
        - DenseMomentEvaluator(minus).evaluate_property((1, 0), (2, 1), (1, 2), do_HT=True)
    ) / (2.0 * step)

    np.testing.assert_allclose(analytic, fd, rtol=1e-6, atol=1e-8)


def _small_rr_input_data():
    n_vib = 3
    return {
        "Duschinsky_matrix": np.array(
            [
                [0.98, 0.08, 0.02],
                [-0.07, 0.99, 0.04],
                [0.01, -0.05, 0.97],
            ]
        ),
        "Duschinsky_vector": np.array([0.03, -0.02, 0.01]),
        "zero_point_diff": 2.0 / 219474.63,
        "harmonic_energies_initial_state": np.array([900.0, 1200.0, 1600.0]) * cm_1_to_au,
        "harmonic_energies_target_state": np.array([880.0, 1180.0, 1580.0]) * cm_1_to_au,
        "transition_dipole": np.array([1.0, 0.2, -0.1]),
        "transition_dipole_harmonic_derivative": np.array(
            [
                [0.01, -0.02, 0.015],
                [0.005, 0.01, -0.004],
                [-0.006, 0.003, 0.008],
            ]
        ),
        "transition_magnetic_dipole": np.array([0.0, 1.0, 0.0]) * 1j,
        "transition_magnetic_dipole_derivative": np.zeros((3, n_vib), dtype=complex),
        "transition_quadrupole": np.zeros(6),
        "transition_quadrupole_derivative": np.zeros((6, n_vib)),
    }


def _small_rr(tmp_path, backend):
    return ResonanceRaman(
        do_optical_rotation=False,
        n_iter=8,
        integration_type="exponential",
        gamma=200,
        initial_state="1-0",
        final_state="2-1",
        temperature=None,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=True,
        incident_frequency=2.0,
        print_tensors=False,
        raman_backend=backend,
        out_filename=str(tmp_path / f"rr_{backend}.md"),
    )


def _single_mode_alpha_rr(tmp_path, *, integration_type, integration_density=10.0):
    rr = ResonanceRaman(
        do_optical_rotation=False,
        n_iter=16,
        integration_type=integration_type,
        integration_density=integration_density,
        gamma=200,
        initial_state="0",
        final_state="1",
        temperature=None,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=False,
        incident_frequency=25000.0,
        print_tensors=False,
        raman_backend="direct",
        out_filename=str(tmp_path / f"single_mode_{integration_type}_{integration_density}.md"),
    )
    rr.add_state(state_from_standard_arrays({
        "Duschinsky_matrix": np.eye(1),
        "Duschinsky_vector": np.array([0.16]),
        "zero_point_diff": 30000.0 * cm_1_to_au,
        "harmonic_energies_initial_state": np.array([1000.0]) * cm_1_to_au,
        "harmonic_energies_target_state": np.array([1030.0]) * cm_1_to_au,
        "transition_dipole": np.array([1.0, 0.3, -0.2], dtype=complex),
        "transition_dipole_harmonic_derivative": np.zeros((3, 1), dtype=complex),
        "transition_magnetic_dipole": np.zeros(3, dtype=complex),
        "transition_magnetic_dipole_derivative": np.zeros((3, 1), dtype=complex),
        "transition_quadrupole": np.zeros(6),
        "transition_quadrupole_derivative": np.zeros((6, 1)),
    }))
    return rr


def _single_mode_direct_alpha(rr):
    integrator = rr._make_integrator(tensor_eval_settings=rr.tensor_eval_settings)
    alpha = rr._integrate_direct_moment_assignments(
        [(0,)],
        (),
        (1,),
        rr.all_input_data[0],
        integrator,
    )[(0,)]
    return alpha, integrator.n_points


def _single_mode_quad_vec_alpha_reference(input_data):
    scipy_integrate = pytest.importorskip("scipy.integrate")
    constants = prepare_intermediate_constants(
        input_data["omega_initial"],
        input_data["omega_target"],
        input_data["J"],
        input_data["K"],
    )

    def integrand(time):
        if time == 0.0:
            time = 1.0e-14
        prefactor, eta, d_inv, c_inv, _ = get_intermediates(
            input_data["omega_initial"],
            input_data["omega_target"],
            input_data["energy_diff"],
            input_data["gamma"],
            input_data["J"],
            input_data["K"],
            time,
            0.0,
            constants,
        )
        data = input_data.copy()
        data["identity"] = np.ones_like(input_data["K"])
        data["prefactor"] = np.array([prefactor], dtype=np.complex128)
        data["eta"] = eta[:, np.newaxis]
        data["exp_omega"] = np.exp(
            1j * input_data["omega_initial"] * time
        )[:, np.newaxis]
        data["D_inv"] = d_inv[:, :, np.newaxis]
        data["C_inv"] = c_inv[:, :, np.newaxis]
        alpha = DenseMomentEvaluator(data).evaluate_assignments(
            (),
            (1,),
            [(0,)],
            do_HT=False,
            integrate_time=True,
        )[:, :, 0]
        return (np.exp(-input_data["gamma"] * time) * alpha).reshape(-1)

    alpha, _ = scipy_integrate.quad_vec(
        integrand,
        0.0,
        np.inf,
        epsabs=1.0e-10,
        epsrel=1.0e-10,
        limit=300,
    )
    return alpha.reshape(3, 3)


def test_nonorthogonal_duschinsky_direct_fc_closure_is_normalized():
    """The generic Gaussian wavepacket prefactor includes its coordinate Jacobian."""
    omega_initial = np.array([0.004])
    omega_target = np.array([0.005])
    J = np.array([[0.83]])
    K = np.array([0.12])
    time = 37.0
    prefactor, eta, d_inv, c_inv, _ = get_intermediates(
        omega_initial,
        omega_target,
        0.0,
        0.0,
        J,
        K,
        time,
        0.0,
        prepare_intermediate_constants(omega_initial, omega_target, J, K),
    )
    data = {
        "prefactor": np.array([prefactor]),
        "eta": eta[:, np.newaxis],
        "K": K,
        "identity": np.ones(1),
        "sqrt_omega_s0": np.sqrt(omega_initial),
        "exp_omega": np.exp(1j * omega_initial * time)[:, np.newaxis],
        "C_inv": c_inv[:, :, np.newaxis],
        "D_inv": d_inv[:, :, np.newaxis],
        "dip": np.array([1.0, 0.0, 0.0]),
        "ddip": np.zeros((3, 1)),
    }
    evaluator = DenseMomentEvaluator(data)
    closure = 0.0
    for quanta in range(13):
        final_state = () if quanta == 0 else (quanta,)
        assignments = (
            np.empty((1, 0), dtype=int)
            if quanta == 0
            else np.array([[0]])
        )
        amplitude = evaluator.evaluate_assignments(
            (),
            final_state,
            assignments,
            do_HT=False,
            integrate_time=False,
        )[0, 0, 0, 0]
        closure += abs(amplitude) ** 2

    np.testing.assert_allclose(closure, 1.0, rtol=0.0, atol=1e-10)


def test_intermediate_can_omit_coordinate_jacobian_for_rr_convention():
    omega_initial = np.array([0.004])
    omega_target = np.array([0.005])
    J = np.array([[0.83]])
    K = np.array([0.12])
    constants = prepare_intermediate_constants(omega_initial, omega_target, J, K)
    args = (omega_initial, omega_target, 0.0, 0.0, J, K, 37.0, 0.0, constants)

    with_jacobian = get_intermediates(*args)[0]
    without_jacobian = get_intermediates(
        *args, include_coordinate_jacobian=False
    )[0]

    np.testing.assert_allclose(
        with_jacobian / without_jacobian,
        abs(np.linalg.det(J)),
        rtol=1e-13,
        atol=1e-13,
    )


def test_sinh_integrator_single_mode_alpha_converges_with_density(tmp_path):
    coarse = _single_mode_alpha_rr(
        tmp_path,
        integration_type="sinh",
        integration_density=8.0,
    )
    fine = _single_mode_alpha_rr(
        tmp_path,
        integration_type="sinh",
        integration_density=16.0,
    )
    try:
        reference = _single_mode_quad_vec_alpha_reference(fine.all_input_data[0])
        coarse_alpha, coarse_points = _single_mode_direct_alpha(coarse)
        fine_alpha, fine_points = _single_mode_direct_alpha(fine)
    finally:
        coarse.close()
        fine.close()

    reference_norm = np.linalg.norm(reference)
    coarse_error = np.linalg.norm(coarse_alpha - reference) / reference_norm
    fine_error = np.linalg.norm(fine_alpha - reference) / reference_norm

    assert fine_points > coarse_points
    assert fine_error < 0.002
    assert fine_error < coarse_error / 100.0


def test_direct_backend_generic_batch_matches_symbolic_backend(tmp_path):
    pytest.importorskip("symengine")
    input_data = _small_rr_input_data()

    symbolic = _small_rr(tmp_path, "symbolic")
    direct = _small_rr(tmp_path, "direct")
    try:
        symbolic.add_state(state_from_standard_arrays(input_data))
        direct.add_state(state_from_standard_arrays(input_data))
        symbolic_transitions = symbolic.run()["resonance_Raman_transitions"]
        direct_transitions = direct.run()["resonance_Raman_transitions"]
    finally:
        symbolic.close()
        direct.close()

    np.testing.assert_allclose(direct_transitions["frequency"], symbolic_transitions["frequency"])
    np.testing.assert_allclose(
        direct_transitions["intensity"],
        symbolic_transitions["intensity"],
        rtol=1e-10,
        atol=1e-18,
    )
