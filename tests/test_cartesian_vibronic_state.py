import numpy as np
import pytest
import aries.vibrational.cartesian as cartesian
from aries.constants import amu_to_au, cm_1_to_au
from aries.geometry import rotate_quadrupole
from aries.resonance_raman import ResonanceRaman
from aries.tensor_eval_settings import TensorEvalSettings
from aries.vibrational.cartesian import build_cartesian_vibronic_state


def test_cartesian_state_uses_absolute_frequencies_for_zero_point_shift(tmp_path):
    rr = ResonanceRaman(
        do_optical_rotation=False,
        n_iter=8,
        integration_type="exponential",
        gamma=100,
        initial_state="0",
        final_state="1",
        temperature=None,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=False,
        incident_frequency=12000.0,
        print_tensors=False,
        out_filename=str(tmp_path / "out.md"),
        n_threads=1,
        tensor_eval_settings=TensorEvalSettings(),
    )

    excitation_energy = 20000.0 * cm_1_to_au
    rr.add_state(build_cartesian_vibronic_state(
        coords_initial=np.zeros((3, 1)),
        coords_target=np.zeros((3, 1)),
        masses=np.array([1.0]),
        L_initial=np.array([[1.0], [0.0], [0.0]]),
        freqs_initial=np.array([1000.0]),
        excitation_energy=excitation_energy,
        transition_dipole=np.array([1.0, 0.0, 0.0]),
        transition_dipole_harmonic_derivative=None,
        transition_magnetic_dipole=np.zeros(3, dtype=complex),
        transition_magnetic_dipole_derivative=None,
        transition_quadrupole=np.zeros(6),
        transition_quadrupole_derivative=None,
        gradient_target=np.zeros((3, 1)),
        L_target=np.array([[1.0], [0.0], [0.0]]),
        freqs_target=np.array([-500.0]),
        freqs_in_cm=True,
        transition_dipole_cart_derivative=np.zeros((3, 3)),
        transition_magnetic_dipole_cart_derivative=None,
        transition_quadrupole_cart_derivative=None,
        optical_activity=rr.do_optical_rotation,
    ))

    input_data = rr.all_input_data[0]
    zero_point_diff = float(
        input_data["incident_frequency_au"]
        + input_data["energy_diff"]
        + 0.5 * np.sum(input_data["omega_target"])
    )
    expected = excitation_energy - 0.5 * (1000.0 - 500.0) * cm_1_to_au

    assert np.isclose(zero_point_diff, expected)
    rr.close()


def _make_rr(tmp_path, *, optical_rotation=False):
    return ResonanceRaman(
        do_optical_rotation=optical_rotation,
        n_iter=8,
        integration_type="exponential",
        gamma=100,
        initial_state="0",
        final_state="1",
        temperature=None,
        temperature_order=None,
        temperature_min_percentage=None,
        vibrational_progression=None,
        HT=True,
        incident_frequency=12000.0,
        print_tensors=False,
        out_filename=str(tmp_path / "out.md"),
        n_threads=1,
        tensor_eval_settings=TensorEvalSettings(),
    )


def _quadratic_cartesian_state(
    monkeypatch,
    *,
    same_geometry,
    target_force_field,
    gradient_initial=None,
    gradient_target=None,
    include_ht=False,
):
    monkeypatch.setattr(cartesian, "inertia_axes", lambda coords, masses: np.eye(3))
    monkeypatch.setattr(
        cartesian,
        "superpose",
        lambda reference, target, masses: (np.eye(3), np.zeros(3)),
    )
    masses = np.array([1.0, 2.0])
    mass_sqrt = np.repeat(np.sqrt(masses * amu_to_au), 3)
    L_initial = np.eye(6)[:, [0, 4]]
    angle = 0.31
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    L_target = L_initial @ rotation if target_force_field else None
    omega_i = np.array([0.4, 0.6])
    omega_f = np.array([0.35, 0.55]) if target_force_field else omega_i
    coords_initial = np.zeros((3, 2))
    coords_target = np.zeros_like(coords_initial)
    if not same_geometry:
        coords_target[0, 0] = 0.2 / mass_sqrt[0]

    def cart_gradient(g, modes):
        if g is None:
            return None
        return mass_sqrt * (modes @ np.asarray(g, dtype=float))

    initial_cart_gradient = cart_gradient(gradient_initial, L_initial)
    target_cart_gradient = cart_gradient(
        gradient_target, L_target if target_force_field else L_initial
    )
    dipole = np.array([0.8, -0.1, 0.3])
    dipole_derivative = np.array([[0.02, -0.01], [0.01, 0.03], [-0.02, 0.015]])
    state = build_cartesian_vibronic_state(
        coords_initial,
        coords_target,
        masses,
        L_initial,
        omega_i,
        0.12,
        dipole,
        dipole_derivative,
        np.zeros(3, dtype=complex),
        np.zeros((3, 2), dtype=complex),
        np.zeros(6),
        np.zeros((6, 2)),
        include_ht=include_ht,
        gradient_initial=initial_cart_gradient,
        gradient_target=target_cart_gradient,
        L_target=L_target,
        freqs_target=omega_f if target_force_field else None,
        freqs_in_cm=False,
    )
    J0 = L_initial.T @ L_target if target_force_field else np.eye(2)
    K0 = np.array([0.2 if not same_geometry else 0.0, 0.0])
    gi = np.zeros(2) if gradient_initial is None else np.asarray(gradient_initial)
    gf = np.zeros(2) if gradient_target is None else np.asarray(gradient_target)
    return state, J0, K0, gi, gf, omega_i, omega_f


def test_cartesian_endpoint_data_recenter_general_quadratic_models(monkeypatch):
    cases = [
        (True, False, None, [0.01, 0.0]),
        (True, True, None, [0.01, 0.0]),
        (False, False, None, None),
        (False, True, None, None),
        (False, True, None, [0.01, -0.02]),
        (False, False, None, [0.01, -0.02]),
        (True, True, [0.02, 0.0], None),
    ]
    for same, target_force, gi, gf in cases:
        state, J0, K0, gi_q, gf_q, omega_i, omega_f = _quadratic_cartesian_state(
            monkeypatch,
            same_geometry=same,
            target_force_field=target_force,
            gradient_initial=gi,
            gradient_target=gf,
        )
        from aries.vibrational.harmonic import (
            harmonic_relaxation_energy,
            harmonic_stationary_shift,
        )

        di = harmonic_stationary_shift(omega_i, gi_q)
        df = harmonic_stationary_shift(omega_f, gf_q)
        np.testing.assert_allclose(state.transform.J, J0, atol=1e-14)
        np.testing.assert_allclose(state.transform.K, K0 + J0 @ df - di, atol=1e-12)
        expected_energy = (
            0.12
            + harmonic_relaxation_energy(omega_f, gf_q)
            - harmonic_relaxation_energy(omega_i, gi_q)
            - 0.5 * np.sum(np.abs(omega_i))
            + 0.5 * np.sum(np.abs(omega_f))
        )
        np.testing.assert_allclose(state.energy_diff, expected_energy)


def test_cartesian_diagnostics_report_aligned_geometry_gradient_and_unit_metric(
    monkeypatch,
):
    monkeypatch.setattr(cartesian, "inertia_axes", lambda coords, masses: np.eye(3))
    monkeypatch.setattr(
        cartesian, "superpose", lambda reference, target, masses: (np.eye(3), np.zeros(3))
    )
    gradient_i = np.array([[3e-5, 0.0], [4e-5, 0.0], [0.0, 2e-5]])
    gradient_f = np.array([[1e-5, 0.0], [0.0, 0.0], [0.0, 6e-5]])
    state = build_cartesian_vibronic_state(
        np.zeros((3, 2)),
        np.array([[0.03, 0.0], [0.0, 0.0], [0.0, 0.0]]),
        np.array([1.0, 2.0]),
        np.eye(6)[:, [0, 4]],
        np.array([0.4, 0.6]),
        0.12,
        np.ones(3),
        None,
        np.zeros(3),
        None,
        np.zeros(6),
        None,
        gradient_initial=gradient_i,
        gradient_target=gradient_f,
        L_target=np.eye(6)[:, [0, 4]],
        freqs_target=np.array([0.4, 0.6]),
        freqs_in_cm=False,
    )
    assert state.diagnostics.maximum_geometry_displacement == pytest.approx(0.03)
    assert state.diagnostics.maximum_gradient == pytest.approx(6e-5)
    assert state.diagnostics.minimum_metric_eigenvalue == 1.0
    assert state.diagnostics.maximum_metric_eigenvalue == 1.0
    assert set(state.metadata) == {"source"}


def test_shared_force_field_same_geometry_uses_target_stationary_shift(monkeypatch):
    state, _, _, _, gf, omega_i, _ = _quadratic_cartesian_state(
        monkeypatch,
        same_geometry=True,
        target_force_field=False,
        gradient_target=[0.01, -0.02],
    )
    np.testing.assert_allclose(
        state.transform.K, -gf / omega_i**2, rtol=1e-13, atol=1e-14
    )


def test_target_force_field_same_geometry_uses_target_stationary_shift(monkeypatch):
    state, J0, _, _, gf, _, omega_f = _quadratic_cartesian_state(
        monkeypatch,
        same_geometry=True,
        target_force_field=True,
        gradient_target=[0.01, -0.02],
    )
    np.testing.assert_allclose(state.transform.K, J0 @ (-gf / omega_f**2))


def test_property_is_recentered_only_when_ht_is_enabled(monkeypatch):
    ht_state, _, _, _, gf, omega_i, _ = _quadratic_cartesian_state(
        monkeypatch,
        same_geometry=True,
        target_force_field=False,
        gradient_target=[0.01, -0.02],
        include_ht=True,
    )
    no_ht_state, *_ = _quadratic_cartesian_state(
        monkeypatch,
        same_geometry=True,
        target_force_field=False,
        gradient_target=[0.01, -0.02],
        include_ht=False,
    )
    d_f = -gf / omega_i**2
    raw_dipole_derivative = np.array(
        [[0.02, -0.01], [0.01, 0.03], [-0.02, 0.015]]
    )
    np.testing.assert_allclose(
        ht_state.properties.dipole,
        np.array([0.8, -0.1, 0.3]) + raw_dipole_derivative @ d_f,
    )
    np.testing.assert_allclose(
        ht_state.properties.dipole_derivative, raw_dipole_derivative
    )
    np.testing.assert_array_equal(no_ht_state.properties.dipole, [0.8, -0.1, 0.3])
    np.testing.assert_array_equal(no_ht_state.properties.dipole_derivative, 0.0)


def test_small_supplied_gradient_is_used_without_a_reporting_threshold(monkeypatch):
    monkeypatch.setattr(cartesian, "inertia_axes", lambda coords, masses: np.eye(3))
    monkeypatch.setattr(
        cartesian, "superpose", lambda reference, target, masses: (np.eye(3), np.zeros(3))
    )

    def build(gradient_value):
        return build_cartesian_vibronic_state(
            np.zeros((3, 2)),
            np.array([[0.2, 0.0], [0.0, 0.0], [0.0, 0.0]]),
            [1.0, 1.0],
            np.eye(6)[:, [0]],
            [0.4],
            0.12,
            [0.8, -0.1, 0.3],
            None,
            np.zeros(3),
            None,
            np.zeros(6),
            None,
            gradient_target=np.array([[gradient_value, 0.0], [0.0, 0.0], [0.0, 0.0]]),
            L_target=np.eye(6)[:, [0]],
            freqs_target=[0.35],
            freqs_in_cm=False,
        )

    near_stationary = build(0.5e-6)
    nonstationary = build(1.5e-6)
    assert np.linalg.norm(near_stationary.transform.K) > 0.0
    geometric_shift = np.array([0.2 * np.sqrt(amu_to_au)])
    np.testing.assert_allclose(
        nonstationary.transform.K - geometric_shift,
        3.0 * (near_stationary.transform.K - geometric_shift),
    )


def test_cartesian_state_is_invariant_to_target_rigid_motion(tmp_path):
    from tests.test_harmonic_transform import make_rr

    rng = np.random.default_rng(701)
    coords_initial = np.array(
        [[0.0, 1.0, 0.2], [0.0, 0.1, 1.1], [0.0, 0.3, 0.2]]
    )
    coords_target = coords_initial + np.array(
        [[0.02, -0.01, 0.03], [0.01, 0.02, -0.01], [-0.02, 0.01, 0.015]]
    )
    masses = np.ones(3)
    modes = np.eye(9)
    freqs_i = np.linspace(0.012, 0.020, 9)
    freqs_f = np.linspace(0.013, 0.021, 9)
    gradient_i = rng.normal(size=9) * 1e-5
    gradient_f = rng.normal(size=9) * 1e-5
    dipole = np.array([0.7, -0.2, 0.4])
    dipole_derivative = rng.normal(size=(3, 9)) * 1e-3
    magnetic = np.array([0.1j, 0.2 + 0.1j, -0.3j])
    magnetic_derivative = rng.normal(size=(3, 9)) * 1e-3j
    quadrupole = np.array([0.2, -0.1, 0.05, 0.03, -0.04, 0.08])
    quadrupole_derivative = rng.normal(size=(6, 9)) * 1e-3

    def prepare(target_coords, target_modes, target_gradient, mu, dmu, mdip, dmdip, quad, dquad):
        return build_cartesian_vibronic_state(
            coords_initial,
            target_coords,
            masses,
            modes,
            freqs_i,
            0.08,
            mu,
            None,
            mdip,
            None,
            quad,
            None,
            include_ht=True,
            optical_activity=True,
            gradient_initial=gradient_i,
            gradient_target=target_gradient,
            L_target=target_modes,
            freqs_target=freqs_f,
            freqs_in_cm=False,
            transition_dipole_cart_derivative=dmu,
            transition_magnetic_dipole_cart_derivative=dmdip,
            transition_quadrupole_cart_derivative=dquad,
        )

    state_a = prepare(
        coords_target, modes, gradient_f, dipole, dipole_derivative,
        magnetic, magnetic_derivative, quadrupole, quadrupole_derivative,
    )

    angle = 0.63
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    T = np.kron(np.eye(3), rotation)
    Q_rotation = np.column_stack(
        [rotate_quadrupole(rotation, np.eye(6)[:, i]) for i in range(6)]
    )
    translation = np.array([1.4, -0.8, 0.5])
    state_b = prepare(
        rotation @ coords_target + translation[:, None],
        T @ modes,
        T @ gradient_f,
        rotation @ dipole,
        rotation @ dipole_derivative @ T.T,
        rotation @ magnetic,
        rotation @ magnetic_derivative @ T.T,
        rotate_quadrupole(rotation, quadrupole),
        Q_rotation @ quadrupole_derivative @ T.T,
    )

    for name in ("omega_initial", "omega_target", "J", "K"):
        np.testing.assert_allclose(
            getattr(state_a.transform, name), getattr(state_b.transform, name),
            rtol=2e-8, atol=2e-10, err_msg=name,
        )
    for name in (
        "dipole", "dipole_derivative", "magnetic_dipole",
        "magnetic_dipole_derivative", "quadrupole", "quadrupole_derivative",
    ):
        np.testing.assert_allclose(
            getattr(state_a.properties, name), getattr(state_b.properties, name),
            rtol=2e-8, atol=2e-10, err_msg=name,
        )
    assert state_a.energy_diff == pytest.approx(state_b.energy_diff, abs=1e-12)
    assert state_a.diagnostics.maximum_geometry_displacement == pytest.approx(
        state_b.diagnostics.maximum_geometry_displacement, abs=1e-12
    )
    assert state_a.diagnostics.maximum_gradient == pytest.approx(
        state_b.diagnostics.maximum_gradient, rel=2e-8, abs=1e-12
    )
    assert state_a.diagnostics.maximum_geometry_displacement == pytest.approx(
        state_b.diagnostics.maximum_geometry_displacement, abs=1e-12
    )
    assert state_a.diagnostics.maximum_gradient == pytest.approx(
        state_b.diagnostics.maximum_gradient, rel=2e-8, abs=1e-12
    )
    assert state_a.diagnostics.minimum_metric_eigenvalue == 1.0
    assert state_b.diagnostics.maximum_metric_eigenvalue == 1.0

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    rr_a = make_rr(tmp_path / "a", ht=True, optical_rotation=True)
    rr_b = make_rr(tmp_path / "b", ht=True, optical_rotation=True)
    try:
        rr_a.add_state(state_a)
        rr_b.add_state(state_b)
        transitions_a = rr_a.run()["resonance_Raman_transitions"]
        transitions_b = rr_b.run()["resonance_Raman_transitions"]
        np.testing.assert_allclose(transitions_a["frequency"], transitions_b["frequency"])
        np.testing.assert_allclose(
            transitions_a["intensity"], transitions_b["intensity"],
            rtol=2e-8, atol=1e-16,
        )
    finally:
        rr_a.close()
        rr_b.close()


def _run_simple_ht_case(tmp_path, monkeypatch, *, optical_rotation):
    monkeypatch.setattr(cartesian, "inertia_axes", lambda coords, masses: np.eye(3))
    monkeypatch.setattr(
        cartesian,
        "superpose",
        lambda reference, target, masses: (np.eye(3), np.zeros(3)),
    )

    rr = _make_rr(tmp_path, optical_rotation=optical_rotation)
    rr.add_state(build_cartesian_vibronic_state(
        coords_initial=np.zeros((3, 1)),
        coords_target=np.zeros((3, 1)),
        masses=np.array([1.0]),
        L_initial=np.array([[1.0], [0.0], [0.0]]),
        freqs_initial=np.array([1000.0]),
        excitation_energy=20000.0 * cm_1_to_au,
        transition_dipole=np.array([1.0, 0.0, 0.0]),
        transition_dipole_harmonic_derivative=None,
        transition_magnetic_dipole=np.zeros(3, dtype=complex),
        transition_magnetic_dipole_derivative=np.zeros((3, 1), dtype=complex),
        transition_quadrupole=np.zeros(6),
        transition_quadrupole_derivative=np.zeros((6, 1)),
        include_ht=True,
        gradient_target=np.zeros((3, 1)),
        L_target=np.array([[1.0], [0.0], [0.0]]),
        freqs_target=np.array([1000.0]),
        freqs_in_cm=True,
        transition_dipole_cart_derivative=np.array(
            [[10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        ),
        transition_magnetic_dipole_cart_derivative=np.zeros((3, 3), dtype=complex),
        transition_quadrupole_cart_derivative=np.zeros((6, 3)),
        optical_activity=rr.do_optical_rotation,
    ))
    input_data = rr.all_input_data[0].copy()
    rr.close()
    return input_data


def test_cartesian_producer_uses_target_frame_transition_dipole_derivatives(
    tmp_path,
    monkeypatch,
):
    input_data = _run_simple_ht_case(
        tmp_path,
        monkeypatch,
        optical_rotation=False,
    )

    expected = 10.0 / np.sqrt(amu_to_au)
    np.testing.assert_allclose(input_data["dip"], np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(input_data["ddip"][:, 0], np.array([expected, 0.0, 0.0]))


def test_cartesian_producer_keeps_transition_derivative_source_for_rroa(
    tmp_path,
    monkeypatch,
):
    input_data = _run_simple_ht_case(
        tmp_path,
        monkeypatch,
        optical_rotation=True,
    )

    expected = 10.0 / np.sqrt(amu_to_au)
    np.testing.assert_allclose(input_data["dip"], np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(input_data["ddip"][:, 0], np.array([expected, 0.0, 0.0]))


def test_cartesian_ah_gap_correction_matches_harmonic_restoring_force(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(cartesian, "inertia_axes", lambda coords, masses: np.eye(3))
    monkeypatch.setattr(
        cartesian, "superpose", lambda reference, target, masses: (np.eye(3), np.zeros(3))
    )
    angle = 0.31
    Li = np.eye(6)[:, [0, 4]]
    Lf = np.eye(6)[:, [0, 4]] @ np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    masses = np.array([1.0, 2.0])
    coords_i = np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    coords_f = np.array([[0.15, 1.18], [0.04, -0.08], [0.02, 0.07]])
    omega_i = np.array([0.04, 0.06])
    omega_f = np.array([0.045, 0.055])
    dipole = np.array([0.8, -0.1, 0.3])
    cart_derivative = np.arange(18, dtype=float).reshape(3, 6) * 1e-3
    state = build_cartesian_vibronic_state(
        coords_i, coords_f, masses, Li, omega_i, 0.2, dipole, None,
        np.zeros(3), None, np.zeros(6), None,
        optical_activity=False, include_ht=True, L_target=Lf,
        freqs_target=omega_f, freqs_in_cm=False,
        transition_dipole_cart_derivative=cart_derivative,
        transition_dipole_cart_derivative_is_velocity=True,
    )
    sqrt_mass = np.repeat(np.sqrt(masses * amu_to_au), 3)
    centered_initial = coords_i - np.average(coords_i, axis=1, weights=masses)[:, None]
    displacement = (coords_f - centered_initial).T.reshape(-1) * sqrt_mass
    expected_K = Li.T @ displacement
    expected_J = Li.T @ Lf
    expected_gap = -expected_J.T @ (omega_i**2 * expected_K)
    expected_derivative = cart_derivative @ (Lf / sqrt_mass[:, None])
    expected_derivative += np.outer(dipole, expected_gap / 0.2)
    np.testing.assert_allclose(state.transform.K, expected_K, atol=1e-14)
    np.testing.assert_allclose(state.transform.J, expected_J, atol=1e-14)
    np.testing.assert_allclose(
        state.properties.dipole_derivative, expected_derivative,
        rtol=1e-12, atol=1e-12,
    )


def test_omitted_endpoint_gradients_are_treated_as_stationary():
    kwargs = dict(
        coords_initial=np.zeros((3, 1)), coords_target=np.zeros((3, 1)),
        masses=np.array([1.0]), L_initial=np.array([[1.0], [0.0], [0.0]]),
        freqs_initial=[1000.0], excitation_energy=0.1,
        transition_dipole=np.ones(3), transition_dipole_harmonic_derivative=None,
        transition_magnetic_dipole=np.zeros(3),
        transition_magnetic_dipole_derivative=None,
        transition_quadrupole=np.zeros(6), transition_quadrupole_derivative=None,
        gradient_target=None,
    )
    state = build_cartesian_vibronic_state(**kwargs)
    np.testing.assert_array_equal(state.transform.K, [0.0])
    assert state.diagnostics.maximum_gradient == 0.0


def test_mixed_array_and_cartesian_states_share_multi_state_ingestion(tmp_path):
    rr = _make_rr(tmp_path)
    try:
        from tests.vibronic_helpers import state_from_standard_arrays

        standard = {
            "Duschinsky_matrix": np.eye(1),
            "Duschinsky_vector": np.zeros(1),
            "zero_point_diff": 0.08,
            "harmonic_energies_initial_state": np.array([0.02]),
            "harmonic_energies_target_state": np.array([0.02]),
            "transition_dipole": np.array([1.0, 0.0, 0.0]),
            "transition_dipole_harmonic_derivative": np.zeros((3, 1)),
            "transition_magnetic_dipole": np.zeros(3),
            "transition_magnetic_dipole_derivative": np.zeros((3, 1)),
            "transition_quadrupole": np.zeros(6),
            "transition_quadrupole_derivative": np.zeros((6, 1)),
        }
        rr.add_state(state_from_standard_arrays(standard))
        state = build_cartesian_vibronic_state(
            np.zeros((3, 1)),
            np.zeros((3, 1)),
            [1.0],
            np.array([[1.0], [0.0], [0.0]]),
            [0.02],
            0.08,
            np.array([1.0, 0.0, 0.0]),
            np.zeros((3, 1)),
            np.zeros(3),
            np.zeros((3, 1)),
            np.zeros(6),
            np.zeros((6, 1)),
            L_target=np.array([[1.0], [0.0], [0.0]]),
            freqs_target=[0.02],
            freqs_in_cm=False,
        )
        rr.add_state(state)
        assert len(rr.all_input_data) == 2
        for input_data in rr.all_input_data:
            np.testing.assert_array_equal(input_data["omega_initial"], [0.02])
            np.testing.assert_array_equal(input_data["omega_target"], [0.02])
            np.testing.assert_array_equal(input_data["J"], np.eye(1))
            np.testing.assert_array_equal(input_data["K"], np.zeros(1))
    finally:
        rr.close()
