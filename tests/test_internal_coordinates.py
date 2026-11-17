"""Geometry preprocessing and harmonic-gauge invariants, separate from RR."""

import numpy as np
import pytest

pytest.importorskip("geometric")
pytest.importorskip("scipy")
from geometric.internal import Angle, Dihedral, Distance, LinearAngle, OutOfPlane

from aries.geometry import rotate_quadrupole
from aries.internal_coordinates.derivative_transform import transform_derivatives
from aries.internal_coordinates.dic_basis import (
    conventional_basis,
    primitive_null_space,
    reference_normal_gauge,
)
from aries.internal_coordinates.geometric_adapter import (
    GeometricPrimitiveAdapter,
    common_primitive_adapter,
    endpoint_primitives,
    primitive_key,
)
from aries.internal_coordinates.normal_modes import solve_normal_modes
from aries.internal_coordinates.optimization import (
    _barrier_loss_and_derivative,
    _metric_loss_from_metric,
    _metric_whitener,
    _prepare_reduced_metrics,
    _reduced_metric,
    chart_constraints,
    harmonic_momentum_covariance,
    metric_loss_gradient,
    optimize_harmonic_basis,
    potential_loss_gradient,
)
from aries.internal_coordinates.pipeline import build_internal_coordinate_result
from aries.internal_coordinates.state_model import build_state_model
from aries.internal_coordinates.topology import Topology, build_common_topology
from aries.internal_coordinates.units import cartesian_masses
from aries.temperature.fourier import dense_correlation
from aries.internal_coordinates.vibronic import build_internal_vibronic_state
from tests.test_harmonic_transform import make_rr, properties


def water_endpoints():
    initial = np.array([[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.6, 1.7, 0.0]])
    target = np.array([[0.0, 0.0, 0.0], [1.92, 0.03, 0.0], [-0.53, 1.79, 0.0]])
    return initial, target


def test_frozen_topology_union_and_overrides():
    initial = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [5.0, 1.0, 0.0]])
    target = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.8, 0.0, 0.0]])
    t = build_common_topology(["H"] * 3, initial, target, covalent_radii=[0.31] * 3)
    assert t.bonds == ((0, 1), (1, 2))
    changed = build_common_topology(
        ["H"] * 3,
        initial,
        target,
        covalent_radii=[0.31] * 3,
        add_bonds=[(2, 0)],
        remove_bonds=[(1, 0)],
    )
    assert changed.bonds == ((0, 2), (1, 2))


def test_endpoint_pool_union_preserves_geometry_dependent_bends():
    topology = Topology(("H", "O", "H"), ((0, 1), (1, 2)))
    first = np.array([[-1.8, 0.0, 0.0], [0.0, 0.0, 0.0], [1.79, 0.01, 0.0]])
    last = np.array([[-1.8, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.8, 0.0]])
    a, b = endpoint_primitives(topology, first), endpoint_primitives(topology, last)
    adapter, sizes = common_primitive_adapter(topology, first, last)
    expected = {primitive_key(p) for p in a + b}
    assert set(adapter.keys) == expected
    assert any(key[0] == "LinearAngle" for key in adapter.keys)
    assert any(key[0] == "Angle" for key in adapter.keys)
    assert sizes == (len(a), len(b))
    repeat, _ = common_primitive_adapter(topology, first, last)
    assert repeat.keys == adapter.keys
    assert adapter.keys == tuple(sorted(adapter.keys))


def test_identity_only_canonicalizes_verified_distance_symmetry():
    x = np.array([[0.0, 0.0, 0.0], [1.2, 0.4, 0.1], [1.8, 1.1, 0.3], [2.8, 1.2, 1.0]])
    a, b = Distance(0, 1), Distance(1, 0)
    assert primitive_key(a) == primitive_key(b)
    np.testing.assert_allclose(a.value(x), b.value(x))
    np.testing.assert_allclose(a.derivative(x), b.derivative(x))
    np.testing.assert_allclose(a.second_derivative(x), b.second_derivative(x))
    assert primitive_key(Dihedral(0, 1, 2, 3)) != primitive_key(Dihedral(3, 2, 1, 0))
    assert primitive_key(OutOfPlane(0, 1, 2, 3)) != primitive_key(
        OutOfPlane(0, 1, 3, 2)
    )
    p, q = LinearAngle(0, 1, 2, 0), LinearAngle(0, 1, 2, 1)
    p.reset(x)
    q.reset(x)
    assert primitive_key(p) != primitive_key(q)


def test_torsion_difference_wraps_across_pi():
    def geometry(angle):
        return np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, np.cos(angle), np.sin(angle)],
            ]
        )

    topology = Topology(("C",) * 4, ((0, 1), (1, 2), (2, 3)))
    adapter = GeometricPrimitiveAdapter(topology, [Dihedral(0, 1, 2, 3)])
    first, last = geometry(np.deg2rad(179)), geometry(np.deg2rad(-179))
    difference = adapter.difference(last, first)[0]
    assert abs(difference) == pytest.approx(np.deg2rad(2), abs=1e-14)
    expected = np.angle(
        np.exp(1j * (adapter.values(last)[0] - adapter.values(first)[0]))
    )
    assert difference == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize(
    "kind", ["distance", "angle", "linear0", "linear1", "dihedral", "oop"]
)
def test_wilson_and_curvature_agree_with_independent_finite_differences(kind):
    x = np.array([[0.0, 0.0, 0.0], [1.2, 0.4, 0.1], [1.8, 1.1, 0.3], [2.8, 1.2, 1.0]])
    p = {
        "distance": Distance(0, 1),
        "angle": Angle(0, 1, 2),
        "linear0": LinearAngle(0, 1, 2, 0),
        "linear1": LinearAngle(0, 1, 2, 1),
        "dihedral": Dihedral(0, 1, 2, 3),
        "oop": OutOfPlane(0, 1, 2, 3),
    }[kind]
    if isinstance(p, LinearAngle):
        p.reset(x)
    adapter = GeometricPrimitiveAdapter(Topology(("C",) * 4, ()), [p])
    B, DB = adapter.wilson_B(x)[0], adapter.second_derivatives(x)[0]
    step = 2e-5
    finite_B, finite_DB = [], []
    for index in range(x.size):
        plus, minus = x.copy(), x.copy()
        plus.reshape(-1)[index] += step
        minus.reshape(-1)[index] -= step
        finite_B.append(adapter.difference(plus, minus)[0] / (2 * step))
        finite_DB.append(
            (adapter.wilson_B(plus)[0] - adapter.wilson_B(minus)[0]) / (2 * step)
        )
    np.testing.assert_allclose(B, finite_B, rtol=2e-7, atol=2e-8)
    np.testing.assert_allclose(DB, np.array(finite_DB).T, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(DB, DB.T, atol=1e-12)


def test_nonstationary_hessian_requires_gradient_curvature_term():
    # y=(x+x²/2): H_x = B.T F B + g_y DB at a nonstationary point.
    B, DB = np.array([[1.4]]), np.array([[[1.0]]])
    F, g = np.array([[2.3]]), np.array([0.7])
    H = B.T @ F @ B + g[0] * DB[0]
    gy, actual, _G, A = transform_derivatives(B, DB, B.T @ g, H, np.array([2.0]))
    np.testing.assert_allclose(actual, F, atol=1e-14)
    np.testing.assert_allclose(gy, g, atol=1e-14)
    assert not np.allclose(A.T @ H @ A, F)


def _harmonic_problem():
    initial, target = water_endpoints()
    masses = np.array([16.0, 1.0, 1.0])
    topology = build_common_topology(
        ["O", "H", "H"], initial, target, add_bonds=[(1, 2)]
    )
    adapter, _ = common_primitive_adapter(topology, initial, target)
    C0 = conventional_basis(adapter.wilson_B(initial), rank=3)
    force = np.diag([0.04, 0.06, 0.08])
    Bi, Bf = C0.T @ adapter.wilson_B(initial), C0.T @ adapter.wilson_B(target)
    return initial, target, masses, adapter, Bi.T @ force @ Bi, Bf.T @ force @ Bf


def test_conventional_modes_close_cartesian_frequencies_and_reconstruct_fg():
    initial, target, masses, adapter, Hi, Hf = _harmonic_problem()
    result = build_internal_coordinate_result(
        ["O", "H", "H"],
        masses,
        initial,
        target,
        Hi,
        Hf,
        reference_state="initial",
        align=False,
        primitive_adapter=adapter,
    )
    model = result.model_initial
    mass = cartesian_masses(masses)
    eigenvalues = np.linalg.eigvalsh(Hi / np.sqrt(mass[:, None] * mass[None, :]))[-3:]
    np.testing.assert_allclose(
        model.frequencies**2, eigenvalues, rtol=1e-10, atol=1e-14
    )
    np.testing.assert_allclose(model.L @ model.L.T, model.G, atol=1e-12)
    np.testing.assert_allclose(
        model.L.T @ model.F @ model.L, np.diag(model.frequencies**2), atol=1e-12
    )
    np.testing.assert_allclose(
        model.L.T @ np.linalg.solve(model.G, model.L), np.eye(3), atol=1e-12
    )
    np.testing.assert_allclose(
        result.J_builder @ result.transform.J, np.eye(3), atol=1e-12
    )
    np.testing.assert_allclose(
        result.J_builder @ result.transform.K + result.K_builder, 0, atol=1e-12
    )
    assert result.transform.orthogonality_residual > 1e-3
    assert abs(result.transform.abs_det_J - 1) > 1e-3


@pytest.mark.parametrize("reference", ["initial", "target"])
def test_optimized_normal_gauge_and_random_z_local_invariance(reference):
    initial, target, masses, adapter, Hi, Hf = _harmonic_problem()
    kwargs = {
        "reference_state": reference,
        "align": False,
        "primitive_adapter": adapter,
    }
    baseline = build_internal_coordinate_result(
        ["O", "H", "H"], masses, initial, target, Hi, Hf, **kwargs
    )
    result = build_internal_coordinate_result(
        ["O", "H", "H"],
        masses,
        initial,
        target,
        Hi,
        Hf,
        coordinate_policy="optimized_harmonic",
        **kwargs,
    )
    x = initial if reference == "initial" else target
    old = baseline.model_initial if reference == "initial" else baseline.model_target
    new = result.model_initial if reference == "initial" else result.model_target
    np.testing.assert_allclose(new.G, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(
        new.F, np.diag(old.frequencies**2), rtol=1e-8, atol=1e-12
    )
    B = adapter.wilson_B(x)
    CA, N = reference_normal_gauge(baseline.C, old.L), primitive_null_space(B)
    rng = np.random.default_rng(8)
    for _ in range(5):
        C = CA + N @ rng.normal(size=(N.shape[1], 3))
        np.testing.assert_allclose(C.T @ B, CA.T @ B, atol=1e-12)
        F = Hi if reference == "initial" else Hf
        candidate = build_state_model(adapter, x, C, masses, F)
        np.testing.assert_allclose(
            candidate.F, np.diag(old.frequencies**2), rtol=1e-8, atol=1e-12
        )
        np.testing.assert_allclose(candidate.G, np.eye(3), atol=1e-10)
    optimization = result.metadata["optimization"]
    assert optimization["final_objective"] <= optimization["initial_objective"] + 1e-9
    # Physical objectives from the former SLSQP solver at a2c5e5e.
    slsqp_objective = {
        "initial": 0.001258223114325662,
        "target": 0.0011403760387326963,
    }
    assert optimization["final_objective"] <= slsqp_objective[reference] + 1e-10
    assert optimization["minimum_chart_margin"] > 0


@pytest.mark.parametrize("kinetic", [False, True])
def test_metric_loss_and_chart_analytic_directional_gradients(kinetic):
    rng = np.random.default_rng(21)
    C = rng.normal(size=(5, 3))
    Hs = []
    for _ in range(4):
        A = rng.normal(size=(5, 7))
        Hs.append(A @ A.T)
    # Eigenvalue directional derivatives require a nondegenerate spectrum.
    # The true reference spectrum is identically one and invariant under NZ.
    GA = C.T @ Hs[0] @ C + np.diag([1.0, 2.0, 4.0])
    covariance = np.diag([0.2, 0.3, 0.4]) if kinetic else None
    _loss, gradient = metric_loss_gradient(C, Hs, GA, momentum_covariance=covariance)
    _, chart_grad = chart_constraints(C, Hs, GA, 0.05, 20.0)
    for _ in range(4):
        direction = rng.normal(size=C.shape)
        step = 1e-6
        plus = metric_loss_gradient(
            C + step * direction, Hs, GA, momentum_covariance=covariance
        )[0]
        minus = metric_loss_gradient(
            C - step * direction, Hs, GA, momentum_covariance=covariance
        )[0]
        assert (plus - minus) / (2 * step) == pytest.approx(
            np.sum(gradient * direction), rel=2e-7, abs=1e-8
        )
        plus = chart_constraints(C + step * direction, Hs, GA, 0.05, 20.0)[0]
        minus = chart_constraints(C - step * direction, Hs, GA, 0.05, 20.0)[0]
        np.testing.assert_allclose(
            (plus - minus) / (2 * step),
            np.einsum("kpn,pn->k", chart_grad, direction),
            rtol=2e-6,
            atol=1e-7,
        )


def test_optional_potential_gradient_differentiates_both_basis_factors():
    rng = np.random.default_rng(2)
    C, direction = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    samples = [
        (rng.normal(size=(5, 6)), rng.normal(size=5), rng.normal(size=6))
        for _ in range(3)
    ]
    F, mass = np.diag([0.2, 0.4, 0.7]), np.arange(1.0, 7.0)
    _, gradient = potential_loss_gradient(C, F, samples, mass)
    step = 1e-6
    plus = potential_loss_gradient(C + step * direction, F, samples, mass)[0]
    minus = potential_loss_gradient(C - step * direction, F, samples, mass)[0]
    assert (plus - minus) / (2 * step) == pytest.approx(
        np.sum(gradient * direction), rel=2e-7
    )


def test_internal_producer_feeds_identical_general_j_to_direct_rr_and_dense(tmp_path):
    initial, target, masses, _adapter, Hi, Hf = _harmonic_problem()
    built = build_internal_coordinate_result(
        ["O", "H", "H"],
        masses,
        initial,
        target,
        Hi,
        Hf,
        reference_state="initial",
        align=False,
        add_bonds=[(1, 2)],
    )
    assert built.metadata["endpoint_pool_sizes"] is not None
    built_aligned = build_internal_coordinate_result(
        ["O", "H", "H"],
        masses,
        initial,
        target,
        Hi,
        Hf,
        reference_state="initial",
        align=True,
        add_bonds=[(1, 2)],
    )
    prepared = build_internal_vibronic_state(
        ["O", "H", "H"],
        masses,
        initial,
        target,
        Hi,
        Hf,
        0.08,
        np.array([1.0, 0.2, -0.1]),
        transition_dipole_cart_derivative=np.zeros((3, 9)),
        HT=True,
        reference_state="initial",
        add_bonds=[(1, 2)],
    )
    np.testing.assert_allclose(prepared.transform.J, built.transform.J, atol=1e-14)
    np.testing.assert_allclose(prepared.transform.K, built.transform.K, atol=1e-14)
    assert prepared.metadata["source"] == "internal"
    assert prepared.diagnostics.minimum_metric_eigenvalue == pytest.approx(
        built.metadata["minimum_metric_eigenvalue"]
    )
    assert prepared.diagnostics.maximum_metric_eigenvalue == pytest.approx(
        built.metadata["maximum_metric_eigenvalue"]
    )
    assert prepared.diagnostics.maximum_geometry_displacement == pytest.approx(
        built_aligned.metadata["maximum_geometry_displacement"]
    )
    rr = make_rr(tmp_path, ht=True)
    try:
        t = prepared.transform
        rr.add_state(prepared)
        assert len(rr.all_input_data) == 1
        direct = rr.run()
        assert np.all(np.isfinite(direct["resonance_Raman_transitions"]["intensity"]))
        state = dict(
            rr.all_input_data[-1], times=np.array([3.0, 7.0]), weights=np.array([0.4, 0.6])
        )
        result = dense_correlation(
            state,
            tau_grid=np.array([-2.0, 0.0, 2.0]),
            beta=500.0,
            eta=20.0,
            include_ht=True,
        )
        assert np.all(np.isfinite(result.raw_correlation))
        np.testing.assert_array_equal(state["J"], t.J)
        np.testing.assert_array_equal(state["K"], t.K)
        assert t.orthogonality_residual > 1e-3
        assert abs(t.abs_det_J - 1) > 1e-3
    finally:
        rr.close()
    report = (tmp_path / "rr.txt").read_text()
    expected_range = (
        f"{prepared.diagnostics.minimum_metric_eigenvalue:.3f} - "
        f"{prepared.diagnostics.maximum_metric_eigenvalue:.3f}"
    )
    assert f"Kinetic metric eigenvalue range:    {expected_range}" in report


def test_internal_vibronic_state_is_invariant_to_target_rigid_motion(tmp_path):
    initial, target, masses, _adapter, Hi, Hf = _harmonic_problem()
    rng = np.random.default_rng(873)
    gi, gf = rng.normal(size=9) * 1e-4, rng.normal(size=9) * 1e-4
    dipole = np.array([0.7, -0.2, 0.4])
    dipole_derivative = rng.normal(size=(3, 9)) * 1e-3
    velocity = np.array([0.2, 0.5, -0.1])
    velocity_derivative = rng.normal(size=(3, 9)) * 1e-3
    magnetic = np.array([0.1j, 0.3 + 0.2j, -0.2j])
    magnetic_derivative = rng.normal(size=(3, 9)) * 1e-3j
    quadrupole = np.array([0.2, -0.1, 0.05, 0.03, -0.04, 0.08])
    quadrupole_derivative = rng.normal(size=(6, 9)) * 1e-3
    args = dict(
        symbols=["O", "H", "H"], masses=masses,
        coords_initial=initial, coords_target=target,
        hessian_initial=Hi, hessian_target=Hf, excitation_energy=0.08,
        transition_dipole=dipole, gradient_initial=gi, gradient_target=gf,
        transition_dipole_cart_derivative=dipole_derivative,
        transition_dipole_velocity=velocity,
        transition_dipole_velocity_cart_derivative=velocity_derivative,
        transition_magnetic_dipole=magnetic,
        transition_magnetic_dipole_cart_derivative=magnetic_derivative,
        transition_quadrupole=quadrupole,
        transition_quadrupole_cart_derivative=quadrupole_derivative,
        HT=True, optical_activity=True, reference_state="target",
        add_bonds=[(1, 2)],
    )
    state_a = build_internal_vibronic_state(**args)

    angle = 0.73
    rotation = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    translation = np.array([2.4, -1.3, 0.8])
    T = np.kron(np.eye(3), rotation)
    Qrot = np.column_stack([
        rotate_quadrupole(rotation, np.eye(6)[:, i]) for i in range(6)
    ])
    rotated_args = args | {
        "coords_target": target @ rotation.T + translation,
        "hessian_target": T @ Hf @ T.T,
        "gradient_target": T @ gf,
        "transition_dipole": rotation @ dipole,
        "transition_dipole_cart_derivative": rotation @ dipole_derivative @ T.T,
        "transition_dipole_velocity": rotation @ velocity,
        "transition_dipole_velocity_cart_derivative": (
            rotation @ velocity_derivative @ T.T
        ),
        "transition_magnetic_dipole": rotation @ magnetic,
        "transition_magnetic_dipole_cart_derivative": (
            rotation @ magnetic_derivative @ T.T
        ),
        "transition_quadrupole": rotate_quadrupole(rotation, quadrupole),
        "transition_quadrupole_cart_derivative": (
            Qrot @ quadrupole_derivative @ T.T
        ),
    }
    state_b = build_internal_vibronic_state(**rotated_args)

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
    assert state_a.diagnostics.minimum_metric_eigenvalue == pytest.approx(
        state_b.diagnostics.minimum_metric_eigenvalue, rel=2e-8, abs=1e-12
    )
    assert state_a.diagnostics.maximum_metric_eigenvalue == pytest.approx(
        state_b.diagnostics.maximum_metric_eigenvalue, rel=2e-8, abs=1e-12
    )

    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    rr_a = make_rr(dir_a, ht=True, optical_rotation=True)
    rr_b = make_rr(dir_b, ht=True, optical_rotation=True)
    try:
        rr_a.add_state(state_a)
        rr_b.add_state(state_b)
        trans_a = rr_a.run()["resonance_Raman_transitions"]
        trans_b = rr_b.run()["resonance_Raman_transitions"]
        np.testing.assert_allclose(trans_a["frequency"], trans_b["frequency"], atol=1e-8)
        np.testing.assert_allclose(
            trans_a["intensity"], trans_b["intensity"], rtol=2e-8, atol=1e-16
        )
    finally:
        rr_a.close()
        rr_b.close()


def test_hard_chart_constraint_rejects_rank_loss_without_clipping():
    CA, N = np.eye(2), np.zeros((2, 0))
    metrics = [np.eye(2), np.diag([1.0, 0.0])]
    margins, _ = chart_constraints(CA, metrics, np.eye(2), 0.05)
    assert np.min(margins) == pytest.approx(-0.05)
    with pytest.raises(ArithmeticError, match="chart"):
        optimize_harmonic_basis(CA, N, metrics, np.eye(2))


def test_frozen_kinetic_covariance_and_null_variable_objective_gradient():
    initial, target, masses, adapter, Hi, _Hf = _harmonic_problem()
    B = adapter.wilson_B(initial)
    C0, N = conventional_basis(B, rank=3), primitive_null_space(B)
    model = build_state_model(adapter, initial, C0, masses, Hi)
    CA = reference_normal_gauge(C0, model.L)
    mass = cartesian_masses(masses)
    Hs = [
        (adapter.wilson_B(x) / mass) @ adapter.wilson_B(x).T for x in (initial, target)
    ]
    S = harmonic_momentum_covariance(model.frequencies)
    np.testing.assert_allclose(np.diag(S), model.frequencies / 2)
    rng = np.random.default_rng(18)
    Z = rng.normal(size=(N.shape[1], 3))

    def loss(z):
        value, gradient = metric_loss_gradient(
            CA + N @ z, Hs, np.eye(3), momentum_covariance=S
        )
        return value + 1e-4 * np.sum(z * z), N.T @ gradient + 2e-4 * z

    _, gradient = loss(Z)
    for _ in range(4):
        direction = rng.normal(size=Z.shape)
        step = 1e-5
        numeric = (loss(Z + step * direction)[0] - loss(Z - step * direction)[0]) / (
            2 * step
        )
        assert numeric == pytest.approx(
            np.sum(gradient * direction), rel=2e-7, abs=1e-10
        )


def test_nonstationary_optimized_reference_preserves_harmonic_data():
    initial, target, masses, adapter, _Hi, Hf = _harmonic_problem()
    C0 = conventional_basis(adapter.wilson_B(initial), rank=3)
    B = C0.T @ adapter.wilson_B(initial)
    DB = np.einsum("pa,pij->aij", C0, adapter.second_derivatives(initial))
    g = np.array([0.001, -0.002, 0.003])
    force = np.diag([0.04, 0.06, 0.08])
    H = B.T @ force @ B + np.einsum("a,aij->ij", g, DB)
    model = build_state_model(adapter, initial, C0, masses, H, B.T @ g)
    result = build_internal_coordinate_result(
        ["O", "H", "H"],
        masses,
        initial,
        target,
        H,
        Hf,
        gradient_initial=B.T @ g,
        coordinate_policy="optimized_harmonic",
        reference_state="initial",
        align=False,
        primitive_adapter=adapter,
    )
    np.testing.assert_allclose(result.model_initial.G, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(
        result.model_initial.F, np.diag(model.frequencies**2), atol=1e-12
    )
    np.testing.assert_allclose(result.model_initial.gradient, model.L.T @ g, atol=1e-12)
    assert (
        result.metadata["optimization"]["reference_curvature_constraint_residual"]
        < 1e-12
    )


def test_missing_potential_gradient_information_is_rejected():
    initial, target, masses, adapter, Hi, Hf = _harmonic_problem()
    with pytest.raises(ValueError, match="nonzero electronic gradient"):
        build_internal_coordinate_result(
            ["O", "H", "H"],
            masses,
            initial,
            target,
            Hi,
            Hf,
            potential_path=[(target, np.zeros(9))],
            coordinate_policy="optimized_harmonic",
            reference_state="initial",
            align=False,
            primitive_adapter=adapter,
        )


def test_alignment_rotates_target_hessian_consistently():
    initial, target, masses, _adapter, Hi, Hf = _harmonic_problem()
    first = build_internal_coordinate_result(
        ["O", "H", "H"],
        masses,
        initial,
        target,
        Hi,
        Hf,
        reference_state="initial",
        add_bonds=[(1, 2)],
    )
    angle = 0.6
    R = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotated = target @ R.T + np.array([2.0, -1.0, 0.5])
    T = np.kron(np.eye(3), R)
    second = build_internal_coordinate_result(
        ["O", "H", "H"],
        masses,
        initial,
        rotated,
        Hi,
        T @ Hf @ T.T,
        reference_state="initial",
        add_bonds=[(1, 2)],
    )
    np.testing.assert_allclose(
        first.transform.omega_target, second.transform.omega_target, atol=1e-12
    )
    np.testing.assert_allclose(first.transform.J, second.transform.J, atol=1e-10)
    np.testing.assert_allclose(first.transform.K, second.transform.K, atol=1e-10)


def test_nonstationary_molecular_force_closure():
    initial, _target, masses, adapter, _Hi, _Hf = _harmonic_problem()
    C = conventional_basis(adapter.wilson_B(initial), rank=3)
    B = C.T @ adapter.wilson_B(initial)
    DB = np.einsum("pa,pij->aij", C, adapter.second_derivatives(initial))
    gradient = np.array([0.001, -0.002, 0.003])
    F = np.diag([0.04, 0.06, 0.08])
    H = B.T @ F @ B + np.einsum("a,aij->ij", gradient, DB)
    model = build_state_model(adapter, initial, C, masses, H, B.T @ gradient)
    np.testing.assert_allclose(model.gradient, gradient, atol=1e-14)
    np.testing.assert_allclose(model.F, F, atol=1e-12)


def test_invalid_intermediate_geometry_is_reported():
    first = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    last = first[::-1].copy()
    with pytest.raises(ValueError, match="t=0.5"):
        build_internal_coordinate_result(
            ["H", "H"],
            [1.0, 1.0],
            first,
            last,
            np.eye(6),
            np.eye(6),
            reference_state="initial",
            align=False,
        )


@pytest.mark.parametrize("potential", [False, True])
def test_weighted_harmonic_coordinate_optimization_uses_supplied_information(potential):
    initial, target, masses, adapter, Hi, Hf = _harmonic_problem()
    C0 = conventional_basis(adapter.wilson_B(initial), rank=3)
    model = build_state_model(adapter, initial, C0, masses, Hi)
    CA = reference_normal_gauge(C0, model.L)
    kwargs = {"momentum_covariance": harmonic_momentum_covariance(model.frequencies)}
    if potential:
        B = adapter.wilson_B(target)
        d = adapter.difference(target, initial)
        gradient = B.T @ CA @ np.diag(model.frequencies**2) @ CA.T @ d
        kwargs["potential_path"] = [(target, gradient)]
    result = build_internal_coordinate_result(
        ["O", "H", "H"],
        masses,
        initial,
        target,
        Hi,
        Hf,
        reference_state="initial",
        coordinate_policy="optimized_harmonic",
        align=False,
        primitive_adapter=adapter,
        **kwargs,
    )
    measured = result.metadata["optimization"]
    assert measured["final_objective"] <= measured["initial_objective"] + 1e-9
    assert result.metadata["minimum_metric_eigenvalue"] > 0.05


def test_mode_sign_determinism_and_signed_imaginary_frequency():
    F, G = np.diag([-4.0, 9.0]), np.eye(2)
    model = solve_normal_modes(F, G)
    repeated = solve_normal_modes(F, G)
    np.testing.assert_array_equal(model.L, repeated.L)
    np.testing.assert_array_equal(model.frequencies, [-2.0, 3.0])
    assert np.all(model.L[np.argmax(abs(model.L), axis=0), np.arange(2)] >= 0)


def _random_reduced_problem(p=8, n=3, r=4):
    rng = np.random.default_rng(731 + p)
    basis, _ = np.linalg.qr(rng.normal(size=(p, p)))
    CA, N = basis[:, :n], basis[:, n:n + r]
    V, _ = np.linalg.qr(rng.normal(size=(n, n - 1)))
    Hs = []
    for _ in range(3):
        B = rng.normal(size=(p, p)) / np.sqrt(p)
        Hs.append(np.eye(p) + B @ B.T)
    X = rng.normal(size=(r, n - 1)) * 0.04
    return rng, CA, N, V, Hs, X


@pytest.mark.parametrize("dimensions", [(6, 2, 3), (8, 3, 4), (11, 4, 5)])
def test_reduced_metric_equals_explicit_null_gauge(dimensions):
    _, CA, N, V, Hs, X = _random_reduced_problem(*dimensions)
    C = CA + N @ X @ V.T
    for H, coefficients in zip(Hs, _prepare_reduced_metrics(CA, N, Hs)):
        G, _ = _reduced_metric(X @ V.T, coefficients)
        np.testing.assert_allclose(G, C.T @ H @ C, rtol=2e-14, atol=2e-14)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("regularization", [0.0, 0.03])
@pytest.mark.parametrize("dimensions", [(6, 2, 3), (8, 3, 4)])
def test_reduced_objective_matches_legacy_and_directional_gradient(weighted, regularization, dimensions):
    rng, CA, N, V, Hs, X = _random_reduced_problem(*dimensions)
    R = CA.T @ Hs[0] @ CA
    W, identity = _metric_whitener(R), np.eye(R.shape[0])
    S = np.diag(np.linspace(0.2, 0.7, R.shape[0])) if weighted else None
    kinetic_mean = 0.5 * np.trace(R @ S) if weighted else None
    reduced = _prepare_reduced_metrics(CA, N, Hs)

    def objective(x):
        loss, gradient = 0.0, np.zeros_like(x)
        for coefficients in reduced:
            G, P_plus_QY = _reduced_metric(x @ V.T, coefficients)
            value, D = _metric_loss_from_metric(G, R, W, S, kinetic_mean, identity)
            loss += value / len(Hs)
            gradient += 2 * P_plus_QY @ D @ V / len(Hs)
        return loss + regularization * np.sum(x * x), gradient + 2 * regularization * x

    value, gradient = objective(X)
    old_value, old_gradient = metric_loss_gradient(
        CA + N @ X @ V.T, Hs, R, momentum_covariance=S
    )
    assert value == pytest.approx(old_value + regularization * np.sum(X * X), rel=1e-13)
    np.testing.assert_allclose(
        gradient, N.T @ old_gradient @ V + 2 * regularization * X,
        rtol=2e-13, atol=2e-14,
    )
    for _ in range(4):
        direction = rng.normal(size=X.shape)
        step = 1e-6
        numeric = (objective(X + step * direction)[0] - objective(X - step * direction)[0]) / (2 * step)
        assert numeric == pytest.approx(np.sum(gradient * direction), rel=2e-7, abs=1e-9)


@pytest.mark.parametrize("upper", [None, 20.0])
def test_reduced_logdet_barrier_directional_gradient(upper):
    rng, CA, N, V, Hs, X = _random_reduced_problem()
    W, identity = _metric_whitener(CA.T @ Hs[0] @ CA), np.eye(3)
    reduced = _prepare_reduced_metrics(CA, N, Hs)

    def objective(x):
        loss, gradient = 0.0, np.zeros_like(x)
        for coefficients in reduced:
            G, P_plus_QY = _reduced_metric(x @ V.T, coefficients)
            value, D = _barrier_loss_and_derivative(G, W, identity, 0.1, upper, 0.03)
            loss += value / len(Hs)
            gradient += 2 * P_plus_QY @ D @ V / len(Hs)
        return loss, gradient

    _, gradient = objective(X)
    for _ in range(4):
        direction = rng.normal(size=X.shape)
        step = 1e-6
        numeric = (objective(X + step * direction)[0] - objective(X - step * direction)[0]) / (2 * step)
        assert numeric == pytest.approx(np.sum(gradient * direction), rel=3e-7, abs=1e-10)


def test_phase_one_recovers_initially_infeasible_chart():
    CA, N = np.array([[1.0], [0.0]]), np.array([[0.0], [1.0]])
    Hs = [np.diag([1.0, 0.0]), np.outer([0.1, 1.0], [0.1, 1.0])]
    C, metadata = optimize_harmonic_basis(CA, N, Hs, np.eye(1))
    margins, gradients = chart_constraints(C, Hs, np.eye(1), 0.05, with_gradients=False)
    assert gradients is None
    assert margins.min() > 0
    assert metadata["phase1_iterations"] > 0
    assert metadata["iterations"] <= 200
    assert metadata["final_objective"] < metadata["initial_objective"]


def test_phase_one_reports_impossible_chart():
    CA, N = np.array([[1.0], [0.0]]), np.array([[0.0], [1.0]])
    Hs = [np.diag([1.0, 0.0]), np.diag([0.01, 0.0])]
    with pytest.raises(ArithmeticError, match="Phase I.*minimum eigenvalue"):
        optimize_harmonic_basis(CA, N, Hs, np.eye(1))


def test_barrier_line_search_handles_infeasible_trial_steps():
    CA, N = np.array([[1.0], [0.0]]), np.array([[0.0], [1.0]])
    Hs = [np.diag([1.0, 0.0]), np.outer([0.5, 10.0], [0.5, 10.0])]
    C, metadata = optimize_harmonic_basis(CA, N, Hs, np.eye(1), chart_upper=2.0)
    assert metadata["final_objective"] < 1e-6
    margins, _ = chart_constraints(C, Hs, np.eye(1), 0.05, 2.0)
    assert margins.min() > 0


@pytest.mark.parametrize("zero_directions", [False, True])
def test_zero_variable_chart_needs_no_optimizer(zero_directions):
    CA = np.array([[1.0], [0.0]])
    N = np.array([[0.0], [1.0]]) if zero_directions else np.zeros((2, 0))
    C, metadata = optimize_harmonic_basis(
        CA, N, [np.diag([1.0, 0.0])], np.eye(1),
        reference_gradient=np.ones(1) if zero_directions else None,
    )
    np.testing.assert_array_equal(C, CA)
    assert metadata["variables"] == 0
    assert metadata["iterations"] == 0


def test_phase_one_spectral_penalty_directional_gradient():
    from aries.internal_coordinates.optimization import _phase_one_loss_and_derivative

    rng, CA, N, V, Hs, X = _random_reduced_problem()
    W = np.eye(3) / np.sqrt(2.0)
    coefficients = _prepare_reduced_metrics(CA, N, Hs)[1]

    def objective(x):
        G, P_plus_QY = _reduced_metric(x @ V.T, coefficients)
        value, D = _phase_one_loss_and_derivative(G, W, 0.7, 1.3, 1e-6)
        return value, 2 * P_plus_QY @ D @ V

    _, gradient = objective(X)
    for _ in range(4):
        direction = rng.normal(size=X.shape)
        step = 1e-6
        numeric = (objective(X + step * direction)[0] - objective(X - step * direction)[0]) / (2 * step)
        assert numeric == pytest.approx(np.sum(gradient * direction), rel=1e-6, abs=1e-9)


def test_margin_only_validation_matches_constraint_validator():
    _, CA, N, V, Hs, X = _random_reduced_problem()
    C = CA + N @ X @ V.T
    expected, _ = chart_constraints(C, Hs, np.eye(3), 0.05, 20.0)
    actual, gradients = chart_constraints(
        C, Hs, np.eye(3), 0.05, 20.0, with_gradients=False
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
    assert gradients is None


def test_barrier_solution_near_active_lower_bound():
    CA, N = np.array([[1.0], [0.0]]), np.array([[0.0], [1.0]])
    Hs = [np.diag([1.0, 0.0]), np.outer([0.1, 1.0], [0.1, 1.0]),
          np.outer([0.8, -2.0], [0.8, -2.0])]
    C, metadata = optimize_harmonic_basis(CA, N, Hs, np.eye(1))
    boundary = np.sqrt(0.05) - 0.1
    reference_loss = metric_loss_gradient(CA + N * boundary, Hs, np.eye(1))[0]
    reference_loss += 1e-5 * boundary**2
    assert metadata["final_objective"] <= reference_loss + 1e-8
    margins, _ = chart_constraints(C, Hs, np.eye(1), 0.05)
    assert margins.min() > 0


def test_optimizer_iteration_budget_is_enforced():
    _, CA, N, _, Hs, _ = _random_reduced_problem()
    with pytest.raises(ArithmeticError, match="1-iteration budget"):
        optimize_harmonic_basis(CA, N, Hs, np.eye(3), max_iterations=1)
