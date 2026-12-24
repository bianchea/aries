from dataclasses import dataclass

import numpy as np
import pytest

from aries.internal_gaussian_kernel import (
    AmplitudePathSpec,
    BoundarySpec,
    CoordinateFactor,
    DiagonalHarmonicSurface,
    DenseHarmonicSurface,
    DirectGaussianContractionPlanner,
    GaussianBlock,
    GaussianFactor,
    DuschinskyHarmonicSurface,
    IntegrationSpec,
    IntegrationVariable,
    InteractionSpec,
    MomentEvaluator,
    MomentFamily,
    OutputSpec,
    PropagationSpec,
    RuntimeContext,
    compile_kernel,
    coordinate_expansion,
    gaussian_derivative_expansion_terms,
    ground_boundary,
    hermite_projection_expansion_terms,
    ht_linear_expansion,
    operator_interaction,
    ordered_amplitude_path,
    projected_boundary,
)


@dataclass(frozen=True)
class LaserSpec:
    field_id: str
    carrier_ref: str = None


@dataclass(frozen=True)
class TimeDomainTimeModel:
    label: str


@dataclass(frozen=True)
class ResolventTimeModel:
    label: str
    frequency_ref: str
    damping_ref: str
    lower: float = 0.0
    upper: float = None
    points: int = 128
    integrate: bool = True

    def integration_weight(self, _path, times, runtime_context, _propagation):
        tau = times[self.label]
        omega = runtime_context.parameter(self.frequency_ref)
        gamma = runtime_context.parameter(self.damping_ref)
        return np.exp((1j * omega - gamma) * tau)


@dataclass(frozen=True)
class CustomTimeModel:
    label: str
    weight_ref: str
    lower: float = 0.0
    upper: float = None
    points: int = 128
    integrate: bool = True


def test_moment_evaluator_returns_unnormalized_moments():
    A = np.array([[2.0]], dtype=complex)
    b = np.array([4.0], dtype=complex)
    c = 0.0
    families = (
        MomentFamily.from_coordinates(()),
        MomentFamily.from_coordinates((CoordinateFactor("n", "h"),)),
        MomentFamily.from_coordinates((CoordinateFactor("n", "h", 2),)),
    )

    values = MomentEvaluator(("n",), 1).evaluate(A, b, c, families)

    normalization = np.sqrt(np.pi) * np.exp(4.0)
    np.testing.assert_allclose(values[0], normalization)
    np.testing.assert_allclose(values[1], np.array([2.0 * normalization]))
    np.testing.assert_allclose(values[2], np.array([4.5 * normalization]))


def test_continuous_mehler_route_ignores_overflowed_principal_product():
    """Large-mode production normalization must stay in logarithmic form."""
    factor = GaussianFactor(
        (0,), np.eye(1), np.zeros(1),
        mehler_normalization_squared=complex(np.inf),
        mehler_log_normalization=0j,
        mehler_log_squared_continuous=0j)
    _, _, normalization, _ = MomentEvaluator._combined_mehler_normal_form(
        np.eye(1, dtype=complex), np.zeros(1, dtype=complex), 0j, (factor,),
        root_route="continuous", collect_metadata=False)
    np.testing.assert_allclose(normalization, np.sqrt(2*np.pi))


def _single_node_boundary(A, b, c=0.0):
    A = np.asarray(A, dtype=complex)
    b = np.asarray(b, dtype=complex)

    def provider(boundary, context):
        return (GaussianFactor(context.node_indices(boundary.node), A, b, c),)

    return provider


def test_compiled_kernel_contracts_linear_coordinate_moment():
    mean = np.array([0.2, -0.4], dtype=complex)
    path = AmplitudePathSpec(
        nodes=("n",),
        boundaries=(BoundarySpec("initial", "n", "g"),),
        interactions=(
            InteractionSpec(
                "dipole",
                "n",
                "mu",
                (ht_linear_expansion("mu1", "n", "h", ("h",)),),
            ),
        ),
        output=OutputSpec("kernel", ()),
    )
    kernel = compile_kernel(path)
    coefficients = {"mu1": np.array([3.0, 5.0], dtype=complex)}
    context = RuntimeContext(
        n_modes=2,
        coefficients=coefficients,
        boundary_factor_provider=_single_node_boundary(np.eye(2), mean),
    )

    result = kernel.evaluate(context)["kernel"]

    normalization = 2.0 * np.pi * np.exp(0.5 * np.dot(mean, mean))
    expected = normalization * np.dot(coefficients["mu1"], mean)
    np.testing.assert_allclose(result, expected)


def test_insertions_are_multiplied_before_moment_request():
    mean = np.array([0.2, -0.4], dtype=complex)
    mu = np.array([3.0, 5.0], dtype=complex)
    nu = np.array([-0.5, 7.0], dtype=complex)
    path = AmplitudePathSpec(
        nodes=("n",),
        boundaries=(BoundarySpec("initial", "n", "g"),),
        lasers=(
            LaserSpec("pump", carrier_ref="omega_p"),
            LaserSpec("probe", carrier_ref="omega_pr"),
        ),
        interactions=(
            InteractionSpec(
                "first",
                "n",
                "mu",
                (ht_linear_expansion("mu1", "n", "h", ("h",)),),
                field_refs=("pump",),
            ),
            InteractionSpec(
                "second",
                "n",
                "nu",
                (ht_linear_expansion("nu1", "n", "p", ("p",)),),
                field_refs=("probe",),
            ),
        ),
        output=OutputSpec("kernel", ()),
    )

    kernel = compile_kernel(path)

    assert len(kernel.moment_registry.families) == 1
    family = kernel.moment_registry.families[0]
    assert family.axes == ("h", "p")

    context = RuntimeContext(
        n_modes=2,
        coefficients={"mu1": mu, "nu1": nu},
        boundary_factor_provider=_single_node_boundary(np.eye(2), mean),
    )
    result = kernel.evaluate(context)["kernel"]

    normalization = 2.0 * np.pi * np.exp(0.5 * np.dot(mean, mean))
    second_moment = np.outer(mean, mean) + np.eye(2)
    expected = normalization * np.einsum("h,p,hp->", mu, nu, second_moment)
    np.testing.assert_allclose(result, expected)


def test_direct_contraction_handles_repeated_cubic_wick_moment():
    A = np.array([[2.0, 0.3], [0.3, 1.5]], dtype=complex)
    covariance = np.linalg.inv(A)
    mean = np.array([0.2, -0.1], dtype=complex)
    b = A @ mean
    left = np.array([[1.0, -0.5], [0.25, 2.0]], dtype=complex)
    middle = np.array([0.7, -1.2], dtype=complex)
    right = np.array([1.5, 0.4], dtype=complex)
    path = AmplitudePathSpec(
        nodes=("n",),
        boundaries=(BoundarySpec("initial", "n", "g"),),
        interactions=(
            InteractionSpec(
                "left",
                "n",
                "left",
                (coordinate_expansion("left", "n", "h", ("a", "h")),),
            ),
            InteractionSpec(
                "middle",
                "n",
                "middle",
                (coordinate_expansion("middle", "n", "h", ("h",)),),
            ),
            InteractionSpec(
                "right",
                "n",
                "right",
                (coordinate_expansion("right", "n", "h", ("h",)),),
            ),
        ),
        output=OutputSpec("kernel", ("a",)),
    )
    context = RuntimeContext(
        n_modes=2,
        coefficients={"left": left, "middle": middle, "right": right},
        boundary_factor_provider=_single_node_boundary(A, b),
    )

    result = compile_kernel(path).evaluate(context)["kernel"]

    normalization = (2.0 * np.pi) ** (2 / 2) * np.exp(0.5 * b @ mean) / np.sqrt(np.linalg.det(A))
    cubic = mean**3 + 3.0 * mean * np.diag(covariance)
    expected = normalization * np.einsum("ah,h,h,h->a", left, middle, right, cubic)
    np.testing.assert_allclose(result, expected)


def test_manual_cached_contraction_path_matches_numpy_einsum():
    rng = np.random.default_rng(123)
    operand_pairs = (
        (rng.normal(size=4), (0,)),
        (rng.normal(size=(3, 4)), (1, 2)),
        (rng.normal(size=(2, 4)), (3, 4)),
        (rng.normal(size=(4, 4)), (0, 2)),
        (rng.normal(size=(4, 4)), (0, 4)),
        (rng.normal(size=4), (2,)),
    )
    output_labels = (0, 3, 1)
    operands = []
    for array, labels in operand_pairs:
        operands.extend([array, labels])
    path = np.einsum_path(*operands, output_labels, optimize=True)[0]

    result = DirectGaussianContractionPlanner._execute_path(
        operand_pairs,
        output_labels,
        path,
    )
    expected = np.einsum(*operands, output_labels, optimize=True)

    np.testing.assert_allclose(result, expected)


def test_same_node_same_slot_is_canonicalized_as_power():
    mean = np.array([0.2, -0.4], dtype=complex)
    left = np.array([3.0, 5.0], dtype=complex)
    right = np.array([-0.5, 7.0], dtype=complex)
    path = AmplitudePathSpec(
        nodes=("n",),
        boundaries=(BoundarySpec("initial", "n", "g"),),
        interactions=(
            InteractionSpec(
                "left",
                "n",
                "left",
                (ht_linear_expansion("left", "n", "h", ("h",)),),
            ),
            InteractionSpec(
                "right",
                "n",
                "right",
                (ht_linear_expansion("right", "n", "h", ("h",)),),
            ),
        ),
        output=OutputSpec("kernel", ()),
    )

    kernel = compile_kernel(path)
    family = kernel.moment_registry.families[0]
    assert family.axes == ("h",)
    assert family.coordinate_factors == (CoordinateFactor("n", "h", 2),)

    context = RuntimeContext(
        n_modes=2,
        coefficients={"left": left, "right": right},
        boundary_factor_provider=_single_node_boundary(np.eye(2), mean),
    )
    result = kernel.evaluate(context)["kernel"]

    normalization = 2.0 * np.pi * np.exp(0.5 * np.dot(mean, mean))
    expected = normalization * np.dot(left * right, mean * mean + 1.0)
    np.testing.assert_allclose(result, expected)


def test_gaussian_derivative_helper_applies_quadratic_minus_half_factor():
    mean = np.array([0.3], dtype=complex)
    terms = gaussian_derivative_expansion_terms(
        dA_terms=(("dA", "n", "h", "n", "h", ("h", "h")),),
    )
    path = AmplitudePathSpec(
        nodes=("n",),
        boundaries=(BoundarySpec("initial", "n", "g"),),
        interactions=(InteractionSpec("derivative", "n", "dA", terms),),
        output=OutputSpec("kernel", ()),
    )
    context = RuntimeContext(
        n_modes=1,
        coefficients={"dA": np.array([[3.0]], dtype=complex)},
        boundary_factor_provider=_single_node_boundary(np.eye(1), mean),
    )

    result = compile_kernel(path).evaluate(context)["kernel"]

    normalization = np.sqrt(2.0 * np.pi) * np.exp(0.5 * mean[0] * mean[0])
    expected = -0.5 * 3.0 * normalization * (mean[0] * mean[0] + 1.0)
    np.testing.assert_allclose(result, expected)


def test_time_integration_uses_propagation_provider_at_grid_points():
    path = AmplitudePathSpec(
        nodes=("n",),
        propagations=(
            PropagationSpec(
                "edge",
                "n",
                "n",
                "e",
                TimeDomainTimeModel("tau"),
            ),
        ),
        boundaries=(BoundarySpec("initial", "n", "g"),),
        output=OutputSpec("kernel", ()),
        integration=IntegrationSpec((IntegrationVariable("tau", 0.0, 1.0, 1001),)),
    )

    def propagation_provider(propagation, context):
        tau = context.time_value(propagation.time_label)
        return (GaussianFactor(context.node_indices("n"), np.eye(1), np.zeros(1), -tau),)

    context = RuntimeContext(
        n_modes=1,
        propagation_factor_provider=propagation_provider,
    )
    result = compile_kernel(path).integrate(context)["kernel"]

    expected = np.sqrt(2.0 * np.pi) * (1.0 - np.exp(-1.0))
    np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)


def test_default_gaussian_data_providers_are_used():
    path = AmplitudePathSpec(
        nodes=("i", "f"),
        boundaries=(BoundarySpec("initial", "i", "g"),),
        propagations=(
            PropagationSpec(
                "edge",
                "i",
                "f",
                "e",
                TimeDomainTimeModel("tau"),
            ),
        ),
        output=OutputSpec("kernel", ()),
    )
    context = RuntimeContext(
        n_modes=1,
        boundary_gaussian_data={
            "initial": GaussianBlock(("i",), np.array([[2.0]]), np.array([0.4])),
        },
        propagation_gaussian_data={
            "edge": lambda evaluation_context: {
                "nodes": ("f",),
                "A": np.array([[3.0]]),
                "b": np.array([0.6]),
                "c": -evaluation_context.time_value("tau"),
            },
        },
    )

    result = compile_kernel(path).evaluate(context, {"tau": 0.25})["kernel"]

    expected_i = np.sqrt(np.pi) * np.exp(0.5 * 0.4 * 0.4 / 2.0)
    expected_f = np.sqrt(2.0 * np.pi / 3.0) * np.exp(0.5 * 0.6 * 0.6 / 3.0 - 0.25)
    np.testing.assert_allclose(result, expected_i * expected_f)


def test_diagonal_harmonic_surface_supplies_ground_boundary_factor():
    omega = 2.0
    displacement = 0.3
    path = AmplitudePathSpec(
        nodes=("n",),
        boundaries=(BoundarySpec("initial", "n", "g"),),
        output=OutputSpec("kernel", ()),
    )
    context = RuntimeContext(
        n_modes=1,
        surfaces={"g": DiagonalHarmonicSurface([omega], [displacement])},
    )

    result = compile_kernel(path).evaluate(context)["kernel"]

    norm = (omega / np.pi) ** 0.25
    expected = norm * np.sqrt(2.0 * np.pi / omega)
    np.testing.assert_allclose(result, expected)


def test_resolvent_time_model_infers_integration_and_weight():
    path = AmplitudePathSpec(
        nodes=("n",),
        propagations=(
            PropagationSpec(
                "edge",
                "n",
                "n",
                "e",
                ResolventTimeModel("tau", "omega", "gamma"),
            ),
        ),
        output=OutputSpec("kernel", ()),
    )

    def propagation_block(evaluation_context):
        tau = evaluation_context.time_value("tau")
        return {"nodes": ("n",), "A": np.eye(1), "b": np.zeros(1), "c": -tau}

    kernel = compile_kernel(path)
    assert kernel.integration is not None
    assert kernel.integration.variables[0].label == "tau"

    context = RuntimeContext(
        n_modes=1,
        parameters={"omega": 0.0, "gamma": 2.0},
        propagation_gaussian_data={"edge": propagation_block},
        integration_grids={"tau": np.linspace(0.0, 10.0, 2001)},
    )
    result = kernel.integrate(context)["kernel"]
    expected = np.sqrt(2.0 * np.pi) * (1.0 - np.exp(-30.0)) / 3.0
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


def test_custom_time_model_uses_named_weight_function():
    path = AmplitudePathSpec(
        nodes=("n",),
        propagations=(
            PropagationSpec(
                "edge",
                "n",
                "n",
                "e",
                CustomTimeModel("tau", "weight"),
            ),
        ),
        output=OutputSpec("kernel", ()),
    )

    def weight(_path, times, _context):
        return times["tau"]

    context = RuntimeContext(
        n_modes=1,
        propagation_gaussian_data={
            "edge": lambda _context: {
                "nodes": ("n",),
                "A": np.eye(1),
                "b": np.zeros(1),
                "c": 0.0,
            },
        },
        weight_functions={"weight": weight},
        integration_grids={"tau": np.linspace(0.0, 1.0, 1001)},
    )

    result = compile_kernel(path).integrate(context)["kernel"]
    expected = 0.5 * np.sqrt(2.0 * np.pi)
    np.testing.assert_allclose(result, expected, rtol=1e-8, atol=1e-8)


def test_integrate_tracks_phase_of_scalar_weight_with_normalization():
    path = AmplitudePathSpec(
        nodes=("n",),
        propagations=(
            PropagationSpec(
                "edge",
                "n",
                "n",
                "e",
                CustomTimeModel("tau", "weight"),
            ),
        ),
        output=OutputSpec("kernel", ()),
    )

    def weight(_path, times, _context):
        return np.exp(1j * np.pi * times["tau"])

    context = RuntimeContext(
        n_modes=1,
        propagation_gaussian_data={
            "edge": lambda _context: {
                "nodes": ("n",),
                "A": np.eye(1),
                "b": np.zeros(1),
                "c": 0.0,
            },
        },
        weight_functions={"weight": weight},
        integration_grids={"tau": np.array([0.0, 1.0, 2.0])},
    phase_tracking=True)

    result = compile_kernel(path).integrate(context)["kernel"]

    expected = 2.0 * np.sqrt(2.0 * np.pi)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_hermite_projection_expansion_terms_build_projected_boundary():
    path = AmplitudePathSpec(
        nodes=("n",),
        boundaries=(
            BoundarySpec(
                "final",
                "n",
                "g",
                kind="projected",
                expansion_terms=hermite_projection_expansion_terms("n", "h", 2),
            ),
        ),
        output=OutputSpec("kernel", ()),
    )
    context = RuntimeContext(
        n_modes=1,
        boundary_gaussian_data={"final": GaussianBlock(("n",), np.eye(1), np.zeros(1))},
    )

    result = compile_kernel(path).evaluate(context)["kernel"]
    expected = np.sqrt(2.0 * np.pi) * (2.0 / np.sqrt(8.0))
    np.testing.assert_allclose(result, expected)


def test_projected_boundary_helper_multiplies_slot_projections():
    boundary = projected_boundary("final", "n", "g", {"h": 1, "p": 1})
    path = AmplitudePathSpec(
        nodes=("n",),
        boundaries=(boundary,),
        output=OutputSpec("kernel", ()),
    )
    mean = np.array([0.2], dtype=complex)
    context = RuntimeContext(
        n_modes=1,
        boundary_gaussian_data={"final": GaussianBlock(("n",), np.eye(1), mean)},
    )

    result = compile_kernel(path).evaluate(context)["kernel"]
    normalization = np.sqrt(2.0 * np.pi) * np.exp(0.5 * np.dot(mean, mean))
    expected = normalization * 2.0 * (mean[0] * mean[0] + 1.0)
    np.testing.assert_allclose(result, expected)


def test_ordered_amplitude_path_and_operator_interaction_helpers():
    interaction = operator_interaction(
        "dipole",
        "node_0",
        "mu",
        output_indices=("a",),
        fc_ref="mu0",
        linear_ref="mu1",
    )
    path = ordered_amplitude_path(
        (),
        (),
        boundaries=(ground_boundary("initial", "node_0", "g"),),
        interactions=(interaction,),
        nodes=("node_0",),
        output_indices=("a",),
    )
    context = RuntimeContext(
        n_modes=2,
        coefficients={
            "mu0": np.array([1.5, -0.2], dtype=complex),
            "mu1": np.array([[2.0, -1.0], [0.25, 0.5]], dtype=complex),
        },
        boundary_gaussian_data={
            "initial": GaussianBlock(("node_0",), np.eye(2), np.array([0.1, -0.3])),
        },
    )

    result = compile_kernel(path).evaluate(context)["kernel"]
    mean = np.array([0.1, -0.3])
    normalization = 2.0 * np.pi * np.exp(0.5 * np.dot(mean, mean))
    expected = normalization * (
        context.coefficients["mu0"] + context.coefficients["mu1"] @ mean
    )
    np.testing.assert_allclose(result, expected)


def test_dense_harmonic_surface_matches_diagonal_ground_boundary_for_diagonal_matrix():
    omega = np.array([1.2, 2.3], dtype=float)
    displacement = np.array([0.1, -0.2], dtype=float)
    path = AmplitudePathSpec(
        nodes=("n",),
        boundaries=(BoundarySpec("initial", "n", "g"),),
        output=OutputSpec("kernel", ()),
    )
    diagonal_context = RuntimeContext(
        n_modes=2,
        surfaces={"g": DiagonalHarmonicSurface(omega, displacement)},
    )
    dense_context = RuntimeContext(
        n_modes=2,
        surfaces={"g": DenseHarmonicSurface(np.diag(omega), displacement)},
    )

    diagonal = compile_kernel(path).evaluate(diagonal_context)["kernel"]
    dense = compile_kernel(path).evaluate(dense_context)["kernel"]
    np.testing.assert_allclose(dense, diagonal)


def test_duschinsky_surface_matches_diagonal_for_identity_rotation():
    omega = np.array([1.2, 2.3], dtype=float)
    displacement = np.array([0.1, -0.2], dtype=float)
    path = AmplitudePathSpec(
        nodes=("n",),
        boundaries=(BoundarySpec("initial", "n", "e"),),
        output=OutputSpec("kernel", ()),
    )
    diagonal_context = RuntimeContext(
        n_modes=2,
        surfaces={"e": DiagonalHarmonicSurface(omega, displacement)},
    )
    duschinsky_context = RuntimeContext(
        n_modes=2,
        surfaces={"e": DuschinskyHarmonicSurface(omega, np.eye(2), displacement, reference="g")},
    )

    diagonal = compile_kernel(path).evaluate(diagonal_context)["kernel"]
    duschinsky = compile_kernel(path).evaluate(duschinsky_context)["kernel"]
    np.testing.assert_allclose(duschinsky, diagonal)


def test_multimode_orthogonal_duschinsky_matches_dense_and_caches_static_check(
        monkeypatch):
    rng = np.random.default_rng(902)
    modes = 4
    rotation, _ = np.linalg.qr(rng.normal(size=(modes, modes)))
    frequencies = np.linspace(0.8, 1.7, modes)
    displacement = np.linspace(-0.2, 0.25, modes)
    surface = DuschinskyHarmonicSurface(
        frequencies, rotation, displacement, energy=0.3, reference="g")
    omega, reference_displacement, energy = surface.dense_arrays(modes)
    path = AmplitudePathSpec(
        nodes=("a", "b"),
        boundaries=(
            BoundarySpec("initial", "a", "e"),
            BoundarySpec("final", "b", "e"),
        ),
        propagations=(
            PropagationSpec(
                "edge", "a", "b", "e", TimeDomainTimeModel("tau")),
        ),
        output=OutputSpec("kernel", ()),
    )
    rotated_context = RuntimeContext(
        n_modes=modes, surfaces={"e": surface})
    dense_context = RuntimeContext(
        n_modes=modes,
        surfaces={"e": DenseHarmonicSurface(
            omega, reference_displacement, energy)})
    orthogonality_checks = []
    original_check = DuschinskyHarmonicSurface.is_orthogonal

    def counted_check(self, n_modes, tolerance=1.0e-12):
        orthogonality_checks.append((id(self), n_modes, tolerance))
        return original_check(self, n_modes, tolerance)

    monkeypatch.setattr(
        DuschinskyHarmonicSurface, "is_orthogonal", counted_check)
    kernel = compile_kernel(path)
    rotated = kernel.evaluate_grid(
        rotated_context, {"tau": np.asarray([0.31, 0.47])})["kernel"]
    dense = kernel.evaluate_grid(
        dense_context, {"tau": np.asarray([0.31, 0.47])})["kernel"]
    np.testing.assert_allclose(rotated, dense, rtol=2e-12, atol=2e-12)
    assert len(orthogonality_checks) == 1
    assert len(rotated_context.surface_data_cache) == 2
    kernel.evaluate_grid(
        rotated_context, {"tau": np.asarray([0.19, 0.23])})
    assert len(orthogonality_checks) == 1
    assert len(rotated_context.surface_data_cache) == 2
    batched = kernel.evaluate_batch(
        rotated_context, ({"tau": 0.31}, {"tau": 0.47}))["kernel"]
    np.testing.assert_allclose(batched, rotated, rtol=2e-12, atol=2e-12)
    repeated = kernel.evaluate_batch(
        rotated_context,
        ({"tau": 0.31}, {"tau": 0.31}, {"tau": 0.47},
         {"tau": 0.31}))["kernel"]
    np.testing.assert_allclose(
        repeated, rotated[[0, 0, 1, 0]], rtol=2e-12, atol=2e-12)


def test_nonorthogonal_duschinsky_is_supported_and_strict_mode_rejects():
    modes = 2
    J = np.array([[1.0, 0.2], [0.0, 1.0]])
    surface = DuschinskyHarmonicSurface(
        frequencies=np.array([1.0, 1.2]),
        duschinsky=J,
        displacement=np.zeros(2),
    reference="g")
    np.testing.assert_array_equal(surface.arrays(modes)[1], J)

    strict_surface = DuschinskyHarmonicSurface(
        frequencies=np.array([1.0, 1.2]),
        duschinsky=J,
        displacement=np.zeros(2),
        coordinate_structure="orthogonal_normal_modes",
    reference="g")
    with pytest.raises(ValueError, match="Duschinsky matrix rejected"):
        strict_surface.arrays(modes)

def test_multimode_harmonic_overlap_has_correct_short_time_branch():
    frequencies = np.linspace(0.01, 0.06, 6)
    path = AmplitudePathSpec(
        nodes=("node_0", "node_1"),
        boundaries=(
            BoundarySpec("initial", "node_0", "g"),
            BoundarySpec("final", "node_1", "g"),
        ),
        propagations=(
            PropagationSpec("edge", "node_0", "node_1", "e", TimeDomainTimeModel("tau")),
        ),
        output=OutputSpec("kernel", ()),
    )
    context = RuntimeContext(
        n_modes=frequencies.size,
        surfaces={
            "g": DiagonalHarmonicSurface(frequencies, np.zeros_like(frequencies)),
            "e": DuschinskyHarmonicSurface(
                frequencies,
                np.eye(frequencies.size),
                np.zeros_like(frequencies),
                energy=-0.5 * np.sum(frequencies),
            reference="g"),
        },
    )

    result = compile_kernel(path).evaluate_grid(context, {"tau": np.array([1.0e-3])})[
        "kernel"
    ]

    np.testing.assert_allclose(result[0], 1.0, rtol=1.0e-10, atol=1.0e-10)


def test_stable_harmonic_prefactor_matches_global_normalization_for_chain():
    path = AmplitudePathSpec(
        nodes=("node_0", "node_1", "node_2"),
        boundaries=(
            BoundarySpec("initial", "node_0", "g"),
            BoundarySpec("final", "node_2", "g"),
        ),
        propagations=(
            PropagationSpec("edge_0", "node_0", "node_1", "e", TimeDomainTimeModel("t1")),
            PropagationSpec("edge_1", "node_1", "node_2", "g", TimeDomainTimeModel("t2")),
        ),
        interactions=(
            InteractionSpec(
                "linear",
                "node_1",
                "mu",
                (ht_linear_expansion("mu1", "node_1", "h", ("a", "h")),),
            ),
        ),
        output=OutputSpec("kernel", ("a",)),
    )
    surfaces = {
        "g": DenseHarmonicSurface(np.array([[1.2, 0.08], [0.08, 1.7]]), [0.1, -0.2]),
        "e": DenseHarmonicSurface(
            np.array([[1.5, -0.12], [-0.12, 2.1]]),
            [-0.15, 0.25],
            energy=0.4,
        ),
    }
    coefficients = {"mu1": np.array([[0.4, -0.2], [0.1, 0.3]], dtype=complex)}
    times = {"t1": 0.37, "t2": 0.22}

    stable = compile_kernel(path).evaluate(
        RuntimeContext(
            n_modes=2,
            surfaces=surfaces,
            coefficients=coefficients,
            stable_harmonic_prefactor=True,
        ),
        times,
    )["kernel"]
    global_det = compile_kernel(path).evaluate(
        RuntimeContext(
            n_modes=2,
            surfaces=surfaces,
            coefficients=coefficients,
            stable_harmonic_prefactor=False,
        ),
        times,
    )["kernel"]

    np.testing.assert_allclose(stable, global_det, rtol=1e-11, atol=1e-11)


def test_branch_continuous_global_det_matches_stable_prefactor_after_caustic():
    omega = 1.0
    path = AmplitudePathSpec(
        nodes=("node_0", "node_1"),
        boundaries=(
            BoundarySpec("initial", "node_0", "g"),
            BoundarySpec("final", "node_1", "g"),
        ),
        propagations=(
            PropagationSpec("edge", "node_0", "node_1", "e", TimeDomainTimeModel("tau")),
        ),
        output=OutputSpec("kernel", ()),
    )
    surfaces = {
        "g": DiagonalHarmonicSurface([omega], [0.0]),
        "e": DiagonalHarmonicSurface([omega], [0.0], energy=-0.5 * omega),
    }
    times = {"tau": np.array([3.2])}

    stable = compile_kernel(path).evaluate_grid(
        RuntimeContext(
            n_modes=1,
            surfaces=surfaces,
            stable_harmonic_prefactor=True,
            phase_tracking=False,
        ),
        times,
    )["kernel"][0]
    global_det = compile_kernel(path).evaluate_grid(
        RuntimeContext(
            n_modes=1,
            surfaces=surfaces,
            stable_harmonic_prefactor=False,
            phase_tracking=False,
        ),
        times,
    )["kernel"][0]

    np.testing.assert_allclose(stable, 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(global_det, 1.0, rtol=1e-12, atol=1e-12)


def test_stable_harmonic_prefactor_falls_back_for_custom_gaussian_data():
    path = AmplitudePathSpec(
        nodes=("n",),
        boundaries=(BoundarySpec("initial", "n", "g"),),
        output=OutputSpec("kernel", ()),
    )
    context = RuntimeContext(
        n_modes=1,
        boundary_gaussian_data={"initial": GaussianBlock(("n",), np.array([[2.0]]), np.array([0.4]))},
        stable_harmonic_prefactor=True,
    )

    result = compile_kernel(path).evaluate(context)["kernel"]

    expected = np.sqrt(np.pi) * np.exp(0.5 * 0.4 * 0.4 / 2.0)
    np.testing.assert_allclose(result, expected)


def test_evaluate_grid_stacks_outputs_over_time_axes():
    path = AmplitudePathSpec(
        nodes=("n",),
        propagations=(
            PropagationSpec("edge", "n", "n", "e", TimeDomainTimeModel("tau")),
        ),
        output=OutputSpec("kernel", ()),
    )

    def propagation_provider(propagation, context):
        tau = context.time_value(propagation.time_label)
        return (GaussianFactor(context.node_indices("n"), np.eye(1), np.zeros(1), -tau),)

    context = RuntimeContext(n_modes=1, propagation_factor_provider=propagation_provider)
    grid = np.array([0.0, 0.5, 1.0])
    result = compile_kernel(path).evaluate_grid(context, {"tau": grid})["kernel"]
    expected = np.sqrt(2.0 * np.pi) * np.exp(-grid)
    np.testing.assert_allclose(result, expected)


def test_evaluate_grid_tracks_scalar_gaussian_phase_when_requested():
    path = AmplitudePathSpec(
        nodes=("n",),
        propagations=(
            PropagationSpec("edge", "n", "n", "e", TimeDomainTimeModel("tau")),
        ),
        output=OutputSpec("kernel", ()),
    )

    def propagation_provider(propagation, context):
        tau = context.time_value(propagation.time_label)
        return (
            GaussianFactor(
                context.node_indices("n"),
                np.eye(1),
                np.zeros(1),
                1j * np.pi * tau,
            ),
        )

    context = RuntimeContext(n_modes=1, propagation_factor_provider=propagation_provider, phase_tracking=True)
    grid = np.array([0.0, 1.0, 2.0])
    result = compile_kernel(path).evaluate_grid(context, {"tau": grid})["kernel"]

    expected = np.full(grid.shape, np.sqrt(2.0 * np.pi), dtype=complex)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_evaluate_grid_can_disable_scalar_gaussian_phase_tracking():
    path = AmplitudePathSpec(
        nodes=("n",),
        propagations=(
            PropagationSpec("edge", "n", "n", "e", TimeDomainTimeModel("tau")),
        ),
        output=OutputSpec("kernel", ()),
    )

    def propagation_provider(propagation, context):
        tau = context.time_value(propagation.time_label)
        return (
            GaussianFactor(
                context.node_indices("n"),
                np.eye(1),
                np.zeros(1),
                1j * np.pi * tau,
            ),
        )

    context = RuntimeContext(
        n_modes=1,
        propagation_factor_provider=propagation_provider,
        phase_tracking=False,
    )
    grid = np.array([0.0, 1.0, 2.0])
    result = compile_kernel(path).evaluate_grid(context, {"tau": grid})["kernel"]

    expected = np.sqrt(2.0 * np.pi) * np.exp(1j * np.pi * grid)
    np.testing.assert_allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize("J", [
    np.array([[1.7]]),
    np.array([[1.0, 0.35], [0.0, 1.0]]),
])
def test_nonorthogonal_coordinate_map_preserves_same_surface_autocorrelation(J):
    """Scaling/shear coordinates must not change a normalized autocorrelation."""

    modes = J.shape[0]
    frequencies = np.linspace(0.8, 1.3, modes)
    displacement = np.linspace(-0.15, 0.2, modes)
    surface = DuschinskyHarmonicSurface(
        frequencies, J, displacement, coordinate_structure="general_linear", reference="g")
    identity_surface = DuschinskyHarmonicSurface(
        frequencies, np.eye(modes), displacement, reference="g")
    path = AmplitudePathSpec(
        nodes=("a", "b"),
        boundaries=(
            BoundarySpec("initial", "a", "e"),
            BoundarySpec("final", "b", "e"),
        ),
        propagations=(
            PropagationSpec("edge", "a", "b", "e", TimeDomainTimeModel("tau")),
        ),
        output=OutputSpec("kernel", ()),
    )
    kernel = compile_kernel(path)
    times = {"tau": np.array([0.19, 0.37, 0.53])}
    general = kernel.evaluate_grid(
        RuntimeContext(n_modes=modes, surfaces={"e": surface}), times)["kernel"]
    identity = kernel.evaluate_grid(
        RuntimeContext(n_modes=modes, surfaces={"e": identity_surface}), times)["kernel"]
    np.testing.assert_allclose(general, identity, rtol=3e-12, atol=3e-12)


def test_nonorthogonal_scalar_and_batched_paths_agree():
    J = np.array([[1.2, 0.3], [-0.1, 0.9]])
    surface = DuschinskyHarmonicSurface(
        [0.7, 1.4], J, [0.1, -0.2],
        coordinate_structure="general_linear", reference="g")
    path = AmplitudePathSpec(
        nodes=("a", "b"),
        boundaries=(BoundarySpec("initial", "a", "e"),
                    BoundarySpec("final", "b", "e")),
        propagations=(PropagationSpec(
            "edge", "a", "b", "e", TimeDomainTimeModel("tau")),),
        output=OutputSpec("kernel", ()),
    )
    kernel = compile_kernel(path)
    runtime = RuntimeContext(n_modes=2, surfaces={"e": surface})
    values = [0.21, 0.38]
    scalar = np.asarray([kernel.evaluate(runtime, {"tau": t})["kernel"]
                         for t in values])
    batched = kernel.evaluate_batch(
        runtime, tuple({"tau": t} for t in values))["kernel"]
    np.testing.assert_allclose(batched, scalar, rtol=3e-12, atol=3e-12)


def test_nonorthogonal_surface_exposes_induced_kinetic_metric():
    J = np.array([[1.2, 0.3], [-0.1, 0.9]])
    K = np.array([0.2, -0.15])
    omega = np.array([0.7, 1.4])
    surface = DuschinskyHarmonicSurface(
        omega, J, K, energy=0.4, coordinate_structure="general_linear", reference="g")
    G, F, h, c = surface.hamiltonian_arrays(2)
    inverse = np.linalg.inv(J)
    np.testing.assert_allclose(G, inverse @ inverse.T)
    np.testing.assert_allclose(F, J.T @ np.diag(omega**2) @ J)
    np.testing.assert_allclose(h, -J.T @ np.diag(omega**2) @ K)
    assert c == pytest.approx(0.4 + 0.5*K@np.diag(omega**2)@K)
