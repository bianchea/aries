"""Two endpoint harmonic models in one frozen internal chart."""

from dataclasses import dataclass, replace

import numpy as np

from ..geometry import center_of_mass, superpose
from ..vibrational.harmonic import HarmonicTransform, harmonic_curvatures
from .dic_basis import conventional_basis, primitive_null_space, reference_normal_gauge
from .duschinsky import builder_transform, harmonic_transform
from .geometric_adapter import common_primitive_adapter
from .optimization import (
    chart_constraints,
    normalized_metric_eigenvalues,
    optimize_harmonic_basis,
)
from .state_model import build_state_model
from .topology import build_common_topology
from .units import cartesian_masses, coordinates


@dataclass(frozen=True)
class InternalCoordinateResult:
    """Low-level coordinate result; rotation maps raw target into initial frame."""

    transform: HarmonicTransform
    primitives: object
    C: np.ndarray
    model_initial: object
    model_target: object
    J_builder: np.ndarray
    K_builder: np.ndarray
    target_to_initial_rotation: np.ndarray
    metadata: dict


def _align_target(initial, target, masses, hessian, gradient):
    """Use the project's canonical mass-weighted alignment and rotate derivatives."""
    rotation, _ = superpose(initial.T, target.T, masses)
    R = rotation.T
    target = (R @ (target.T - center_of_mass(target.T, masses)[:, None])).T
    T = np.kron(np.eye(len(masses)), R)
    rotated = None if hessian is None else T @ hessian @ T.T
    return target, rotated, T @ gradient, R


def build_internal_coordinate_result(
    symbols,
    masses_amu,
    x_initial,
    x_target,
    hessian_initial,
    hessian_target,
    *,
    gradient_initial=None,
    gradient_target=None,
    reference_state,
    coordinate_policy="conventional",
    align=True,
    bond_scale=1.3,
    covalent_radii=None,
    add_bonds=(),
    remove_bonds=(),
    rank_threshold=1e-8,
    chart_lower=0.05,
    chart_upper=None,
    regularization=1e-5,
    metric_weight=1.0,
    momentum_covariance=None,
    potential_path=None,
    max_iterations=200,
    primitive_adapter=None,
):
    """Create a shared chart and canonical transform from atom-major bohr data.

    Hessians/gradients are Hartree derivatives; masses are amu. Reference state
    is explicitly initial or target. potential_path, when supplied, is a list
    of (geometry, Cartesian gradient) in the aligned initial frame.
    A supplied primitive_adapter supports controlled analytical reference models.
    """
    if reference_state not in ("initial", "target"):
        raise ValueError("reference_state must be 'initial' or 'target'")
    if coordinate_policy not in ("conventional", "optimized_harmonic"):
        raise ValueError("coordinate_policy must be conventional or optimized_harmonic")
    if potential_path is not None and coordinate_policy != "optimized_harmonic":
        raise ValueError(
            "potential_path requires optimized_harmonic coordinate selection"
        )
    initial, target = coordinates(x_initial).copy(), coordinates(x_target).copy()
    masses = np.asarray(masses_amu, float)
    mass = cartesian_masses(masses)
    n = len(masses)
    if initial.shape != (n, 3) or target.shape != initial.shape or len(symbols) != n:
        raise ValueError(
            "endpoint geometry, symbols and masses must have matching atom counts"
        )
    Hi = np.asarray(hessian_initial, float)
    Hf = None if hessian_target is None else np.asarray(hessian_target, float)
    if Hf is None:
        reference_state = "initial"
    gi = (
        np.zeros(3 * n)
        if gradient_initial is None
        else np.asarray(gradient_initial, float).reshape(-1)
    )
    gf = (
        np.zeros(3 * n)
        if gradient_target is None
        else np.asarray(gradient_target, float).reshape(-1)
    )
    if (
        Hi.shape != (3 * n, 3 * n)
        or (Hf is not None and Hf.shape != Hi.shape)
        or gi.shape != (3 * n,)
        or gf.shape != gi.shape
    ):
        raise ValueError("Cartesian Hessian/gradient dimensions do not match endpoints")
    if align:
        initial -= center_of_mass(initial.T, masses)
        target, Hf, gf, target_to_initial_rotation = _align_target(
            initial, target, masses, Hf, gf
        )
    else:
        target_to_initial_rotation = np.eye(3)
    if primitive_adapter is None:
        topology = build_common_topology(
            symbols,
            initial,
            target,
            bond_scale=bond_scale,
            covalent_radii=covalent_radii,
            add_bonds=add_bonds,
            remove_bonds=remove_bonds,
        )
        adapter, pool_sizes = common_primitive_adapter(topology, initial, target)
    else:
        adapter, pool_sizes = primitive_adapter, None
    reference = initial if reference_state == "initial" else target
    Bref = adapter.wilson_B(reference)
    linear = np.linalg.matrix_rank(reference - reference.mean(axis=0), tol=1e-8) <= 1
    rank = 3 * n - (5 if linear else 6)
    C0 = conventional_basis(Bref, rank=rank, relative_threshold=rank_threshold)
    # Every interpolation point is checked; invalid structures cannot be dropped.
    geometries = [(1 - t) * initial + t * target for t in np.linspace(0, 1, 5)]
    Bs = []
    for index, x in enumerate(geometries):
        try:
            adapter.values(x)
            Bs.append(adapter.wilson_B(x))
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(
                f"invalid interpolated primitive chart at t={index / 4:g}: {exc}"
            ) from exc
    Hs = [(B / mass) @ B.T for B in Bs]
    samples = None
    if potential_path is not None:
        samples = []
        for x, g in potential_path:
            adapter.values(x)
            B = adapter.wilson_B(x)
            Hs.append((B / mass) @ B.T)
            gradient = np.asarray(g, float).reshape(-1)
            if gradient.shape != mass.shape or not np.all(np.isfinite(gradient)):
                raise ValueError(
                    "potential_path gradient must have finite atom-major Cartesian shape"
                )
            samples.append((B, adapter.difference(x, reference), gradient))
        if not samples:
            raise ValueError("potential_path cannot be empty")
    C = C0
    optimization = None
    if coordinate_policy == "optimized_harmonic":
        Href, gref = (Hi, gi) if reference_state == "initial" else (Hf, gf)
        model = build_state_model(adapter, reference, C0, masses, Href, gref)
        CA = reference_normal_gauge(C0, model.L)
        reference_metric = CA.T @ ((Bref / mass) @ Bref.T) @ CA
        signed_curvatures = harmonic_curvatures(model.frequencies)
        reference_force = np.diag(signed_curvatures)
        normal_model = build_state_model(adapter, reference, CA, masses, Href, gref)
        if not np.allclose(
            reference_metric, np.eye(rank), atol=1e-8
        ) or not np.allclose(normal_model.F, reference_force, rtol=1e-7, atol=1e-12):
            raise ArithmeticError(
                "reference normal gauge did not close the local harmonic model"
            )
        N = primitive_null_space(Bref, relative_threshold=rank_threshold)
        C, optimization = optimize_harmonic_basis(
            CA,
            N,
            Hs,
            reference_metric,
            regularization=regularization,
            metric_weight=metric_weight,
            chart_lower=chart_lower,
            chart_upper=chart_upper,
            momentum_covariance=momentum_covariance,
            potential_samples=samples,
            reference_force=reference_force,
            reference_gradient=normal_model.gradient,
            masses=mass,
            max_iterations=max_iterations,
        )
        if not np.allclose(C.T @ Bref, CA.T @ Bref, rtol=1e-9, atol=1e-9):
            raise ArithmeticError(
                "null-space optimization changed the reference Wilson matrix"
            )
    ref_G = C.T @ ((Bref / mass) @ Bref.T) @ C
    margins, _ = chart_constraints(
        C, Hs, ref_G, chart_lower, chart_upper, with_gradients=False
    )
    if np.min(margins) <= 0:
        raise ArithmeticError("common chart violates metric eigenvalue bounds")
    chart_eigenvalues = normalized_metric_eigenvalues(C, Hs, ref_G)
    first = build_state_model(adapter, initial, C, masses, Hi, gi)
    if Hf is None:
        # Keep the initial harmonic model, but map derivatives at the target geometry.
        B = C.T @ adapter.wilson_B(target)
        A = np.linalg.solve((B / mass) @ B.T, B / mass).T
        last = replace(first, gradient=A.T @ gf, cartesian_mode_vectors=A @ first.L)
    else:
        last = build_state_model(adapter, target, C, masses, Hf, gf)
    if coordinate_policy == "optimized_harmonic":
        final_reference = first if reference_state == "initial" else last
        if not np.allclose(
            final_reference.G, np.eye(rank), atol=1e-8
        ) or not np.allclose(final_reference.F, reference_force, rtol=1e-7, atol=1e-12):
            raise ArithmeticError(
                "optimized chart changed the reference harmonic model"
            )
    difference = C.T @ adapter.difference(initial, target)
    if Hf is None:
        Jfi = np.eye(rank)
        Kfi = np.linalg.solve(first.L, difference)
        transform = HarmonicTransform(first.frequencies, first.frequencies, Jfi, -Kfi)
    else:
        Jfi, Kfi = builder_transform(first.L, last.L, difference)
        transform = harmonic_transform(first, last, difference)
    return InternalCoordinateResult(
        transform,
        adapter,
        C,
        first,
        last,
        Jfi,
        Kfi,
        target_to_initial_rotation,
        {
            "convention": transform.convention,
            "reference_state": reference_state,
            "coordinate_policy": coordinate_policy,
            "endpoint_pool_sizes": pool_sizes,
            "primitive_count": Bref.shape[0],
            "rank": rank,
            "optimization": optimization,
            "metric_eigenvalues": chart_eigenvalues,
            "minimum_metric_eigenvalue": float(np.min(chart_eigenvalues)),
            "maximum_metric_eigenvalue": float(np.max(chart_eigenvalues)),
            "maximum_geometry_displacement": float(
                np.max(np.linalg.norm(target - initial, axis=1), initial=0.0)
            ),
            "minimum_chart_margin": float(np.min(margins)),
            "condition_number_J": transform.condition_number,
            "abs_det_J": transform.abs_det_J,
            "orthogonality_residual_J": transform.orthogonality_residual,
        },
    )
