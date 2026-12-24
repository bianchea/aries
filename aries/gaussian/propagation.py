"""Runtime contexts, boundary factors and harmonic propagation."""

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Mapping, Optional
import numpy as np
from .graph import (
    AmplitudePathSpec,
    BoundarySpec,
    PropagationSpec,
)
from .surfaces import (
    DenseHarmonicSurface,
    DiagonalHarmonicSurface,
    DuschinskyHarmonicSurface,
    GaussianBlock,
    GaussianFactor,
)


def _resolve_runtime_value(value, evaluation_context):
    if callable(value):
        return value(evaluation_context)
    return value


def _gaussian_block_from_data(data, default_nodes, evaluation_context):
    data = _resolve_runtime_value(data, evaluation_context)
    if isinstance(data, GaussianFactor):
        return data
    if isinstance(data, GaussianBlock):
        nodes = data.nodes
        A = data.A
        b = data.b
        c = data.c
    else:
        nodes = tuple(data.get("nodes", default_nodes))
        A = data["A"]
        b = data.get("b", np.zeros(len(nodes) * evaluation_context.n_modes))
        c = data.get("c", 0.0 + 0.0j)
    variables = []
    for node in nodes:
        variables.extend(evaluation_context.node_indices(node))
    return GaussianFactor(
        tuple(variables),
        _resolve_runtime_value(A, evaluation_context),
        _resolve_runtime_value(b, evaluation_context),
        _resolve_runtime_value(c, evaluation_context),
    )


class EvaluationContext:
    """Runtime helper passed to Gaussian factor providers."""

    def __init__(self, runtime_context, nodes, times,
                 mehler_coordinate_scaling=False, compact_mode_blocks=False):
        self.compact_mode_blocks = bool(compact_mode_blocks)
        self.runtime_context = runtime_context
        self.nodes = tuple(nodes)
        self.times = dict(times or {})
        self.n_modes = int(runtime_context.n_modes)
        self.mehler_coordinate_scaling = bool(mehler_coordinate_scaling)
        self._node_offsets = {
            node: index * self.n_modes for index, node in enumerate(self.nodes)
        }

    def node_indices(self, node):
        start = self._node_offsets[str(node)]
        return tuple(range(start, start + self.n_modes))

    def variable_index(self, node, mode_index):
        return self._node_offsets[str(node)] + int(mode_index)

    def time_value(self, label, default=None):
        if label in self.times:
            return self.times[label]
        if default is not None:
            return default
        raise KeyError("missing time value %r" % label)


@dataclass
class RuntimeContext:
    """Runtime numerical data and providers for a compiled kernel."""

    n_modes: int
    coefficients: Mapping[str, Any] = field(default_factory=dict)
    parameters: Mapping[str, Any] = field(default_factory=dict)
    surfaces: Mapping[str, DiagonalHarmonicSurface] = field(default_factory=dict)
    boundary_gaussian_data: Mapping[str, Any] = field(default_factory=dict)
    propagation_gaussian_data: Mapping[str, Any] = field(default_factory=dict)
    boundary_factor_provider: Optional[Callable[[BoundarySpec, EvaluationContext], Iterable[GaussianFactor]]] = None
    propagation_factor_provider: Optional[Callable[[PropagationSpec, EvaluationContext], Iterable[GaussianFactor]]] = None
    integration_weight_provider: Optional[Callable[[AmplitudePathSpec, Mapping[str, float], "RuntimeContext"], complex]] = None
    weight_functions: Mapping[str, Callable[[AmplitudePathSpec, Mapping[str, float], "RuntimeContext"], complex]] = field(default_factory=dict)
    integration_grids: Mapping[str, Any] = field(default_factory=dict)
    integration_cutoffs: Mapping[str, float] = field(default_factory=dict)
    default_infinite_cutoff: float = 20.0
    # Certified on harmonic pointwise responses; independent of backend guards.
    # Zero disables finite-time approximation but retains exact identity edges.
    short_time_identity_threshold: float = 2.0e-5
    phase_tracking: bool = False
    phase_tracking_threshold: float = math.pi / 2.0
    stable_harmonic_prefactor: bool = True
    matrix_eigendecomposition_cache: Dict[Any, Any] = field(default_factory=dict)
    surface_data_cache: Dict[Any, Any] = field(default_factory=dict)
    propagation_factor_cache: Dict[Any, Any] = field(default_factory=dict)
    propagation_factor_cache_maxsize: int = 16384
    boundary_factor_cache: Dict[Any, Any] = field(default_factory=dict)
    trace: Any = None
    gaussian_diagnostic_observer: Any = None
    gaussian_backend: str = "auto"
    gaussian_dispatch_provenance: Any = None
    gaussian_workload_inventory_cache: Dict[Any, Any] = field(default_factory=dict)
    block_chain_cache: Dict[Any, Any] = field(default_factory=dict)
    block_chain_diagnostics: list = field(default_factory=list)
    # Explicit validation/production telemetry.  Empty unless callers inspect
    # it; records contain no arrays and therefore have bounded size per call.
    gaussian_backend_trace: list = field(default_factory=list)

    def __post_init__(self):
        self.n_modes = int(self.n_modes)
        if self.n_modes < 1:
            raise ValueError("n_modes must be positive")
        self.short_time_identity_threshold = float(self.short_time_identity_threshold)
        if not math.isfinite(self.short_time_identity_threshold) or self.short_time_identity_threshold < 0:
            raise ValueError("short_time_identity_threshold must be finite and nonnegative")
        self.phase_tracking = bool(self.phase_tracking)
        self.phase_tracking_threshold = float(self.phase_tracking_threshold)
        self.stable_harmonic_prefactor = bool(self.stable_harmonic_prefactor)
        if self.phase_tracking_threshold <= 0.0:
            raise ValueError("phase_tracking_threshold must be positive")
        if self.matrix_eigendecomposition_cache is None:
            self.matrix_eigendecomposition_cache = {}
        if self.surface_data_cache is None:
            self.surface_data_cache = {}
        if self.propagation_factor_cache is None:
            self.propagation_factor_cache = {}
        self.propagation_factor_cache_maxsize = int(
            self.propagation_factor_cache_maxsize)
        if self.propagation_factor_cache_maxsize < 0:
            raise ValueError(
                "propagation_factor_cache_maxsize must be nonnegative")
        if self.boundary_factor_cache is None:
            self.boundary_factor_cache = {}
        if self.block_chain_cache is None:
            self.block_chain_cache = {}
        if self.block_chain_diagnostics is None:
            self.block_chain_diagnostics = []
        if self.gaussian_backend_trace is None:
            self.gaussian_backend_trace = []
        from aries.auto_phase_safe_gaussian import DispatchProvenance,normalize_backend
        self.gaussian_backend=normalize_backend(self.gaussian_backend)
        if self.gaussian_dispatch_provenance is None:
            self.gaussian_dispatch_provenance=DispatchProvenance()

    def parameter(self, ref, default=None):
        if ref is None:
            return default
        if ref in self.parameters:
            return self.parameters[ref]
        if default is not None:
            return default
        raise KeyError("missing runtime parameter %r" % ref)


def _surface_from_context(runtime_context, surface_id):
    surface = runtime_context.surfaces[str(surface_id)]
    if isinstance(surface, (DiagonalHarmonicSurface, DenseHarmonicSurface, DuschinskyHarmonicSurface)):
        return surface
    surface_data = dict(surface)
    if "duschinsky" in surface_data:
        return DuschinskyHarmonicSurface(**surface_data)
    if "omega_matrix" in surface_data:
        return DenseHarmonicSurface(**surface_data)
    return DiagonalHarmonicSurface(**surface_data)


def _surface_omega_matrix(surface, n_modes):
    if isinstance(surface, DiagonalHarmonicSurface):
        omega, displacement, energy = surface.arrays(n_modes)
        return np.diag(omega), displacement, energy
    if isinstance(surface, DuschinskyHarmonicSurface):
        return surface.dense_arrays(n_modes)
    return surface.arrays(n_modes)


def _cached_surface_is_orthogonal(runtime_context, surface_id, surface,
                                  tolerance=1.0e-12):
    """Check a static surface coordinate map once per runtime/model identity."""

    raw_surface = runtime_context.surfaces[str(surface_id)]
    key = ("surface_orthogonality", str(surface_id), runtime_context.n_modes,
           id(raw_surface), float(tolerance))
    cache = runtime_context.surface_data_cache
    if key not in cache:
        cache[key] = surface.is_orthogonal(runtime_context.n_modes, tolerance)
    return cache[key]


def _surface_propagation_data(runtime_context, surface_id):
    """Return oscillator data plus an optional reference-coordinate map.

    Orthogonal Duschinsky maps keep the established dense fast path bit-for-bit.
    A non-orthogonal map is propagated in its native canonical coordinates and
    transformed back with the exact coordinate-kernel Jacobian.
    """

    raw_surface = runtime_context.surfaces[str(surface_id)]
    surface = _surface_from_context(runtime_context, surface_id)
    if not (isinstance(surface, DuschinskyHarmonicSurface)
            and not _cached_surface_is_orthogonal(
                runtime_context, surface_id, surface)):
        omega, displacement, energy = _cached_surface_omega_matrix(
            runtime_context, surface_id)
        return omega, displacement, energy, None, 1.0

    key = ("surface_affine_propagation_data", str(surface_id),
           runtime_context.n_modes, id(raw_surface))
    cache = runtime_context.surface_data_cache
    if key not in cache:
        cache[key] = surface.propagation_arrays(runtime_context.n_modes)
    return cache[key]


def _transform_propagator_coordinates(A, b, coordinate_map):
    """Apply the same linear coordinate map to both propagator endpoints."""

    modes = coordinate_map.shape[0]
    transform = np.zeros((2 * modes, 2 * modes), dtype=complex)
    transform[:modes, :modes] = coordinate_map
    transform[modes:, modes:] = coordinate_map
    return transform.T @ A @ transform, transform.T @ b


def _cached_surface_omega_matrix(runtime_context, surface_id):
    """Return immutable dense surface data, prepared once per runtime.

    This is deliberately mode-count agnostic.  In particular, an orthogonal
    Duschinsky rotation is lowered to its dense reference-coordinate matrix
    once rather than once per sampled entry.
    """

    surface = _surface_from_context(runtime_context, surface_id)
    key = ("surface_dense_data", str(surface_id), runtime_context.n_modes,
           id(runtime_context.surfaces[str(surface_id)]))
    cache = runtime_context.surface_data_cache
    if key not in cache:
        omega, displacement, energy = _surface_omega_matrix(
            surface, runtime_context.n_modes)
        omega = np.asarray(omega, dtype=complex)
        displacement = np.asarray(displacement, dtype=complex)
        omega.setflags(write=False)
        displacement.setflags(write=False)
        cache[key] = (omega, displacement, complex(energy))
    return cache[key]


def _cached_eigendecomposition(runtime_context, key, matrix):
    cache = runtime_context.matrix_eigendecomposition_cache
    if key not in cache:
        from .block_chain import _is_diagonal
        if _is_diagonal(matrix):
            # Preserve the common coordinate basis, including degenerate modes.
            vectors = np.eye(len(matrix), dtype=complex)
            cache[key] = (np.diag(matrix).copy(), vectors, vectors)
        else:
            values, vectors = np.linalg.eig(matrix)
            cache[key] = (values, vectors, np.linalg.inv(vectors))
    return cache[key]


def _matrix_function_from_eigendecomposition(decomposition, func):
    values, vectors, inverse = decomposition
    if vectors is inverse:  # Exact diagonal decomposition from the cache.
        return np.diag(func(values)), values
    return (vectors * func(values)) @ inverse, values


def _right_solve(numerator, denominator):
    """Return numerator @ inv(denominator) without forming the inverse."""

    return np.linalg.solve(denominator.T, numerator.T).T


def _logdet_I_minus(matrix):
    return np.sum(np.log(1.0 - np.linalg.eigvals(matrix)))


def _cayley_from_width(Gamma, omega_decomposition):
    values, vectors, inverse = omega_decomposition
    omega_inv_sqrt = (vectors * (1.0 / np.sqrt(values))) @ inverse
    B = omega_inv_sqrt @ Gamma @ omega_inv_sqrt
    identity = np.eye(B.shape[0], dtype=complex)
    return _right_solve(B - identity, B + identity)


def _stable_harmonic_step_logdet(Gamma, omega_decomposition, tau):
    values, vectors, inverse = omega_decomposition
    Z = _cayley_from_width(Gamma, omega_decomposition)
    V = (vectors * np.exp(-1j * values * tau)) @ inverse
    Z_new = V @ Z @ V
    return (
        -0.5j * np.sum(values) * tau
        + 0.5 * _logdet_I_minus(Z)
        - 0.5 * _logdet_I_minus(Z_new)
    )


def _stable_overlap_logdet(Gamma, reference_Gamma):
    decomposition = np.linalg.eig(reference_Gamma)
    values, vectors = decomposition
    inverse = np.linalg.inv(vectors)
    reference_decomposition = (values, vectors, inverse)
    Z = _cayley_from_width(Gamma, reference_decomposition)
    n_modes = Gamma.shape[0]
    return (
        0.5 * n_modes * np.log(np.pi)
        - 0.5 * np.sum(np.log(values))
        + 0.5 * _logdet_I_minus(Z)
    )


def harmonic_ground_boundary_factor(boundary, evaluation_context):
    """Build the normalized ground-state Gaussian factor for one node."""

    omega_matrix, displacement, _energy = _cached_surface_omega_matrix(
        evaluation_context.runtime_context, boundary.surface)
    A = omega_matrix
    b = omega_matrix @ displacement
    sign, logabsdet = np.linalg.slogdet(omega_matrix)
    logdet = logabsdet + np.log(sign)
    c = (
        0.25 * (logdet - evaluation_context.n_modes * np.log(np.pi))
        - 0.5 * (displacement @ omega_matrix @ displacement)
    )
    if boundary.conjugate:
        A = A.conj()
        b = b.conj()
        c = complex(c).conjugate()
    if evaluation_context.compact_mode_blocks:
        from .block_chain import ModeDiagonalMatrix, _is_diagonal
        if _is_diagonal(A):
            A = ModeDiagonalMatrix(np.diag(A)[None, None, :])
    return GaussianFactor(evaluation_context.node_indices(boundary.node), A, b, c)


def _harmonic_factor_key(propagation, evaluation_context):
    tau = complex(evaluation_context.time_value(propagation.time_label))
    return (
        "harmonic_propagation_factor/v1", str(propagation.surface),
        str(propagation.start_node), str(propagation.end_node),
        float(tau.real), float(tau.imag), bool(propagation.conjugate),
        evaluation_context.n_modes,
        bool(evaluation_context.mehler_coordinate_scaling),
        evaluation_context.compact_mode_blocks)


def harmonic_propagation_factor(propagation, evaluation_context):
    """Build a real-time harmonic propagator Gaussian factor.

    Coordinates are ordered as `(end_node, start_node)` in the local block.
    The expression follows the mass-weighted harmonic oscillator kernel.
    """

    omega_matrix, displacement, energy, coordinate_map, coordinate_jacobian = (
        _surface_propagation_data(
            evaluation_context.runtime_context, propagation.surface))
    tau = complex(evaluation_context.time_value(propagation.time_label))
    factor_key = _harmonic_factor_key(propagation, evaluation_context)
    runtime = evaluation_context.runtime_context
    factor_cache = runtime.propagation_factor_cache
    if runtime.propagation_factor_cache_maxsize and factor_key in factor_cache:
        return factor_cache[factor_key]
    decomposition = _cached_eigendecomposition(
        evaluation_context.runtime_context,
        ("propagation_surface", propagation.surface, evaluation_context.n_modes),
        omega_matrix,
    )
    omega = decomposition[0]
    sin_wt = np.sin(omega * tau)
    if np.any(np.abs(sin_wt) < 1.0e-14):
        x = np.real(omega*tau)
        nearest = np.rint(x/np.pi).astype(int)
        if np.any((nearest != 0) & (
                np.abs(x-nearest*np.pi) < 1.0e-12)):
            raise ValueError(
                "EXACT_NONZERO_CAUSTIC: ordinary coordinate-space "
                "harmonic propagation is distributional")
        raise ValueError("harmonic propagation is singular at this time value")
    compact = (evaluation_context.compact_mode_blocks
               and decomposition[1] is decomposition[2] and coordinate_map is None)
    n_modes = evaluation_context.n_modes
    if compact:
        from .block_chain import ModeDiagonalMatrix
        M = omega*np.cos(omega*tau)/sin_wt
        N = omega/sin_wt
        A = ModeDiagonalMatrix(np.array([[-1j*M, 1j*N], [1j*N, -1j*M]]))
        linear = 1j*(N-M)*displacement
        displacement_term = np.dot(displacement, (M-N)*displacement)
    else:
        M, _ = _matrix_function_from_eigendecomposition(
            decomposition, lambda value: value*np.cos(value*tau)/np.sin(value*tau))
        N, _ = _matrix_function_from_eigendecomposition(
            decomposition, lambda value: value/np.sin(value*tau))
        A = np.zeros((2*n_modes, 2*n_modes), dtype=complex)
        A[:n_modes, :n_modes] = -1j*M
        A[n_modes:, n_modes:] = -1j*M
        A[:n_modes, n_modes:] = 1j*N
        A[n_modes:, :n_modes] = 1j*N
        linear = 1j*((N-M) @ displacement)
        displacement_term = displacement @ (M-N) @ displacement
    b = np.concatenate([linear, linear])
    logdet_omega = np.sum(np.log(omega))
    logdet_sin = np.sum(np.log(sin_wt))
    mehler_log_normalization = 0.5 * (
        logdet_omega - logdet_sin - n_modes * np.log(2.0 * np.pi * 1j))
    # Kept for dense/reference diagnostics. Large mode counts can overflow
    # this explicit product; scaled G0 and G4 routes bypass it entirely.
    if evaluation_context.mehler_coordinate_scaling:
        # Scaled Gaussian routes consume only reciprocal magnitudes
        # and an analytic phase integer.  It must never form this product.
        mehler_normalization_squared = 1.0+0.0j
    else:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            mehler_normalization_squared = np.prod(
                omega / (2.0 * np.pi * 1j * sin_wt))
    real_tau = float(np.real(tau))
    mehler_caustic_count = int(np.sum(np.floor(
        np.real(omega) * real_tau / np.pi))) if real_tau > 0 else 0
    mode_caustics = (np.floor(np.real(omega)*real_tau/np.pi).astype(int)
        if real_tau > 0 else np.zeros_like(np.real(omega), dtype=int))
    mehler_reciprocal_magnitude = np.sqrt(
        2.0*np.pi*np.abs(sin_wt)/np.real(omega))
    mehler_phase_mod8 = int(np.sum(-1-2*mode_caustics)) % 8
    nearest_indices = np.maximum(
        1, np.rint(np.real(omega)*real_tau/np.pi).astype(int))
    mode_distances = np.abs(
        real_tau-nearest_indices*np.pi/np.real(omega))
    nearest_position = int(np.argmin(mode_distances))
    mehler_log_squared_continuous = complex(np.sum(
        np.log(omega) - np.log(2.0*np.pi) - np.log(np.abs(sin_wt))
        - 1j*(0.5*np.pi + np.pi*mode_caustics)))
    c = (1j * displacement_term
         + mehler_log_normalization - 1j * energy * tau)
    if coordinate_map is not None:
        # K_q(J x_f, J x_i) carries |det J| so that propagation is
        # unitary in the reference-coordinate measure.
        A, b = _transform_propagator_coordinates(A, b, coordinate_map)
        log_jacobian = np.log(coordinate_jacobian)
        c += log_jacobian
        mehler_log_normalization += log_jacobian
        mehler_normalization_squared *= coordinate_jacobian ** 2
        mehler_log_squared_continuous += 2.0 * log_jacobian
    else:
        log_jacobian = 0.0
    if propagation.conjugate:
        A = A.conj()
        b = b.conj()
        c = complex(c).conjugate()
        mehler_normalization_squared = complex(
            mehler_normalization_squared).conjugate()
        mehler_log_normalization = complex(
            mehler_log_normalization).conjugate()
        mehler_log_squared_continuous = complex(
            mehler_log_squared_continuous).conjugate()
        mehler_phase_mod8 = (-mehler_phase_mod8) % 8
    if evaluation_context.mehler_coordinate_scaling:
        # On the scaled route c is explicitly c0: the harmonic-kernel
        # normalization is absent, while a non-orthogonal coordinate-kernel
        # Jacobian remains a physical scalar factor.
        c = c-mehler_log_normalization+log_jacobian
    variables = evaluation_context.node_indices(propagation.end_node) + evaluation_context.node_indices(
        propagation.start_node
    )
    factor = GaussianFactor(
        variables, A, b, c,
        mehler_normalization_squared=mehler_normalization_squared,
        mehler_log_normalization=mehler_log_normalization,
        mehler_log_squared_continuous=
            mehler_log_squared_continuous,
        mehler_caustic_count=mehler_caustic_count,
        mehler_min_abs_sin=float(np.min(np.abs(sin_wt))),
        mehler_min_caustic_distance=float(mode_distances[nearest_position]),
        mehler_nearest_caustic_index=int(nearest_indices[nearest_position]),
        mehler_reciprocal_magnitude=mehler_reciprocal_magnitude,
        mehler_phase_mod8=mehler_phase_mod8)
    if runtime.propagation_factor_cache_maxsize:
        factor_cache[factor_key] = factor
        while len(factor_cache) > runtime.propagation_factor_cache_maxsize:
            factor_cache.pop(next(iter(factor_cache)))
    return factor


def _harmonic_propagation_arrays_batch(propagation, evaluation_contexts, *, compact=False):
    """Return array-native Mehler data for a batch of physical intervals."""
    contexts = tuple(evaluation_contexts)
    if not contexts:
        return None
    runtime = contexts[0].runtime_context
    if any(x.runtime_context is not runtime for x in contexts):
        raise ValueError("batched propagation requires one runtime context")
    omega_matrix, displacement, energy, coordinate_map, coordinate_jacobian = (
        _surface_propagation_data(runtime, propagation.surface))
    decomposition = _cached_eigendecomposition(
        runtime, ("propagation_surface", propagation.surface,
                  contexts[0].n_modes), omega_matrix)
    omega, vectors, inverse = decomposition
    if compact and (vectors is not inverse or coordinate_map is not None):
        return None
    requested_tau = np.asarray([
        complex(x.time_value(propagation.time_label)) for x in contexts])
    tau, inverse_tau = np.unique(requested_tau, return_inverse=True)
    mehler_coordinate_scaling = bool(
        contexts[0].mehler_coordinate_scaling)
    sin_wt = np.sin(tau[:, None]*omega[None, :])
    if np.any(np.abs(sin_wt) < 1e-14):
        return None
    cos_wt = np.cos(tau[:, None]*omega[None, :])
    fm = omega[None, :]*cos_wt/sin_wt
    fn = omega[None, :]/sin_wt
    batch = len(tau); modes = contexts[0].n_modes
    if compact:
        A = np.empty((batch, 2, 2, modes), complex)
        A[:, 0, 0] = A[:, 1, 1] = -1j*fm
        A[:, 0, 1] = A[:, 1, 0] = 1j*fn
        linear = 1j*(fn-fm)*displacement
        displacement_term = np.einsum("i,bi->b", displacement, (fm-fn)*displacement)
    else:
        if vectors is inverse:
            M = np.zeros((batch, modes, modes), complex)
            N = np.zeros_like(M)
            index = np.arange(modes)
            M[:, index, index] = fm
            N[:, index, index] = fn
        else:
            # Scale eigenvector columns, then use BLAS for each dense product.
            M = (vectors[None, :, :] * fm[:, None, :]) @ inverse
            N = (vectors[None, :, :] * fn[:, None, :]) @ inverse
        A = np.zeros((batch, 2*modes, 2*modes), complex)
        A[:, :modes, :modes] = -1j*M
        A[:, modes:, modes:] = -1j*M
        A[:, :modes, modes:] = 1j*N
        A[:, modes:, :modes] = 1j*N
        linear = 1j*((N-M) @ displacement)
        displacement_term = (displacement @ (M-N)) @ displacement
    b = np.concatenate((linear, linear), axis=1)
    log_norm = .5*(np.sum(np.log(omega))
        - np.sum(np.log(sin_wt), axis=1)
        - modes*np.log(2*np.pi*1j))
    if mehler_coordinate_scaling:
        norm_squared = np.ones(len(tau), dtype=complex)
    else:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            norm_squared = np.prod(
                omega[None, :]/(2*np.pi*1j*sin_wt), axis=1)
    real_tau = np.real(tau)
    real_omega = np.real(omega)
    crossings = np.floor(
        real_tau[:, None]*real_omega[None, :]/np.pi).astype(int)
    crossings[real_tau <= 0] = 0
    caustic_count = np.sum(crossings, axis=1)
    reciprocal_magnitude = np.sqrt(
        2.0*np.pi*np.abs(sin_wt)/real_omega[None, :])
    phase_mod8 = np.sum(-1-2*crossings, axis=1).astype(int) % 8
    nearest = np.maximum(1, np.rint(
        real_tau[:, None]*real_omega[None, :]/np.pi).astype(int))
    distances = np.abs(
        real_tau[:, None]-nearest*np.pi/real_omega[None, :])
    nearest_position = np.argmin(distances, axis=1)
    log_squared = np.sum(
        np.log(omega)[None, :]-np.log(2*np.pi)
        - np.log(np.abs(sin_wt))
        - 1j*(.5*np.pi+np.pi*crossings), axis=1)
    c = 1j*displacement_term+log_norm-1j*energy*tau
    if coordinate_map is not None:
        modes = contexts[0].n_modes
        transform = np.zeros((2*modes, 2*modes), dtype=complex)
        transform[:modes, :modes] = coordinate_map
        transform[modes:, modes:] = coordinate_map
        A = transform.T @ A @ transform
        b = np.einsum("ij,bj->bi", transform.T, b)
        log_jacobian = np.log(coordinate_jacobian)
        c += log_jacobian
        log_norm += log_jacobian
        if not mehler_coordinate_scaling:
            norm_squared *= coordinate_jacobian ** 2
        log_squared += 2.0 * log_jacobian
    else:
        log_jacobian = 0.0
    if propagation.conjugate:
        A=A.conj();b=b.conj();c=c.conj()
        norm_squared=norm_squared.conj()
        log_norm=log_norm.conj();log_squared=log_squared.conj()
        phase_mod8 = (-phase_mod8) % 8
    if mehler_coordinate_scaling:
        c = c-log_norm+log_jacobian
    variables = (contexts[0].node_indices(propagation.end_node)
                 + contexts[0].node_indices(propagation.start_node))
    # Scatter only numerical arrays.  Production batch evaluation consumes
    # these directly and therefore avoids one GaussianFactor allocation per
    # edge per history.
    return {
        "variables": variables,
        "A": A[inverse_tau],
        "b": b[inverse_tau],
        "c": c[inverse_tau],
        "mehler_normalization_squared": norm_squared[inverse_tau],
        "mehler_log_normalization": log_norm[inverse_tau],
        "mehler_log_squared_continuous": log_squared[inverse_tau],
        "mehler_caustic_count": caustic_count[inverse_tau],
        "mehler_min_abs_sin":
            np.min(np.abs(sin_wt), axis=1)[inverse_tau],
        "mehler_min_caustic_distance":
            distances[np.arange(batch), nearest_position][inverse_tau],
        "mehler_nearest_caustic_index":
            nearest[np.arange(batch), nearest_position][inverse_tau],
        "mehler_reciprocal_magnitude": reciprocal_magnitude[inverse_tau],
        "mehler_phase_mod8": phase_mod8[inverse_tau],
    }


def harmonic_propagation_factor_batch(propagation, evaluation_contexts):
    """Batch uncached harmonic factors; reuse exact durations and scalar cache."""
    contexts = tuple(evaluation_contexts)
    if not contexts:
        return ()
    runtime = contexts[0].runtime_context
    if any(x.runtime_context is not runtime for x in contexts):
        raise ValueError("batched propagation requires one runtime context")
    keys = tuple(_harmonic_factor_key(propagation, x) for x in contexts)
    cache = runtime.propagation_factor_cache
    found = {key: cache[key] for key in keys
             if runtime.propagation_factor_cache_maxsize and key in cache}
    missing = dict((key, context) for key, context in zip(keys, contexts) if key not in found)
    if missing:
        pending = tuple(missing.values())
        compact = pending[0].compact_mode_blocks
        arrays = (_harmonic_propagation_arrays_batch(propagation, pending, compact=True)
                  if compact else None)
        compact = arrays is not None
        if arrays is None:
            arrays = _harmonic_propagation_arrays_batch(propagation, pending)
        if arrays is None:
            # Retain the scalar caustic/domain checks.
            found.update((key, harmonic_propagation_factor(propagation, context))
                         for key, context in missing.items())
        else:
            from .block_chain import ModeDiagonalMatrix
            for i, key in enumerate(missing):
                # Own each cached array rather than retaining a complete tile.
                metadata = {name: (value[i].copy() if isinstance(value[i], np.ndarray) else value[i])
                            for name, value in arrays.items() if name.startswith("mehler_")}
                factor = GaussianFactor(arrays["variables"],
                    ModeDiagonalMatrix(arrays["A"][i]) if compact else arrays["A"][i].copy(),
                    arrays["b"][i].copy(), arrays["c"][i], **metadata)
                found[key] = factor
                if runtime.propagation_factor_cache_maxsize:
                    cache[key] = factor
                    while len(cache) > runtime.propagation_factor_cache_maxsize:
                        cache.pop(next(iter(cache)))
    return tuple(found[key] for key in keys)


def default_boundary_factor_provider(boundary, evaluation_context):
    """Resolve a boundary Gaussian block from runtime data.

    Runtime data may be keyed by boundary id, `(kind, surface)`, or kind.
    Values can be `GaussianBlock`, `GaussianFactor`, mapping objects with
    `A`, `b`, optional `c`, optional `nodes`, or callables returning one of
    those objects.
    """

    data_map = evaluation_context.runtime_context.boundary_gaussian_data
    key_options = (
        boundary.boundary_id,
        (boundary.kind, boundary.surface),
        boundary.kind,
    )
    for key in key_options:
        if key in data_map:
            return (_gaussian_block_from_data(data_map[key], (boundary.node,), evaluation_context),)
    if boundary.kind in {"ground", "projected"} and boundary.surface in evaluation_context.runtime_context.surfaces:
        cache_key = (
            "harmonic_ground_boundary",
            evaluation_context.compact_mode_blocks,
            boundary.boundary_id,
            boundary.node,
            boundary.surface,
            boundary.kind,
            boundary.conjugate,
            evaluation_context.n_modes,
            id(evaluation_context.runtime_context.surfaces[boundary.surface]),
        )
        cache = evaluation_context.runtime_context.boundary_factor_cache
        if cache_key not in cache:
            cache[cache_key] = harmonic_ground_boundary_factor(boundary, evaluation_context)
        return (cache[cache_key],)
    return ()


def default_propagation_factor_provider(propagation, evaluation_context):
    """Resolve a propagation Gaussian block from runtime data.

    Runtime data may be keyed by edge id or `(surface, branch)`.  If no node
    order is supplied in the block, propagation variables are ordered as
    `(end_node, start_node)`, matching `K(Q_end, Q_start; t)`.
    """

    data_map = evaluation_context.runtime_context.propagation_gaussian_data
    key_options = (
        propagation.edge_id,
        (propagation.surface, propagation.branch),
        propagation.surface,
    )
    for key in key_options:
        if key in data_map:
            return (
                _gaussian_block_from_data(
                    data_map[key],
                    (propagation.end_node, propagation.start_node),
                    evaluation_context,
                ),
            )
    if propagation.surface in evaluation_context.runtime_context.surfaces:
        return (harmonic_propagation_factor(propagation, evaluation_context),)
    return ()


def _stable_prefactor_boundaries(path):
    if len(path.nodes) != len(path.propagations) + 1 or not path.propagations:
        return None
    for index, propagation in enumerate(path.propagations):
        if propagation.start_node != path.nodes[index] or propagation.end_node != path.nodes[index + 1]:
            return None
        if propagation.conjugate:
            return None

    boundaries_by_node = {boundary.node: boundary for boundary in path.boundaries}
    if len(boundaries_by_node) != len(path.boundaries):
        return None
    initial = boundaries_by_node.get(path.nodes[0])
    final = boundaries_by_node.get(path.nodes[-1])
    if initial is None or final is None or len(boundaries_by_node) != 2:
        return None
    if initial.conjugate or final.conjugate:
        return None
    if initial.kind not in {"ground", "projected"} or final.kind not in {"ground", "projected"}:
        return None
    return initial, final


def _can_use_stable_harmonic_prefactor(path, runtime_context):
    if getattr(path, "graph_kind", "amplitude") != "amplitude":
        return False
    if not runtime_context.stable_harmonic_prefactor:
        return False
    if runtime_context.boundary_factor_provider is not None:
        return False
    if runtime_context.propagation_factor_provider is not None:
        return False
    if runtime_context.boundary_gaussian_data or runtime_context.propagation_gaussian_data:
        return False
    boundaries = _stable_prefactor_boundaries(path)
    if boundaries is None:
        return False
    initial, final = boundaries
    surface_ids = {initial.surface, final.surface}
    surface_ids.update(propagation.surface for propagation in path.propagations)
    if not all(surface_id in runtime_context.surfaces for surface_id in surface_ids):
        return False
    for surface_id in surface_ids:
        surface = _surface_from_context(runtime_context, surface_id)
        if (isinstance(surface, DuschinskyHarmonicSurface)
                and not _cached_surface_is_orthogonal(
                    runtime_context, surface_id, surface)):
            # The recurrence currently assumes an identity kinetic metric.
            # The general factor path below is exact for affine coordinates.
            return False
    return True


def _stable_harmonic_chain_normalization(path, runtime_context, times):
    if not _can_use_stable_harmonic_prefactor(path, runtime_context):
        return None

    evaluation_context = EvaluationContext(runtime_context, path.nodes, times)
    initial_boundary, final_boundary = _stable_prefactor_boundaries(path)
    n_modes = runtime_context.n_modes

    try:
        initial_factor = harmonic_ground_boundary_factor(initial_boundary, evaluation_context)
        Gamma = np.array(initial_factor.A, dtype=complex, copy=True)
        r = np.array(initial_factor.b, dtype=complex, copy=True)
        log_normalization = complex(initial_factor.c)

        for propagation in path.propagations:
            omega_matrix, displacement, energy = \
                _cached_surface_omega_matrix(
                    runtime_context, propagation.surface)
            tau = complex(evaluation_context.time_value(propagation.time_label))
            decomposition = _cached_eigendecomposition(
                runtime_context,
                ("propagation_surface", propagation.surface, n_modes),
                omega_matrix,
            )
            omega = decomposition[0]
            sin_wt = np.sin(omega * tau)
            if np.any(np.abs(sin_wt) < 1.0e-14):
                return None
            M, _ = _matrix_function_from_eigendecomposition(
                decomposition,
                lambda value: value * np.cos(value * tau) / np.sin(value * tau),
            )
            N, _ = _matrix_function_from_eigendecomposition(
                decomposition,
                lambda value: value / np.sin(value * tau),
            )

            A_ff = -1j * M
            A_ii = -1j * M
            A_fi = 1j * N
            A_if = 1j * N
            linear = 1j * ((N - M) @ displacement)

            C = Gamma + A_ii
            source = r + linear
            C_inv_source = np.linalg.solve(C, source)
            C_inv_A_if = np.linalg.solve(C, A_if)

            log_normalization += (
                1j * (displacement @ (M - N) @ displacement)
                - 1j * energy * tau
                + _stable_harmonic_step_logdet(Gamma, decomposition, tau)
                + 0.5 * (source @ C_inv_source)
            )
            Gamma = A_ff - A_fi @ C_inv_A_if
            r = linear - A_fi @ C_inv_source

        final_factor = harmonic_ground_boundary_factor(final_boundary, evaluation_context)
        final_Gamma = final_factor.A
        final_source = r + final_factor.b
        final_C = Gamma + final_Gamma
        log_normalization += (
            complex(final_factor.c)
            + _stable_overlap_logdet(Gamma, final_Gamma)
            + 0.5 * (final_source @ np.linalg.solve(final_C, final_source))
        )
    except (KeyError, ValueError, np.linalg.LinAlgError, FloatingPointError):
        return None

    normalization = np.exp(log_normalization)
    if not np.isfinite(normalization.real) or not np.isfinite(normalization.imag):
        return None
    return normalization
