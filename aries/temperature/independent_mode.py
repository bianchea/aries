"""Shared independent-mode generating-function evaluation."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from math import isqrt
from multiprocessing import get_context

import numpy as np

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - optional runtime dependency.
    threadpool_limits = None


_WORKER_FUNCTION = None
_WORKER_STATE = None


def _worker_init(worker_function, state):
    global _WORKER_FUNCTION, _WORKER_STATE
    _WORKER_FUNCTION = worker_function
    _WORKER_STATE = state


def _run_task(task):
    if _WORKER_FUNCTION is None:
        raise RuntimeError("independent-mode worker function was not initialized")
    if threadpool_limits is None:
        return _WORKER_FUNCTION(_WORKER_STATE, task)
    with threadpool_limits(limits=1, user_api="blas"):
        return _WORKER_FUNCTION(_WORKER_STATE, task)


def _data_with_dipole_derivative(data, *, include_ht):
    """Provide the dipole derivative expected by FC or FCHT contractions."""
    if include_ht:
        if "ddip" not in data:
            raise ValueError("FCHT evaluation requires dipole derivative data")
        return data
    n_modes = np.asarray(data["boltzmann_weights"], dtype=float).shape[0]
    dip = np.asarray(data["dip"], dtype=complex)
    copied = dict(data)
    copied["ddip"] = np.zeros((dip.shape[0], n_modes), dtype=complex)
    return copied


DIPOLE_ALPHA_COMPONENTS = 16


def component_indices(dim=3):
    p10 = [1 + index for index in range(dim)]
    p01 = [1 + dim + index for index in range(dim)]
    p11 = [
        [1 + 2 * dim + row * dim + column for column in range(dim)]
        for row in range(dim)
    ]
    return p10, p01, p11


def as_time_vector(value, n_time):
    array = np.asarray(value, dtype=complex)
    if array.ndim == 0:
        return np.full((n_time,), array, dtype=complex)
    return array.reshape(-1)


def mode_time_data(data, name, n_modes, n_time):
    array = np.asarray(data[name], dtype=complex)
    if array.ndim == 0:
        return np.full((n_modes, n_time), array, dtype=complex)
    if array.ndim == 1:
        return np.repeat(array[:, np.newaxis], n_time, axis=1)
    return array.reshape(array.shape[0], -1)


def diagonal_time_data(data, diag_name, dense_name, n_modes, n_time):
    if diag_name in data:
        return mode_time_data(data, diag_name, n_modes, n_time)
    if dense_name not in data:
        raise KeyError(f"prepared temperature data requires {diag_name} or {dense_name}")
    dense = np.asarray(data[dense_name], dtype=complex)
    if dense.ndim == 3:
        return np.einsum("iit->it", dense)
    if dense.ndim == 2:
        return np.repeat(np.diag(dense)[:, np.newaxis], n_time, axis=1)
    return mode_time_data({dense_name: dense}, dense_name, n_modes, n_time)


def prepare_traced_block_data(data, n_time):
    """Validate and normalize arrays shared by Cauchy and Fourier."""

    ddip = np.asarray(data["ddip"], dtype=complex)
    if ddip.ndim != 2:
        raise ValueError("ddip must be a property-component by mode matrix")
    n_modes = ddip.shape[1]
    return {
        "ddip": ddip,
        "eta": mode_time_data(data, "eta", n_modes, n_time),
        "D": diagonal_time_data(data, "D_inv_diag", "D_inv", n_modes, n_time),
        "C": diagonal_time_data(data, "C_inv_diag", "C_inv", n_modes, n_time),
        "K": np.asarray(data["K"]),
        "identity": np.asarray(data["identity"]),
        "sqrt_omega": np.asarray(data["sqrt_omega_s0"]),
        "exp_omega": mode_time_data(data, "exp_omega", n_modes, n_time),
    }


def alpha_coefficients(data, n_time):
    """Build FC/HT property coefficients for pair contractions."""

    ddip = np.asarray(data["ddip"], dtype=complex)
    n_modes = ddip.shape[1]
    dip = np.asarray(data["dip"], dtype=complex)
    eta = mode_time_data(data, "eta", n_modes, n_time)
    d_matrix = diagonal_time_data(data, "D_inv_diag", "D_inv", n_modes, n_time)
    c_matrix = diagonal_time_data(data, "C_inv_diag", "C_inv", n_modes, n_time)
    prefactor = as_time_vector(data.get("prefactor", 1.0), n_time)

    vacuum_left = -0.5 * np.einsum("ht,xh->xt", eta, ddip)
    vacuum_right = -0.5 * np.einsum("ht,yh->yt", eta, ddip)
    vacuum_connected = 0.5 * np.einsum(
        "ht,xh,yh->xyt", d_matrix - c_matrix, ddip, ddip
    )
    left = dip[:, np.newaxis] + vacuum_left
    right = dip[:, np.newaxis] + vacuum_right

    dim = dip.shape[0]
    p10, p01, p11 = component_indices(dim)
    coefficients = np.zeros(
        (DIPOLE_ALPHA_COMPONENTS, dim, dim, n_time), dtype=complex
    )
    coefficients[0] = left[:, np.newaxis, :] * right[np.newaxis, :, :] + vacuum_connected
    for row in range(dim):
        coefficients[p10[row], row] = right
        coefficients[p01[row], :, row] = left
        for column in range(dim):
            coefficients[p11[row][column], row, column] = 1.0
    return coefficients * prefactor[np.newaxis, np.newaxis, np.newaxis, :]


COORDINATE_FACTORS = (
    "left_final",
    "left_initial",
    "right_final",
    "right_initial",
)

_COORDINATE_ALIASES = {
    "left_final": "left_final",
    "lf": "left_final",
    "qf": "left_final",
    "Q_f": "left_final",
    "left_initial": "left_initial",
    "li": "left_initial",
    "qi": "left_initial",
    "Q_i": "left_initial",
    "right_final": "right_final",
    "rf": "right_final",
    "qfp": "right_final",
    "Q_f'": "right_final",
    "Q_f_prime": "right_final",
    "right_initial": "right_initial",
    "ri": "right_initial",
    "qip": "right_initial",
    "Q_i'": "right_initial",
    "Q_i_prime": "right_initial",
}
_FACTOR_INDEX = {name: index for index, name in enumerate(COORDINATE_FACTORS)}


def _canonical_coordinate_factor(factor):
    try:
        return _COORDINATE_ALIASES[str(factor)]
    except KeyError as exc:
        allowed = ", ".join(COORDINATE_FACTORS)
        raise ValueError(
            f"unknown coordinate factor {factor!r}; expected one of {allowed}"
        ) from exc


@dataclass(frozen=True)
class LocalMomentRequest:
    """Request one local independent-mode moment block.

    ``factors`` is a variable-length product of coordinate-copy factors.  The
    empty tuple requests the base FC block.  Repeated factors are allowed, e.g.
    ``("left_final", "left_final")``.
    """

    delta: int
    factors: tuple[str, ...] = ()

    def __post_init__(self):
        if isinstance(self.factors, str):
            raise TypeError("factors must be an iterable of coordinate-factor names")
        object.__setattr__(self, "delta", int(self.delta))
        object.__setattr__(
            self,
            "factors",
            tuple(_canonical_coordinate_factor(factor) for factor in self.factors),
        )

    @classmethod
    def from_powers(cls, delta, powers):
        """Build a request from compressed four-copy powers.

        This is a compatibility convenience for formulas written as
        ``(a, b, c, d)``.  The public representation remains a variable-length
        factor product.
        """

        if len(powers) != len(COORDINATE_FACTORS):
            raise ValueError("powers must have one entry per coordinate copy")
        factors = []
        for factor, power in zip(COORDINATE_FACTORS, powers):
            power = int(power)
            if power < 0:
                raise ValueError("coordinate powers must be non-negative")
            factors.extend([factor] * power)
        return cls(delta, tuple(factors))


class IndependentModeKernel:
    """Reusable local Gaussian kernel for independent-mode marker points."""

    def __init__(
        self,
        time,
        *,
        time_pair_batch_size=None,
        max_time_pair_batch_bytes=128 * 1024 * 1024,
    ):
        self.time = int(time)
        self.time_pair_batch_size = (
            None if time_pair_batch_size is None else int(time_pair_batch_size)
        )
        if self.time_pair_batch_size is not None and self.time_pair_batch_size < 1:
            raise ValueError("time_pair_batch_size must be positive")
        self.max_time_pair_batch_bytes = int(max_time_pair_batch_bytes)
        if self.max_time_pair_batch_bytes < 1:
            raise ValueError("max_time_pair_batch_bytes must be positive")

    def prepare(self, data):
        """Prepare traced-temperature data for repeated local requests."""

        prefactor = np.asarray(data.get("prefactor", 1.0))
        n_time = prefactor.shape[0] if prefactor.ndim >= 1 else 1
        if n_time != self.time:
            raise ValueError("data prefactor time dimension does not match kernel time")

        data = _data_with_dipole_derivative(data, include_ht=True)
        prepared = prepare_traced_block_data(data, n_time)
        n_modes = prepared["ddip"].shape[1]
        boltzmann = np.asarray(data["boltzmann_weights"], dtype=float)
        if boltzmann.shape != (n_modes,):
            raise ValueError("boltzmann_weights must have one entry per mode")

        prepared["boltzmann"] = boltzmann
        prefactor_value = np.asarray(data.get("prefactor", 1.0), dtype=complex)
        if prefactor_value.ndim == 0:
            prefactor_value = np.full((n_time,), prefactor_value, dtype=complex)
        prepared["prefactor"] = prefactor_value.reshape(-1)
        prepared["n_modes"] = n_modes
        prepared["n_time"] = n_time
        return prepared

    @staticmethod
    def _source_gaussian_for_mode(prepared, mode_index, time_index):
        D = prepared["D"][mode_index, time_index]
        C = prepared["C"][mode_index, time_index]
        sqrt_omega = prepared["sqrt_omega"][mode_index]
        exp_omega = prepared["exp_omega"][mode_index, time_index]
        shifted = prepared["K"][mode_index] - 0.5 * prepared["eta"][mode_index, time_index]

        omega = sqrt_omega * sqrt_omega
        h_same = -1.0 + omega * (D + C)
        h_cross = omega * (D - C)
        linear_base = np.sqrt(2.0) * sqrt_omega * shifted
        matrix = np.asarray(
            [
                [h_same, h_cross * exp_omega],
                [h_cross * exp_omega, h_same * exp_omega * exp_omega],
            ],
            dtype=complex,
        )
        linear = np.asarray([linear_base, exp_omega * linear_base], dtype=complex)
        q_form = np.sqrt(2.0) * sqrt_omega * np.asarray(
            [0.5 * (D + C), 0.5 * (D - C) * exp_omega],
            dtype=complex,
        )
        p_form = np.sqrt(2.0) * sqrt_omega * np.asarray(
            [0.5 * (D - C), 0.5 * (D + C) * exp_omega],
            dtype=complex,
        )
        return matrix, linear, q_form, p_form

    @staticmethod
    def _moment_for_sorted_indices_vectorized(mean, covariance, indices, cache):
        key = tuple(indices)
        if key in cache:
            return cache[key]
        if not key:
            result = np.ones(mean.shape[0], dtype=complex)
            cache[key] = result
            return result

        first = key[0]
        rest = key[1:]
        result = mean[:, first] * IndependentModeKernel._moment_for_sorted_indices_vectorized(
            mean,
            covariance,
            rest,
            cache,
        )
        for pos, partner in enumerate(rest):
            remaining = rest[:pos] + rest[pos + 1 :]
            result = (
                result
                + covariance[:, first, partner]
                * IndependentModeKernel._moment_for_sorted_indices_vectorized(
                    mean,
                    covariance,
                    remaining,
                    cache,
                )
            )
        cache[key] = result
        return result

    @staticmethod
    def _normalize_requests(requests):
        normalized = []
        for request in requests:
            if isinstance(request, LocalMomentRequest):
                normalized.append(request)
            else:
                delta, factors = request
                normalized.append(LocalMomentRequest(delta, tuple(factors)))
        return tuple(dict.fromkeys(normalized))

    @staticmethod
    def _resolve_slice(value, n_time):
        if value is None:
            return slice(0, int(n_time))
        start = 0 if value.start is None else int(value.start)
        stop = int(n_time) if value.stop is None else int(value.stop)
        if start < 0 or stop < start or stop > n_time:
            raise ValueError("time slice is outside the prepared time grid")
        return slice(start, stop)

    @staticmethod
    def _sqrt_det_from_accretive_eigenvalues(systems):
        eigvals = np.linalg.eigvals(systems)
        if np.any(np.real(eigvals) <= 0.0):
            raise ValueError(
                "independent-mode kernel system has eigenvalues outside the positive complex half-plane"
            )
        return np.prod(np.sqrt(eigvals), axis=1)

    def evaluate_moments_at_points(
        self,
        prepared,
        requests,
        points,
        *,
        left_slice=None,
        right_slice=None,
    ):
        """Evaluate local moments for an arbitrary point-by-mode marker grid."""

        requests = self._normalize_requests(requests)
        if any(request.delta != 0 for request in requests):
            raise ValueError("unextracted marker moments require delta=0 requests")
        n_modes = int(prepared["n_modes"])
        points = np.asarray(points, dtype=complex)
        if points.ndim == 1:
            points = points[np.newaxis, :]
        if points.ndim != 2 or points.shape[1] != n_modes or points.shape[0] == 0:
            raise ValueError("points must have shape (n_points, n_modes)")
        if np.any(points == 0.0):
            raise ValueError("independent-mode points must be nonzero")
        n_points = points.shape[0]

        left_slice = self._resolve_slice(left_slice, prepared["n_time"])
        right_slice = self._resolve_slice(right_slice, prepared["n_time"])
        left_indices = range(int(left_slice.start), int(left_slice.stop))
        right_indices = range(int(right_slice.start), int(right_slice.stop))
        n_left = len(left_indices)
        n_right = len(right_indices)
        if not requests:
            return [{} for _ in range(n_modes)]

        left_sources = [
            [
                self._source_gaussian_for_mode(prepared, mode_index, time_index)
                for time_index in left_indices
            ]
            for mode_index in range(n_modes)
        ]
        right_sources = [
            [
                self._source_gaussian_for_mode(prepared, mode_index, time_index)
                for time_index in right_indices
            ]
            for mode_index in range(n_modes)
        ]

        left_matrices = np.asarray(
            [[source[0] for source in mode_sources] for mode_sources in left_sources],
            dtype=complex,
        )
        right_matrices = np.asarray(
            [
                [source[0].conj() for source in mode_sources]
                for mode_sources in right_sources
            ],
            dtype=complex,
        )
        hessians = np.zeros((n_modes, n_left, n_right, 4, 4), dtype=complex)
        hessians[:, :, :, :2, :2] = left_matrices[:, :, np.newaxis, :, :]
        hessians[:, :, :, 2:, 2:] = right_matrices[:, np.newaxis, :, :, :]

        boltzmann = np.asarray(prepared["boltzmann"], dtype=float)
        sigmas = np.zeros((n_points, n_modes, 4, 4), dtype=complex)
        sigmas[:, :, 0, 2] = points
        sigmas[:, :, 1, 3] = boltzmann[np.newaxis, :] / points
        sigmas[:, :, 2, 0] = points
        sigmas[:, :, 3, 1] = boltzmann[np.newaxis, :] / points
        systems = np.eye(4, dtype=complex) - np.matmul(
            sigmas[:, :, np.newaxis, np.newaxis, :, :],
            hessians[np.newaxis, :, :, :, :, :],
        )
        covariance = np.linalg.solve(
            systems,
            np.broadcast_to(
                sigmas[:, :, np.newaxis, np.newaxis, :, :],
                systems.shape,
            ),
        )

        left_linear = np.asarray(
            [[source[1] for source in mode_sources] for mode_sources in left_sources],
            dtype=complex,
        )
        right_linear = np.asarray(
            [
                [source[1].conj() for source in mode_sources]
                for mode_sources in right_sources
            ],
            dtype=complex,
        )
        linear = np.empty((n_modes, n_left, n_right, 4), dtype=complex)
        linear[:, :, :, :2] = left_linear[:, :, np.newaxis, :]
        linear[:, :, :, 2:] = right_linear[:, np.newaxis, :, :]
        mean = np.matmul(
            covariance,
            linear[np.newaxis, ..., np.newaxis],
        )[..., 0]

        left_forms = np.asarray(
            [
                [[source[2], source[3]] for source in mode_sources]
                for mode_sources in left_sources
            ],
            dtype=complex,
        )
        right_forms = np.asarray(
            [
                [[source[2].conj(), source[3].conj()] for source in mode_sources]
                for mode_sources in right_sources
            ],
            dtype=complex,
        )
        forms = np.zeros((n_modes, n_left, n_right, 4, 4), dtype=complex)
        forms[:, :, :, :2, :2] = left_forms[:, :, np.newaxis, :, :]
        forms[:, :, :, 2:, 2:] = right_forms[:, np.newaxis, :, :, :]
        point_forms = forms[np.newaxis, ...]
        obs_mean = np.matmul(point_forms, mean[..., np.newaxis])[..., 0]
        obs_cov = np.matmul(
            np.matmul(point_forms, covariance),
            np.swapaxes(point_forms, -1, -2),
        )

        sqrt_det = self._sqrt_det_from_accretive_eigenvalues(
            systems.reshape(-1, 4, 4)
        ).reshape(n_points, n_modes, n_left, n_right)
        values = np.exp(0.5 * np.sum(mean * linear, axis=-1)) / sqrt_det
        flat_mean = obs_mean.reshape(-1, 4)
        flat_covariance = obs_cov.reshape(-1, 4, 4)
        moment_cache = {(): np.ones(flat_mean.shape[0], dtype=complex)}
        blocks = []
        all_moments = {}
        request_indices = {
            request: tuple(sorted(_FACTOR_INDEX[factor] for factor in request.factors))
            for request in requests
        }
        for request in requests:
            moment = self._moment_for_sorted_indices_vectorized(
                flat_mean,
                flat_covariance,
                request_indices[request],
                moment_cache,
            ).reshape(n_points, n_modes, n_left, n_right)
            all_moments[request] = values * moment
        for mode_index in range(n_modes):
            blocks.append(
                {
                    request: all_moments[request][:, mode_index]
                    for request in requests
                }
            )
        return blocks

    def resolved_time_pair_batch_size(self, n_time, n_modes, point_count=None):
        if self.time_pair_batch_size is not None:
            return min(int(n_time), self.time_pair_batch_size)
        if point_count is None:
            point_count = 1
        bytes_per_kernel = np.dtype(np.complex128).itemsize
        simultaneous_states = max(4, 80 * int(n_modes) * max(1, int(point_count)))
        max_pairs = max(
            1,
            self.max_time_pair_batch_bytes
            // (bytes_per_kernel * simultaneous_states),
        )
        return min(int(n_time), max(1, int(np.sqrt(max_pairs))))

    @staticmethod
    def time_pair_slices(n_time, batch_size):
        batch_size = max(1, int(batch_size))
        for start in range(0, int(n_time), batch_size):
            yield slice(start, min(int(n_time), start + batch_size))


def resolved_tensorized_ht_batch_size(
    kernel,
    n_time,
    n_modes,
    default_batch_size,
    point_count=1,
    *,
    tensor_point_count=None,
    live_mask_states,
    cartesian_components=81,
    retained_cartesian_tensors=1,
    worker_count=1,
):
    """Cap a time-pair batch for local and tensorized HT working arrays.

    ``live_mask_states`` counts simultaneously live 16-mask arrays.  The
    estimate includes 80 local Gaussian values per mode and marker, 16
    retained scalar moment blocks per mode and tensor marker, the Cartesian
    components in each live mask state, and completed Cartesian tensors.
    Local markers and tensor markers differ for Cauchy: contour points are
    consumed before its tensor contraction begins. The byte budget is shared
    evenly across concurrent workers.
    """

    n_modes = int(n_modes)
    point_count = max(1, int(point_count))
    if tensor_point_count is None:
        tensor_point_count = point_count
    tensor_point_count = max(1, int(tensor_point_count))
    live_mask_states = int(live_mask_states)
    cartesian_components = int(cartesian_components)
    retained_cartesian_tensors = int(retained_cartesian_tensors)
    worker_count = int(worker_count)
    if n_modes < 1 or live_mask_states < 1 or cartesian_components < 1:
        raise ValueError("tensorized HT batch dimensions must be positive")
    if retained_cartesian_tensors < 0:
        raise ValueError("retained_cartesian_tensors must be non-negative")
    if worker_count < 1:
        raise ValueError("worker_count must be positive")

    local_values = 80 * n_modes * point_count
    local_moment_values = 16 * n_modes * tensor_point_count
    cartesian_values = cartesian_components * tensor_point_count * (
        live_mask_states + retained_cartesian_tensors
    )
    bytes_per_pair = np.dtype(np.complex128).itemsize * (
        local_values + local_moment_values + cartesian_values
    )
    worker_budget = kernel.max_time_pair_batch_bytes // worker_count
    max_pairs = max(1, worker_budget // bytes_per_pair)
    memory_batch_size = max(1, isqrt(max_pairs))
    return min(
        int(n_time),
        int(default_batch_size),
        memory_batch_size,
    )


_HT_ENDPOINT_FACTORS = (
    "left_final",
    "left_initial",
    "right_final",
    "right_initial",
)
_HT_RECORDS = tuple(product((0, 1), repeat=len(_HT_ENDPOINT_FACTORS)))
_HT_CONNECTED_ENDPOINT_PAIRS = ((0, 1), (2, 3))


def _cartesian_endpoint_factor(vectors):
    return np.einsum("r,s,l,k->rslk", *vectors, optimize=False)


def prepare_endpoint_cartesian_factors(endpoints):
    """Prepare subset-DP factors for four possibly different properties."""

    values = tuple(np.asarray(item[0], dtype=complex) for item in endpoints)
    derivatives = tuple(np.asarray(item[1], dtype=complex) for item in endpoints)
    n_modes = derivatives[0].shape[1]
    if any(item.shape[1] != n_modes for item in derivatives):
        raise ValueError("endpoint property derivatives must share the mode axis")
    endpoint_values = (values[0], values[1], values[2].conj(), values[3].conj())
    endpoint_derivatives = (
        derivatives[0],
        derivatives[1],
        derivatives[2].conj(),
        derivatives[3].conj(),
    )
    ones = tuple(np.ones(value.size, dtype=complex) for value in values)
    mode_factors = []
    for mode_index in range(n_modes):
        factors = {}
        for mask in range(16):
            vectors = tuple(
                endpoint_derivatives[endpoint][:, mode_index]
                if mask & (1 << endpoint)
                else ones[endpoint]
                for endpoint in range(4)
            )
            factors[mask] = _cartesian_endpoint_factor(vectors)
        mode_factors.append(factors)
    value_factors = {}
    for mask in range(16):
        vectors = tuple(
            ones[endpoint]
            if mask & (1 << endpoint)
            else endpoint_values[endpoint]
            for endpoint in range(4)
        )
        value_factors[mask] = _cartesian_endpoint_factor(vectors)
    return mode_factors, value_factors


def base_moment_requests(transition_delta=0):
    return (LocalMomentRequest(0), LocalMomentRequest(transition_delta))


def base_blocks_from_moments(moments_by_mode, n_modes, transition_delta=0):
    spectator = []
    active = []
    for mode_index in range(n_modes):
        blocks = moments_by_mode[mode_index]
        lookup = {request.delta: value for request, value in blocks.items()}
        spectator.append(lookup[0])
        active.append(lookup[transition_delta])
    return spectator, active


def base_blocks_at_points(
    kernel,
    prepared,
    n_modes,
    left_slice,
    right_slice,
    points,
    transition_delta=0,
):
    moments = kernel.evaluate_moments_at_points(
        prepared,
        base_moment_requests(transition_delta),
        points,
        left_slice=left_slice,
        right_slice=right_slice,
    )
    return base_blocks_from_moments(moments, n_modes, transition_delta)


def _ht_record_terms(delta, record):
    selected = {index for index, value in enumerate(record) if value}
    available_pairs = [
        pair
        for pair in _HT_CONNECTED_ENDPOINT_PAIRS
        if pair[0] in selected and pair[1] in selected
    ]
    terms = []
    for pair_mask in range(1 << len(available_pairs)):
        connected = []
        paired_endpoints = set()
        for pair_position, pair in enumerate(available_pairs):
            if pair_mask & (1 << pair_position):
                connected.append(pair)
                paired_endpoints.update(pair)
        remaining = sorted(selected - paired_endpoints)
        for subset_mask in range(1 << len(remaining)):
            factors = []
            omitted = []
            for subset_position, endpoint_index in enumerate(remaining):
                if subset_mask & (1 << subset_position):
                    factors.append(_HT_ENDPOINT_FACTORS[endpoint_index])
                else:
                    omitted.append(endpoint_index)
            terms.append(
                (
                    LocalMomentRequest(delta, tuple(factors)),
                    tuple(omitted),
                    tuple(connected),
                )
            )
    return tuple(terms)


def ht_moment_requests(transition_delta=0):
    request_set = set()
    for delta in tuple(dict.fromkeys((0, int(transition_delta)))):
        for record in _HT_RECORDS:
            for request, _, _ in _ht_record_terms(delta, record):
                request_set.add(request)
    return tuple(request_set)


def _endpoint_constants(prepared, mode_index, left_slice, right_slice):
    left_eta = -0.5 * prepared["eta"][mode_index, left_slice]
    right_eta = -0.5 * prepared["eta"][mode_index, right_slice].conj()
    return (
        left_eta[:, np.newaxis],
        left_eta[:, np.newaxis],
        right_eta[np.newaxis, :],
        right_eta[np.newaxis, :],
    )


def _endpoint_connections(prepared, mode_index, left_slice, right_slice):
    left_connected = 0.5 * (
        prepared["D"][mode_index, left_slice]
        - prepared["C"][mode_index, left_slice]
    )
    right_connected = 0.5 * (
        prepared["D"][mode_index, right_slice]
        - prepared["C"][mode_index, right_slice]
    ).conj()
    return {
        (0, 1): left_connected[:, np.newaxis],
        (2, 3): right_connected[np.newaxis, :],
    }


def ht_blocks_from_moments(
    prepared,
    moments_by_mode,
    n_modes,
    left_slice,
    right_slice,
    transition_delta=0,
):
    """Add endpoint constants and connections to local HT moments."""

    deltas = tuple(dict.fromkeys((0, int(transition_delta))))
    per_mode = []
    for mode_index in range(n_modes):
        moments = moments_by_mode[mode_index]
        blocks = {delta: {} for delta in deltas}
        endpoint_constants = _endpoint_constants(
            prepared, mode_index, left_slice, right_slice
        )
        endpoint_connections = _endpoint_connections(
            prepared, mode_index, left_slice, right_slice
        )
        for delta in deltas:
            for record in _HT_RECORDS:
                value = None
                for request, omitted, connected in _ht_record_terms(delta, record):
                    coefficient = 1.0
                    for endpoint_index in omitted:
                        coefficient = coefficient * endpoint_constants[endpoint_index]
                    for pair in connected:
                        coefficient = coefficient * endpoint_connections[pair]
                    term = coefficient * moments[request]
                    value = term if value is None else value + term
                blocks[delta][record] = value
        per_mode.append(blocks)
    return per_mode


def ht_blocks_at_points(
    kernel,
    prepared,
    n_modes,
    left_slice,
    right_slice,
    points,
    transition_delta=0,
):
    moments = kernel.evaluate_moments_at_points(
        prepared,
        ht_moment_requests(transition_delta),
        points,
        left_slice=left_slice,
        right_slice=right_slice,
    )
    return ht_blocks_from_moments(
        prepared,
        moments,
        n_modes,
        left_slice,
        right_slice,
        transition_delta,
    )


def pair_invariant_weights(alpha_coeff, left_slice, right_slice):
    left = alpha_coeff[0, :, :, left_slice]
    right = alpha_coeff[0, :, :, right_slice]
    left_trace = np.einsum("xxt->t", left)
    right_trace = np.einsum("xxu->u", right)
    left_sym = 0.5 * (left + np.swapaxes(left, 0, 1))
    right_sym = 0.5 * (right + np.swapaxes(right, 0, 1))
    left_asym = 0.5 * (left - np.swapaxes(left, 0, 1))
    right_asym = 0.5 * (right - np.swapaxes(right, 0, 1))
    trace_trace = left_trace[:, np.newaxis] * right_trace.conj()[np.newaxis, :]
    fro_s = np.einsum("xyt,xyu->tu", left_sym, right_sym.conj(), optimize=True)
    fro_a = np.einsum("xyt,xyu->tu", left_asym, right_asym.conj(), optimize=True)
    return {
        "alpha2": trace_trace / 9.0,
        "b_s_alph": (3.0 * fro_s - trace_trace) / 2.0,
        "b_a_alph": 3.0 * fro_a / 2.0,
    }


def combine_endpoint_states(left_states, right_entries):
    """Combine two four-endpoint state sets using disjoint integer masks."""

    right_entries = tuple(right_entries)
    combined = [None] * 16
    for left_mask, left_value in enumerate(left_states):
        if left_value is None:
            continue
        for right_mask, right_value in right_entries:
            if right_value is None or left_mask & right_mask:
                continue
            mask = left_mask | right_mask
            value = left_value * right_value
            combined[mask] = (
                value if combined[mask] is None else combined[mask] + value
            )
    return combined


def endpoint_mode_states(local_moments, mode_factors, delta):
    """Apply endpoint derivative factors to one local block per mode."""

    mode_states = []
    for mode_index, moments in enumerate(local_moments):
        states = [None] * 16
        for record, block in moments[delta].items():
            mask = sum(
                int(selected) << endpoint
                for endpoint, selected in enumerate(record)
            )
            factor = mode_factors[mode_index][mask]
            value = factor[(...,) + (None,) * block.ndim] * block
            states[mask] = value if states[mask] is None else states[mask] + value
        mode_states.append(states)
    return mode_states


def finish_endpoint_states(states, value_factors):
    """Apply fixed endpoint values to combined four-endpoint states."""

    sample = next(value for value in states if value is not None)
    total = np.zeros_like(sample)
    for mask, value in enumerate(states):
        if value is not None:
            factor = value_factors[mask]
            total += factor[(...,) + (None,) * (value.ndim - 4)] * value
    return total


def combine_endpoint_subset_states(entries_by_mode, value_factors):
    """Combine four-endpoint moment states with a disjoint-mask dynamic program."""

    entries_by_mode = tuple(entries_by_mode)
    if not entries_by_mode:
        raise ValueError("at least one mode is required")

    states = [None] * 16
    for mask, value in entries_by_mode[0]:
        states[mask] = value if states[mask] is None else states[mask] + value

    for local_entries in entries_by_mode[1:]:
        states = combine_endpoint_states(states, local_entries)

    return finish_endpoint_states(states, value_factors)


def run_process_tasks(worker_function, state, tasks, cpu_workers):
    """Run spawn-safe tasks with one BLAS thread per worker."""

    tasks = tuple(tasks)
    if not tasks:
        return []
    with ProcessPoolExecutor(
        max_workers=min(int(cpu_workers), len(tasks)),
        mp_context=get_context("spawn"),
        initializer=_worker_init,
        initargs=(worker_function, state),
    ) as executor:
        return list(executor.map(_run_task, tasks))


__all__ = ["IndependentModeKernel", "LocalMomentRequest"]
