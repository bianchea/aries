from concurrent.futures import ThreadPoolExecutor
import math
import os
from typing import Optional

import numpy as np

from .intermediates import get_intermediates, prepare_intermediate_constants
from .tensor_eval_settings import TensorEvalSettings


_MATRIX_BUFFER_NAMES = {
    "C_inv": "c_inv",
    "D_inv": "d_inv",
    "CD_sum": "cd_sum",
    "CD_diff": "cd_diff",
}


def _beta_from_eps(eps, gamma_ratio=1.0):
    """Set the sinh origin scale to ``1 / gamma_max`` at fixed tail time."""
    L = -math.log(eps) * gamma_ratio
    if L <= 1.0:
        return 0.0
    b = max(5.5, math.log(L) + 2.0)
    for _ in range(100):
        s = math.sinh(b)
        f = L * b / s - 1.0
        if abs(f) < 1e-14:
            break
        fp = L * (s - b * math.cosh(b)) / (s * s)
        b -= f / fp
    return b


DEFAULT_EPS = 1e-10
DEFAULT_BETA = _beta_from_eps(DEFAULT_EPS)
DEFAULT_L = -math.log(DEFAULT_EPS)


def _damping_values(gamma):
    """Validate positive electronic dampings without changing their units."""
    if np.iscomplexobj(gamma):
        raise ValueError("gamma values must be real and strictly positive")
    values = np.asarray(gamma, dtype=float)
    if values.ndim > 1 or values.size == 0:
        raise ValueError("gamma must be a positive scalar or a non-empty 1-D array")
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("gamma values must be finite and strictly positive")
    return values


def _damping_weights(times, reference_weights, gammas):
    if gammas.ndim == 0:
        return reference_weights
    return reference_weights * np.exp(-(gammas[:, np.newaxis] - gammas.min()) * times)


def _get_available_memory_bytes():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        avail_pages = os.sysconf("SC_AVPHYS_PAGES")
        return int(page_size) * int(avail_pages)
    except (ValueError, OSError, AttributeError):
        return None


def _get_required_tensor_names(equation):
    names = set()
    for term in equation.addends:
        for factor in term:
            if len(factor) == 2:
                name, _ = factor
            elif len(factor) == 3:
                name, _, _ = factor
            else:
                continue
            names.add(name)
    return names


def _resolve_memory_limit_bytes(memory_limit):
    if memory_limit is not None:
        limit = int(memory_limit)
        return limit if limit > 0 else None

    available_bytes = _get_available_memory_bytes()
    if available_bytes is None:
        return None
    return int(0.20 * available_bytes)


def _build_output_estimate_data(data, equation, n_vib, time_len=1):
    estimate_data = data.copy()
    required_tensors = _get_required_tensor_names(equation)
    complex_dtype = np.complex128

    if "identity" in required_tensors and "identity" not in estimate_data:
        estimate_data["identity"] = np.ones_like(data["K"])
    if "prefactor" in required_tensors and "prefactor" not in estimate_data:
        estimate_data["prefactor"] = np.zeros((time_len,), dtype=complex_dtype)
    if "eta" in required_tensors and "eta" not in estimate_data:
        estimate_data["eta"] = np.zeros((n_vib, time_len), dtype=complex_dtype)
    if "exp_omega" in required_tensors and "exp_omega" not in estimate_data:
        estimate_data["exp_omega"] = np.zeros((n_vib, time_len), dtype=complex_dtype)
    if "D_inv" in required_tensors and "D_inv" not in estimate_data:
        estimate_data["D_inv"] = np.zeros((n_vib, n_vib, time_len), dtype=complex_dtype)
    if "C_inv" in required_tensors and "C_inv" not in estimate_data:
        estimate_data["C_inv"] = np.zeros((n_vib, n_vib, time_len), dtype=complex_dtype)
    if "CD_sum" in required_tensors and "CD_sum" not in estimate_data:
        estimate_data["CD_sum"] = np.zeros(
            (n_vib, n_vib, time_len), dtype=complex_dtype
        )
    if "CD_diff" in required_tensors and "CD_diff" not in estimate_data:
        estimate_data["CD_diff"] = np.zeros(
            (n_vib, n_vib, time_len), dtype=complex_dtype
        )

    return estimate_data


class Integrator:
    def __init__(
        self,
        integration_type: str = "sinh",
        n_points: int = 1024,
        C: float = 10.0,
        eps: float = DEFAULT_EPS,
        n_threads: int = 1,
        time_chunk_size: Optional[int] = None,
        memory_limit: Optional[int] = None,
        tensor_eval_settings: Optional[TensorEvalSettings] = None,
        workers: int = 1,
    ):
        self.integration_type = integration_type
        self.n_points = n_points
        self.n_threads = n_threads
        self.time_chunk_size = time_chunk_size
        self.memory_limit = memory_limit
        self.tensor_eval_settings = tensor_eval_settings
        self.workers = int(workers)
        if self.workers < 1:
            raise ValueError("workers must be at least 1")

        if integration_type == "sinh":
            self.C = C
            self.eps = eps
            if not np.isfinite(C) or C <= 0.0:
                raise ValueError(
                    "sinh integration density C must be finite and positive"
                )
            if not np.isfinite(eps) or not 0.0 < eps < 1.0:
                raise ValueError("sinh integration eps must satisfy 0 < eps < 1")
            self.beta = _beta_from_eps(eps)
        elif integration_type != "exponential":
            raise NotImplementedError(
                f"Integration type '{integration_type}' not implemented"
            )
        if not isinstance(n_points, (int, np.integer)) or n_points < 1:
            raise ValueError("n_points must be a positive integer")

    def _exponential_time_grid(self, gamma):
        gammas = _damping_values(gamma)
        gamma = float(gammas.min())
        total_area = 1.0 / gamma
        area = total_area / self.n_points
        time = 0.0
        times = np.empty((self.n_points,), dtype=float)
        weights = np.full((self.n_points,), area, dtype=float)

        for index in range(self.n_points):
            time, new_time = self._advance_time_step(gamma, area, time, index)
            times[index] = time
            time = new_time

        return times, _damping_weights(times, weights, gammas)

    def _sinh_time_grid(self, data):
        gammas = _damping_values(data["gamma"])
        gamma = float(gammas.min())
        gamma_ratio = float(gammas.max()) / gamma
        if not np.isfinite(gamma_ratio):
            raise ValueError("gamma_max / gamma_min is too large for the sinh grid")
        L = -math.log(self.eps)
        self.beta = _beta_from_eps(self.eps, gamma_ratio)
        sinh_beta = math.sinh(self.beta)
        origin_scale = self.beta / sinh_beta if self.beta else 1.0
        omega_initial = np.asarray(data["omega_initial"], dtype=float)
        omega_target = np.asarray(data.get("omega_target", omega_initial), dtype=float)
        detuning_scale = abs(
            float(data.get("energy_diff", 0.0)) + 0.5 * float(np.sum(omega_target))
        )
        omega_s = max(
            float(np.max(np.abs(omega_initial))),
            float(np.max(np.abs(omega_target))) if omega_target.size else 0.0,
            detuning_scale,
        )

        if omega_s <= 0:
            N = max(2, int(np.ceil(1.0 + self.C * L)))
        else:
            factor = math.sqrt(1.0 + (sinh_beta / L) ** 2)
            N = int(
                np.ceil(
                    1.0
                    + self.C
                    * omega_s
                    * L
                    * origin_scale
                    / (2.0 * np.pi * gamma)
                    * factor
                )
            )
        N = max(N, 2)
        self.n_points = N

        T_max = L / gamma
        du = 1.0 / N
        u = (np.arange(N) + 0.5) * du
        times = T_max * np.sinh(self.beta * u) / sinh_beta if self.beta else T_max * u
        dt_du = T_max * origin_scale * np.cosh(self.beta * u)
        weights = du * dt_du * np.exp(-gamma * times)
        return times, _damping_weights(times, weights, gammas)

    def build_time_grid(self, data):
        """Return shared times and damped quadrature weights (atomic units).

        ``data['gamma']`` may be a scalar (weights shape ``(N,)``) or a
        non-empty 1-D array (weights shape ``(n_gamma, N)``), in input order.
        Exponential uses gamma_min. Sinh covers ``-log(eps) / gamma_min``
        and concentrates the origin using gamma_max; its density C also
        accounts for the existing harmonic-frequency and detuning scales.
        This grid policy is not a spectral convergence guarantee.
        """
        if self.integration_type == "exponential":
            return self._exponential_time_grid(data["gamma"])
        if self.integration_type == "sinh":
            return self._sinh_time_grid(data)
        raise NotImplementedError(
            f"Integration type '{self.integration_type}' not implemented"
        )

    def _estimate_chunk_size(self, n_vib, reserved_bytes=0, output_bytes_per_time=0):
        if self.time_chunk_size is not None:
            return max(1, min(self.n_points, int(self.time_chunk_size)))

        budget_bytes = _resolve_memory_limit_bytes(self.memory_limit)
        if budget_bytes is None:
            return max(1, min(self.n_points, 64))

        budget_bytes = max(0, budget_bytes - int(reserved_bytes))
        if budget_bytes <= 0:
            return 1

        # Per time-point storage (complex128):
        #   prefactor: 1
        #   eta + exp_omega: 2 * n_vib
        #   matrix pairs (C/D or CD_sum/CD_diff): 2 * n_vib^2
        # Multiply by a safety factor for temporary arrays during contractions.
        per_time_entries = 1 + 2 * n_vib + 2 * n_vib * n_vib
        per_time_bytes = per_time_entries * 16 + output_bytes_per_time
        safety_factor = 2.5
        chunk_size = int(budget_bytes / (per_time_bytes * safety_factor))

        # Reasonable bounds to avoid pathological small/huge chunks.
        chunk_size = max(1, chunk_size)
        chunk_size = min(chunk_size, self.n_points)
        return chunk_size

    def _resolve_evaluator_memory_limit(
        self, equation, data, n_vib, n_outputs=1, n_parallel=1
    ):
        total_memory_limit = _resolve_memory_limit_bytes(self.memory_limit)
        output_bytes = 0
        estimate_data = _build_output_estimate_data(data, equation, n_vib)
        output_bytes = int(equation.estimate_output_bytes(**estimate_data))

        evaluator_memory_limit = None
        reserved_bytes = 0
        if total_memory_limit is not None:
            # Reserve the final sum and the partial sums held by worker futures.
            partial_count = 1 if n_parallel == 1 else n_parallel + 1
            accumulator_bytes = output_bytes * n_outputs * partial_count
            remaining_after_accumulator = max(0, total_memory_limit - accumulator_bytes)
            if remaining_after_accumulator > 0:
                evaluator_memory_limit = max(
                    output_bytes, remaining_after_accumulator // 2
                )
                evaluator_memory_limit = min(
                    evaluator_memory_limit, remaining_after_accumulator
                )
            reserved_bytes = accumulator_bytes + (evaluator_memory_limit or 0)

        return evaluator_memory_limit, reserved_bytes

    @staticmethod
    def _required_matrix_buffers(required_tensors):
        return {
            tensor_name: tensor_name in required_tensors
            for tensor_name in _MATRIX_BUFFER_NAMES
        }

    @staticmethod
    def _allocate_chunk_buffers(n_vib, chunk_len, required_matrix_buffers):
        buffers = {
            "prefactor": np.zeros((chunk_len,), dtype=np.complex128),
            "eta": np.zeros((n_vib, chunk_len), dtype=np.complex128),
            "exp_omega": np.zeros((n_vib, chunk_len), dtype=np.complex128),
        }
        for tensor_name, enabled in required_matrix_buffers.items():
            if enabled:
                buffer_name = _MATRIX_BUFFER_NAMES[tensor_name]
                buffers[buffer_name] = np.zeros(
                    (n_vib, n_vib, chunk_len), dtype=np.complex128
                )
        return buffers

    def _advance_time_step(self, gamma, area, time, index):
        exp_gamma = np.exp(-gamma * time)
        tmp = exp_gamma - gamma * area
        if tmp <= 0.0:
            if index != self.n_points - 1:
                raise ValueError(
                    "Error in the integration, try changing the number of the iterations"
                )
            return np.log(exp_gamma / 2.0) / (-gamma), None

        new_time = np.log(tmp) / (-gamma)
        y_mid = (exp_gamma + tmp) / 2.0
        return np.log(y_mid) / (-gamma), new_time

    @staticmethod
    def _store_intermediates(
        buffers, local_i, omega_initial, time, prefactor, eta, D_inv, C_inv
    ):
        buffers["prefactor"][local_i] = prefactor
        buffers["eta"][:, local_i] = eta
        buffers["exp_omega"][:, local_i] = np.exp(1j * omega_initial * time)

        if "cd_sum" in buffers:
            buffers["cd_sum"][:, :, local_i] = 0.5 * (C_inv + D_inv)
        if "cd_diff" in buffers:
            buffers["cd_diff"][:, :, local_i] = 0.5 * (D_inv - C_inv)
        if "d_inv" in buffers:
            buffers["d_inv"][:, :, local_i] = D_inv
        if "c_inv" in buffers:
            buffers["c_inv"][:, :, local_i] = C_inv

    @staticmethod
    def _build_chunk_data(data, buffers, required_matrix_buffers):
        chunk_data = data.copy()
        chunk_data["prefactor"] = buffers["prefactor"]
        chunk_data["eta"] = buffers["eta"]
        chunk_data["exp_omega"] = buffers["exp_omega"]

        for tensor_name, buffer_name in _MATRIX_BUFFER_NAMES.items():
            if required_matrix_buffers[tensor_name]:
                chunk_data[tensor_name] = buffers[buffer_name]
            else:
                chunk_data.pop(tensor_name, None)

        return chunk_data

    def _evaluate_time_batch(self, equation, chunk_data, memory_limit, weights):
        result = equation.evaluate(
            memory_limit=memory_limit,
            settings=self.tensor_eval_settings,
            **chunk_data,
        )
        if weights is not None:
            result = np.tensordot(weights, result, axes=(-1, -1))
        return result

    def integrate(self, equation, data):
        """Integrate symbolic tensors, using workers for independent time batches.

        Gaussian preparation retains its serial phase tracking. Worker-local
        equation copies keep contraction caches separate; partial sums are
        reduced in time order. Both scalar damping and damping scans are supported.
        """
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            return self._integrate(equation, data, executor)

    def _integrate(self, equation, data, executor):
        """Integrate a Raman tensor, retaining a leading axis for a gamma list.

        Gaussian intermediates and time-resolved tensor contractions are
        shared across damping values; only the final weighted sums differ.
        """
        times, weights = self.build_time_grid(data)
        gamma = float(np.min(data["gamma"]))
        multiple_gamma = weights.ndim == 2
        if multiple_gamma:
            # Keep the electronic-time axis until every Gaussian tensor has
            # been evaluated once, then reduce it with all damping weights.
            equation = equation.with_out_indices((*equation.out_indices, "time"))
        N = self.n_points

        data["identity"] = np.ones_like(data["K"])

        n_vib = len(data["omega_initial"])
        evaluator_memory_limit, reserved_bytes = self._resolve_evaluator_memory_limit(
            equation,
            data,
            n_vib,
            n_outputs=weights.shape[0] if multiple_gamma else 1,
            n_parallel=min(self.workers, N),
        )

        output_bytes_per_time = (
            equation.estimate_output_bytes(
                **_build_output_estimate_data(data, equation, n_vib)
            )
            if multiple_gamma
            else 0
        )
        chunk_size = self._estimate_chunk_size(
            n_vib,
            reserved_bytes=reserved_bytes,
            output_bytes_per_time=output_bytes_per_time,
        )
        required_matrix_buffers = self._required_matrix_buffers(
            _get_required_tensor_names(equation)
        )
        worker_count = min(self.workers, chunk_size)
        if evaluator_memory_limit is not None:
            one_output = equation.estimate_output_bytes(
                **_build_output_estimate_data(data, equation, n_vib)
            )
            worker_count = min(
                worker_count, max(1, evaluator_memory_limit // max(1, one_output))
            )
        worker_equations = (
            [equation.copy() for _ in range(worker_count)]
            if worker_count > 1
            else [equation]
        )
        phase = 0.0
        intermediate_constants = prepare_intermediate_constants(
            data["omega_initial"], data["omega_target"], data["J"], data["K"]
        )
        result = None
        for chunk_start in range(0, N, chunk_size):
            chunk_end = min(chunk_start + chunk_size, N)
            chunk_len = chunk_end - chunk_start
            buffers = self._allocate_chunk_buffers(
                n_vib, chunk_len, required_matrix_buffers
            )

            for local_i in range(chunk_len):
                i = chunk_start + local_i
                t = times[i]
                w = 1.0 if multiple_gamma else weights[i]

                prefactor, eta, D_inv, C_inv, phase = get_intermediates(
                    data["omega_initial"],
                    data["omega_target"],
                    data["energy_diff"],
                    gamma,
                    data["J"],
                    data["K"],
                    t,
                    phase,
                    intermediate_constants,
                )

                self._store_intermediates(
                    buffers,
                    local_i,
                    data["omega_initial"],
                    t,
                    w * prefactor,
                    eta,
                    D_inv,
                    C_inv,
                )

            active_workers = min(worker_count, chunk_len)
            if active_workers == 1:
                chunk_data = self._build_chunk_data(
                    data, buffers, required_matrix_buffers
                )
                chunk_result = self._evaluate_time_batch(
                    worker_equations[0],
                    chunk_data,
                    evaluator_memory_limit,
                    weights[:, chunk_start:chunk_end] if multiple_gamma else None,
                )
            else:
                worker_memory = (
                    None
                    if evaluator_memory_limit is None
                    else max(1, evaluator_memory_limit // active_workers)
                )
                boundaries = np.linspace(0, chunk_len, active_workers + 1, dtype=int)
                futures = []
                for index, (start, stop) in enumerate(
                    zip(boundaries[:-1], boundaries[1:])
                ):
                    worker_buffers = {
                        key: value[..., start:stop] for key, value in buffers.items()
                    }
                    chunk_data = self._build_chunk_data(
                        data, worker_buffers, required_matrix_buffers
                    )
                    futures.append(
                        executor.submit(
                            self._evaluate_time_batch,
                            worker_equations[index],
                            chunk_data,
                            worker_memory,
                            weights[:, chunk_start + start : chunk_start + stop]
                            if multiple_gamma
                            else None,
                        )
                    )
                chunk_result = futures[0].result()
                for future in futures[1:]:
                    chunk_result += future.result()
            if result is None:
                result = chunk_result
            else:
                result += chunk_result

        return result
