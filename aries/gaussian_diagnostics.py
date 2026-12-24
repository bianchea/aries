"""Memory-bounded, read-only diagnostics for joint Gaussian evaluations."""

from dataclasses import dataclass
from hashlib import sha256
import heapq
import json
import math

import numpy as np


SCHEMA_VERSION = "gaussian-marginal-diagnostic/v1"


def _complex_parts(value):
    value = complex(value)
    return [float(value.real), float(value.imag)]


@dataclass(frozen=True)
class GaussianMarginalDiagnosticDigest:
    schema_version: str
    node_count: int
    finite_node_count: int
    nonfinite_node_count: int
    extrema: dict
    extremum_node_ids: dict
    worst_nodes: tuple
    diagnostic_hash: str

    def to_dict(self):
        return {
            "schema_version": self.schema_version,
            "node_count": self.node_count,
            "finite_node_count": self.finite_node_count,
            "nonfinite_node_count": self.nonfinite_node_count,
            "extrema": dict(self.extrema),
            "extremum_node_ids": dict(self.extremum_node_ids),
            "worst_nodes": list(self.worst_nodes),
            "diagnostic_hash": self.diagnostic_hash,
        }


class GaussianDiagnosticAccumulator:
    """Online scalar reduction with bounded deterministic worst-node sets."""

    _SMALL = (
        "sigma_min", "rcond", "log_abs_det", "lambda_min_real")
    _LARGE = (
        "condition_number", "normalization_log_magnitude",
        "molecular_magnitude", "weighted_magnitude")

    def __init__(self, metadata=None, *, retain_per_category=8):
        self.metadata = dict(metadata or {})
        self.retain_per_category = int(retain_per_category)
        if self.retain_per_category < 1:
            raise ValueError("retain_per_category must be positive")
        self._current = None
        self._records = {}
        self._heaps = {key: [] for key in self._SMALL + self._LARGE}
        self._extrema = {}
        self._extremum_nodes = {}
        self._node_count = 0
        self._finite_count = 0
        self._nonfinite_count = 0

    @property
    def retained_record_count(self):
        return len(self._records)

    @property
    def storage_bound(self):
        return self.retain_per_category * len(self._heaps)

    def begin_node(self, metadata):
        if self._current is not None:
            raise RuntimeError("previous Gaussian diagnostic node unfinished")
        self._current = {"metadata": dict(metadata)}

    def consume_gaussian(self, A, b, c, normalization, values):
        if self._current is None:
            return
        A = np.asarray(A, complex)
        b = np.asarray(b, complex)
        normalization = complex(normalization)
        molecular = complex(np.asarray(next(iter(values.values()))).reshape(-1)[0])
        finite = bool(
            np.all(np.isfinite(A)) and np.all(np.isfinite(b)) and
            np.isfinite(complex(c).real) and np.isfinite(complex(c).imag) and
            np.isfinite(normalization.real) and
            np.isfinite(normalization.imag) and
            np.isfinite(molecular.real) and np.isfinite(molecular.imag))
        if finite:
            singular = np.linalg.svd(A, compute_uv=False)
            sigma_max = float(singular[0]) if singular.size else 0.0
            sigma_min = float(singular[-1]) if singular.size else 0.0
            rcond = sigma_min/sigma_max if sigma_max else 0.0
            condition = sigma_max/sigma_min if sigma_min else math.inf
            real_part = (A + A.conjugate().T).real/2
            real_eigenvalues = np.linalg.eigvalsh(real_part)
            sign, logabsdet = np.linalg.slogdet(A)
            lambda_min = float(real_eigenvalues[0])
            lambda_max = float(real_eigenvalues[-1])
            arg_det = float(np.angle(sign))
        else:
            sigma_min = sigma_max = rcond = math.nan
            condition = math.inf
            lambda_min = lambda_max = logabsdet = arg_det = math.nan
        self._current.update({
            "matrix_dimension": int(A.shape[0]),
            "finite": finite,
            "sigma_min": sigma_min,
            "sigma_max": sigma_max,
            "rcond": float(rcond),
            "condition_number": float(condition),
            "lambda_min_real": lambda_min,
            "lambda_max_real": lambda_max,
            "log_abs_det": float(logabsdet),
            "arg_det": arg_det,
            "normalization_log_magnitude": (
                float(np.log(abs(normalization)))
                if normalization else -math.inf),
            "normalization_phase": float(np.angle(normalization)),
            "normalization_finite": bool(
                np.isfinite(normalization.real) and
                np.isfinite(normalization.imag)),
            "molecular": _complex_parts(molecular),
            "molecular_magnitude": float(abs(molecular)),
            "gaussian_trace_hash": self._record_hash(
                A, b, c, normalization, self._current["metadata"]),
            "schur_available": False,
        })

    def finish_node(self, molecular_scalar, weighted_contribution):
        if self._current is None:
            return
        record = self._current
        self._current = None
        molecular = complex(molecular_scalar)
        weighted = complex(weighted_contribution)
        record["molecular"] = _complex_parts(molecular)
        record["molecular_magnitude"] = float(abs(molecular))
        record["weighted_contribution"] = _complex_parts(weighted)
        record["weighted_magnitude"] = float(abs(weighted))
        node_id = str(record["metadata"]["inner_node_id"])
        record["inner_node_id"] = node_id
        self._node_count += 1
        if record.get("finite", False) and np.isfinite(
                record["weighted_magnitude"]):
            self._finite_count += 1
        else:
            self._nonfinite_count += 1
        self._update_extrema(record)
        self._retain(record)

    def finalize(self):
        if self._current is not None:
            raise RuntimeError("unfinished Gaussian diagnostic node")
        selected_ids = set()
        for heap in self._heaps.values():
            selected_ids.update(item[2] for item in heap)
        records = tuple(
            self._records[node_id] for node_id in sorted(selected_ids))
        payload = {
            "schema_version": SCHEMA_VERSION,
            "metadata": self.metadata,
            "node_count": self._node_count,
            "finite_node_count": self._finite_count,
            "nonfinite_node_count": self._nonfinite_count,
            "extrema": self._extrema,
            "extremum_node_ids": self._extremum_nodes,
            "worst_nodes": records,
        }
        digest_hash = sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":"),
            allow_nan=True).encode()).hexdigest()
        return GaussianMarginalDiagnosticDigest(
            SCHEMA_VERSION, self._node_count, self._finite_count,
            self._nonfinite_count, dict(self._extrema),
            dict(self._extremum_nodes), records, digest_hash)

    @staticmethod
    def _record_hash(A, b, c, normalization, metadata):
        digest = sha256()
        for value in (np.asarray(A), np.asarray(b)):
            digest.update(str(value.shape).encode())
            digest.update(str(value.dtype).encode())
            digest.update(value.tobytes())
        digest.update(repr(complex(c)).encode())
        digest.update(repr(complex(normalization)).encode())
        digest.update(json.dumps(
            metadata, sort_keys=True, default=str).encode())
        return digest.hexdigest()

    def _update_extrema(self, record):
        for key in self._SMALL:
            candidate = record[key]
            current = self._extrema.get("minimum_" + key)
            node = record["inner_node_id"]
            old_node = self._extremum_nodes.get("minimum_" + key, "")
            if current is None or (candidate, node) < (current, old_node):
                self._extrema["minimum_" + key] = candidate
                self._extremum_nodes["minimum_" + key] = node
        for key in self._LARGE:
            candidate = record[key]
            current = self._extrema.get("maximum_" + key)
            node = record["inner_node_id"]
            old_node = self._extremum_nodes.get("maximum_" + key, "")
            if current is None or (candidate, node) > (current, old_node):
                self._extrema["maximum_" + key] = candidate
                self._extremum_nodes["maximum_" + key] = node
        for key in ("lambda_max_real", "log_abs_det",
                    "normalization_log_magnitude"):
            for direction, function in (("minimum", min), ("maximum", max)):
                name = direction + "_" + key
                if name not in self._extrema:
                    self._extrema[name] = record[key]
                    self._extremum_nodes[name] = record["inner_node_id"]
                else:
                    selected = function(self._extrema[name], record[key])
                    if selected != self._extrema[name]:
                        self._extrema[name] = selected
                        self._extremum_nodes[name] = record["inner_node_id"]

    def _retain(self, record):
        node_id = record["inner_node_id"]
        self._records[node_id] = record
        for key in self._SMALL + self._LARGE:
            value = float(record[key])
            # Heap keeps the best K. For minima, larger negative priority is
            # worse; for maxima, smaller positive priority is worse.
            priority = -value if key in self._SMALL else value
            item = (priority, node_id, node_id)
            heap = self._heaps[key]
            if len(heap) < self.retain_per_category:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
        live = {
            item[2] for category_heap in self._heaps.values()
            for item in category_heap}
        for stale in tuple(self._records):
            if stale not in live:
                del self._records[stale]


__all__ = [
    "GaussianDiagnosticAccumulator",
    "GaussianMarginalDiagnosticDigest",
    "SCHEMA_VERSION",
]
