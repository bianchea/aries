from collections import Counter
from dataclasses import dataclass

import numpy as np

try:
    import opt_einsum as oe
except ImportError:
    oe = None

from .tensor_eval_settings import TensorEvalSettings

__all__ = ["TensorExpr", "TensorEvalSettings"]


@dataclass(frozen=True)
class _EinsumTermArgs:
    operands: tuple
    operand_shapes: tuple
    runtime_args: tuple
    expression_args: tuple


@dataclass(frozen=True)
class _EinsumDAGNode:
    key: tuple
    cache_key: tuple
    labels: tuple
    factors: tuple
    children: tuple = ()
    factor: object = None


class TensorExpr:
    """Sparse sum-of-products tensor expression evaluated by einsum.

    ``addends`` maps factor tuples to scalar coefficients. Each factor names a
    runtime tensor and the symbolic index labels used in its contraction. The
    expression can then be evaluated against concrete arrays without rebuilding
    the symbolic equation.
    """

    def __init__(self, addends=None, out_indices=(), eval_settings=None):
        self.addends = addends.copy() if addends is not None else {}
        self.out_indices = tuple(out_indices)
        self.eval_settings = self._coerce_eval_settings(eval_settings)
        self._einsum_path_cache = {}
        self._opt_einsum_expr_cache = {}
        self._last_memory_report = None
        self.simplify()

    @staticmethod
    def _array_nbytes(arr):
        return int(np.asarray(arr).nbytes)

    @staticmethod
    def _shape_nbytes(shape, dtype=np.complex128):
        size = int(np.dtype(dtype).itemsize)
        total = 1
        for dim in shape:
            total *= int(dim)
        return total * size

    @classmethod
    def _labels_nbytes(cls, labels, dim_map, dtype=np.complex128):
        return cls._shape_nbytes(tuple(dim_map[idx] for idx in labels), dtype=dtype)

    @staticmethod
    def _normalize_memory_limit(memory_limit):
        if memory_limit is None:
            return None
        limit = int(memory_limit)
        if limit <= 0:
            return None
        return limit

    def estimate_output_bytes(self, **data):
        dim_map = self._infer_dim_map(data)
        out_shape = tuple(dim_map[idx] for idx in self.out_indices)
        return self._shape_nbytes(out_shape)

    def get_last_memory_report(self):
        return self._last_memory_report

    @classmethod
    def from_addends(cls, addends, out_indices=(), eval_settings=None):
        return cls(addends=addends, out_indices=out_indices, eval_settings=eval_settings)

    def copy(self):
        return TensorExpr(self.addends, self.out_indices, eval_settings=self.eval_settings)

    @staticmethod
    def _coerce_eval_settings(settings):
        if settings is None or isinstance(settings, TensorEvalSettings):
            return settings
        if isinstance(settings, dict):
            return TensorEvalSettings(**settings)
        raise TypeError("eval_settings must be a TensorEvalSettings instance, dict, or None")

    def _resolve_eval_settings(self, settings=None):
        resolved = self._coerce_eval_settings(settings)
        if resolved is not None:
            return resolved
        if self.eval_settings is not None:
            return self.eval_settings
        return TensorEvalSettings()

    def get_equation(self):
        return self

    def _canonicalize_dummy_indices(self, factors):
        out_set = set(self.out_indices)
        mapping = {}
        next_dummy = 0

        canon_factors = []
        for name, ss, is_conj in factors:
            canon_ss = []
            for idx in ss:
                if idx in out_set:
                    canon_ss.append(idx)
                    continue
                if idx not in mapping:
                    mapping[idx] = f"@d{next_dummy}"
                    next_dummy += 1
                canon_ss.append(mapping[idx])
            canon_factors.append(self._pack_factor(name, tuple(canon_ss), is_conj))

        return canon_factors

    def simplify(self, tol=1e-12):
        coeff_by_key = {}
        rep_term_by_key = {}
        for term, coeff in self.addends.items():
            if abs(coeff) <= tol:
                continue
            unpacked = [self._unpack_factor(f) for f in term]
            unpacked.sort(
                key=lambda x: (x[0], x[2], len(x[1]), tuple(map(str, x[1])))
            )
            canon = self._canonicalize_dummy_indices(unpacked)
            norm_key = tuple(
                sorted(canon, key=lambda x: (x[0], tuple(map(str, x[1])), x[2]))
            )
            if norm_key not in rep_term_by_key:
                rep_term_by_key[norm_key] = tuple(
                    sorted(
                        (
                            self._pack_factor(name, tuple(ss), is_conj)
                            for name, ss, is_conj in unpacked
                        ),
                        key=lambda x: (x[0], tuple(map(str, x[1])), x[2]),
                    )
                )
            coeff_by_key[norm_key] = coeff_by_key.get(norm_key, 0.0) + coeff

        self.addends = {
            rep_term_by_key[key]: coeff
            for key, coeff in coeff_by_key.items()
            if abs(coeff) > tol
        }
        return self

    def __len__(self):
        return len(self.addends)

    def __add__(self, other):
        if not isinstance(other, TensorExpr):
            return NotImplemented
        if self.out_indices != other.out_indices:
            raise ValueError("Cannot add tensor expressions with different output indices")
        out = self.copy()
        for term, coeff in other.addends.items():
            out.addends[term] = out.addends.get(term, 0.0) + coeff
        return out.simplify()

    def __iadd__(self, other):
        tmp = self + other
        self.addends = tmp.addends
        self.out_indices = tmp.out_indices
        return self

    def mul_factor(self, name, indices):
        factor = self._pack_factor(name, tuple(indices), False)
        addends = {}
        for term, coeff in self.addends.items():
            addends[term + (factor,)] = coeff
        return TensorExpr(addends, self.out_indices, eval_settings=self.eval_settings)

    @staticmethod
    def _unpack_factor(factor):
        if len(factor) == 2:
            name, ss = factor
            return name, tuple(ss), False
        if len(factor) == 3:
            name, ss, is_conj = factor
            return name, tuple(ss), bool(is_conj)
        raise ValueError(f"Unsupported factor format: {factor}")

    @staticmethod
    def _pack_factor(name, ss, is_conj):
        return (name, tuple(ss), bool(is_conj))

    def conjugate(self):
        addends = {}
        for term, coeff in self.addends.items():
            new_term = []
            for factor in term:
                name, ss, is_conj = self._unpack_factor(factor)
                new_term.append(self._pack_factor(name, ss, not is_conj))
            addends[tuple(new_term)] = np.conj(coeff)
        return TensorExpr(addends, self.out_indices, eval_settings=self.eval_settings)

    def simplify_known_real_conjugates(self, real_tensor_names):
        real_names = set(real_tensor_names)
        addends = {}
        for term, coeff in self.addends.items():
            new_term = []
            for factor in term:
                name, ss, is_conj = self._unpack_factor(factor)
                if is_conj and name in real_names:
                    is_conj = False
                new_term.append(self._pack_factor(name, ss, is_conj))
            addends[tuple(new_term)] = addends.get(tuple(new_term), 0.0) + coeff
        return TensorExpr(addends, self.out_indices, eval_settings=self.eval_settings)

    def trace(self, idx_a, idx_b):
        if idx_a not in self.out_indices or idx_b not in self.out_indices:
            raise ValueError(
                f"Trace indices must be output indices. Got ({idx_a}, {idx_b}) for {self.out_indices}"
            )
        if idx_a == idx_b:
            raise ValueError("Trace requires two different indices")

        mapping = {idx_b: idx_a}
        traced = self.relabel_indices(mapping)
        new_out = tuple(i for i in traced.out_indices if i not in {idx_a, idx_b})
        traced.out_indices = new_out
        return traced.simplify()

    def __mul__(self, other):
        if isinstance(other, (int, float, complex, np.number)):
            addends = {term: coeff * other for term, coeff in self.addends.items()}
            return TensorExpr(addends, self.out_indices, eval_settings=self.eval_settings)

        if not isinstance(other, TensorExpr):
            return NotImplemented

        if self.out_indices != other.out_indices:
            raise ValueError(
                "Cannot multiply tensor expressions with different output indices "
                f"({self.out_indices} != {other.out_indices})"
            )

        addends = {}
        for term_a, coeff_a in self.addends.items():
            for term_b, coeff_b in other.addends.items():
                term = term_a + term_b
                addends[term] = addends.get(term, 0.0) + coeff_a * coeff_b
        return TensorExpr(addends, self.out_indices, eval_settings=self.eval_settings)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if not isinstance(other, (int, float, complex, np.number)):
            return NotImplemented
        if other == 0:
            raise ZeroDivisionError("division by zero")
        return self * (1.0 / other)

    def with_out_indices(self, out_indices):
        out = self.copy()
        out.out_indices = tuple(out_indices)
        return out

    def relabel_indices(self, mapping):
        addends = {}
        for term, coeff in self.addends.items():
            new_term = []
            for factor in term:
                name, ss, is_conj = self._unpack_factor(factor)
                new_ss = tuple(mapping.get(s, s) for s in ss)
                new_term.append(self._pack_factor(name, new_ss, is_conj))
            addends[tuple(new_term)] = addends.get(tuple(new_term), 0.0) + coeff
        out_indices = tuple(mapping.get(s, s) for s in self.out_indices)
        return TensorExpr(addends, out_indices, eval_settings=self.eval_settings)

    def __getitem__(self, subscripts):
        if not isinstance(subscripts, tuple):
            subscripts = (subscripts,)
        if len(subscripts) != len(self.out_indices):
            raise ValueError(
                f"Expected {len(self.out_indices)} output indices, got {len(subscripts)}"
            )
        mapping = {old: new for old, new in zip(self.out_indices, subscripts)}
        return self.relabel_indices(mapping).with_out_indices(subscripts)

    @staticmethod
    def _format_coeff(coeff):
        c = complex(coeff)
        if abs(c.imag) < 1e-12:
            return f"{c.real:.12g}"
        if abs(c.real) < 1e-12:
            return f"{c.imag:.12g}j"
        return f"({c.real:.12g}{c.imag:+.12g}j)"

    def to_symbolic(self, max_terms=None):
        terms = sorted(self.addends.items(), key=lambda kv: str(kv[0]))
        total = len(terms)
        if max_terms is None or max_terms <= 0 or max_terms > total:
            max_terms = total

        lines = [f"out_indices={self.out_indices}"]
        for i, (term, coeff) in enumerate(terms[:max_terms], 1):
            factors = []
            for factor in term:
                name, ss, is_conj = self._unpack_factor(factor)
                idx = ",".join(map(str, ss))
                f = f"{name}[{idx}]"
                if is_conj:
                    f = f"conj({f})"
                factors.append(f)
            monomial = " * ".join(factors) if factors else "1"
            lines.append(f"{i:04d}: {self._format_coeff(coeff)} * {monomial}")

        if max_terms < total:
            lines.append(f"... ({total - max_terms} more terms)")

        return "\n".join(lines)

    def _infer_dim_map(self, data):
        dim_map = {}
        for term in self.addends:
            for factor in term:
                name, ss, _ = self._unpack_factor(factor)
                arr = np.asarray(data[name])
                if arr.ndim != len(ss):
                    raise ValueError(
                        f"Tensor '{name}' has ndim={arr.ndim}, expected {len(ss)} for indices {ss}"
                    )
                for ax, idx in enumerate(ss):
                    d = arr.shape[ax]
                    if idx in dim_map and dim_map[idx] != d:
                        raise ValueError(
                            f"Inconsistent dimension for index {idx}: {dim_map[idx]} vs {d}"
                        )
                    dim_map[idx] = d
        return dim_map

    def _einsum_cache_key(self, term, operand_shapes, engine, memory_limit=None):
        return (
            engine,
            term,
            self.out_indices,
            tuple(tuple(shape) for shape in operand_shapes),
            memory_limit,
        )

    def _build_einsum_term_args(self, term, data):
        label_to_int = {}
        operands = []
        operand_specs = []
        operand_shapes = []

        for factor in term:
            name, ss, is_conj = self._unpack_factor(factor)
            arr = np.asarray(data[name])
            if is_conj:
                arr = np.conj(arr)
            operands.append(arr)
            operand_shapes.append(tuple(arr.shape))

            spec = []
            for idx in ss:
                if idx not in label_to_int:
                    label_to_int[idx] = len(label_to_int)
                spec.append(label_to_int[idx])
            operand_specs.append(tuple(spec))

        out_spec = []
        for idx in self.out_indices:
            if idx not in label_to_int:
                label_to_int[idx] = len(label_to_int)
            out_spec.append(label_to_int[idx])

        runtime_args = []
        for arr, spec in zip(operands, operand_specs):
            runtime_args.extend([arr, list(spec)])
        runtime_args.append(list(out_spec))

        expression_args = []
        for shape, spec in zip(operand_shapes, operand_specs):
            expression_args.extend([shape, list(spec)])
        expression_args.append(list(out_spec))

        return _EinsumTermArgs(
            operands=tuple(operands),
            operand_shapes=tuple(operand_shapes),
            runtime_args=tuple(runtime_args),
            expression_args=tuple(expression_args),
        )

    def _get_numpy_einsum_path(
        self,
        term,
        operand_shapes,
        runtime_args,
        cache_einsum_path,
        force_path=False,
    ):
        if not cache_einsum_path and not force_path:
            return True

        cache_key = self._einsum_cache_key(term, operand_shapes, "numpy")
        path = self._einsum_path_cache.get(cache_key) if cache_einsum_path else None
        if path is None:
            try:
                path, _ = np.einsum_path(*runtime_args, optimize=True)
            except ValueError as exc:
                raise ValueError(f"Error in einsum_path for {self}") from exc
            if cache_einsum_path:
                self._einsum_path_cache[cache_key] = path
        return path

    def _get_opt_einsum_expression(
        self,
        term,
        operand_shapes,
        expression_args,
        cache_einsum_path,
        memory_limit,
    ):
        if oe is None:
            raise RuntimeError("opt_einsum is not available")

        if not cache_einsum_path:
            return oe.contract_expression(
                *expression_args, optimize=True, memory_limit=memory_limit
            )

        cache_key = self._einsum_cache_key(
            term, operand_shapes, "opt_einsum", memory_limit=memory_limit
        )
        expression = self._opt_einsum_expr_cache.get(cache_key)
        if expression is None:
            expression = oe.contract_expression(
                *expression_args,
                optimize=True,
                memory_limit=memory_limit,
            )
            self._opt_einsum_expr_cache[cache_key] = expression
        return expression

    @staticmethod
    def _label_sort_key(label):
        return (type(label).__name__, str(label))

    @staticmethod
    def _node_sort_key(node):
        return repr(node.key)

    @classmethod
    def _canonicalize_dag_factors(cls, factors, output_labels):
        output_set = set(output_labels)
        mapping = {}
        next_dummy = 0
        canonical = []

        for name, ss, is_conj, shape, dtype in sorted(
            factors,
            key=lambda item: (
                item[0],
                item[2],
                len(item[1]),
                tuple(map(str, item[1])),
                item[3],
                item[4],
            ),
        ):
            canon_ss = []
            for idx in ss:
                if idx in output_set:
                    canon_ss.append(idx)
                    continue
                if idx not in mapping:
                    mapping[idx] = f"@d{next_dummy}"
                    next_dummy += 1
                canon_ss.append(mapping[idx])
            canonical.append((name, tuple(canon_ss), is_conj, shape, dtype))

        return tuple(
            sorted(
                canonical,
                key=lambda item: (
                    item[0],
                    tuple(map(str, item[1])),
                    item[2],
                    item[3],
                    item[4],
                ),
            )
        )

    @classmethod
    def _dag_cache_key(cls, factors, output_labels):
        return (
            "contract",
            cls._canonicalize_dag_factors(factors, output_labels),
            tuple(output_labels),
        )

    @classmethod
    def _canonical_dag_labels(cls, selected_nodes, unselected_nodes, out_indices):
        selected_labels = []
        selected_set = set()
        for node in selected_nodes:
            for label in node.labels:
                if label not in selected_set:
                    selected_set.add(label)
                    selected_labels.append(label)

        if not unselected_nodes:
            return tuple(label for label in out_indices if label in selected_set)

        needed_labels = set(out_indices)
        for node in unselected_nodes:
            needed_labels.update(node.labels)

        return tuple(
            sorted(
                (label for label in selected_labels if label in needed_labels),
                key=cls._label_sort_key,
            )
        )

    def _build_einsum_dag_leaf(self, factor, data, leaf_values):
        name, ss, is_conj = self._unpack_factor(factor)
        arr = np.asarray(data[name])
        if is_conj:
            arr = np.conj(arr)

        packed = self._pack_factor(name, tuple(ss), is_conj)
        factor_info = (name, tuple(ss), is_conj, tuple(arr.shape), str(arr.dtype))
        key = ("leaf", packed, tuple(arr.shape), str(arr.dtype))
        node = _EinsumDAGNode(
            key=key,
            cache_key=key,
            labels=tuple(ss),
            factors=(factor_info,),
            factor=packed,
        )
        leaf_values.setdefault(key, arr)
        return node

    def _build_einsum_dag_term_plan(self, term, data, cache_einsum_path):
        if not term:
            return None, {}, {}, []

        term_args = self._build_einsum_term_args(term, data)
        path = self._get_numpy_einsum_path(
            term,
            term_args.operand_shapes,
            term_args.runtime_args,
            cache_einsum_path,
            force_path=True,
        )

        leaf_values = {}
        current_nodes = [
            self._build_einsum_dag_leaf(factor, data, leaf_values)
            for factor in term
        ]
        nodes_by_key = {node.key: node for node in current_nodes}
        internal_keys = []

        for contraction in path[1:]:
            selected_indices = tuple(int(index) for index in contraction)
            selected_index_set = set(selected_indices)
            selected_nodes = [current_nodes[index] for index in selected_indices]
            unselected_nodes = [
                node
                for index, node in enumerate(current_nodes)
                if index not in selected_index_set
            ]
            labels = self._canonical_dag_labels(
                selected_nodes, unselected_nodes, self.out_indices
            )
            children = tuple(sorted(selected_nodes, key=self._node_sort_key))
            factors = tuple(
                factor
                for child in children
                for factor in child.factors
            )
            key = ("contract", tuple(child.key for child in children), labels)
            cache_key = self._dag_cache_key(factors, labels)
            node = nodes_by_key.get(key)
            if node is None:
                node = _EinsumDAGNode(
                    key=key,
                    cache_key=cache_key,
                    labels=labels,
                    factors=factors,
                    children=children,
                )
                nodes_by_key[key] = node
            internal_keys.append(node.cache_key)

            current_nodes = [
                node
                for index, node in enumerate(current_nodes)
                if index not in selected_index_set
            ]
            current_nodes.append(node)

        if len(current_nodes) != 1:
            raise ValueError(f"Invalid einsum DAG path for {self}")

        return current_nodes[0], nodes_by_key, leaf_values, internal_keys

    def _evaluate_dag_contraction(self, child_values, child_labels, output_labels):
        label_to_int = {}
        runtime_args = []

        for value, labels in zip(child_values, child_labels):
            spec = []
            for label in labels:
                if label not in label_to_int:
                    label_to_int[label] = len(label_to_int)
                spec.append(label_to_int[label])
            runtime_args.extend([value, spec])

        out_spec = []
        for label in output_labels:
            if label not in label_to_int:
                label_to_int[label] = len(label_to_int)
            out_spec.append(label_to_int[label])
        runtime_args.append(out_spec)

        try:
            return np.einsum(*runtime_args, optimize=True)
        except ValueError as exc:
            raise ValueError(f"Error in einsum DAG contraction for {self}") from exc

    def _evaluate_dag_node(
        self, node, leaf_values, ref_counts, value_cache, cache_state
    ):
        if node.cache_key in value_cache:
            return value_cache[node.cache_key]

        if node.factor is not None:
            return leaf_values[node.key]

        child_values = [
            self._evaluate_dag_node(
                child, leaf_values, ref_counts, value_cache, cache_state
            )
            for child in node.children
        ]
        value = self._evaluate_dag_contraction(
            child_values,
            [child.labels for child in node.children],
            node.labels,
        )

        if ref_counts[node.cache_key] > 1:
            nbytes = self._array_nbytes(value)
            cache_limit = cache_state["limit"]
            if cache_limit is None or cache_state["bytes"] + nbytes <= cache_limit:
                value_cache[node.cache_key] = value
                cache_state["bytes"] += nbytes

        return value

    def _evaluate_einsum_dag(
        self,
        *,
        data,
        memory_limit=None,
        cache_einsum_path=True,
    ):
        dim_map = self._infer_dim_map(data)
        out_shape = tuple(dim_map[idx] for idx in self.out_indices)
        result = np.zeros(out_shape, dtype=np.complex128)

        plans = []
        ref_counts = Counter()
        leaf_values = {}

        for term, coeff in self.addends.items():
            root, _, term_leaf_values, internal_keys = self._build_einsum_dag_term_plan(
                term, data, cache_einsum_path
            )
            plans.append((root, coeff))
            ref_counts.update(internal_keys)
            leaf_values.update(term_leaf_values)

        value_cache = {}
        cache_state = {"bytes": 0, "limit": memory_limit}

        for root, coeff in plans:
            if root is None:
                term_value = 1.0
            else:
                term_value = self._evaluate_dag_node(
                    root, leaf_values, ref_counts, value_cache, cache_state
                )
                if root.labels != self.out_indices:
                    term_value = self._evaluate_dag_contraction(
                        [term_value], [root.labels], self.out_indices
                    )
            result += coeff * term_value

        self._last_memory_report = {
            "backend": "numpy_einsum_dag",
            "memory_limit": memory_limit,
            "result_bytes": self._array_nbytes(result),
            "cache_limit": memory_limit,
            "cache_bytes": cache_state["bytes"],
            "cache_entries": len(value_cache),
            "einsum_path_cache_entries": len(self._einsum_path_cache),
            "opt_einsum_cache_entries": len(self._opt_einsum_expr_cache),
        }
        return result

    def _evaluate_einsum(
        self,
        *,
        data,
        engine,
        memory_limit=None,
        cache_einsum_path=True,
        report_backend=None,
    ):
        dim_map = self._infer_dim_map(data)
        out_shape = tuple(dim_map[idx] for idx in self.out_indices)
        result = np.zeros(out_shape, dtype=np.complex128)

        for term, coeff in self.addends.items():
            term_args = self._build_einsum_term_args(term, data)
            if engine == "opt_einsum":
                expression = self._get_opt_einsum_expression(
                    term,
                    term_args.operand_shapes,
                    term_args.expression_args,
                    cache_einsum_path,
                    memory_limit,
                )
                term_value = expression(*term_args.operands)
            else:
                optimize = self._get_numpy_einsum_path(
                    term,
                    term_args.operand_shapes,
                    term_args.runtime_args,
                    cache_einsum_path,
                )
                term_value = np.einsum(*term_args.runtime_args, optimize=optimize)
            result += coeff * term_value

        self._last_memory_report = {
            "backend": report_backend
            or ("opt_einsum" if engine == "opt_einsum" else "numpy_einsum"),
            "memory_limit": memory_limit if engine == "opt_einsum" else None,
            "result_bytes": self._array_nbytes(result),
            "cache_limit": None,
            "cache_bytes": 0,
            "cache_entries": 0,
            "einsum_path_cache_entries": len(self._einsum_path_cache),
            "opt_einsum_cache_entries": len(self._opt_einsum_expr_cache),
        }
        return result

    def evaluate(self, memory_limit=None, settings=None, **data):
        settings = self._resolve_eval_settings(settings)
        memory_limit = self._normalize_memory_limit(memory_limit)
        if settings.evaluation_strategy == "einsum_dag":
            return self._evaluate_einsum_dag(
                data=data,
                memory_limit=memory_limit,
                cache_einsum_path=settings.cache_einsum_path,
            )
        return self._evaluate_einsum(
            data=data,
            engine=settings.resolved_einsum_engine(),
            memory_limit=memory_limit,
            cache_einsum_path=settings.cache_einsum_path,
        )

    def __repr__(self):
        return f"TensorExpr(n_addends={len(self.addends)}, out_indices={self.out_indices})"
