import numpy as np
import pytest

from aries.tensor_eval_settings import TensorEvalSettings
from aries.tensor_expr import TensorExpr


def make_shared_subexpr_expr():
    addends = {
        (
            ("A", ("i",), False),
            ("B", ("i",), False),
            ("C", ("j",), False),
        ): 1.0,
        (
            ("A", ("i",), False),
            ("B", ("i",), False),
            ("D", ("j",), False),
        ): 1.0,
    }
    return TensorExpr.from_addends(addends, out_indices=("j",))


def make_alpha_equivalent_shared_subexpr_expr():
    addends = {
        (
            ("A", ("i",), False),
            ("B", ("i",), False),
            ("C", ("j",), False),
        ): 1.0,
        (
            ("A", ("k",), False),
            ("B", ("k",), False),
            ("D", ("j",), False),
        ): 1.0,
    }
    return TensorExpr.from_addends(addends, out_indices=("j",))


def make_data():
    return {
        "A": np.array([1.0, 2.0, 3.0]),
        "B": np.array([0.5, 1.5, 2.5]),
        "C": np.array([1.0, 4.0]),
        "D": np.array([2.0, 3.0]),
    }


def test_estimate_output_bytes_matches_complex128_shape():
    expr = make_shared_subexpr_expr()

    assert expr.estimate_output_bytes(**make_data()) == 2 * np.dtype(np.complex128).itemsize


def test_numpy_einsum_path_cache_reuses_same_shape_plan():
    expr = make_shared_subexpr_expr()
    data = make_data()
    settings = TensorEvalSettings(einsum_engine="numpy", cache_einsum_path=True)

    result1 = expr.evaluate(settings=settings, **data)
    report1 = expr.get_last_memory_report()
    result2 = expr.evaluate(settings=settings, **data)
    report2 = expr.get_last_memory_report()

    np.testing.assert_allclose(result1, np.array([33.0, 77.0]))
    np.testing.assert_allclose(result2, np.array([33.0, 77.0]))
    assert report1 is not None
    assert report2 is not None
    assert report1["backend"] == "numpy_einsum"
    assert report1["einsum_path_cache_entries"] >= 1
    assert report2["einsum_path_cache_entries"] == report1["einsum_path_cache_entries"]


def test_einsum_dag_matches_numpy_and_reuses_shared_node():
    expr = make_shared_subexpr_expr()
    data = make_data()
    settings = TensorEvalSettings(
        einsum_engine="numpy",
        evaluation_strategy="einsum_dag",
        cache_einsum_path=True,
    )

    result = expr.evaluate(settings=settings, **data)
    report = expr.get_last_memory_report()

    np.testing.assert_allclose(result, np.array([33.0, 77.0]))
    assert report is not None
    assert report["backend"] == "numpy_einsum_dag"
    assert report["cache_entries"] >= 1
    assert report["cache_bytes"] > 0


def test_einsum_dag_reuses_alpha_equivalent_dummy_intermediate():
    expr = make_alpha_equivalent_shared_subexpr_expr()
    settings = TensorEvalSettings(
        einsum_engine="numpy",
        evaluation_strategy="einsum_dag",
        cache_einsum_path=True,
    )

    result = expr.evaluate(settings=settings, **make_data())
    report = expr.get_last_memory_report()

    np.testing.assert_allclose(result, np.array([33.0, 77.0]))
    assert report is not None
    assert report["cache_entries"] == 1
    assert report["cache_bytes"] > 0


def test_einsum_dag_cache_respects_memory_limit():
    expr = make_shared_subexpr_expr()
    settings = TensorEvalSettings(
        einsum_engine="numpy",
        evaluation_strategy="einsum_dag",
        cache_einsum_path=True,
    )

    result = expr.evaluate(memory_limit=1, settings=settings, **make_data())
    report = expr.get_last_memory_report()

    np.testing.assert_allclose(result, np.array([33.0, 77.0]))
    assert report is not None
    assert report["cache_limit"] == 1
    assert report["cache_entries"] == 0
    assert report["cache_bytes"] == 0


def test_opt_einsum_cache_is_shape_aware():
    pytest.importorskip("opt_einsum")

    expr = TensorExpr.from_addends(
        {
            (("A", ("i", "k"), False), ("B", ("k", "j"), False)): 1.0,
        },
        out_indices=("i", "j"),
    )
    settings = TensorEvalSettings(einsum_engine="opt_einsum", cache_einsum_path=True)

    data1 = {
        "A": np.arange(6.0).reshape(2, 3),
        "B": np.arange(12.0).reshape(3, 4),
    }
    data2 = {
        "A": np.arange(8.0).reshape(4, 2),
        "B": np.arange(10.0).reshape(2, 5),
    }

    result1 = expr.evaluate(settings=settings, **data1)
    report1 = expr.get_last_memory_report()
    result1_repeat = expr.evaluate(settings=settings, **data1)
    report1_repeat = expr.get_last_memory_report()
    result2 = expr.evaluate(settings=settings, **data2)
    report2 = expr.get_last_memory_report()

    np.testing.assert_allclose(result1, np.einsum("ik,kj->ij", data1["A"], data1["B"], optimize=True))
    np.testing.assert_allclose(result1_repeat, result1)
    np.testing.assert_allclose(result2, np.einsum("ik,kj->ij", data2["A"], data2["B"], optimize=True))
    assert report1 is not None
    assert report1_repeat is not None
    assert report2 is not None
    assert report1["backend"] == "opt_einsum"
    assert report1["opt_einsum_cache_entries"] == report1_repeat["opt_einsum_cache_entries"]
    assert report2["opt_einsum_cache_entries"] == report1["opt_einsum_cache_entries"] + 1
