"""A formula runs as flat operator steps: operators import freely, the text never reaches imports,
and a repeated subexpression runs once.
"""

from __future__ import annotations

import ast
import importlib
import sys

import numpy as np
import pytest

import rivus.core.research.features.formula.engine as engine_module
from rivus.core.research.features.formula.engine import FormulaDisallowedNodeError, FormulaEngine


def _counting_ops() -> tuple[dict, list[str]]:
    calls: list[str] = []

    def shift(x: np.ndarray, k: int) -> np.ndarray:
        calls.append(f"shift{k}")
        return x + k

    def total(x: np.ndarray) -> np.ndarray:
        calls.append("total")
        return x.sum(axis=1)

    return {"shift": shift, "total": total}, calls


def test_an_operator_imports_a_module_that_is_not_loaded_yet() -> None:
    def lazy(x: np.ndarray) -> np.ndarray:
        return x * importlib.import_module("colorsys").ONE_THIRD

    sys.modules.pop("colorsys", None)
    out = FormulaEngine({"lazy": lazy}).evaluate("lazy(field('close'))", {"close": np.ones(3)})
    assert out.tolist() == pytest.approx([1 / 3] * 3)


@pytest.mark.parametrize(
    "formula",
    ["__import__", "add(__import__, 1)", "__import__('os')", "__builtins__", "np.__dict__"],
)
def test_a_formula_cannot_name_the_import_hook_or_any_dunder(formula: str) -> None:
    with pytest.raises(ValueError, match="dunder|disallowed"):
        FormulaEngine().evaluate(formula, {"close": np.ones((3, 5))})


@pytest.mark.parametrize(
    ("name", "expected"),
    [("__x__", True), ("__x", False), ("x__", False), ("x", False)],
)
def test_only_names_dunder_on_both_sides_are_refused(name: str, expected: bool) -> None:
    assert engine_module._is_dunder(name) is expected


def test_an_import_statement_in_the_parsed_tree_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    real_parse = ast.parse
    monkeypatch.setattr(
        engine_module.ast, "parse", lambda code, *args, **kwargs: real_parse(code, mode="exec")
    )
    with pytest.raises(FormulaDisallowedNodeError, match="disallowed import statement"):
        engine_module._validate_ast("import os", "import os", {})


def test_a_repeated_subexpression_runs_once_per_call() -> None:
    ops, calls = _counting_ops()
    data = {"close": np.arange(6.0).reshape(2, 3)}
    out = FormulaEngine(ops).evaluate(
        "total(shift(field('close'), 1)) * total(shift(field('close'), 1)) - total(field('close'))",
        data,
    )
    assert out.tolist() == [(3.0 + 3) ** 2 - 3.0, (12.0 + 3) ** 2 - 12.0]
    assert sorted(calls) == ["shift1", "total", "total"]


def test_a_batch_shares_subexpressions_across_formulas() -> None:
    ops, calls = _counting_ops()
    data = {"close": np.arange(6.0).reshape(2, 3)}
    shared = "total(shift(field('close'), 2))"
    first, second = FormulaEngine(ops).evaluate_batch([shared, f"{shared} * 2"], data)
    assert second.tolist() == (first * 2).tolist() == [18.0, 36.0]
    assert calls == ["shift2", "total"]


def test_a_branch_python_would_skip_is_not_evaluated() -> None:
    ops, calls = _counting_ops()
    data = {"close": np.ones((2, 3))}
    engine = FormulaEngine(ops)
    kept = engine.evaluate("total(field('close')) if 1 else total(shift(field('close'), 9))", data)
    assert kept.tolist() == [3.0, 3.0]
    assert calls == ["total"]
