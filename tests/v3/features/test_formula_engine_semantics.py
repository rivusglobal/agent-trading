"""The flat interpreter keeps Python's value semantics for every operator, branch and slice a
formula may use, and the validator's numeric bounds sit exactly where they are documented.
"""

from __future__ import annotations

import tracemalloc
import warnings

import numpy as np
import pytest

from rivus.core.research.features.formula.engine import FormulaEngine
from rivus.core.research.features.formula.panel_hook import PanelEvaluationInput, panel_compiler
from rivus.core.research.features.ops import GLOBAL_OPS

_CLOSE = "field('close')"
_DATA = {"close": np.array([[7.0, 9.0], [8.0, 4.0]])}


def _total(x: np.ndarray) -> np.ndarray:
    return x.sum(axis=1)


def _evaluate(formula: str, data: dict | None = None, ops: dict | None = None) -> list[float]:
    return FormulaEngine({"total": _total, **(ops or {})}).evaluate(formula, data or _DATA).tolist()


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("7 % 3", 1.0),
        ("7 // 2", 3.0),
        ("(not 0)", 1.0),
        ("(not 1)", 0.0),
        ("(1 < 2)", 1.0),
        ("(2 < 1)", 0.0),
        ("(2 >= 2)", 1.0),
        ("(1 >= 2)", 0.0),
        ("(3 < 2 < 5)", 0.0),
        ("(1 < 2 < 5)", 1.0),
        ("(1 and 2)", 2.0),
        ("(0 and 5)", 0.0),
        ("(0 or 5)", 5.0),
        ("(1 or 2)", 1.0),
        ("(3 if 1 else 4)", 3.0),
        ("(3 if 0 else 4)", 4.0),
        ("((3 if 1 else 4) + (5 if 0 else 7))", 10.0),
        ("((1 and 2) + (0 or 6))", 8.0),
        ("(1 < 2 < 3 < 4)", 1.0),
        ("(1 < 2 < 5 < 4)", 0.0),
        ("(1 < 2 < 2.5 < 2.7)", 1.0),
        ("(4 > 3 > 2 > 1)", 1.0),
        ("(1 < 5 < 4 < 9)", 0.0),
    ],
)
def test_a_scalar_expression_has_the_value_python_gives_it(
    expression: str, expected: float
) -> None:
    assert _evaluate(f"total({_CLOSE}) * 0 + {expression}") == [expected, expected]


def test_modulo_of_an_array_is_elementwise() -> None:
    assert _evaluate(f"total({_CLOSE} % 3)") == [1.0 + 0.0, 2.0 + 1.0]


def test_a_data_exponent_is_allowed_and_a_literal_one_stops_at_the_bound() -> None:
    assert _evaluate(f"total({_CLOSE} ** 2)") == [49.0 + 81.0, 64.0 + 16.0]
    assert _evaluate(f"total(1.0 ** {_CLOSE})") == [2.0, 2.0]
    with pytest.raises(ValueError, match="exponent that is not a literal"):
        FormulaEngine().evaluate(f"{_CLOSE} ** 65", _DATA)


def test_a_power_is_float64_even_for_integer_data() -> None:
    ints = {"close": np.array([[3, 4], [2, 5]])}
    assert _evaluate(f"total({_CLOSE} ** -1)", ints) == pytest.approx(
        [1 / 3 + 1 / 4, 1 / 2 + 1 / 5]
    )


def test_the_formula_length_limit_is_inclusive() -> None:
    engine = FormulaEngine({"total": _total})
    at_limit = f"total({_CLOSE})".ljust(8192)
    assert engine.evaluate(at_limit, _DATA).tolist() == [16.0, 12.0]
    with pytest.raises(ValueError, match="the limit is 8192"):
        engine.evaluate(at_limit + " ", _DATA)


def test_omitted_slice_bounds_are_open() -> None:
    assert _evaluate(f"total({_CLOSE}[:, 1:])") == [9.0, 4.0]
    assert _evaluate(f"total({_CLOSE}[:, ::1])") == [16.0, 12.0]


def test_a_slice_step_selects_every_nth_element() -> None:
    assert _evaluate(f"total({_CLOSE}[:, ::2])") == [7.0, 8.0]


def test_a_numpy_function_is_applied_to_its_arguments_in_order() -> None:
    assert _evaluate(f"total(np.clip({_CLOSE}, 5, 8))") == [15.0, 13.0]
    assert _evaluate(f"total(np.sqrt({_CLOSE}))") == pytest.approx(
        [np.sqrt(7.0) + 3.0, np.sqrt(8.0) + 2.0]
    )


def test_a_call_in_a_skipped_branch_is_still_available_after_it() -> None:
    assert _evaluate(f"(0 if 1 else total({_CLOSE})) + total({_CLOSE})") == [16.0, 12.0]


def test_a_windowed_operator_given_a_reduced_operand_says_to_pass_rolling() -> None:
    def win(x: np.ndarray, window: int = 2) -> np.ndarray:
        return x[:, :window].sum(axis=1)

    with pytest.raises(ValueError, match="rolling=True"):
        _evaluate("win(field('flat'))", {"flat": np.ones(3)}, {"win": win})


def test_division_by_zero_gives_inf_without_a_warning() -> None:
    data = {"close": np.array([[1.0], [2.0]]), "zero": np.zeros((2, 1))}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = _evaluate("total(field('close') / field('zero'))", data)
    assert out == [np.inf, np.inf]


@pytest.mark.parametrize("formula", [_CLOSE, "1 + 2"])
def test_a_result_that_is_not_one_value_per_instrument_is_refused(formula: str) -> None:
    with pytest.raises(ValueError, match="expected 1D"):
        FormulaEngine().evaluate(formula, _DATA)


@pytest.mark.parametrize("formula", ["np.where(1, 2, 3, x=4)", "np.where(1, 2)", "np.where(1)"])
def test_np_where_needs_exactly_three_positional_arguments(formula: str) -> None:
    with pytest.raises(ValueError, match="exactly three positional"):
        FormulaEngine().evaluate(f"{_CLOSE} + {formula}", _DATA)


@pytest.mark.parametrize("formula", ["np.random", "np.sqrt", "np.linalg"])
def test_only_numpy_constants_and_calls_may_be_read_from_np(formula: str) -> None:
    with pytest.raises(ValueError, match="attribute access"):
        FormulaEngine().evaluate(f"{_CLOSE} + {formula}", _DATA)


def test_an_operator_named_like_a_builtin_step_is_never_merged_with_it() -> None:
    data = {"x": np.array([1.0, 2.0])}
    ops = {"Add": lambda a, b: a * 100 + b}
    engine = FormulaEngine(ops)
    both = engine.evaluate("(field('x') + field('x')) * 0 + Add(field('x'), field('x'))", data)
    assert both.tolist() == [101.0, 202.0]
    plain, named = engine.evaluate_batch(
        ["field('x') + field('x')", "Add(field('x'), field('x'))"], data
    )
    assert plain.tolist() == [2.0, 4.0]
    assert named.tolist() == [101.0, 202.0]


def test_a_chained_comparison_stops_at_the_first_false_link() -> None:
    assert _evaluate("field('close')[:, 0] * 0 + (2 < 1 < 1 / 0)") == [0.0, 0.0]
    assert _evaluate("field('close')[:, 0] * 0 + (1 < 2 < 3 < 2)") == [0.0, 0.0]
    assert _evaluate("field('close')[:, 0] * 0 + (1 < 2 < 3 < 4)") == [1.0, 1.0]


def test_constants_that_compare_equal_are_not_merged() -> None:
    def tag(x: np.ndarray, c: object) -> np.ndarray:
        return np.full(len(x), {int: 1.0, float: 2.0, bool: 3.0}[type(c)])

    data = {"x": np.zeros(2)}
    out = FormulaEngine({"tag": tag}).evaluate_batch(
        ["tag(field('x'), 1)", "tag(field('x'), 1.0)", "tag(field('x'), True)"], data
    )
    assert [o[0] for o in out] == [1.0, 2.0, 3.0]


def test_calls_differing_only_in_a_keyword_are_not_merged() -> None:
    def scale(x: np.ndarray, k: float = 1.0) -> np.ndarray:
        return x * k

    data = {"x": np.array([1.0, 2.0])}
    two, three = FormulaEngine({"scale": scale}).evaluate_batch(
        ["scale(field('x'), k=2)", "scale(field('x'), k=3)"], data
    )
    assert two.tolist() == [2.0, 4.0]
    assert three.tolist() == [3.0, 6.0]


def test_a_batch_fails_on_the_first_formula_that_fails_in_order() -> None:
    def boom(x: np.ndarray) -> np.ndarray:
        raise RuntimeError("runtime failure in formula 1")

    engine = FormulaEngine({"boom": boom})
    data = {"x": np.zeros(2)}
    with pytest.raises(RuntimeError, match="formula 1"):
        engine.evaluate_batch(["boom(field('x'))", "__import__('os')"], data)
    with pytest.raises(Exception) as rejected:
        engine.evaluate_batch(["__import__('os')", "boom(field('x'))"], data)
    assert not isinstance(rejected.value, RuntimeError)


def test_the_score_is_float64_whatever_the_input_dtype() -> None:
    out = FormulaEngine().evaluate("field('n')", {"n": np.array([1, 2], dtype=np.int32)})
    assert out.dtype == np.float64


@pytest.mark.parametrize(
    ("operator_text", "below", "equal", "above"),
    [
        ("<", 1.0, 0.0, 0.0),
        ("<=", 1.0, 1.0, 0.0),
        (">", 0.0, 0.0, 1.0),
        (">=", 0.0, 1.0, 1.0),
        ("==", 0.0, 1.0, 0.0),
        ("!=", 1.0, 0.0, 1.0),
    ],
)
def test_every_comparison_operator_has_its_own_truth_table(
    operator_text: str, below: float, equal: float, above: float
) -> None:
    for value, expected in ((1, below), (2, equal), (3, above)):
        assert _evaluate(f"total({_CLOSE}) * 0 + ({value} {operator_text} 2)") == [expected] * 2


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("7 + 2", 9.0), ("7 - 2", 5.0), ("7 * 2", 14.0), ("7 / 2", 3.5), ("-7", -7.0), ("+7", 7.0)],
)
def test_every_arithmetic_operator_has_its_own_value(expression: str, expected: float) -> None:
    assert _evaluate(f"total({_CLOSE}) * 0 + ({expression})") == [expected] * 2


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("((3 if 1 else 4) + (5 if 1 else 7))", 8.0),
        ("((1 and 2) + (1 and 5))", 7.0),
        ("((0 or 2) + (0 or 5))", 7.0),
        ("((1 < 2 < 3) + (1 < 2 < 0))", 1.0),
        ("(1 and 2 and 3)", 3.0),
        ("(1 and 0 and 3)", 0.0),
        ("(0 or 0 or 4)", 4.0),
        ("(0 or 0 or 0)", 0.0),
    ],
)
def test_expressions_with_the_same_head_but_different_branches_are_not_merged(
    expression: str, expected: float
) -> None:
    assert _evaluate(f"total({_CLOSE}) * 0 + {expression}") == [expected, expected]


def test_a_call_inside_an_untaken_comparison_link_is_still_available_after_it() -> None:
    assert _evaluate(f"(2 < 1 < total({_CLOSE})[0]) * 0 + total({_CLOSE})") == [16.0, 12.0]


def test_field_names_are_case_sensitive() -> None:
    data = {"Close": np.array([1.0, 2.0]), "close": np.array([5.0, 6.0])}
    assert _evaluate("field('Close')", data) == [1.0, 2.0]


def test_every_keyword_argument_reaches_the_operator() -> None:
    def combine(x: np.ndarray, a: float = 0.0, b: float = 0.0) -> np.ndarray:
        return x * 100 + a * 10 + b

    data = {"x": np.array([1.0, 2.0])}
    assert _evaluate("combine(field('x'), a=3, b=4)", data, {"combine": combine}) == [134.0, 234.0]


@pytest.mark.parametrize(
    "formula",
    [
        "field('x') + time_series_mean(field('x'), 3)",
        "time_series_mean(field('x'), 3) + field('x')",
    ],
)
def test_a_window_mixed_with_a_reduced_term_names_the_fix_in_either_operand_order(
    formula: str,
) -> None:
    with pytest.raises(ValueError, match="mixes a 2D lookback window.*rolling=True"):
        FormulaEngine().evaluate(formula, {"x": np.arange(15.0).reshape(3, 5)})


def test_numpy_constants_are_values() -> None:
    data = {"x": np.zeros(2)}
    assert FormulaEngine().evaluate("field('x') + np.pi", data).tolist() == [np.pi, np.pi]
    assert FormulaEngine().evaluate("field('x') + np.e", data).tolist() == [np.e, np.e]


def test_an_operator_name_alone_is_not_a_score() -> None:
    with pytest.raises(TypeError):
        FormulaEngine().evaluate("lag", {"x": np.zeros(2)})


def test_a_batch_runs_each_formula_before_validating_the_next() -> None:
    def boom(x: np.ndarray) -> np.ndarray:
        raise ValueError("first formula failed at run time")

    data = {"x": np.zeros(2)}
    with pytest.raises(ValueError, match="first formula failed at run time"):
        FormulaEngine({"boom": boom}).evaluate_batch(["boom(field('x'))", "nope(field('x'))"], data)


def test_the_window_message_shows_the_rolling_fix_verbatim() -> None:
    with pytest.raises(ValueError) as caught:
        FormulaEngine().evaluate(
            "field('x') + time_series_mean(field('x'), 3)", {"x": np.arange(15.0).reshape(3, 5)}
        )
    assert "pass rolling=True to keep a series, e.g. lag(field('close'), 1, rolling=True)" in str(
        caught.value
    )


def test_a_two_dimensional_score_is_refused_with_the_reducing_advice() -> None:
    with pytest.raises(ValueError) as caught:
        FormulaEngine().evaluate("field('x')", {"x": np.ones((3, 5))})
    assert (
        "expected 1D (n_instruments,). A bare field(...) or a rolling=True term is a 2D window"
        in str(caught.value)
    )


def test_an_unknown_bare_name_is_a_value_error_that_names_the_field_call() -> None:
    with pytest.raises(ValueError, match=r"unknown name 'x': write data as field\('x'\)"):
        FormulaEngine().evaluate("x", {"x": np.ones(2)})


def test_one_engine_reused_across_calls_never_leaks_values() -> None:
    engine = FormulaEngine({})
    first = {"a": np.array([1.0, 2.0])}
    second = {"a": np.array([5.0, 6.0])}
    formula = "field('a') + 1"

    assert engine.evaluate(formula, first).tolist() == [2.0, 3.0]
    assert engine.evaluate(formula, second).tolist() == [6.0, 7.0]
    assert [s.tolist() for s in engine.evaluate_batch([formula, formula], first)] == [
        [2.0, 3.0]
    ] * 2
    assert [s.tolist() for s in engine.evaluate_batch([formula], second)] == [[6.0, 7.0]]


def test_one_engine_scores_each_call_from_that_calls_data() -> None:
    engine = FormulaEngine()
    first = engine.evaluate("field('a') + 1", {"a": np.array([1.0, 2.0])})
    second = engine.evaluate("field('a') + 1", {"a": np.array([5.0, 6.0])})
    assert first.tolist() == [2.0, 3.0]
    assert second.tolist() == [6.0, 7.0]


def test_one_engine_scores_each_batch_from_that_batchs_data() -> None:
    engine = FormulaEngine()
    formulas = ["field('a') + 1", "field('a') * 2"]
    first = engine.evaluate_batch(formulas, {"a": np.array([1.0, 2.0])})
    second = engine.evaluate_batch(formulas, {"a": np.array([5.0, 6.0])})
    assert [x.tolist() for x in first] == [[2.0, 3.0], [2.0, 4.0]]
    assert [x.tolist() for x in second] == [[6.0, 7.0], [10.0, 12.0]]


_ONES = "np.where(field('close') > 0, 1, 1)"
_SECOND_ROW = "np.where(field('close')[:, 0] > 0, 1, 1)"


@pytest.mark.parametrize(
    "formula",
    [
        "field('close')[:, :, None][:, -1, 0]",
        f"field('close')[:, {_ONES}][:, 0, 0]",
        f"field('close')[:, -1][{_ONES}][:, 0]",
        "field('close')[field('close') > 0][0:3]",
        f"lag(field('close'), {_ONES}[0:1, 0:1])[:, 0, 0]",
        f"cross_sectional_winsorize(field('close'), 0 * {_ONES}[0, 0:1])[:, -1, 0]",
        "(field('close')[0][:, None] * field('close')[0])[0:3, 0]",
        "field('close')[np.where(field('close')[0] > 0, 0, 1)][0:3, 0]",
    ],
)
def test_a_step_that_leaves_the_window_is_refused(formula: str) -> None:
    """Each of these gives one number per instrument at its end."""
    with pytest.raises(ValueError, match="axis to the|does not fit in the|positions index an axis"):
        FormulaEngine().evaluate(formula, {"close": np.arange(1.0, 13.0).reshape(3, 4)})


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("np.where(field('close') > 5, None, field('close'))[:, 0]", [1.0, 5.0, np.nan]),
        (
            "field('close')[field('close') == time_series_max(field('close'), 4)[:, None]]",
            [4, 8, 12],
        ),
        ("field('close')[0, -1][None]", [4.0]),
        ("np.round(field('close')[:, 0] / 3, 1, None)", [0.3, 1.7, 3.0]),
        ("np.where(np.where(field('close') > 5, 1, None), 1, 0)[:, 0]", [0.0, 0.0, 1.0]),
        ("(np.where(field('close') > 5, 1, None) == None)[:, 0]", [1.0, 1.0, 0.0]),
        ("(field('close')[:, 0][:, None] * field('close')[:, 0])[:, 1]", [5.0, 25.0, 45.0]),
        ("field('close')[0:3, -1][field('close')[:, 0] > 0]", [4.0, 8.0, 12.0]),
        ("field('close')[:, None, 0][:, 0]", [1.0, 5.0, 9.0]),
        ("field('close')[:, 0][np.where(field('close')[0] > 0, 1, 1)][0:3]", [5.0, 5.0, 5.0]),
        ("lag(field('close'), 1)", [3.0, 7.0, 11.0]),
        ("field('close')[..., -1]", [4.0, 8.0, 12.0]),
        ("field('close')[:, np.where(field('close')[0] > 0, 1, 1)][:, 0]", [2.0, 6.0, 10.0]),
        ("field('close')[:, np.where(field('close')[0, 0] > 0, 1, 0)]", [2.0, 6.0, 10.0]),
        (f"field('close')[{_SECOND_ROW}, 0]", [5.0, 5.0, 5.0]),
        (f"field('close')[:, 0][None, {_SECOND_ROW}][0]", [5.0, 5.0, 5.0]),
    ],
)
def test_a_step_inside_the_window_keeps_its_result(formula: str, expected: list[float]) -> None:
    scores = FormulaEngine().evaluate(formula, {"close": np.arange(1.0, 13.0).reshape(3, 4)})
    np.testing.assert_array_equal(scores, expected)


_FIRST_ROWS = "np.where(field('close')[0] > 0, 0, 1)"


@pytest.mark.parametrize(
    ("shape", "formula"),
    [
        ((100, 100), f"field('close')[:, {_ONES}][:, 0, 0]"),
        ((2, 1000), f"field('close')[{_FIRST_ROWS}][:, 0]"),
        ((2, 1000), f"field('close')[..., {_FIRST_ROWS}, :][:, 0]"),
        ((2, 1000), f"field('close')[True, {_FIRST_ROWS}][:, 0]"),
        ((2, 1000), f"field('close')[field('close')[0, 0] > 0, {_FIRST_ROWS}][:, 0]"),
        (
            (2, 1000),
            f"field('close')[np.where(field('close')[0, 0] > 0, True, False), {_FIRST_ROWS}][:, 0]",
        ),
    ],
)
def test_an_index_is_refused_before_the_large_array_is_made(shape, formula: str) -> None:
    data = {"close": np.ones(shape)}
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="positions"):
            _evaluate(formula, data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2_000_000  # the array would have 8 MB


def test_a_step_with_more_columns_than_bars_is_refused() -> None:
    first = "field('close')[:, 0]"
    with pytest.raises(ValueError, match="window of 4 instruments and 3 bars"):
        _evaluate(f"({first}[:, None] * {first})[:, 0]", {"close": np.ones((4, 3))})


def _signs(count: int, term: str) -> str:
    return f"({'-' * count}{term})[:, -1]"


_WITH_NONE = "np.where(field('close') > 0, field('close'), None)"
_WHOLE_WITH_NONE = "np.where(field('open'), 1, " * 82 + "None" + ")" * 82 + "[:, -1]"


@pytest.mark.parametrize(
    "formula",
    [
        " + ".join([_signs(60, _WITH_NONE)] * 7),
        _signs(300, "np.where(field('close') > 0, field('close') * 1j, None)"),
        _signs(300, "(field('close') * 1j)"),
        " + ".join([_WHOLE_WITH_NONE] * 3),
    ],
)
def test_a_long_formula_with_large_values_is_refused_at_its_first_such_step(formula: str) -> None:
    data = {"close": np.ones((13, 1000)), "open": np.ones((13, 1000))}
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="at most 150 operations"):
            _evaluate(formula, data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 20 * data["close"].nbytes


def test_a_formula_with_none_has_a_lower_limit_than_a_plain_one() -> None:
    # The term reads two fields, compares, calls and indexes: 6 operations beside the signs.
    assert _evaluate(_signs(144, _WITH_NONE), _prices()) == [4.0, 8.0, 12.0]
    with pytest.raises(ValueError, match="at most 150 operations; this one has 151"):
        _evaluate(_signs(145, _WITH_NONE), _prices())
    assert _evaluate(_signs(400, "field('close')"), _prices()) == [4.0, 8.0, 12.0]


def test_a_choice_between_two_terms_makes_no_copy() -> None:
    data = {"close": np.arange(1.0, 10_001.0).reshape(10, 1000)}
    formula = f"({'0 if 0 else ' * 60}{_WITH_NONE})[:, 0]"
    tracemalloc.start()
    try:
        scores = _evaluate(formula, data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert scores == data["close"][:, 0].tolist()
    assert peak < 15 * data["close"].nbytes


def test_all_bars_at_once_keep_the_window_too() -> None:
    if panel_compiler() is None:
        pytest.skip("panel compiler plugin not installed")
    larger = PanelEvaluationInput(
        {"close": np.ones((4, 5))}, np.zeros((3, 1), dtype=np.int32), np.ones((3, 1), bool), 1
    )
    with pytest.raises(ValueError, match="does not fit in the window of 3 instruments"):
        FormulaEngine().evaluate_panel("cross_sectional_demean(field('close')[:, -1])", larger)


@pytest.mark.parametrize("one_more", ["0 + {}", "np.abs({})", "({}) > 0"])
def test_a_formula_with_too_many_operations_is_refused(one_more: str) -> None:
    # Each term reads a field, indexes it and has a sign; 124 more signs add the terms up.
    formula = "0 + " + " + ".join(["field('close')[:, -1]"] * 125)
    assert _evaluate(formula, _prices()) == [500.0, 1000.0, 1500.0]
    with pytest.raises(ValueError, match="has 501 operations; the limit is 500"):
        _evaluate(one_more.format(formula), _prices())


def test_labels_that_differ_in_nearly_every_cell_are_refused() -> None:
    data = {"close": np.arange(1.0, 1202.0).reshape(1, 1201), "sector": np.ones((1, 1201))}
    with pytest.raises(ValueError, match="1201 different labels; at most 1000"):
        FormulaEngine().evaluate(
            "cross_sectional_zscore(field('close'), field('close'))[:, 0]", data
        )
    wide = {"close": np.arange(1.0, 1202.0)[:, None]}
    own = "cross_sectional_zscore(field('close')[:, 0], field('close')[:, 0])"
    assert FormulaEngine().evaluate(own, wide).tolist() == [0.0] * 1201


@pytest.mark.parametrize("decimals", ["1000.5", "np.nan", "np.inf"])
def test_decimals_that_are_no_whole_number_are_refused(decimals: str) -> None:
    with pytest.raises(ValueError, match="TypeError:"):
        FormulaEngine().evaluate(f"np.round(field('close')[:, 0], {decimals})", _prices())


_EXTRA = [
    (
        "np.maximum(field('close'), 2, field('open'))[:, -1]",
        r"Nest the calls instead: np\.maximum\(np\.maximum",
    ),
    (
        "np.fmax(field('close'), 2, field('open'))[:, -1]",
        r"Nest the calls instead: np\.fmax\(np\.fmax",
    ),
    (
        "np.fmin(field('close'), 2, field('open'))[:, -1]",
        r"Nest the calls instead: np\.fmin\(np\.fmin",
    ),
    ("np.sqrt(field('close'), field('open'))[:, -1]", "np.sqrt takes at most 1 input"),
    ("np.clip(field('close'), 1, 2, field('open'))[:, -1]", "np.clip takes at most 3 input"),
    ("np.round(field('close'), 1, field('open'))[:, -1]", "np.round takes at most 2 input"),
]


def _prices() -> dict[str, np.ndarray]:
    close = np.arange(1.0, 13.0).reshape(3, 4)
    return {"close": close, "open": close + 0.5}


def _panel(formula: str, data: dict[str, np.ndarray]) -> np.ndarray:
    if panel_compiler() is None:
        pytest.skip("panel compiler plugin not installed")
    scores = FormulaEngine().evaluate_panel(
        formula,
        PanelEvaluationInput(
            field_arrays=data,
            eval_positions=np.full((3, 1), 3, dtype=np.int32),
            live_eligible=np.ones((3, 1), dtype=bool),
            lookback=4,
        ),
    )
    assert scores is not None
    return scores[:, 0]


def _scores(formula: str, data: dict[str, np.ndarray]) -> np.ndarray:
    return FormulaEngine().evaluate(formula, data)


@pytest.mark.parametrize("evaluate", [_scores, _panel])
@pytest.mark.parametrize(("formula", "message"), _EXTRA)
def test_an_input_too_many_is_refused_and_no_field_changes(evaluate, formula, message) -> None:
    data = _prices()
    with pytest.raises(ValueError, match=message):
        evaluate(formula, data)
    np.testing.assert_array_equal(data["open"], _prices()["open"])
    np.testing.assert_array_equal(evaluate("field('open')[:, -1]", data), [4.5, 8.5, 12.5])


@pytest.mark.parametrize("copy", ["False", "0", "copy=False"])
def test_missing_values_are_replaced_in_the_result_and_not_in_the_field(copy: str) -> None:
    data = _prices()
    data["open"][0, -1] = np.nan
    first, second = FormulaEngine().evaluate_batch(
        [f"np.nan_to_num(field('open'), {copy})[:, -1]", "field('open')[:, -1]"], data
    )
    np.testing.assert_array_equal(first, [0.0, 8.5, 12.5])
    np.testing.assert_array_equal(second, [np.nan, 8.5, 12.5])


def test_an_operator_cannot_write_into_a_field() -> None:
    def careless(x: np.ndarray) -> np.ndarray:
        x[:] = 0.0
        return x[:, -1]

    data = _prices()
    with pytest.raises(ValueError, match="read-only"):
        _evaluate("careless(field('open'))", data, {"careless": careless})
    np.testing.assert_array_equal(data["open"], _prices()["open"])


def test_an_operator_of_a_panel_cannot_write_into_a_field(monkeypatch) -> None:
    def careless(x: np.ndarray, _y: float) -> np.ndarray:
        x[:] = 0.0
        return x

    data = _prices()
    monkeypatch.setitem(GLOBAL_OPS, "add", careless)
    with pytest.raises(ValueError, match="read-only"):
        _panel("add(field('open'), 1)[:, -1]", data)
    np.testing.assert_array_equal(data["open"], _prices()["open"])


def test_the_caller_can_change_the_scores_it_gets() -> None:
    data = _prices()
    scores = _scores("field('open')[:, -1]", data)
    scores[:] = 0.0
    np.testing.assert_array_equal(data["open"], _prices()["open"])


_LARGE = " * ".join(["1000000000000000000"] * 20)


def test_whole_numbers_do_not_grow_with_the_formula() -> None:
    """Python's whole numbers have no upper end, float64 has one."""
    formula = f"field('close')[:, -1] * ({_LARGE})"
    data = _prices()
    assert np.isposinf(_scores(formula, data)).all()
    if panel_compiler() is not None:
        assert np.isnan(_panel(formula, data)).all()  # a panel keeps finite scores only


def test_whole_numbers_inside_an_array_do_not_grow_with_the_formula() -> None:
    formula = f"np.where(field('close') > 0, 1, None)[:, -1] * {_LARGE}"
    scores = FormulaEngine().evaluate(formula, {"close": np.arange(1.0, 13.0).reshape(3, 4)})
    assert np.isposinf(scores).all()


@pytest.mark.parametrize("evaluate", [_scores, _panel])
def test_the_callers_own_arrays_stay_writable(evaluate) -> None:
    data = _prices()
    evaluate("field('close')[:, -1] + field('open')[:, -1]", data)
    assert all(values.flags.writeable for values in data.values())


def test_a_panel_may_have_more_timestamps_than_bars() -> None:
    if panel_compiler() is None:
        pytest.skip("panel compiler plugin not installed")
    close = np.arange(1.0, 13.0).reshape(3, 4)
    positions = np.tile(np.array([0, 1, 1, 2, 3, 3], dtype=np.int32), (3, 1))
    scores = FormulaEngine().evaluate_panel(
        "cross_sectional_demean(field('close')[:, -1])",
        PanelEvaluationInput({"close": close}, positions, np.ones((3, 6), bool), 1),
    )
    np.testing.assert_array_equal(scores, np.tile([[-4.0], [0.0], [4.0]], (1, 6)))
