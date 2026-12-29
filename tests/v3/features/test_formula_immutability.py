"""No formula can change the data it reads or a result another formula shares, and a formula that
fails says so as a ``ValueError``.
"""

from __future__ import annotations

import inspect
import itertools

import numpy as np
import pytest

from rivus.core.research.features.formula.engine import ALLOWED_NP_FUNCS, FormulaEngine
from rivus.core.research.features.formula.panel_hook import PanelEvaluationInput
from rivus.core.research.features.ops import GLOBAL_OPS

_FIELDS = ("close", "volume", "open", "high")
_CLOSE, _VOLUME, _OPEN, _HIGH = (f"field('{name}')" for name in _FIELDS)
_ARGUMENTS = (_CLOSE, _VOLUME, _OPEN, _HIGH)
_OPERATOR_ARGUMENTS = {
    "x": _CLOSE,
    "y": _VOLUME,
    "a": _CLOSE,
    "b": _VOLUME,
    "num": _CLOSE,
    "denom": _VOLUME,
    "cond": f"{_CLOSE} > {_OPEN}",
    "mask": f"{_CLOSE} > {_OPEN}",
    "when_true": _CLOSE,
    "when_false": _VOLUME,
    "window": "4",
    "n": "1",
    "q": "0.5",
    "halflife": "3",
}


def _data() -> dict[str, np.ndarray]:
    """Writable arrays with a NaN and an inf, so a fill or a clip has something to overwrite."""
    rng = np.random.default_rng(7)
    data = {name: rng.uniform(1.5, 9.5, (5, 12)) for name in _FIELDS}
    for array in data.values():
        array[1, 3] = np.nan
        array[2, 5] = np.inf
    return data


def _assert_unchanged(data: dict[str, np.ndarray]) -> None:
    for name, expected in _data().items():
        np.testing.assert_array_equal(data[name], expected, err_msg=name)
        assert data[name].flags.writeable


def _run_everywhere(formula: str) -> str | None:
    """Evaluate per timestamp and as a batch panel, check the inputs survived, return the
    refusal if any.
    """
    data = _data()
    engine = FormulaEngine()
    panel = PanelEvaluationInput(
        field_arrays=data,
        eval_positions=np.tile(np.arange(6, 12), (5, 1)),
        live_eligible=np.ones((5, 6), dtype=bool),
        lookback=12,
    )
    refusal = None
    try:
        engine.evaluate(formula, data)
    except ValueError as exc:
        refusal = str(exc)
    _assert_unchanged(data)
    try:
        engine.evaluate_panel(formula, panel)
    except (ValueError, TypeError, IndexError):
        pass
    _assert_unchanged(data)
    return refusal


@pytest.mark.parametrize("name", sorted(ALLOWED_NP_FUNCS))
def test_no_numpy_call_can_write_into_an_input(name: str) -> None:
    refusals = []
    for count in range(1, 5):
        for args in itertools.permutations(_ARGUMENTS, count):
            refusals.append(_run_everywhere(f"np.{name}({', '.join(args)})[:, -1]"))
        for extra in ("", ", 0", ", False"):
            _run_everywhere(f"np.{name}({_CLOSE}{extra}, copy=False)[:, -1]")
    # wrapped in an operator too, so a batch panel compiler plans and runs the call
    for count in (1, 2, 4):
        joined = ", ".join(_ARGUMENTS[:count])
        _run_everywhere(f"cross_sectional_demean(np.{name}({joined})[:, -1])")

    fn = getattr(np, name)
    if isinstance(fn, np.ufunc):
        # one positional beyond the inputs is the output array
        joined = ", ".join(_ARGUMENTS[: fn.nin + 1])
        refusal = str(_run_everywhere(f"np.{name}({joined})[:, -1]"))
        assert (
            "write into an input" in refusal
            or "Nest the calls" in refusal
            or "takes at most" in refusal
        ), refusal


@pytest.mark.parametrize(
    "formula",
    [
        f"np.clip({_CLOSE}, 2, 3, {_VOLUME})[:, -1]",
        f"np.round({_CLOSE}, 0, {_VOLUME})[:, -1]",
    ],
)
def test_the_known_write_routes_are_refused(formula: str) -> None:
    refusal = str(_run_everywhere(formula))
    assert "write into an input" in refusal or "takes at most" in refusal


@pytest.mark.parametrize("name", ["maximum", "minimum", "fmax", "fmin"])
def test_a_three_way_extremum_is_refused_with_the_nested_form(name: str) -> None:
    refusal = str(_run_everywhere(f"np.{name}({_CLOSE}, {_OPEN}, {_HIGH})[:, -1]"))

    assert f"np.{name}(np.{name}(a, b), c)" in refusal, refusal
    assert _run_everywhere(f"np.{name}(np.{name}({_CLOSE}, {_OPEN}), {_HIGH})[:, -1]") is None


@pytest.mark.parametrize("name", sorted(GLOBAL_OPS))
def test_no_operator_writes_into_its_input(name: str) -> None:
    parameters = inspect.signature(GLOBAL_OPS[name]).parameters.values()
    required = [_OPERATOR_ARGUMENTS[p.name] for p in parameters if p.default is p.empty]
    rolling = any(p.name == "rolling" for p in parameters)
    call = f"{name}({', '.join(required)})"
    series = f"{name}({', '.join(required)}, rolling=True)" if rolling else call
    # a 1D-input operator gets the last bar, a windowed one the whole window
    refusals = [_run_everywhere(call), _run_everywhere(f"{series}[:, -1]")]
    refusals.append(_run_everywhere(f"{name}({', '.join(a + '[:, -1]' for a in required)})"))
    # at least one form ran to a result, so the operator was really exercised
    assert None in refusals, refusals


@pytest.mark.parametrize("symbol", ["+", "-", "*", "/", "//", "%", "**", "<", "<=", "==", "!="])
def test_no_operator_symbol_writes_into_its_input(symbol: str) -> None:
    right = "2" if symbol == "**" else _VOLUME
    assert _run_everywhere(f"({_CLOSE} {symbol} {right})[:, -1]") is None
    assert _run_everywhere(f"-{_CLOSE}[:, -1] + +{_VOLUME}[:, -1]") is None


@pytest.mark.parametrize("extra", ["", ", 0", ", False", ", copy=False"])
def test_nan_to_num_fills_a_copy(extra: str) -> None:
    data = _data()
    last = data["close"][:, -1].copy()
    last[1] = np.nan
    data["close"][:, -1] = last
    filled = np.nan_to_num(last)
    formula = f"cross_sectional_demean(np.nan_to_num(lag({_CLOSE}, 0){extra}))"

    np.testing.assert_allclose(FormulaEngine().evaluate(formula, data), filled - filled.mean())
    np.testing.assert_array_equal(data["close"][:, -1], last)


def test_a_shared_intermediate_cannot_be_overwritten_by_a_later_formula() -> None:
    shared = f"np.abs({_VOLUME})"
    reader = f"{shared}[:, -1]"
    writer = f"np.sqrt(np.abs({_CLOSE}), {shared})[:, -1]"
    engine = FormulaEngine()
    expected = engine.evaluate(reader, _data())
    with pytest.raises(ValueError, match="write into an input|takes at most"):
        engine.evaluate_batch([reader, writer], _data())
    np.testing.assert_array_equal(engine.evaluate_batch([reader, reader], _data())[1], expected)


def test_a_returned_score_is_the_callers_own_copy() -> None:
    data = _data()
    scores = FormulaEngine().evaluate(f"{_CLOSE}[:, -1]", data)
    scores[:] = 0.0
    _assert_unchanged(data)


@pytest.mark.parametrize(
    ("formula", "advice"),
    [
        (f"{_CLOSE}[:, :, None]", "does not fit in the window"),
        (f"({_CLOSE}[:, :, None] + {_CLOSE}[:, None, :])[:, 0, 0]", "does not fit in the window"),
        (f"{_CLOSE}[None][0][:, -1]", "does not fit in the window"),
        (f"{_CLOSE}[{_CLOSE} > 2]", "does not fit in the"),
        (f"lag({_CLOSE}, 0)[100]", "IndexError"),
        (f"1 / 0 + lag({_CLOSE}, 0)", "ZeroDivisionError"),
        ("close[:, -1]", r"write data as field\('close'\)"),
        (f"time_series_mean({_CLOSE}, 100)", "Use window <= 12"),
        (f"time_series_slope({_CLOSE}, 13)", "Use window <= 12"),
        (f"time_series_mean({_CLOSE}, 100.0)", "Use window <= 12"),
        (f"time_series_mean({_CLOSE}, np.abs(100))", "Use window <= 12"),
        (f"time_series_mean({_CLOSE}, window=100)", "Use window <= 12"),
        (f"{_CLOSE}[0, {_CLOSE} > 3]", "IndexError"),
    ],
)
def test_a_failing_formula_raises_a_value_error_that_says_what_to_change(
    formula: str, advice: str
) -> None:
    with pytest.raises(ValueError, match=advice):
        FormulaEngine().evaluate(formula, _data())


def test_a_reduced_term_can_still_be_broadcast_against_its_window() -> None:
    data = _data()
    scores = FormulaEngine().evaluate(f"({_OPEN} - lag({_OPEN}, 0)[:, None])[:, -1]", data)
    np.testing.assert_allclose(scores, np.zeros(5))
