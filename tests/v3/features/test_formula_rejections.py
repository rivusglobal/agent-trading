"""Agent-written formulas are untrusted: each class of formula the validator refuses is refused
before any step runs, by evaluation and by canonicalisation alike.
"""

from __future__ import annotations

import numpy as np
import pytest

from rivus.core.research.features.formula.engine import (
    FormulaDisallowedNodeError,
    FormulaEngine,
    FormulaLiteralSubscriptError,
    canonicalize_formula,
)

_CLOSE = "field('close')"
_REJECTED: list[tuple[str, type[Exception], str]] = [
    # node types outside the allowlist
    (f"(lambda: {_CLOSE})()", ValueError, "non-name target"),
    (f"[x for x in {_CLOSE}]", ValueError, "list/tuple value|disallowed AST node type"),
    (f"{{1: {_CLOSE}}}", FormulaDisallowedNodeError, "disallowed AST node type: Dict"),
    (f"{{{_CLOSE}}}", FormulaDisallowedNodeError, "disallowed AST node type: Set"),
    ("f'{1}'", FormulaDisallowedNodeError, "disallowed AST node type"),
    ("(y := 1)", FormulaDisallowedNodeError, "disallowed AST node type: NamedExpr"),
    (f"add(*{_CLOSE})", ValueError, "does not match its signature|Starred"),
    # attribute reads, dunders and imports
    (f"{_CLOSE}.shape", ValueError, "attribute access"),
    (f"{_CLOSE}.T", ValueError, "attribute access"),
    ("np.pi.real", ValueError, "attribute access"),
    ("np.random.normal(1)", ValueError, "attribute access|non-name target"),
    (f"{_CLOSE}.__class__", ValueError, "dunder attribute"),
    ("np.__dict__", ValueError, "dunder attribute"),
    ("__import__('os')", ValueError, "dunder"),
    ("__builtins__", ValueError, "dunder"),
    # chained and unbounded powers
    ("2 ** 3 ** 2", ValueError, "exponent that is not a literal"),
    (f"{_CLOSE} ** (2 ** 3)", ValueError, "exponent that is not a literal"),
    (f"({_CLOSE} ** 2) ** 2", ValueError, "nests"),
    ("(2 ** 3) ** 2", ValueError, "nests"),
    ("9 ** 9999", ValueError, "exponent"),
    (f"{_CLOSE} ** 1000", ValueError, "exponent"),
    (f"{_CLOSE} ** -1000", ValueError, "exponent"),
    # oversized integer literals and sequence or string values
    (f"{_CLOSE} + {10**18 + 1}", ValueError, "integer literal above"),
    (f"{_CLOSE} + (1, 2)", ValueError, "list/tuple value"),
    (f"{_CLOSE} * [1] * 99999999", ValueError, "list/tuple value"),
    ("'abc' * 99999999", ValueError, "string literal"),
    ("[1, 2][0]", FormulaLiteralSubscriptError, "subscripts a list/tuple literal"),
    # call targets
    ("foo(1)", ValueError, "disallowed function 'foo'"),
    ("exec('1')", ValueError, "disallowed function 'exec'"),
    ("eval('1')", ValueError, "disallowed function 'eval'"),
    ("open('f')", ValueError, "disallowed function 'open'"),
    ("np.save('f', 1)", ValueError, "disallowed numpy function np.save"),
    ("np.load('f')", ValueError, "disallowed numpy function np.load"),
    (f"{_CLOSE}.sum()", ValueError, "disallowed object|non-name target"),
    (f"time_series_mean({_CLOSE}, 3)(1)", ValueError, "non-name target"),
    ("np.where(1)", ValueError, "np.where without exactly three"),
    ("time_series_mean()", ValueError, "does not match its signature|Starred"),
    # keyword arguments that could alias or smuggle an output
    (f"np.clip({_CLOSE}, 0, 1, out={_CLOSE})", ValueError, "forbidden keyword argument 'out'"),
    (f"np.sqrt({_CLOSE}, where={_CLOSE} > 0)", ValueError, "forbidden keyword argument 'where'"),
    (f"time_series_mean({_CLOSE}, 3, **{{}})", ValueError, "kwargs unpacking"),
]


@pytest.mark.parametrize(("formula", "error", "message"), _REJECTED)
def test_a_refused_formula_runs_no_step(formula: str, error: type[Exception], message: str) -> None:
    close = np.arange(12.0).reshape(3, 4)
    data = {"close": close.copy()}
    ran: list[str] = []

    def spy(x: np.ndarray, *_: object) -> np.ndarray:
        ran.append("ran")
        return x

    engine = FormulaEngine({"time_series_mean": spy, "add": spy})
    with pytest.raises(error, match=message):
        engine.evaluate(formula, data)
    assert ran == []
    np.testing.assert_array_equal(data["close"], close)


@pytest.mark.parametrize(("formula", "error", "message"), _REJECTED)
def test_canonicalisation_refuses_the_same_formulas(
    formula: str, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        canonicalize_formula(formula)


def test_an_overlong_formula_is_refused_before_parsing() -> None:
    formula = "1 + " * 3000 + "1"
    with pytest.raises(ValueError, match="characters; the limit is"):
        FormulaEngine().evaluate(formula, {"close": np.ones(3)})
    with pytest.raises(ValueError, match="characters; the limit is"):
        canonicalize_formula(formula)


def test_a_field_the_data_lacks_is_refused() -> None:
    with pytest.raises(ValueError, match=r"missing fields: \['nope'\]"):
        FormulaEngine().evaluate("field('nope')", {"close": np.ones(3)})


def test_a_power_is_float64_even_for_an_integer_panel() -> None:
    out = FormulaEngine().evaluate("field('n') ** 2", {"n": np.array([3, 4], dtype=np.int64)})
    assert out.dtype == np.float64
    assert out.tolist() == [9.0, 16.0]
