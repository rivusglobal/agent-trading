"""The pre-exec interface check resolves a base class the way Python would, without running
the submission."""

from __future__ import annotations

import pytest

from rivus.core.strategies.validation.static_interface import static_interface_error

_HEADER = """
from enum import Enum
from typing import Generic, TypeVar
from rivus_sdk import Strategy

T = TypeVar("T")
"""

_METHODS = """
    def target_intents(self, ctx, portfolio):
        return []

    def required_warmup_bars(self):
        return {"1h": 1}
"""

_STRATEGY = f"class S(Strategy):{_METHODS}"


def _error(preamble: str, strategy: str = _STRATEGY) -> str | None:
    return static_interface_error(f"{_HEADER}\n{preamble}\n{strategy}", "S")


@pytest.mark.parametrize(
    "preamble",
    [
        "class GamestateMissingError(RuntimeError):\n    pass",
        "class Side(str, Enum):\n    HOME = 'home'",
        "class Rows(list[int]):\n    pass",
        "class Box(Generic[T]):\n    pass\n\nclass IntBox(Box[int]):\n    pass",
    ],
)
def test_builtin_and_generic_bases_are_accepted(preamble: str) -> None:
    assert _error(preamble) is None


def test_user_class_shadowing_a_builtin_is_judged_as_the_user_class() -> None:
    child = "class S(RuntimeError):\n    pass"

    assert _error(f"class RuntimeError(Strategy):{_METHODS}", child) is None
    assert "must implement the pipeline Strategy" in str(
        _error("class RuntimeError:\n    pass", child)
    )


@pytest.mark.parametrize(
    "rebinding",
    [
        "RuntimeError = Strategy",
        "def RuntimeError():\n    pass",
        "if True:\n    class RuntimeError(Strategy):\n        pass",
        "try:\n    from rivus_sdk import Strategy as RuntimeError\nexcept ImportError:\n    pass",
        "match Strategy:\n    case RuntimeError:\n        pass",
        "match [Strategy]:\n    case [*RuntimeError]:\n        pass",
        "match {}:\n    case {**RuntimeError}:\n        pass",
        "try:\n    pass\nexcept ValueError as RuntimeError:\n    pass",
    ],
)
def test_builtin_name_rebound_outside_a_top_level_class_is_refused(rebinding: str) -> None:
    error = _error(rebinding, f"class S(RuntimeError):{_METHODS}")

    assert error is not None and "cannot be checked" in error


def test_builtin_that_is_not_a_class_is_refused() -> None:
    error = _error("class Bad(len):\n    pass")

    assert error is not None and "cannot be checked" in error
