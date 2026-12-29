"""Only a binding of the module name before its use takes a builtin base away."""

from __future__ import annotations

import pytest

from rivus.core.strategies.validation.static_interface import static_interface_error

_STRATEGY = """
class S(Strategy):
    def target_intents(self, ctx, portfolio):
        return []

    def required_warmup_bars(self):
        return {"1h": 1}
"""


def _error(preamble: str) -> str | None:
    return static_interface_error(f"from rivus_sdk import Strategy\n{preamble}\n{_STRATEGY}", "S")


@pytest.mark.parametrize(
    "preamble",
    [
        "RuntimeError = Strategy\nunrelated = 1\nclass E(RuntimeError):\n    pass",
        "async def RuntimeError():\n    pass\nclass E(RuntimeError):\n    pass",
        "list = Strategy\nclass E(list[int]):\n    pass",
        "RuntimeError = Strategy\nclass E(RuntimeError.__base__):\n    pass",
    ],
)
def test_a_rebound_builtin_name_is_refused_however_the_base_spells_it(preamble: str) -> None:
    error = _error(preamble)

    assert error is not None and "cannot be checked" in error


@pytest.mark.parametrize(
    "preamble",
    [
        "alias = RuntimeError\nclass E(RuntimeError):\n    pass",
        "def helper():\n    list = []\n    return list\nclass Rows(list):\n    pass",
    ],
)
def test_reading_a_builtin_or_binding_a_local_leaves_the_builtin_base(preamble: str) -> None:
    assert _error(preamble) is None
