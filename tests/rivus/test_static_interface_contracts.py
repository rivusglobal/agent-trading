"""Behavioral contracts for runtime method checks, leak-chain resolution, and import bindings."""

from __future__ import annotations

import pytest

from rivus.core.strategies.validation.static_interface import (
    leaked_module_error,
    runtime_interface_error,
    static_interface_error,
)

_VALID_STRATEGY = """
from rivus_sdk import Strategy

class ValidStrategy(Strategy):
    def target_intents(self, ctx, portfolio):
        return []

    def required_warmup_bars(self):
        return {"1h": 1}
"""


class _RaisingDescriptor:
    def __get__(self, instance: object, owner: type | None = None) -> object:
        raise AttributeError("descriptor unavailable on class")


def test_runtime_interface_error_accepts_callable_and_rejects_broken_methods() -> None:
    class Good:
        def target_intents(self, ctx: object, portfolio: object) -> list[object]:
            return []

        def required_warmup_bars(self) -> dict[str, int]:
            return {"1h": 1}

    class NonCallableMethod:
        target_intents = None

        def required_warmup_bars(self) -> dict[str, int]:
            return {"1h": 1}

    class RaisingDescriptorMethod:
        target_intents = _RaisingDescriptor()

        def required_warmup_bars(self) -> dict[str, int]:
            return {"1h": 1}

    assert runtime_interface_error({"Good": Good}, "Good") is None

    non_callable_err = runtime_interface_error({"Bad": NonCallableMethod}, "Bad")
    assert non_callable_err is not None and "target_intents" in non_callable_err

    descriptor_err = runtime_interface_error({"Bad": RaisingDescriptorMethod}, "Bad")
    assert descriptor_err is not None and "target_intents" in descriptor_err


@pytest.mark.parametrize(
    ("code", "expected_module"),
    [
        ("import collections\nx = collections._sys\n", "sys"),
        ("import collections\nc = collections\ns = c._sys\n", "sys"),
        ("import collections\nc = collections\nm = c._sys.modules\no = m['os']\n", "os"),
    ],
)
def test_leaked_module_error_catches_direct_and_aliased_chains(
    code: str,
    expected_module: str,
) -> None:
    error = leaked_module_error(code)

    assert error is not None and expected_module in error


def test_leaked_module_error_ignores_unresolved_attribute_chains() -> None:
    code = """
import math

missing = math.not_a_real_attribute
deeper = missing.also_missing
"""
    assert leaked_module_error(code) is None


def test_import_bindings_resolve_submodules_and_reject_missing_symbols() -> None:
    with_submodule = f"from collections import abc\n{_VALID_STRATEGY}"
    assert static_interface_error(with_submodule, "ValidStrategy") is None

    with_missing = f"from math import nonexistent_symbol_xyz\n{_VALID_STRATEGY}"
    error = static_interface_error(with_missing, "ValidStrategy")
    assert error is not None and "unresolved import" in error
