"""Narrow an ``Optional`` a test has just produced, failing the test when it is ``None``."""

from __future__ import annotations

from typing import TypeVar

T = TypeVar("T")


def require_present(value: T | None) -> T:
    """Return ``value``; an assertion failure (not an AttributeError later) if it is ``None``."""
    assert value is not None
    return value
