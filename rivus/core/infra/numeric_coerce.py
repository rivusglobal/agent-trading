"""Number conversion for values read from untyped rows, JSON documents and config mappings."""

from __future__ import annotations

from typing import SupportsFloat, SupportsInt


def to_float(value: object) -> float:
    """``float(value)`` for a str or float-convertible number; any other type is a ``TypeError``."""
    if isinstance(value, (str, SupportsFloat)):
        return float(value)
    raise TypeError(f"cannot convert {type(value).__name__} to float")


def to_int(value: object) -> int:
    """``int(value)`` for a str or an int-convertible number; any other type is a ``TypeError``."""
    if isinstance(value, (str, SupportsInt)):
        return int(value)
    raise TypeError(f"cannot convert {type(value).__name__} to int")
