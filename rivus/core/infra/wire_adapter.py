"""Boundary adapter for raw wire, row and config values: the one place they are type-probed."""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Mapping, MutableMapping
from datetime import datetime
from decimal import Decimal
from typing import Any, TypeAlias, TypeIs

JsonObject: TypeAlias = dict[str, Any]
JsonMapping: TypeAlias = Mapping[str, Any]
JsonMutableMapping: TypeAlias = MutableMapping[str, Any]

_NUMBER_TEXT = re.compile(
    r"[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?|inf(?:inity)?|nan)", re.IGNORECASE
)


def is_str(value: object) -> TypeIs[str]:
    return isinstance(value, str)


def is_bool(value: object) -> TypeIs[bool]:
    return isinstance(value, bool)


def is_int(value: object) -> TypeIs[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def is_datetime(value: object) -> TypeIs[datetime]:
    return isinstance(value, datetime)


def is_dict(value: object) -> TypeIs[dict[str, object]]:
    """For decoded wire, row and config documents, whose object keys are text."""
    return isinstance(value, dict)


def is_mapping(value: object) -> TypeIs[Mapping[str, object]]:
    """:func:`is_dict` for any mapping."""
    return isinstance(value, Mapping)


def is_list(value: object) -> TypeIs[list[Any]]:
    return isinstance(value, list)


def is_tuple(value: object) -> TypeIs[tuple[Any, ...]]:
    return isinstance(value, tuple)


def int_or_none(value: object) -> int | None:
    """The integer a wire value names: a finite number (truncated) or signed digit text.

    ``None`` for anything else, so a caller states what a value that is no number means.
    """
    if isinstance(value, str):
        text = value.strip()
        digits = text[1:] if text.startswith(("+", "-")) else text
        return int(text) if digits.isdecimal() else None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, (numbers.Real, Decimal)) and math.isfinite(value):
        return int(math.trunc(value))
    return None


def to_int(value: object) -> int:
    """:func:`int_or_none` for a value the writer always sets: anything else raises."""
    parsed = int_or_none(value)
    if parsed is None:
        raise ValueError(f"a wire value is not an integer: {type(value).__name__}")
    return parsed


def float_or_none(value: object) -> float | None:
    """The float a wire value names: a number or decimal text; ``None`` for anything else."""
    if isinstance(value, str):
        text = value.strip()
        return float(text) if _NUMBER_TEXT.fullmatch(text) else None
    if isinstance(value, (numbers.Real, Decimal)):
        return float(value)
    return None
