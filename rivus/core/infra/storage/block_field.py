"""Read one field of a stored summary block, failing as a ``ValueError`` naming it.

Callers treat ``ValueError`` as "this stored result is unusable", so missing keys
and bad types must not escape as other errors. The message never carries the value and
the cause is not chained.
"""

from __future__ import annotations

import re
from decimal import Decimal
from enum import Enum
from typing import Any, Callable, Mapping, TypeVar

T = TypeVar("T")


class StoredTypeError(TypeError, ValueError):
    """A stored scalar has the wrong type; still a ValueError so "stored value unusable" handlers
    catch it."""


class StoredBlockError(ValueError):
    """A stored block is unusable; ``block_name`` and
    ``field`` locate the fault, never its value.
    """

    def __init__(self, message: str, block_name: str, field: str) -> None:
        super().__init__(message)
        self.block_name = block_name
        self.field = field


def funding_flag(raw: object) -> bool | None:
    """The stored funding flag: a bool, or ``None`` for a stamp that predates the field."""
    if raw is None:
        return None
    if raw is True or raw is False:
        return raw is True
    raise StoredTypeError("not a bool")


def require_mapping(block: object, block_name: str) -> Mapping[str, object]:
    if not isinstance(block, Mapping):
        raise StoredBlockError(f"{block_name} must be a mapping", block_name, "")
    return block


# Magnitude budget of a stored non-zero Decimal, under the default 28-digit context.
# Upper bound: the batch merge sums up to MAX_BACKTEST_BATCH_DISPATCH_WINDOWS (10**5) windows and
# the exit breakdown then quantizes the sum to TRADE_BREAKDOWN_FRACTION_PLACES (10) places. A
# value with adjusted exponent <= 11 is below 10**12, so the sum is below 10**17; a sum of 28
# nines is rounded by the context (not trapped) and may round UP to exactly 10**17, which is 18
# integer digits, and 18 + 10 = 28 fits. At adjusted 12 the same 28-digit sum rounds up to 10**18
# (19 digits), 19 + 10 = 29, and the quantize raises decimal.InvalidOperation, which is not a
# ValueError (proved with 10**5 copies of 9999999999999.999999999999999 in the budget tests).
# Lower bound: a ratio x / capital_base must not overflow; with x below 10**18 and a divisor of at
# least 10**-28 (the context's whole digit budget) the quotient stays far inside Emax.
# Digit cap: the context precision, so a 10**6-digit mantissa never reaches the stored parent.
# Zero is exempt from the magnitude bound (a legitimate 0E-29 fee or P&L), but not from parsing.
MAX_STORED_DECIMAL_ADJUSTED = 11
MIN_STORED_DECIMAL_ADJUSTED = -28
MAX_STORED_DECIMAL_DIGITS = 28
# Largest stored count (orders, legs, positions) per window. Summed over 10**5 windows it stays at
# 21 digits; an unbounded int would reach json.dumps (4300-digit limit) outside any refusal scope.
MAX_STORED_COUNT = 10**15


def finite_decimal(raw: str | Decimal) -> Decimal:
    """``Decimal(raw)``, refusing NaN, infinities and out-of-budget values at the reader: a
    NaN or extreme exponent would later raise non-``ValueError`` errors in merge math.
    """
    parsed = Decimal(raw)
    if not parsed.is_finite():
        raise ValueError("not finite")
    if len(parsed.as_tuple().digits) > MAX_STORED_DECIMAL_DIGITS:
        raise ValueError("too many digits")
    if parsed.is_zero():
        return parsed
    if not MIN_STORED_DECIMAL_ADJUSTED <= parsed.adjusted() <= MAX_STORED_DECIMAL_ADJUSTED:
        raise ValueError("magnitude out of range")
    return parsed


def stored_money(raw: object) -> Decimal:
    """``finite_decimal`` of a stored str, int or Decimal; any other type is refused first.

    The type check precedes ``str()`` because ``str()`` of a deeply nested list raises
    RecursionError.
    """
    if isinstance(raw, bool) or not isinstance(raw, (str, int, Decimal)):
        raise StoredTypeError("not a number")
    return finite_decimal(str(raw))


E = TypeVar("E", bound=Enum)

_MONTH_LABEL = re.compile(r"[0-9]{4}-[0-9]{2}")
_DAY_LABEL = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_YEAR_LABEL = re.compile(r"[0-9]{4}")


def enum_value(enum_cls: type[E]) -> Callable[[object], E]:
    """A parser for one member of ``enum_cls``; a non-str is refused before the lookup."""

    def parse(raw: object) -> E:
        if not isinstance(raw, str):
            raise StoredTypeError("not an enum value")
        return enum_cls(raw)

    return parse


def _label(raw: object, pattern: re.Pattern[str]) -> str:
    # ASCII digits only ([0-9], not \d): a label is copied into prompts and storage keys.
    if not isinstance(raw, str) or pattern.fullmatch(raw) is None:
        raise ValueError("not a label")
    return raw


def stored_month(raw: object) -> str:
    return _label(raw, _MONTH_LABEL)


def stored_day(raw: object) -> str:
    return _label(raw, _DAY_LABEL)


def stored_year(raw: object) -> str:
    return _label(raw, _YEAR_LABEL)


def stored_text(raw: object) -> str:
    if not isinstance(raw, str):
        raise StoredTypeError("not a string")
    return raw


def optional_stored_text(raw: object) -> str | None:
    return None if raw is None else stored_text(raw)


def stored_list(raw: object) -> list[object]:
    if not isinstance(raw, (list, tuple)):
        raise StoredTypeError("not a list")
    return list(raw)


def optional_stored_money(raw: object) -> Decimal | None:
    return None if raw is None else stored_money(raw)


def optional_bounded_count(raw: object) -> int | None:
    return None if raw is None else bounded_count(raw)


def bounded_str(raw: object, max_chars: int) -> str:
    """A non-empty ASCII ``str`` of at most ``max_chars``
    characters; copied into the stored parent.
    """
    if not isinstance(raw, str) or not raw or len(raw) > max_chars or not raw.isascii():
        raise ValueError("not a bounded non-empty string")
    return raw


def optional_bounded_str(raw: object, max_chars: int) -> str | None:
    return None if raw is None else bounded_str(raw, max_chars)


def bounded_count(raw: object) -> int:
    """An ``int`` (never a bool) in ``[0, MAX_STORED_COUNT]``; type-checked before any str()."""
    if isinstance(raw, bool) or not isinstance(raw, int) or not 0 <= raw <= MAX_STORED_COUNT:
        raise ValueError("not a bounded count")
    return raw


def read_block_field(
    block: object, key: str, block_name: str, parse: Callable[[Any], T] = lambda raw: raw
) -> T:
    """``parse(block[key])``; a missing key or a value ``parse`` rejects (incl. a KeyError from a
    nested dict) raises ValueError."""
    mapping = require_mapping(block, block_name)
    if key not in mapping:
        raise StoredBlockError(f"{block_name} missing field {key}", block_name, key)
    try:
        return parse(mapping[key])
    except (TypeError, ValueError, ArithmeticError, KeyError):
        pass  # raised below, outside the handler, so the parse error (and its text) is not chained
    raise StoredBlockError(f"{block_name} field {key} is malformed", block_name, key)
