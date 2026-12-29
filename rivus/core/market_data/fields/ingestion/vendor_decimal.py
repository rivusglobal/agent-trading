"""One explicit parse rule for a numeric cell of a vendor row.

Accepted: an optionally signed plain decimal, optionally with an exponent (``12``,
``-0.5``, ``.5``, ``1e3``), surrounding whitespace ignored. Everything else raises
:class:`MalformedVendorNumericError`: empty, ``--``, ``N/A``, ``NaN``,
``Infinity``, an exponent beyond float range (``1e999``), a thousands separator (``1,234``),
``12.5.3``, ``1_000``. A missing value is
never coerced to zero or ``None``: the caller decides what an absent cell means before it
calls this.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

# Largest |adjusted exponent| a vendor decimal may carry. Callers convert to float, which
# overflows to inf beyond ~1e308 and underflows to 0.0 below ~1e-308; 300 keeps every
# accepted value a finite, non-zero-collapsing float.
VENDOR_DECIMAL_MAX_ABS_ADJUSTED_EXPONENT: int = 300


class MalformedVendorNumericError(ValueError):
    """A vendor row carried a numeric field that is not a finite plain decimal.

    A :class:`ValueError` subclass, so it is inside ``SOURCE_ISOLATED_ERRORS``: it fails
    the one entry that needed the row (counted FAILED under the F6 tolerance and streak
    rules), never the whole run. ``field`` and ``value_repr`` (the raw value's ``repr``
    truncated to :data:`VALUE_REPR_MAX_CHARS`) are typed attributes for the log event.
    """

    VALUE_REPR_MAX_CHARS = 40

    def __init__(self, field: str, value: object, reason: str) -> None:
        self.field = field
        self.reason = reason
        self.value_repr = repr(value)[: self.VALUE_REPR_MAX_CHARS]
        super().__init__(f"malformed numeric field {field!r}: {reason} ({self.value_repr})")


_PLAIN_DECIMAL = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")


def parse_vendor_decimal(value: object, *, field: str) -> Decimal:
    """Return ``value`` as a finite :class:`~decimal.Decimal` or raise the typed error."""
    text = str(value).strip()
    if _PLAIN_DECIMAL.fullmatch(text) is None:
        raise MalformedVendorNumericError(field, value, "not a plain decimal")
    try:
        parsed = Decimal(text)
    except InvalidOperation:  # vendor-parse boundary: an exponent beyond Decimal's own range
        raise MalformedVendorNumericError(field, value, "unrepresentable exponent") from None
    return require_float_range(parsed, field=field, reported=value)


def require_float_range(value: Decimal, *, field: str, reported: object) -> Decimal:
    """Return ``value`` if its magnitude survives a float conversion, else raise the typed error.

    Also guards a derived quantity (a product of two accepted factors can leave float range).
    """
    if abs(value.adjusted()) > VENDOR_DECIMAL_MAX_ABS_ADJUSTED_EXPONENT:
        raise MalformedVendorNumericError(field, reported, "exponent outside float range")
    return value
