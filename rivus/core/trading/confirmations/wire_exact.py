"""Whether an order body, which carries numbers as JSON floats, holds a decimal exactly."""

from decimal import Decimal


def is_wire_exact(value: Decimal) -> bool:
    """True when ``value`` survives the float round trip the signing gateway hashes the order
    body through (``Decimal(repr(float))``); an approved order whose number does not could never
    match its approved hash. Non-finite values are never exact."""
    return value.is_finite() and Decimal(repr(float(value))) == value
