"""Polymarket CLOB order-book payload parsing: the one owner of its classification.

``PolymarketClobClient`` returns whatever the endpoint sent: the parsed JSON, or
``resp.text`` on a 200 whose body is not JSON (a proxy HTML page, a schema
change). Every way the part of that payload a caller needs can be unusable is
classified here, as ``PolymarketOrderBookUnreadableError``, so no ``KeyError``/
``InvalidOperation``/``TypeError`` from a bad book can reach a caller.
Each reader validates only what it returns: a damaged half of the
book a caller does not use can never refuse its order.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Literal


class PolymarketOrderBookUnreadableError(Exception):
    """The venue answered the order-book read, but not with a usable book: a
    non-JSON body (a proxy page), a non-object payload, or a missing,
    malformed or non-finite field. The message names the field and its type
    only, never payload content."""


BookSide = Literal["bids", "asks"]


def _finite_decimal(value: object, field_name: str) -> Decimal:
    # bool is an int subclass, never a venue number.
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise PolymarketOrderBookUnreadableError(
            f"{field_name} is {type(value).__name__}, not a number"
        )
    try:
        parsed = Decimal(str(value))
    # sanctioned: untrusted venue payload. ValueError: an int past Python's
    # int->str digit limit (unreachable through json.loads, which caps first).
    except (InvalidOperation, ValueError):
        raise PolymarketOrderBookUnreadableError(f"{field_name} is not a decimal") from None
    if not parsed.is_finite():
        raise PolymarketOrderBookUnreadableError(f"{field_name} is not finite")
    return parsed


def _json_object(payload: object) -> dict[object, object]:
    if not isinstance(payload, dict):
        raise PolymarketOrderBookUnreadableError(
            f"payload is {type(payload).__name__}, not a JSON object"
        )
    return payload


def parse_level_prices(payload: object, side: BookSide) -> tuple[Decimal, ...]:
    """Every level price on ONE side of the book, unsorted (the venue's order is
    not assumed). The other side is never read. Raise
    ``PolymarketOrderBookUnreadableError`` unless ``side`` is a list of priced levels."""
    book = _json_object(payload)
    if side not in book:
        raise PolymarketOrderBookUnreadableError(f"no {side!r} field")
    levels = book[side]
    if not isinstance(levels, list):
        raise PolymarketOrderBookUnreadableError(f"{side!r} is {type(levels).__name__}, not a list")
    prices: list[Decimal] = []
    for index, level in enumerate(levels):
        if not isinstance(level, dict) or "price" not in level:
            raise PolymarketOrderBookUnreadableError(f"{side}[{index}] has no price")
        prices.append(_finite_decimal(level["price"], f"{side}[{index}].price"))
    return tuple(prices)


def parse_min_order_size(payload: object) -> Decimal:
    """The venue minimum order size alone; the level arrays are never read.
    Raise ``PolymarketOrderBookUnreadableError`` unless it is finite and non-negative."""
    book = _json_object(payload)
    if "min_order_size" not in book:
        raise PolymarketOrderBookUnreadableError("no 'min_order_size' field")
    minimum = _finite_decimal(book["min_order_size"], "min_order_size")
    if minimum < 0:
        raise PolymarketOrderBookUnreadableError("min_order_size is negative")
    return minimum
