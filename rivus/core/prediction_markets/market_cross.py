"""How a MARKET order is sent to a prediction venue that is given a limit order instead."""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Optional


def clamp_market_clob_price(price: Decimal, tick: Decimal, venue_side: str) -> Decimal:
    """Snap a MARKET-cross price onto the CLOB tick and ``[tick, 1-tick]``.

    A MARKET order is a limit at the best opposite book price, which can sit off-tick or past the
    venue cap. BUY rounds up and SELL rounds down (both more aggressive), then the price is clipped
    to the tick bounds.
    """
    if tick <= 0:
        raise ValueError(f"tick must be positive, got {tick}")
    if venue_side not in {"BUY", "SELL"}:
        raise ValueError(f"venue_side must be BUY or SELL, got {venue_side!r}")
    min_px = tick
    max_px = Decimal("1") - tick
    rounding = ROUND_CEILING if venue_side == "BUY" else ROUND_FLOOR
    quantized = (price / tick).to_integral_value(rounding=rounding) * tick
    if quantized > max_px:
        return max_px
    if quantized < min_px:
        return min_px
    return quantized


def crossing_limit_price(
    side: str,
    best_bid: Optional[Decimal],
    best_ask: Optional[Decimal],
    tick: Decimal,
    *,
    reduce_only: bool,
) -> Optional[Decimal]:
    """The limit that stands in for a market order, or ``None`` when the opposite side of the book
    is empty (nothing to trade against, so nothing is sent).

    A reduce-only order (a protective stop or an exit) takes the worst price its side allows, a
    "sell" at ``tick`` and a "buy" at ``1 - tick``: it reaches every level, so the whole size
    exits in one send, with the unbounded slippage of a market order. Any other order takes the
    best opposite price on the tick (a "buy" the best ask, a "sell" the best bid).
    """
    best = best_ask if side == "buy" else best_bid
    if best is None or not 0 < best < 1:
        return None
    if reduce_only:
        return Decimal("1") - tick if side == "buy" else tick
    return clamp_market_clob_price(best, tick, side.upper())
