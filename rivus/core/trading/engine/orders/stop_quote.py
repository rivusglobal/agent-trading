"""Quote used to trigger a resting stop before the bar seals.

Paper and live only: backtest fills a stop from the sealed bar's high and low
(``SimulatedAdapter.try_fill_stop_order``). Prices are the instrument's own quote: a binary venue
streams the YES token, so a short (NO) stop triggers when the YES quote rises through it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Optional

from rivus.core.contracts.market_event import EventType, MarketEvent

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StopQuote:
    """Best prices a stop can trade against. Either side may be absent."""

    bid: Optional[Decimal]
    ask: Optional[Decimal]


def stop_quote_from_event(event: MarketEvent) -> Optional[StopQuote]:
    """Return the quote a resting stop can trade, or None for other events.

    A sealed bar is not a quote. The bar path fills stops from its high and
    low, and treating the bar as a second trigger would submit the exit twice.
    """
    if event.event_type == EventType.TRADE:
        price = _decimal_price(event.payload.get("price"), event)
        if price is None:
            return None
        return StopQuote(bid=price, ask=price)
    if event.event_type in (EventType.BOOK_L2, EventType.BOOK_L1):
        bid = _best_price(event.payload.get("bids"), best=max, event=event)
        ask = _best_price(event.payload.get("asks"), best=min, event=event)
        if bid is None and ask is None:
            return None
        return StopQuote(bid=bid, ask=ask)
    return None


def _best_price(levels: object, *, best, event: MarketEvent) -> Optional[Decimal]:
    if not isinstance(levels, list):
        return None
    prices: list[Decimal] = []
    for level in levels:
        if not isinstance(level, (list, tuple)) or not level:
            continue
        price = _decimal_price(level[0], event)
        if price is not None:
            prices.append(price)
    if not prices:
        return None
    return best(prices)


def _decimal_price(value: object, event: MarketEvent) -> Optional[Decimal]:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        return None
    try:
        price = value if isinstance(value, Decimal) else Decimal(str(value))
    except InvalidOperation:
        logger.warning(
            "tick_stop_quote_unreadable",
            extra={"instrument_id": event.instrument_id, "event_type": event.event_type.value},
        )
        return None
    if price.is_nan() or not price.is_finite() or price <= 0:
        return None
    return price
