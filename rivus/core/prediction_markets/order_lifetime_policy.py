"""The one owner of per-venue-family order lifetime.

The engine's MARKET, LIMIT and STOP queue sites read their TTL from the policy
:func:`resolve_order_lifetime_policy` returns for the order's instrument. Sites that still
carry a TTL of their own (the run's ``limit_order_ttl_bars``, ``paper_exchange``'s order
default) are not covered here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta
from typing import assert_never

from rivus.core.contracts.instrument_convention import OTHER_VENUE_FAMILY, VenueFamily
from rivus.core.prediction_markets.constant import (
    GTC_TTL_BARS,
    MIN_FILL_TIMEOUT_TTL_BARS,
    STOP_ORDER_TTL_BARS,
)
from rivus.core.prediction_markets.instrument_convention import lifetime_convention_for_instrument
from rivus.core.prediction_markets.types import MarketOrderTtlRule, TradabilitySource


@dataclass(frozen=True)
class OrderLifetimePolicy:
    """TTL rule per order type and the ``tradable_until`` source for one venue family."""

    family: VenueFamily
    market_ttl_rule: MarketOrderTtlRule
    stop_ttl_bars: int
    tradability_source: TradabilitySource

    def market_ttl_bars(self, *, fill_timeout_seconds: float, bar_seconds: float) -> int:
        """Own-bar fill attempts a MARKET order gets before its remainder is released."""
        if self.market_ttl_rule is MarketOrderTtlRule.GTC:
            return GTC_TTL_BARS
        if self.market_ttl_rule is MarketOrderTtlRule.LIVE_FILL_TIMEOUT:
            return max(MIN_FILL_TIMEOUT_TTL_BARS, math.ceil(fill_timeout_seconds / bar_seconds))
        assert_never(self.market_ttl_rule)

    def market_ttl_duration(
        self, *, fill_timeout_seconds: float, bar_seconds: float
    ) -> timedelta | None:
        """Event-time deadline offset for a MARKET order, or ``None`` for GTC families.

        Bound to ``market_ttl_bars * bar_seconds`` so dense bars keep exact bar-count fill
        behavior (including ``fill_timeout_seconds < bar_seconds`` getting its next-bar open
        attempt), while sparse contracts expire on event time even when no own bar arrives.
        """
        if self.market_ttl_rule is MarketOrderTtlRule.GTC:
            return None
        if self.market_ttl_rule is MarketOrderTtlRule.LIVE_FILL_TIMEOUT:
            ttl_bars = self.market_ttl_bars(
                fill_timeout_seconds=fill_timeout_seconds, bar_seconds=bar_seconds
            )
            return timedelta(seconds=ttl_bars * bar_seconds)
        assert_never(self.market_ttl_rule)

    def limit_ttl_bars(self, configured_ttl_bars: int) -> int:
        """Every family takes the run's ``limit_order_ttl_bars``; a per-family rule is a named
        behaviour change."""
        return configured_ttl_bars


def resolve_order_lifetime_policy(instrument_id: str) -> OrderLifetimePolicy:
    """The order-lifetime policy for ``instrument_id``'s venue family."""
    convention = lifetime_convention_for_instrument(instrument_id)
    if convention is None:
        return OrderLifetimePolicy(
            OTHER_VENUE_FAMILY, MarketOrderTtlRule.GTC, STOP_ORDER_TTL_BARS, TradabilitySource.NONE
        )
    return OrderLifetimePolicy(
        convention.family,
        convention.market_ttl_rule,
        STOP_ORDER_TTL_BARS,
        convention.tradability_source,
    )
