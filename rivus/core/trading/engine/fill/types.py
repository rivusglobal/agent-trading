"""Small value types and enums of ``rivus.core.trading.engine.fill``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True)
class FillCounts:
    """``blocked_thin_flat_bar`` / ``capped_by_participation``: thin-bar rules.
    ``declined_slip_to_payout_bound`` / ``declined_binary_reference_out_of_range``: binary-share
    orders declined because slippage reached 1 (buy) / 0 (sell), or the bar price was outside
    [0, 1]."""

    blocked_thin_flat_bar: int
    capped_by_participation: int
    declined_slip_to_payout_bound: int
    declined_binary_reference_out_of_range: int


class FillVolumeBasis(StrEnum):
    # Today's behaviour: the cap is a share of the bar's TOTAL traded volume,
    # whatever the taker direction.
    TOTAL = "total"
    # What a MARKET (taker) order consumes: a buy is capped by taker-BUY volume
    # (the asks that really traded), a sell by taker-SELL volume. Recommended
    # reading for the simulator's market orders.
    SAME_SIDE_TAKER = "same_side_taker"
    # What a RESTING order's counterparties provide: a buy is capped by
    # taker-SELL volume, a sell by taker-BUY volume. A sensitivity bound.
    OPPOSITE_SIDE_TAKER = "opposite_side_taker"


class LimitFillPolicy(StrEnum):
    """How ``SimulatedAdapter.try_fill_limit_order`` tests reachability and crossing."""

    # Under both policies ``limit_at_open`` decides what the open does to the order. A new
    # post_only=True order is declined (OrderDeclineReason.POST_ONLY_WOULD_CROSS) only when the last
    # close was already better than its limit, whatever the next bar does; without a last close,
    # when it would cross bar.open (buy >= open, sell <= open). Otherwise it waits: an open beyond
    # its limit fills it as a maker, like any waiting order.
    #
    # Default: a waiting order fills on bar.low <= limit_price (buy) / bar.high >= limit_price
    # (sell).
    TOUCH = "touch"
    # Tier A passive-maker policy: a waiting buy fills strictly when bar.low < limit_price (sell:
    # bar.high > limit); equality at the boundary never fills.
    STRICT_TOUCH_THROUGH = "strict_touch_through"
