"""Trade-Intent Outbox Contracts

When a strategy config sets ``execution_owner=user_agent`` +
``signal_delivery=mcp_pull`` for a prediction-market instrument, the paper
engine emits a durable :class:`TradeIntent` to the outbox instead of
simulating a fill. An agent-side executor (outside Rivus) polls for pending
intents via MCP, places real orders, and reports order events back.
``IntentStatus`` lives on the store record: the frozen intent is what to do, the record what
happened.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum

from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.venue.constant import VenueId

_TRADE_INTENT_ORDER_TYPES = frozenset({SignalOrderType.MARKET, SignalOrderType.LIMIT})


class IntentStatus(StrEnum):
    """Lifecycle of a trade intent in the outbox store.

    A PENDING intent past ``expires_at`` becomes EXPIRED and is never returned as executable.
    PENDING -> FILLED | CANCELLED | EXPIRED. There is no DELIVERED status: delivery is a pure read,
    and every non-expired PENDING intent is served on every read (at-least-once).
    """

    PENDING = "pending"
    FILLED = "filled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


@dataclass(frozen=True)
class VenueExecutionSpec:
    """Everything a venue-side executor needs to place an order, with zero
    consumer-side catalog/Gamma/CLOB lookups (by design).

    ``tick_size`` is a Decimal (money-adjacent precision, per project
    convention) even though it is a price increment, not a price — it must
    round-trip exactly for order-price rounding.
    """

    venue: VenueId
    condition_id: str
    token_id: str
    tick_size: Decimal
    neg_risk: bool

    def __post_init__(self) -> None:
        if not self.condition_id.strip():
            raise ValueError("VenueExecutionSpec.condition_id must not be empty")
        if not self.token_id.strip():
            raise ValueError("VenueExecutionSpec.token_id must not be empty")
        if self.tick_size.is_nan() or not self.tick_size.is_finite():
            raise ValueError(f"VenueExecutionSpec.tick_size must be finite, got {self.tick_size!r}")
        if self.tick_size <= Decimal("0"):
            raise ValueError(f"VenueExecutionSpec.tick_size must be > 0, got {self.tick_size!r}")


@dataclass(frozen=True)
class TradeIntent:
    """An immutable instruction: "place this order by this time."

    Mirrors ``Trade``'s signed-quantity convention (positive = buy, negative =
    sell) and carries the durable broker order kind, so consumers never have
    to re-derive execution semantics from a nullable price.

    ``expires_at`` is MANDATORY — derived by the caller
    from ``Signal.horizon_seconds``. An expired intent is never executable;
    the store transitions it to ``IntentStatus.EXPIRED`` rather than deleting
    it (audit trail).
    """

    intent_id: str
    strategy_id: str
    engine_id: str
    instrument_id: str
    quantity: Decimal  # Positive = buy, negative = sell (mirrors Trade.quantity)
    limit_price: Decimal
    created_at: datetime
    expires_at: datetime
    execution: VenueExecutionSpec
    order_type: SignalOrderType = SignalOrderType.LIMIT

    def __post_init__(self) -> None:
        if ":" not in self.instrument_id:
            raise ValueError(
                f"instrument_id must be 'market:feedcode' format, got: {self.instrument_id}"
            )
        if not self.intent_id.strip():
            raise ValueError("TradeIntent.intent_id must not be empty")
        if not self.strategy_id.strip():
            raise ValueError("TradeIntent.strategy_id must not be empty")
        if not self.engine_id.strip():
            raise ValueError("TradeIntent.engine_id must not be empty")
        if self.quantity.is_nan() or not self.quantity.is_finite():
            raise ValueError(f"TradeIntent.quantity must be finite, got {self.quantity!r}")
        if self.quantity == Decimal("0"):
            raise ValueError("TradeIntent.quantity must not be zero")
        if self.limit_price.is_nan() or not self.limit_price.is_finite():
            raise ValueError(f"TradeIntent.limit_price must be finite, got {self.limit_price!r}")
        if self.limit_price <= Decimal("0"):
            raise ValueError(f"TradeIntent.limit_price must be > 0, got {self.limit_price!r}")
        # Closes the half-bound this contract carried before the
        # engine-level price-domain admission gate existed (rivus.core.
        # trading.engine.market.price_domain) -- a price a probability-scaled venue could
        # never quote (>= 1) must fail here too, not just at the lower bound.
        # Bare Decimal literal (not PriceDomain.probability_scaled()): this
        # module must stay a leaf with no engine/backtest/realtime/strategies
        # imports.
        if self.limit_price >= Decimal("1"):
            raise ValueError(f"TradeIntent.limit_price must be < 1, got {self.limit_price!r}")
        if self.expires_at <= self.created_at:
            raise ValueError(
                "TradeIntent.expires_at must be strictly after created_at: "
                f"created_at={self.created_at!r} expires_at={self.expires_at!r}"
            )
        if self.order_type not in _TRADE_INTENT_ORDER_TYPES:
            raise ValueError(
                f"TradeIntent.order_type must be market or limit, got {self.order_type!r}"
            )

    @property
    def is_buy(self) -> bool:
        return self.quantity > 0

    @property
    def is_sell(self) -> bool:
        return self.quantity < 0

    def is_expired(self, now: datetime) -> bool:
        """True when ``now`` is at or past ``expires_at``.

        Intentionally inclusive (``>=``, not ``>``): an intent must never be
        executed once its horizon has fully elapsed, so the boundary instant
        itself counts as expired.
        """
        return now >= self.expires_at
