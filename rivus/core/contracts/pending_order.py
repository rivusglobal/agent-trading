"""Pending Order Contract

Immutable, typed representation of a limit/stop/market order waiting for
fill in ``PendingOrderQueue``: flat ``Optional[Decimal]`` fields plus a
``SignalOrderType`` discriminator, no discriminated union type.
"""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Optional

from rivus.core.contracts.signal import Signal, SignalOrderType


@dataclass(frozen=True)
class PendingOrder:
    """A pending order waiting for fill on next bar.

    ``trigger_price`` is the STOP trigger: required for STOP, None for LIMIT/MARKET.
    ``limit_price`` is the fill cap: required for LIMIT; optional stop-limit cap for STOP (None is a
    plain market stop); None for MARKET, which fills at the next open."""

    order_id: str
    signal: Signal
    instrument_id: str
    quantity: Decimal
    order_type: SignalOrderType
    trigger_price: Optional[Decimal]
    limit_price: Optional[Decimal]
    created_bar_timestamp: datetime
    # None or 0 = GTC (no expiry, e.g., market orders and unbounded stops);
    # >0 = expires after that many bars without a fill.
    ttl_bars: Optional[int]
    bars_elapsed: int = 0
    reduce_only: bool = False  # True for protective stops
    # Event-time deadline: the order is released at the first step
    # whose end is strictly after this instant. None = no time bound.
    expires_at: Optional[datetime] = None
    # Passive-only LIMIT directive: declined if the market already accepts it when it is sent.
    post_only: bool = False
    # When a stop's price was reached and the stop was acted on without filling it completely. It
    # never triggers a second time: from then on a stop-limit waits as a limit order.
    triggered_at: Optional[datetime] = None
    # Whether the market already accepted the limit when the order was sent, or when the stop-limit
    # triggered, and has not refused it since. None while the sender's last price is not known.
    is_marketable: Optional[bool] = None
    # The position a simulated LIMIT order leads to, after all size limits. The position held when
    # it fills can differ from the one it was sized on. None: known only by the side of the signal.
    target: Optional[Decimal] = None
    # Close price of the bar (or tick mark) that triggered the originating signal.
    signal_bar_price: Optional[Decimal] = None

    def __post_init__(self) -> None:
        self._validate_order_type_fields()
        self._validate_prices_and_bounds()

    def _validate_order_type_fields(self) -> None:
        if self.order_type is SignalOrderType.MARKET:
            if self.trigger_price is not None:
                raise ValueError(
                    f"MARKET order must not set trigger_price, got {self.trigger_price}"
                )
            if self.limit_price is not None:
                raise ValueError(f"MARKET order must not set limit_price, got {self.limit_price}")
        elif self.order_type is SignalOrderType.LIMIT:
            if self.trigger_price is not None:
                raise ValueError(
                    f"LIMIT order must not set trigger_price, got {self.trigger_price}"
                )
            if self.limit_price is None:
                raise ValueError("LIMIT order must have limit_price set")
        elif self.order_type is SignalOrderType.STOP:
            if self.trigger_price is None:
                raise ValueError("STOP order must have trigger_price set")
            # limit_price optional here — a stop-limit cap; None = uncapped.
        else:
            raise ValueError(
                f"PendingOrder.order_type must be MARKET, LIMIT, or STOP, got {self.order_type}"
            )

    def _validate_prices_and_bounds(self) -> None:
        if self.expires_at is not None and (
            self.expires_at.tzinfo is None or self.expires_at.utcoffset() is None
        ):
            raise ValueError("expires_at must be timezone-aware")

        if self.triggered_at is not None:
            if self.order_type is not SignalOrderType.STOP:
                raise ValueError("triggered_at is only valid on a STOP order")
            if self.triggered_at.tzinfo is None:
                raise ValueError("triggered_at must be timezone-aware")

        if self.post_only and self.order_type is not SignalOrderType.LIMIT:
            raise ValueError(
                f"PendingOrder.post_only is only valid on LIMIT orders, got {self.order_type}"
            )

        for field_name in ("trigger_price", "limit_price", "signal_bar_price"):
            value = getattr(self, field_name)
            if value is not None and (value.is_nan() or not value.is_finite()):
                raise ValueError(f"{field_name} must be finite, got {value!r}")

    @property
    def is_expired(self) -> bool:
        """Check if order has exceeded its TTL (GTC / no-expiry orders never expire)."""
        if self.ttl_bars is None or self.ttl_bars == 0:
            return False
        return self.bars_elapsed >= self.ttl_bars
