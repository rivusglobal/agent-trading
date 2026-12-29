"""Shared execution-domain dataclasses: ``Order``, ``OrderStatus``, ``Fill``.

``Order`` is what an execution adapter is asked to place on a venue and ``Fill`` what the venue
reports back; both are immutable. Simulated fills never pass through this module (the
simulated adapter in ``engine/execution/adapter.py`` produces ``Trade`` directly).
"""

from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from enum import Enum
from typing import Optional

from rivus.core.contracts.signal import SignalOrderType


class OrderStatus(Enum):
    """Order status"""

    PENDING = "pending"
    OPEN = "open"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


def limit_price_on_tick(price: Decimal, tick: Decimal, side: str) -> Decimal:
    """``price`` on the venue's price grid without worsening the order: a "buy" rounds down and a
    "sell" rounds up, so neither trades at a worse price than the one asked for."""
    if side not in ("buy", "sell"):
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
    rounding = ROUND_FLOOR if side == "buy" else ROUND_CEILING
    return (price / tick).to_integral_value(rounding=rounding) * tick


@dataclass(frozen=True)
class Order:
    """An order submitted to an execution adapter. ``quantity`` is an unsigned magnitude in base
    units of the instrument (coins, shares, event contracts; never money, and never a venue's own
    lot such as an OKX swap contract); ``side`` ("buy" or "sell") carries the direction. The
    adapter converts to the venue's wire unit."""

    order_id: str
    instrument_id: str
    order_type: SignalOrderType
    side: str
    quantity: Decimal
    limit_price: Optional[Decimal] = None
    time_in_force: str = "GTC"  # GTC, IOC, FOK, DAY
    # May only shrink an existing position (stops, protective exits). Live
    # venues that support it enforce this exchange-side too.
    reduce_only: bool = False
    # The id the venue is told the order carries on the wire, when the caller fixes it (confirm
    # mode: the proposal id the parent-side gateway binds the order to; a stop: an id derived from
    # the stop, the same after a restart). None leaves the choice to the venue adapter.
    client_order_id: Optional[str] = None
    # An exit while the fate of another order of ours on the instrument is unknown. A venue where
    # the two together could open the opposite position must not take it.
    beside_unproven: bool = False
    # Venue position just before this order is sent, when read. Lets a close call that carries no
    # client id compare the post-send position against its own baseline if its answer is lost.
    position_before: Optional[Decimal] = None


@dataclass(frozen=True)
class Fill:
    """
    Fill (execution) record for an order.

    ``quantity`` is the executed size as an unsigned magnitude in the same base units as
    ``Order.quantity``; ``price`` is quote currency per one of them, ``fees`` quote currency. A fill
    carries no side: direction belongs to the order it fills, so an adapter reports the size the
    venue executed and never signs it.
    """

    fill_id: str
    order_id: str
    instrument_id: str
    timestamp: datetime
    quantity: Decimal
    price: Decimal
    fees: Decimal = Decimal("0")
    # Base units the venue kept out of this fill as its fee (a spot buy charged in the coin
    # bought): the account moved by ``quantity - base_fee``. ``fees`` is its quote value.
    base_fee: Decimal = Decimal("0")
    # Liquidity role reported by the venue: True = maker, False = taker, None = unknown.
    is_maker: Optional[bool] = None

    def __post_init__(self) -> None:
        """Validate fill data."""
        if self.quantity <= Decimal("0"):
            raise ValueError(f"Fill quantity must be positive: {self.quantity}")
        if self.price <= Decimal("0"):
            raise ValueError(f"Fill price must be positive: {self.price}")
        if self.fees < Decimal("0"):
            raise ValueError(f"Fill fees cannot be negative: {self.fees}")
        if self.is_maker is not None and not isinstance(self.is_maker, bool):
            raise ValueError(f"Fill is_maker must be bool or None, got {self.is_maker!r}")

    @property
    def notional_value(self) -> Decimal:
        """Total value of fill"""
        return self.quantity * self.price
