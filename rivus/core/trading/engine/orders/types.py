"""Small value types and enums of ``rivus.core.trading.engine.orders``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import IntEnum, StrEnum
from typing import Optional, Tuple

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Trade
from rivus.core.contracts.signal import Signal, SignalOrderType
from rivus.core.market_data.bars.bar_builder import Bar


def _is_aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc) if _is_aware(value) else value


@dataclass(frozen=True)
class BarTrade:
    """One observed trade print within a bar, used for post-order market fills."""

    timestamp: datetime
    price: Decimal
    size: Decimal

    def __post_init__(self) -> None:
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError(
                f"BarTrade.timestamp must be timezone-aware, got naive {self.timestamp!r}"
            )
        if not self.price.is_finite() or self.price <= 0:
            raise ValueError(f"BarTrade.price must be finite and positive, got {self.price!r}")
        if not self.size.is_finite() or self.size <= 0:
            raise ValueError(f"BarTrade.size must be finite and positive, got {self.size!r}")


@dataclass(frozen=True)
class MarketFillRequest:
    """``order_id`` is the engine-assigned ``PendingOrder.order_id``.

    ``reduce_only``: the order may only shrink the position (see
    ``PendingOrderQueue._is_reduce_only``). It is required, never defaulted: a
    close sent without it can open the opposite position when the engine's
    position view is stale.
    ``reference_bar``: the causal sealed bar strictly prior to the execution bar,
    used by simulated execution-policy executors so limit pricing never reads
    the execution bar's own OHLC.
    ``placed_at``: optional order placement instant. When both ``placed_at`` and
    ``bar_trades`` are supplied, simulated market fills only consider trades with
    ``max(placed_at, bar.timestamp) <= trade.timestamp < bar.end_ts`` (first eligible trade
    price and volume from that window only). ``bar_trades=None`` keeps OHLCV-only bar semantics;
    ``bar_trades=()`` means no observed trades occurred in the bar.
    """

    instrument_id: str
    order_id: str
    quantity: Decimal
    reduce_only: bool
    reference_bar: Optional[Bar] = None
    placed_at: Optional[datetime] = None
    bar_trades: Optional[Tuple[BarTrade, ...]] = None

    def __post_init__(self) -> None:
        if self.placed_at is not None and (
            self.placed_at.tzinfo is None or self.placed_at.utcoffset() is None
        ):
            raise ValueError(
                f"MarketFillRequest.placed_at must be timezone-aware, got naive {self.placed_at!r}"
            )


@dataclass(frozen=True)
class SettledOrder:
    """A held venue order the venue now reports terminal. ``order_id`` is the engine's;
    ``trade`` is what it filled and the ledger has not booked, ``None`` when nothing.
    ``booked``: the signed quantity it traded that the ledger already holds, once that is
    proven. ``newly_booked``: the part of ``booked`` the saved trade log did not name."""

    order_id: str
    instrument_id: str
    trade: Optional[Trade]
    booked: Optional[Decimal] = None
    newly_booked: Optional[Decimal] = None


class BarTurn(IntEnum):
    """The sequence in which one simulated bar fills orders, each turn for every instrument of the
    step before the next one starts."""

    AT_THE_OPEN = 0
    ENTRY_BEFORE_STOP = 1
    STOP = 2
    EXIT_AFTER_STOP = 3
    ENTRY_AFTER_STOP = 4


@dataclass(frozen=True)
class TurnOffer:
    """One bar, ending at ``end``, offered to the orders of one ``turn``. ``engine_stop`` is the
    price of the protective stop that the bar reaches, which is no order of the queue.
    ``bar_trades`` carries observed sub-bar trade prints when the caller has them."""

    turn: BarTurn
    bar: Bar
    end: datetime
    reference_bar: Optional[Bar] = None
    engine_stop: Optional[Decimal] = None
    bar_trades: Optional[Tuple[BarTrade, ...]] = None


class OrderSizingMark(StrEnum):
    """At what price a position that filled on this bar counts in the equity the bar's new orders
    are sized from. Backtest only: paper and live always use the bar close."""

    # Every backtest recorded before the setting existed. Kept so it can be reproduced.
    FILL_PRICE = "fill_price"
    BAR_CLOSE = "bar_close"


class PartialRemainderPolicy(StrEnum):
    # The legacy behaviour: the order leaves the book on its first (partial) fill and the
    # remainder is dropped. Kept so a recorded result can be reproduced bit-for-bit.
    DROP = "drop"
    # A real venue's behaviour: the remainder keeps resting under the same order id, with its
    # original creation bar and TTL, and is retried on each later bar until it fills, is
    # cancelled or expires.
    REST = "rest"


@dataclass(frozen=True)
class CancelOrder:
    order_id: str


@dataclass(frozen=True)
class SubmitOrder:
    """One order, with the field meanings of :class:`PendingOrder`.

    ``quantity`` is signed (positive buys, negative sells), which is the order's side.
    ``stop_price`` is the STOP trigger; ``limit_price`` is the LIMIT price or a stop-limit cap.
    ``created_bar_end`` is the event time of the bar that produced the order: it can only fill
    on a later bar. ``signal`` is the originating signal the legacy fill path stamps onto trades.
    ``client_order_id`` is the id the venue binds the order to (the confirm gate sends the
    approved proposal's id); an exchange that does not bind orders ignores it.
    ``after_decided_exit``: sized for the flat book a decided protective exit leaves at the next
    open, so the order opens a position even while the old one is still held.
    ``target``: the position the order leads to (:attr:`PendingOrder.target`).
    """

    order_id: str
    signal: Signal
    instrument_id: str
    quantity: Decimal
    order_type: SignalOrderType
    stop_price: Optional[Decimal]
    limit_price: Optional[Decimal]
    created_bar_end: datetime
    ttl_bars: Optional[int]
    reduce_only: bool = False
    expires_at: Optional[datetime] = None
    fill_timeout_duration: Optional[timedelta] = None
    client_order_id: Optional[str] = None
    post_only: bool = False
    # The pending order this one replaces: paper matches late bars against it.
    supersedes_order_id: Optional[str] = None
    after_decided_exit: bool = False
    target: Optional[Decimal] = None
    signal_bar_price: Optional[Decimal] = None

    def __post_init__(self) -> None:
        if self.fill_timeout_duration is not None and self.fill_timeout_duration <= timedelta(0):
            raise ValueError(
                f"fill_timeout_duration must be positive, got {self.fill_timeout_duration!r}"
            )

    def to_pending(
        self,
        *,
        placed_at: Optional[datetime] = None,
        bar_delta: Optional[timedelta] = None,
    ) -> PendingOrder:
        expires_at = self.expires_at
        if self.fill_timeout_duration is not None:
            origin = _to_utc(self.created_bar_end)
            placed_utc = None if placed_at is None else _to_utc(placed_at)
            anchor = origin if placed_utc is None else max(origin, placed_utc)
            if (
                self.order_type is SignalOrderType.MARKET
                and placed_utc is not None
                and bar_delta is not None
                and bar_delta > timedelta(0)
                and _is_aware(origin)
                and _is_aware(anchor)
            ):
                remainder = (anchor - origin) % bar_delta
                if remainder != timedelta(0):
                    anchor = anchor + (bar_delta - remainder)
            fill_timeout_deadline = anchor + self.fill_timeout_duration
            expires_utc = None if expires_at is None else _to_utc(expires_at)
            expires_at = (
                fill_timeout_deadline
                if expires_utc is None
                else min(expires_utc, fill_timeout_deadline)
            )
        return PendingOrder(
            order_id=self.order_id,
            signal=self.signal,
            instrument_id=self.instrument_id,
            quantity=self.quantity,
            order_type=self.order_type,
            trigger_price=self.stop_price,
            limit_price=self.limit_price,
            created_bar_timestamp=self.created_bar_end,
            ttl_bars=self.ttl_bars,
            reduce_only=self.reduce_only,
            expires_at=expires_at,
            post_only=self.post_only,
            target=self.target,
            signal_bar_price=self.signal_bar_price,
        )
