"""Portfolio State Contract"""

from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from functools import cached_property
from typing import Dict, Literal, Optional, TypeAlias

from rivus.core.contracts.types import TimestampSemantic
from rivus.core.contracts.venue.descriptor import require_venue_descriptors

TradeFillType: TypeAlias = Literal["market", "limit", "stop", "settlement"]
# ``Trade.reason`` of a perp funding charge: a zero-quantity trade-log line whose fee is the amount.
FUNDING_LINE_REASON = "funding"
# ``Trade.reason`` and ``Trade.trade_id`` prefix of a broker stock-split cash-in-lieu settlement.
SPLIT_CASH_IN_LIEU_REASON = "split_cash_in_lieu"
SPLIT_CASH_IN_LIEU_TRADE_ID_PREFIX = "split-cash-in-lieu:"


def money_per_share(instrument_id: str, signed_amount: Decimal, price: Decimal) -> Decimal:
    """Money one share commits: ``price``, except a short (``signed_amount < 0``) on a 0/1 binary,
    which commits ``1 - price``, what buying the other outcome costs."""
    if signed_amount < 0 and require_venue_descriptors().is_binary_settlement(instrument_id):
        return Decimal("1") - price
    return price


@dataclass(frozen=True)
class Position:
    """
    Immutable position in a single instrument.
    """

    instrument_id: str
    quantity: Decimal  # Positive = long, negative = short, zero = flat
    entry_price: Decimal  # Average entry price
    current_price: Decimal  # Current market price

    # P&L
    unrealized_pnl: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")

    @property
    def market_value(self) -> Decimal:
        """Current market value of position"""
        return self.quantity * self.current_price

    @property
    def committed_value(self) -> Decimal:
        """Signed money the position commits, valued as the engine sizes it (a binary short at
        ``1 - price`` per share); divide by equity for the weight that keeps its share count."""
        unit = money_per_share(self.instrument_id, self.quantity, self.current_price)
        return self.quantity * unit

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def is_short(self) -> bool:
        return self.quantity < 0

    @property
    def is_flat(self) -> bool:
        return self.quantity == 0


@dataclass(frozen=True)
class Portfolio:
    """Immutable portfolio state."""

    timestamp: datetime
    cash: Decimal  # Available cash
    positions: Dict[str, Position] = field(default_factory=dict)  # instrument_id -> Position

    # Metadata
    account_id: str = "default"

    @cached_property
    def total_equity(self) -> Decimal:
        """Total equity = cash + sum(position values)"""
        position_value = sum(pos.market_value for pos in self.positions.values())
        return self.cash + position_value

    @property
    def total_unrealized_pnl(self) -> Decimal:
        """Sum of unrealized P&L across all positions"""
        return sum((pos.unrealized_pnl for pos in self.positions.values()), Decimal("0"))

    @property
    def total_realized_pnl(self) -> Decimal:
        """Realized P&L of OPEN positions only, before fees: a fully closed position takes its
        P&L with it. For the account's result use ``total_equity`` minus starting capital."""
        return sum((pos.realized_pnl for pos in self.positions.values()), Decimal("0"))

    @property
    def total_pnl(self) -> Decimal:
        """Unrealized + realized P&L of OPEN positions only, before fees (not the account's
        result: use ``total_equity`` minus starting capital)."""
        return self.total_unrealized_pnl + self.total_realized_pnl

    def position_weights(self) -> Dict[str, Decimal]:
        """Each held position's ``committed_value / total_equity``: the weight that, re-emitted,
        targets the shares already held."""
        equity = self.total_equity
        if equity <= 0:
            raise ValueError(f"position weights need positive total_equity, got {equity}")
        return {i: p.committed_value / equity for i, p in self.positions.items()}

    def get_position(self, instrument_id: str) -> Optional[Position]:
        """Get position for instrument (None if no position)"""
        return self.positions.get(instrument_id)

    def has_position(self, instrument_id: str) -> bool:
        """Check if portfolio has position in instrument"""
        pos = self.positions.get(instrument_id)
        return pos is not None and not pos.is_flat


@dataclass(frozen=True)
class Trade:
    """
    Immutable trade execution record.
    """

    trade_id: str
    instrument_id: str
    timestamp: datetime

    # Execution details
    quantity: Decimal  # Positive = buy, negative = sell
    price: Decimal  # Execution price
    fees: Decimal = Decimal("0")

    # Slippage tracking
    requested_price: Optional[Decimal] = None  # What we wanted
    slippage_bps: Optional[Decimal] = None  # Actual slippage in bps
    reason: Optional[str] = None  # Optional exit/entry reason label
    # Fill realism: fraction of the bar's range that the limit "captured".
    # 1.0 for market/stop fills, computed for limit fills, None for LiveAdapter
    # (live fills don't have a bar context). Metadata only — does NOT scale
    # quantity or price.
    fill_proportion: Optional[Decimal] = None
    # Engine order path that produced this fill. Pending-order fills inherit
    # this from PendingOrder.order_type, so structured logging never has to
    # infer it from price or fill metadata.
    fill_type: Optional[TradeFillType] = None
    # How to read ``timestamp``: a discrete bar-close instant
    # (``BUCKET_CLOSE`` / ``INCLUSIVE_BUCKET_CLOSE``) or a continuous venue
    # fill instant (``EXCHANGE_TIME``). Set explicitly by the execution
    # adapters, which are the only producers of real fills.
    #
    # ``None`` means "semantic not yet declared", NOT a substitute value —
    # nothing may read ``None`` as an interpretation. It exists because this
    # field is a Phase-1 annotation: ~15 production and ~30 test construction
    # sites predate it, and ``live/state_records.deserialize_trade`` rebuilds
    # Trades from durable checkpoints written before the field existed, which a
    # required field would make unrestorable. Phase 2 annotates the remaining
    # producers and drops the default.
    timestamp_semantic: Optional[TimestampSemantic] = None
    # Primary-frequency bar of this fill, stamped by the backtest engine while
    # it is inside a bar step. None for live fills, quote fills, and trades
    # written before the field existed. Hold length is this index minus the
    # entry fill's index — not wall-clock time. A writer that persists every
    # Trade field must keep the key; a missing key means None.
    bar_index: Optional[int] = None
    # True when this fill executed passively as a maker, False when it executed
    # aggressively as a taker, None when unclassified (e.g. terminal settlement
    # closes or legacy records predating the field).
    is_maker: Optional[bool] = None
    # The signed quantity the order asked for on this bar, set only when the bar's volume cut a
    # simulated fill below it. None: not cut, a live fill, or a record predating the field.
    ordered_quantity: Optional[Decimal] = None

    @property
    def notional_value(self) -> Decimal:
        """Notional value of trade"""
        return abs(self.quantity) * self.price

    @property
    def is_buy(self) -> bool:
        return self.quantity > 0

    @property
    def is_sell(self) -> bool:
        return self.quantity < 0


def is_funding_line(trade: Trade) -> bool:
    """True when ``trade`` is an engine-booked perp funding line rather than a fill."""
    return trade.quantity == 0 and trade.reason == FUNDING_LINE_REASON


def is_split_cash_in_lieu_line(trade: Trade) -> bool:
    """True when ``trade`` is a fractional cash-in-lieu corporate-action split settlement."""
    return trade.reason == SPLIT_CASH_IN_LIEU_REASON and trade.trade_id.startswith(
        SPLIT_CASH_IN_LIEU_TRADE_ID_PREFIX
    )


def apply_trade(portfolio: Portfolio, trade: Trade, timestamp: datetime) -> Portfolio:
    """Apply a single trade to a ``Portfolio``, returning a new ``Portfolio``.

    Pure function — does not mutate ``portfolio``. The single shared
    implementation of "update positions and cash from a fill":
    flip handling, weighted-average entry price on grow, ``realized_pnl``
    accrual on reduce/flip/close, ``unrealized_pnl`` recompute. Both
    ``PortfolioTracker.apply_trade`` and ``PendingOrderQueue.try_fill_all`` (its in-loop
    ``Portfolio``) call this exact function so the two can never numerically diverge.
    """
    cash_change = -(trade.quantity * trade.price) - trade.fees
    if trade.quantity == 0:  # a funding line: cash only, never a position
        return replace(portfolio, timestamp=timestamp, cash=portfolio.cash + cash_change)
    current_pos = portfolio.get_position(trade.instrument_id)

    if current_pos:
        current_qty = current_pos.quantity
        new_qty = current_qty + trade.quantity

        current_sign = 1 if current_qty > 0 else -1 if current_qty < 0 else 0
        new_sign = 1 if new_qty > 0 else -1 if new_qty < 0 else 0
        is_flip = current_sign != 0 and new_sign != 0 and current_sign != new_sign

        if new_qty == 0:
            # Position closed
            realized_pnl_this_trade = current_qty * (trade.price - current_pos.entry_price)
            new_positions = {
                k: v for k, v in portfolio.positions.items() if k != trade.instrument_id
            }
        elif is_flip:
            # Position flipped (e.g. long -> short)
            realized_pnl_this_trade = current_qty * (trade.price - current_pos.entry_price)
            new_entry_price = trade.price
            unrealized_pnl = Decimal("0")

            new_positions = dict(portfolio.positions)
            new_positions[trade.instrument_id] = Position(
                instrument_id=trade.instrument_id,
                quantity=new_qty,
                entry_price=new_entry_price,
                current_price=trade.price,
                unrealized_pnl=unrealized_pnl,
                realized_pnl=current_pos.realized_pnl + realized_pnl_this_trade,
            )
        else:
            if abs(new_qty) > abs(current_qty):
                # Growing position — weighted average entry
                new_entry_price = (
                    (current_pos.entry_price * current_qty) + (trade.price * trade.quantity)
                ) / new_qty
                realized_pnl_this_trade = Decimal("0")
            else:
                # Reducing position
                closed_qty = current_qty - new_qty
                realized_pnl_this_trade = closed_qty * (trade.price - current_pos.entry_price)
                new_entry_price = current_pos.entry_price

            unrealized_pnl = new_qty * (trade.price - new_entry_price)

            new_positions = dict(portfolio.positions)
            new_positions[trade.instrument_id] = Position(
                instrument_id=trade.instrument_id,
                quantity=new_qty,
                entry_price=new_entry_price,
                current_price=trade.price,
                unrealized_pnl=unrealized_pnl,
                realized_pnl=current_pos.realized_pnl + realized_pnl_this_trade,
            )
    else:
        # New position
        new_positions = dict(portfolio.positions)
        new_positions[trade.instrument_id] = Position(
            instrument_id=trade.instrument_id,
            quantity=trade.quantity,
            entry_price=trade.price,
            current_price=trade.price,
            unrealized_pnl=Decimal("0"),
            realized_pnl=Decimal("0"),
        )

    return Portfolio(
        timestamp=timestamp,
        cash=portfolio.cash + cash_change,
        positions=new_positions,
        account_id=portfolio.account_id,
    )


def apply_split(portfolio: Portfolio, instrument_id: str, ratio: Decimal) -> Portfolio:
    """Apply a stock split of ``ratio`` to a held position in ``portfolio``.

    Pure function — does not mutate ``portfolio``. Cash, timestamp, and
    realized/unrealized P&L are unchanged.
    """
    if not ratio.is_finite() or ratio <= 0:
        raise ValueError(f"split ratio must be finite and positive, got {ratio!r}")
    pos = portfolio.get_position(instrument_id)
    if pos is None or pos.is_flat or ratio == Decimal("1"):
        return portfolio
    new_qty = pos.quantity * ratio
    new_entry = pos.entry_price / ratio
    new_current = pos.current_price / ratio
    new_positions = dict(portfolio.positions)
    new_positions[instrument_id] = Position(
        instrument_id=instrument_id,
        quantity=new_qty,
        entry_price=new_entry,
        current_price=new_current,
        unrealized_pnl=new_qty * (new_current - new_entry),
        realized_pnl=pos.realized_pnl,
    )
    return Portfolio(
        timestamp=portfolio.timestamp,
        cash=portfolio.cash,
        positions=new_positions,
        account_id=portfolio.account_id,
    )
