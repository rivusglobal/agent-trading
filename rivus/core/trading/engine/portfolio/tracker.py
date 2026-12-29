"""Portfolio Tracker"""

from datetime import datetime, timezone
from decimal import Decimal
from typing import Dict, KeysView, List, Optional, Tuple

from rivus.core.backtesting.checkpoint_codec import decode_checkpoint_value, encode_checkpoint_value
from rivus.core.backtesting.run.errors import BacktestCheckpointInvalidError
from rivus.core.contracts.portfolio import Portfolio, Position, Trade
from rivus.core.contracts.portfolio import apply_trade as _apply_trade_pure
from rivus.core.trading.engine.portfolio.contributions import CashContribution


class PortfolioTracker:
    """Single source of truth for position state, mark-to-market, P&L.

    Handles open, close, flip, grow and reduce: weighted-average entry on adds, realized P&L on
    reduces, ``cash -= quantity * price + fees``.
    """

    def __init__(self, initial_capital: Decimal):
        self._initial_capital = initial_capital
        self._cash = initial_capital
        self._total_contributed = initial_capital
        self._contributions: List[CashContribution] = []
        self._positions: Dict[str, Position] = {}
        self._latest_timestamp = datetime.now(timezone.utc)
        self._cached_portfolio: Optional[Portfolio] = None

    @property
    def portfolio(self) -> Portfolio:
        cached = self._cached_portfolio
        if cached is None:
            cached = Portfolio(
                timestamp=self._latest_timestamp,
                cash=self._cash,
                positions=dict(self._positions),
            )
            self._cached_portfolio = cached
        return cached

    def held_instrument_ids(self) -> KeysView[str]:
        """Read-only view of instrument ids with a currently open position."""
        return self._positions.keys()

    @property
    def cash(self) -> Decimal:
        return self._cash

    @property
    def total_contributed(self) -> Decimal:
        return self._total_contributed

    @property
    def contributions(self) -> Tuple[CashContribution, ...]:
        return tuple(self._contributions)

    def apply_contribution(self, amount: Decimal, timestamp: datetime) -> CashContribution:
        """Credit a recurring cash contribution to available cash and record its cash flow."""
        if not amount.is_finite() or amount <= 0:
            raise ValueError(f"contribution amount must be finite and positive, got {amount!r}")
        self._cash += amount
        self._total_contributed += amount
        entry = CashContribution(timestamp=timestamp, amount=amount)
        self._contributions.append(entry)
        self._cached_portfolio = None
        return entry

    def seed_cash(self, amount: Decimal) -> None:
        """Set cash to a recovered amount (used during crash recovery)."""
        self._cash = amount
        self._cached_portfolio = None

    def seed_timestamp(self, timestamp: datetime) -> None:
        """Set the latest portfolio timestamp (used during crash recovery)."""
        self._latest_timestamp = timestamp
        self._cached_portfolio = None

    @property
    def equity(self) -> Decimal:
        return self.portfolio.total_equity

    def apply_trade(self, trade: Trade) -> None:
        """
        Update positions and cash from a fill.

        Delegates to the shared pure ``contracts.portfolio.apply_trade``
        — the same function ``PendingOrderQueue.try_fill_all`` uses
        on its own local ``Portfolio`` value, so the two can never
        numerically diverge. Deliberately does NOT touch
        ``self._latest_timestamp`` — that field is owned exclusively by
        ``mark_to_market``.
        """
        updated = _apply_trade_pure(self.portfolio, trade, self._latest_timestamp)
        self._cash = updated.cash
        self._positions = dict(updated.positions)
        self._cached_portfolio = updated

    def apply_funding(self, funding_pnl: Decimal) -> None:
        """Book a perp funding settlement amount (signed P&L to the book) into cash."""
        self._cash += funding_pnl
        self._cached_portfolio = None

    def apply_split(self, instrument_id: str, ratio: Decimal) -> Optional[Position]:
        """Adjust a held position for a stock split of ``ratio`` (e.g. 10 for 10:1, 0.1 for 1:10).

        Multiplies share quantity by ``ratio`` and divides entry and current prices by ``ratio``;
        cash and unrealized P&L are unchanged.
        """
        if not ratio.is_finite() or ratio <= 0:
            raise ValueError(f"split ratio must be finite and positive, got {ratio!r}")
        position = self._positions.get(instrument_id)
        if position is None or position.is_flat or ratio == Decimal("1"):
            return position
        new_quantity = position.quantity * ratio
        new_entry_price = position.entry_price / ratio
        new_current_price = position.current_price / ratio
        updated = Position(
            instrument_id=instrument_id,
            quantity=new_quantity,
            entry_price=new_entry_price,
            current_price=new_current_price,
            unrealized_pnl=new_quantity * (new_current_price - new_entry_price),
            realized_pnl=position.realized_pnl,
        )
        self._positions[instrument_id] = updated
        self._cached_portfolio = None
        return updated

    def mark_to_market(
        self,
        prices: Dict[str, Decimal],
        timestamp: datetime,
    ) -> Portfolio:
        """Update current prices and unrealized P&L. Returns snapshot."""
        timestamp_changed = self._latest_timestamp != timestamp
        self._latest_timestamp = timestamp

        if not self._positions:
            if timestamp_changed:
                self._cached_portfolio = None
            return self.portfolio

        changed = timestamp_changed
        new_positions: Dict[str, Position] = {}
        for instrument_id, position in self._positions.items():
            latest_price = prices.get(instrument_id)

            if latest_price is None:
                new_positions[instrument_id] = position
                continue
            if type(latest_price) is not Decimal:
                latest_price = Decimal(str(latest_price))
            if latest_price == position.current_price:
                new_positions[instrument_id] = position
                continue

            changed = True
            unrealized_pnl = position.quantity * (latest_price - position.entry_price)

            new_positions[instrument_id] = Position(
                instrument_id=instrument_id,
                quantity=position.quantity,
                entry_price=position.entry_price,
                current_price=latest_price,
                unrealized_pnl=unrealized_pnl,
                realized_pnl=position.realized_pnl,
            )

        if changed:
            self._positions = new_positions
            self._cached_portfolio = None
        return self.portfolio

    def seed_position(
        self,
        instrument_id: str,
        quantity: Decimal,
        entry_price: Decimal,
        current_price: Decimal,
    ) -> None:
        """Seed a pre-existing position from exchange reconciliation on startup.

        Call once per instrument the book does not hold yet. ``quantity`` is signed base units
        (positive long, negative short). Cash moves as it did when the position was opened, before
        fees: a long pays ``quantity * entry_price``, a short receives it.
        """
        self._cash -= quantity * entry_price
        unrealized_pnl = quantity * (current_price - entry_price)
        self._positions[instrument_id] = Position(
            instrument_id=instrument_id,
            quantity=quantity,
            entry_price=entry_price,
            current_price=current_price,
            unrealized_pnl=unrealized_pnl,
            realized_pnl=Decimal("0"),
        )
        self._cached_portfolio = None

    def sync_broker_position(
        self,
        instrument_id: str,
        quantity: Decimal,
        entry_price: Decimal,
        current_price: Decimal,
    ) -> bool:
        """Authoritatively synchronize a held live position from the broker.

        Updates ``quantity``, ``entry_price`` (broker average cost), and
        ``current_price`` (broker mark) directly whenever any of them diverge
        from the restored book, adjusting cash by the exact signed cost-basis
        delta (``new_qty * new_entry - old_qty * old_entry``) so
        notional-preserving splits leave cash invariant and manual fills while
        offline never double-debit existing cost basis.
        """
        if not quantity.is_finite() or quantity == 0:
            raise ValueError(
                f"sync_broker_position requires a finite non-zero quantity for {instrument_id!r}"
            )
        if not entry_price.is_finite() or entry_price <= 0:
            raise ValueError(
                f"sync_broker_position requires a finite positive entry_price for {instrument_id!r}"
            )
        if not current_price.is_finite() or current_price <= 0:
            raise ValueError(
                "sync_broker_position requires a finite positive current_price for "
                f"{instrument_id!r}"
            )
        existing = self._positions.get(instrument_id)
        if existing is None or existing.is_flat:
            self.seed_position(
                instrument_id=instrument_id,
                quantity=quantity,
                entry_price=entry_price,
                current_price=current_price,
            )
            return True
        if (
            existing.quantity == quantity
            and existing.entry_price == entry_price
            and existing.current_price == current_price
        ):
            return False
        old_cost = existing.quantity * existing.entry_price
        new_cost = quantity * entry_price
        self._cash -= new_cost - old_cost
        unrealized_pnl = quantity * (current_price - entry_price)
        self._positions[instrument_id] = Position(
            instrument_id=instrument_id,
            quantity=quantity,
            entry_price=entry_price,
            current_price=current_price,
            unrealized_pnl=unrealized_pnl,
            realized_pnl=existing.realized_pnl,
        )
        self._cached_portfolio = None
        return True

    def get_position_quantity(self, instrument_id: str) -> Decimal:
        pos = self._positions.get(instrument_id)
        return pos.quantity if pos else Decimal("0")

    def get_entry_price(self, instrument_id: str) -> Optional[Decimal]:
        pos = self._positions.get(instrument_id)
        return pos.entry_price if pos else None

    def export_checkpoint_state(self) -> dict[str, object]:

        state: dict[str, object] = {
            "initial_capital": encode_checkpoint_value(self._initial_capital),
            "cash": encode_checkpoint_value(self._cash),
            "positions": encode_checkpoint_value(self._positions),
            "latest_timestamp": encode_checkpoint_value(self._latest_timestamp),
        }
        if self._contributions:
            state["total_contributed"] = encode_checkpoint_value(self._total_contributed)
            state["contributions"] = encode_checkpoint_value(
                [(entry.timestamp, entry.amount) for entry in self._contributions]
            )
        return state

    def restore_checkpoint_state(self, state: dict[str, object]) -> None:

        base_expected = {"initial_capital", "cash", "positions", "latest_timestamp"}
        with_contributions = base_expected | {"total_contributed", "contributions"}
        keys = set(state)
        if keys != base_expected and keys != with_contributions:
            raise ValueError("PortfolioTracker checkpoint fields do not match schema")
        initial_capital = decode_checkpoint_value(state["initial_capital"])
        if initial_capital != self._initial_capital:
            raise ValueError("PortfolioTracker initial_capital mismatch")
        cash = decode_checkpoint_value(state["cash"])
        positions = decode_checkpoint_value(state["positions"])
        latest_timestamp = decode_checkpoint_value(state["latest_timestamp"])
        if not isinstance(cash, Decimal) or not isinstance(positions, dict):
            raise BacktestCheckpointInvalidError("invalid PortfolioTracker checkpoint state")
        if not isinstance(latest_timestamp, datetime):
            raise BacktestCheckpointInvalidError("invalid PortfolioTracker latest_timestamp")
        total_contributed = self._initial_capital
        contributions: List[CashContribution] = []
        if keys == with_contributions:
            decoded_total = decode_checkpoint_value(state["total_contributed"])
            decoded_rows = decode_checkpoint_value(state["contributions"])
            if not isinstance(decoded_total, Decimal) or not isinstance(decoded_rows, list):
                raise BacktestCheckpointInvalidError(
                    "invalid PortfolioTracker contribution checkpoint state"
                )
            total_contributed = decoded_total
            for row in decoded_rows:
                if (
                    not isinstance(row, tuple)
                    or len(row) != 2
                    or not isinstance(row[0], datetime)
                    or not isinstance(row[1], Decimal)
                ):
                    raise BacktestCheckpointInvalidError(
                        "invalid PortfolioTracker contribution entry"
                    )
                contributions.append(CashContribution(timestamp=row[0], amount=row[1]))
        self._cash = cash
        self._total_contributed = total_contributed
        self._contributions = contributions
        self._positions = positions
        self._latest_timestamp = latest_timestamp
        self._cached_portfolio = None
