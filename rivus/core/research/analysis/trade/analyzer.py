"""Trade Analyzer - Round-trip Trade Reconstruction & Metrics"""

import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import DefaultDict, Dict, List, Optional, Tuple

from rivus.core.contracts.portfolio import (
    Trade,
    TradeFillType,
    is_funding_line,
    is_split_cash_in_lieu_line,
)
from rivus.core.research.analysis.constant import FLAT_QUANTITY_EPSILON

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RoundTripTrade:
    """A complete entry-to-exit trade."""

    instrument_id: str
    direction: str  # "long" or "short"

    entry_timestamp: datetime
    exit_timestamp: datetime
    entry_price: Decimal
    exit_price: Decimal
    quantity: Decimal

    gross_pnl: Decimal  # Before fees
    total_fees: Decimal
    net_pnl: Decimal  # After fees

    bars_held: Optional[int] = None  # primary bars between fills; None if either index is missing
    exit_reason: str = ""
    # The closing fill's engine path ("stop", "settlement", ...) and the price it
    # asked for (the stop trigger for a stop fill). ``None`` = not recorded.
    exit_fill_type: Optional[TradeFillType] = None
    exit_requested_price: Optional[Decimal] = None

    @property
    def return_pct(self) -> float:
        """Return as percentage."""
        if self.entry_price == 0:
            return 0.0
        if self.direction == "long":
            return float((self.exit_price - self.entry_price) / self.entry_price * 100)
        else:
            return float((self.entry_price - self.exit_price) / self.entry_price * 100)

    @property
    def is_winner(self) -> bool:
        return self.net_pnl > 0


@dataclass(frozen=True)
class PositionLifecycle:
    """One position lifecycle: a maximal run of continuous same-direction exposure.

    ``legs`` is the only stored state — every other attribute is derived from
    it, so aggregation is sum-preserving by construction and cannot drift from
    a parallel accumulator.
    """

    legs: Tuple[RoundTripTrade, ...]

    def __post_init__(self) -> None:
        if not self.legs:
            raise ValueError("PositionLifecycle requires at least one leg")
        instrument_ids = {leg.instrument_id for leg in self.legs}
        if len(instrument_ids) != 1:
            raise ValueError(
                f"PositionLifecycle legs span multiple instruments: {sorted(instrument_ids)}"
            )
        directions = {leg.direction for leg in self.legs}
        if len(directions) != 1:
            raise ValueError(
                f"PositionLifecycle legs span multiple directions: {sorted(directions)}"
            )

    @property
    def instrument_id(self) -> str:
        return self.legs[0].instrument_id

    @property
    def direction(self) -> str:
        return self.legs[0].direction

    @property
    def entry_timestamp(self) -> datetime:
        return min(leg.entry_timestamp for leg in self.legs)

    @property
    def exit_timestamp(self) -> datetime:
        return max(leg.exit_timestamp for leg in self.legs)

    @property
    def quantity(self) -> Decimal:
        return sum((leg.quantity for leg in self.legs), Decimal("0"))

    @property
    def gross_pnl(self) -> Decimal:
        return sum((leg.gross_pnl for leg in self.legs), Decimal("0"))

    @property
    def total_fees(self) -> Decimal:
        return sum((leg.total_fees for leg in self.legs), Decimal("0"))

    @property
    def net_pnl(self) -> Decimal:
        return sum((leg.net_pnl for leg in self.legs), Decimal("0"))

    @property
    def bars_held(self) -> Optional[int]:
        """Longest leg's hold span in primary-frequency bars.

        Summing legs would double-count overlapping time. ``None`` when no leg
        has a bar index (live fills, legacy trades). A leg that itself has no
        index is left out of the max: one unstamped fill must not fail the
        lifecycle or wipe the legs that do have a span.
        """
        known = [leg.bars_held for leg in self.legs if leg.bars_held is not None]
        if not known:
            return None
        return max(known)

    @property
    def avg_entry_price(self) -> Decimal:
        """Quantity-weighted average entry price, exact Decimal.

        No zero-denominator guard: FIFO only emits legs with a positive matched
        quantity and ``__post_init__`` forbids empty ``legs``, so a zero
        denominator is a real bug that must raise rather than be papered over.
        """
        return sum((leg.entry_price * leg.quantity for leg in self.legs), Decimal("0")) / (
            self.quantity
        )

    @property
    def avg_exit_price(self) -> Decimal:
        """Quantity-weighted average exit price, exact Decimal."""
        return sum((leg.exit_price * leg.quantity for leg in self.legs), Decimal("0")) / (
            self.quantity
        )

    @property
    def return_pct(self) -> float:
        """Return as percentage, on the quantity-weighted average prices."""
        entry_price = self.avg_entry_price
        if entry_price == 0:
            return 0.0
        exit_price = self.avg_exit_price
        if self.direction == "long":
            return float((exit_price - entry_price) / entry_price * 100)
        else:
            return float((entry_price - exit_price) / entry_price * 100)

    @property
    def is_winner(self) -> bool:
        """Identical rule to ``RoundTripTrade.is_winner`` — a zero-P&L lifecycle
        counts as a loser, carried over unchanged."""
        return self.net_pnl > 0


@dataclass(frozen=True)
class TradeSummary:
    """Aggregate trade statistics.

    Every count, average and extreme is over position lifecycles, not FIFO legs;
    ``TradeAnalysisReport.round_trips`` stays leg-level.
    """

    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float  # Percentage

    total_pnl: Decimal
    total_fees: Decimal
    gross_pnl: Decimal

    avg_win: Decimal
    avg_loss: Decimal
    largest_win: Decimal
    largest_loss: Decimal

    profit_factor: float  # Net wins / net losses
    avg_bars_held: float

    avg_return_pct: float
    avg_win_return_pct: float
    avg_loss_return_pct: float


@dataclass(frozen=True)
class TradeAnalysisReport:
    """Complete trade analysis output."""

    round_trips: List[RoundTripTrade]
    lifecycles: List[PositionLifecycle]
    summary: TradeSummary
    equity_curve: List[Tuple[datetime, Decimal]]
    drawdown_curve: List[Tuple[datetime, float]]
    monthly_returns: Dict[str, float]
    exit_reason_distribution: Dict[str, int]


@dataclass
class _FIFOEntry:
    """Internal entry for FIFO matching."""

    timestamp: datetime
    price: Decimal
    remaining_qty: Decimal
    fees_allocated: Decimal
    bar_index: Optional[int] = None


def _bar_index(trade: Trade) -> Optional[int]:
    """Primary-bar index on a fill, or None when it was never stamped.

    A non-int (including bool) or a negative index is treated as missing.
    That leg's hold stays unknown instead of raising and failing the run.
    """
    index = trade.bar_index
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        return None
    return index


def _bars_between(entry_index: Optional[int], exit_index: Optional[int]) -> Optional[int]:
    """Bars from the entry fill to the exit fill. Missing or inverted is None."""
    if entry_index is None or exit_index is None or exit_index < entry_index:
        return None
    return exit_index - entry_index


def _closing_exit_reason(trade: Trade) -> str:
    """Closing fill's reason, else its fill type, else ``""`` (counted unknown)."""
    for text in (trade.reason, trade.fill_type):
        if isinstance(text, str) and text.strip():
            return text.strip()
    return ""


def _exit_fee_per_unit(trade: Trade) -> Decimal:
    trade_qty = trade.quantity
    return trade.fees / abs(trade_qty) if trade_qty != 0 else Decimal("0")


def _match_close(
    instrument_id: str,
    trade: Trade,
    open_entries: List[_FIFOEntry],
    current_direction: int,
) -> Tuple[List[RoundTripTrade], Decimal]:
    """FIFO-match a closing ``trade`` against ``open_entries`` (consumed in place).

    A non-zero leftover quantity means the trade flipped the position.
    """
    remaining_close_qty = abs(trade.quantity)
    exit_fee_per_unit = _exit_fee_per_unit(trade)
    legs: List[RoundTripTrade] = []

    while remaining_close_qty >= FLAT_QUANTITY_EPSILON and open_entries:
        entry = open_entries[0]
        match_qty = min(entry.remaining_qty, remaining_close_qty)

        # Allocate fees proportionally
        entry_fee_share = (
            entry.fees_allocated * match_qty / entry.remaining_qty
            if entry.remaining_qty > 0
            else Decimal("0")
        )
        exit_fee_share = exit_fee_per_unit * match_qty
        total_fees = entry_fee_share + exit_fee_share

        # Compute P&L
        direction_str = "long" if current_direction == 1 else "short"
        if current_direction == 1:
            gross_pnl = match_qty * (trade.price - entry.price)
        else:
            gross_pnl = match_qty * (entry.price - trade.price)

        net_pnl = gross_pnl - total_fees

        legs.append(
            RoundTripTrade(
                instrument_id=instrument_id,
                direction=direction_str,
                entry_timestamp=entry.timestamp,
                exit_timestamp=trade.timestamp,
                entry_price=entry.price,
                exit_price=trade.price,
                exit_fill_type=trade.fill_type,
                exit_requested_price=trade.requested_price,
                quantity=match_qty,
                gross_pnl=gross_pnl,
                total_fees=total_fees,
                net_pnl=net_pnl,
                bars_held=_bars_between(entry.bar_index, _bar_index(trade)),
                exit_reason=_closing_exit_reason(trade),
            )
        )

        entry.remaining_qty -= match_qty
        entry.fees_allocated -= entry_fee_share
        remaining_close_qty -= match_qty

        if entry.remaining_qty < FLAT_QUANTITY_EPSILON:
            open_entries.pop(0)
    if remaining_close_qty < FLAT_QUANTITY_EPSILON:
        remaining_close_qty = Decimal(0)
    return legs, remaining_close_qty


class TradeAnalyzer:
    """Analyzes BacktestResult trades to produce round-trip analysis."""

    def analyze(
        self,
        trades: list,
        initial_capital: Decimal,
        *,
        month_key: Optional[Callable[[datetime], str]] = None,
    ) -> TradeAnalysisReport:
        """Analyze trades and produce comprehensive report."""
        if not initial_capital.is_finite() or initial_capital < 0:
            raise ValueError(f"initial_capital must be finite and >= 0, got {initial_capital!r}")

        round_trips, lifecycles = self._reconstruct_round_trips(trades)
        summary = self._compute_summary(lifecycles)
        equity_curve = self._compute_equity_curve(round_trips, initial_capital)
        drawdown_curve = self._compute_drawdown_curve(equity_curve)
        monthly_returns = self._compute_monthly_returns(
            round_trips, initial_capital, month_key=month_key
        )
        exit_reasons = self._compute_exit_reason_distribution(round_trips)

        return TradeAnalysisReport(
            round_trips=round_trips,
            lifecycles=lifecycles,
            summary=summary,
            equity_curve=equity_curve,
            drawdown_curve=drawdown_curve,
            monthly_returns=monthly_returns,
            exit_reason_distribution=exit_reasons,
        )

    def _reconstruct_round_trips(
        self, trades: list
    ) -> Tuple[List[RoundTripTrade], List[PositionLifecycle]]:
        """Reconstruct round-trip trades using FIFO matching, plus their lifecycles."""
        # Group trades by instrument (exclude funding and corporate-action cash-in-lieu lines)
        by_instrument = defaultdict(list)
        for trade in trades:
            if is_split_cash_in_lieu_line(trade) or is_funding_line(trade):
                continue
            by_instrument[trade.instrument_id].append(trade)

        all_round_trips: List[RoundTripTrade] = []
        all_lifecycles: List[PositionLifecycle] = []

        for instrument_id, inst_trades in by_instrument.items():
            round_trips, lifecycles = self._reconstruct_instrument(instrument_id, inst_trades)
            all_round_trips.extend(round_trips)
            all_lifecycles.extend(lifecycles)

        # Sort by entry timestamp
        all_round_trips.sort(key=lambda rt: rt.entry_timestamp)
        all_lifecycles.sort(key=lambda lc: lc.entry_timestamp)
        return all_round_trips, all_lifecycles

    def _reconstruct_instrument(
        self, instrument_id: str, inst_trades: list
    ) -> Tuple[List[RoundTripTrade], List[PositionLifecycle]]:
        """FIFO round trips and lifecycles for ONE instrument's trades."""
        round_trips: List[RoundTripTrade] = []
        lifecycles: List[PositionLifecycle] = []

        # Sort by timestamp
        inst_trades.sort(key=lambda t: t.timestamp)

        # FIFO queue of open entries
        open_entries: List[_FIFOEntry] = []
        current_direction = 0  # 0 = flat, 1 = long, -1 = short
        # Legs realized since the last lifecycle boundary. Reset per
        # instrument, so interleaved multi-instrument activity never mixes.
        lifecycle_legs: List[RoundTripTrade] = []

        for trade in inst_trades:
            trade_qty = trade.quantity
            trade_direction = 1 if trade_qty > 0 else -1

            if current_direction == 0 or trade_direction == current_direction:
                # Opening or adding to position
                open_entries.append(
                    _FIFOEntry(
                        timestamp=trade.timestamp,
                        price=trade.price,
                        remaining_qty=abs(trade_qty),
                        fees_allocated=trade.fees,
                        bar_index=_bar_index(trade),
                    )
                )
                current_direction = trade_direction
            else:
                # Closing or reducing position
                legs, remaining_close_qty = _match_close(
                    instrument_id, trade, open_entries, current_direction
                )
                round_trips.extend(legs)
                lifecycle_legs.extend(legs)

                # Lifecycle boundary: an empty FIFO queue here means the
                # position is flat. Every leg emitted since the previous
                # boundary is one maximal run of same-direction exposure.
                # A flip (below) then opens the NEXT lifecycle from this
                # same fill.
                if not open_entries:
                    lifecycles.append(PositionLifecycle(legs=tuple(lifecycle_legs)))
                    lifecycle_legs = []

                # If we closed more than we had, it's a position flip
                if remaining_close_qty > 0:
                    # Remaining qty becomes a new position in opposite direction
                    flip_fees = _exit_fee_per_unit(trade) * remaining_close_qty
                    open_entries.append(
                        _FIFOEntry(
                            timestamp=trade.timestamp,
                            price=trade.price,
                            remaining_qty=remaining_close_qty,
                            fees_allocated=flip_fees,
                            bar_index=_bar_index(trade),
                        )
                    )
                    current_direction = trade_direction

                if not open_entries:
                    current_direction = 0

        # Warn-only safety net. The engine's _finalize is the
        # authoritative fix — it records synthetic settlement closes so every
        # position is closed by the time we analyze. If we still see leftover
        # open entries here, the trade list bypassed the engine (e.g. a test
        # feeding raw trades) and the held position would otherwise be
        # silently dropped from round-trips. Warn per remaining entry; do NOT
        # construct synthetic round-trips here.
        for entry in open_entries:
            logger.warning(
                "unclosed_open_entries",
                extra={
                    "instrument_id": instrument_id,
                    "entry_timestamp": entry.timestamp.isoformat(),
                    "remaining_qty": str(entry.remaining_qty),
                },
            )

        # A position still open at analysis end (the D4 path above) may
        # already have realized legs. They keep their realized value in the
        # summary so aggregation stays sum-preserving; nothing is
        # synthesized for the OPEN remainder.
        if lifecycle_legs:
            lifecycles.append(PositionLifecycle(legs=tuple(lifecycle_legs)))
        return round_trips, lifecycles

    def _compute_summary(self, lifecycles: List[PositionLifecycle]) -> TradeSummary:
        """Compute aggregate trade statistics in POSITION LIFECYCLE units."""
        if not lifecycles:
            return TradeSummary(
                total_trades=0,
                winning_trades=0,
                losing_trades=0,
                win_rate=0.0,
                total_pnl=Decimal("0"),
                total_fees=Decimal("0"),
                gross_pnl=Decimal("0"),
                avg_win=Decimal("0"),
                avg_loss=Decimal("0"),
                largest_win=Decimal("0"),
                largest_loss=Decimal("0"),
                profit_factor=0.0,
                avg_bars_held=0.0,
                avg_return_pct=0.0,
                avg_win_return_pct=0.0,
                avg_loss_return_pct=0.0,
            )

        winners = [lc for lc in lifecycles if lc.is_winner]
        losers = [lc for lc in lifecycles if not lc.is_winner]

        total_pnl = sum((lc.net_pnl for lc in lifecycles), Decimal("0"))
        total_fees = sum((lc.total_fees for lc in lifecycles), Decimal("0"))
        gross_pnl = sum((lc.gross_pnl for lc in lifecycles), Decimal("0"))

        net_wins = sum((lc.net_pnl for lc in winners), Decimal("0"))
        net_losses = abs(sum((lc.net_pnl for lc in losers), Decimal("0")))

        avg_win = net_wins / len(winners) if winners else Decimal("0")
        avg_loss = (
            sum((lc.net_pnl for lc in losers), Decimal("0")) / len(losers)
            if losers
            else Decimal("0")
        )

        largest_win = max((lc.net_pnl for lc in winners), default=Decimal("0"))
        largest_loss = min((lc.net_pnl for lc in losers), default=Decimal("0"))

        if net_losses > 0:
            profit_factor = float(net_wins / net_losses)
        elif net_wins > 0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0

        # Lifecycles with no bar index are omitted. One legacy fill must not
        # turn the average into a TypeError or a false zero for the rest.
        known_bars = [lc.bars_held for lc in lifecycles if lc.bars_held is not None]
        avg_bars = sum(known_bars) / len(known_bars) if known_bars else 0.0
        avg_return = sum(lc.return_pct for lc in lifecycles) / len(lifecycles)

        avg_win_return = sum(lc.return_pct for lc in winners) / len(winners) if winners else 0.0
        avg_loss_return = sum(lc.return_pct for lc in losers) / len(losers) if losers else 0.0

        return TradeSummary(
            total_trades=len(lifecycles),
            winning_trades=len(winners),
            losing_trades=len(losers),
            win_rate=len(winners) / len(lifecycles) * 100,
            total_pnl=total_pnl,
            total_fees=total_fees,
            gross_pnl=gross_pnl,
            avg_win=avg_win,
            avg_loss=avg_loss,
            largest_win=largest_win,
            largest_loss=largest_loss,
            profit_factor=profit_factor,
            avg_bars_held=avg_bars,
            avg_return_pct=avg_return,
            avg_win_return_pct=avg_win_return,
            avg_loss_return_pct=avg_loss_return,
        )

    def _compute_equity_curve(
        self,
        round_trips: List[RoundTripTrade],
        initial_capital: Decimal,
    ) -> List[Tuple[datetime, Decimal]]:
        """Build equity curve from round-trip exits."""
        if not round_trips:
            return []

        curve = []
        equity = initial_capital

        # Sort by exit timestamp
        sorted_rts = sorted(round_trips, key=lambda rt: rt.exit_timestamp)

        for rt in sorted_rts:
            equity += rt.net_pnl
            curve.append((rt.exit_timestamp, equity))

        return curve

    def _compute_drawdown_curve(
        self,
        equity_curve: List[Tuple[datetime, Decimal]],
    ) -> List[Tuple[datetime, float]]:
        """Compute drawdown curve from equity curve."""
        if not equity_curve:
            return []

        peak = equity_curve[0][1]
        dd_curve = []

        for timestamp, equity in equity_curve:
            if equity > peak:
                peak = equity
            dd = float((peak - equity) / peak * 100) if peak > 0 else 0.0
            dd_curve.append((timestamp, dd))

        return dd_curve

    def _compute_monthly_returns(
        self,
        round_trips: List[RoundTripTrade],
        initial_capital: Decimal,
        *,
        month_key: Optional[Callable[[datetime], str]] = None,
    ) -> Dict[str, float]:
        """Compute monthly return percentages."""
        # Contribution-only runs start with initial_capital=0 (undefined return denominator).
        if not round_trips or initial_capital <= 0:
            return {}

        # Group P&L by month
        monthly_pnl: DefaultDict[str, Decimal] = defaultdict(Decimal)
        for rt in round_trips:
            key = (
                rt.exit_timestamp.strftime("%Y-%m")
                if month_key is None
                else month_key(rt.exit_timestamp)
            )
            monthly_pnl[key] += rt.net_pnl

        # Convert to returns (approximate using initial capital)
        monthly_returns = {}
        for month, pnl in sorted(monthly_pnl.items()):
            monthly_returns[month] = float(pnl / initial_capital * 100)

        return monthly_returns

    def _compute_exit_reason_distribution(
        self, round_trips: List[RoundTripTrade]
    ) -> Dict[str, int]:
        """Count exits by reason."""
        distribution: DefaultDict[str, int] = defaultdict(int)
        for rt in round_trips:
            reason = rt.exit_reason if rt.exit_reason else "unknown"
            distribution[reason] += 1
        return dict(distribution)
