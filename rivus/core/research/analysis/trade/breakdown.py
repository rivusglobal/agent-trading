"""Bounded per-side and worst-trade aggregates of a backtest's closed position lifecycles.

Units: P&L is realised NET (after fees) as a FRACTION of initial capital, summed over position
lifecycles (the unit ``rt_count`` counts). ``first_entry`` / ``last_exit`` bound every
timestamp the block reflects, so a reader can refuse it as a whole when the run touched time
outside the window it is allowed to show. A position still open at the end is not a lifecycle
the analyzer closes, so it is absent from every figure here.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import ROUND_HALF_EVEN, Decimal

from rivus.core.infra.storage.block_field import (
    StoredBlockError,
    bounded_count,
    bounded_str,
    read_block_field,
    stored_money,
)
from rivus.core.infra.wire_adapter import is_mapping
from rivus.core.research.analysis.constant import (
    TRADE_BREAKDOWN_FRACTION_PLACES,
    TRADE_BREAKDOWN_MAX_INSTRUMENT_CHARS,
    TRADE_BREAKDOWN_VERSION,
    TRADE_BREAKDOWN_WORST_COUNT,
)
from rivus.core.research.analysis.errors import DiagnosticInputError
from rivus.core.research.analysis.trade.analyzer import PositionLifecycle
from rivus.core.research.analysis.worst_trade import WorstTrade

_ZERO = Decimal("0")
_QUANTUM = Decimal(1).scaleb(-TRADE_BREAKDOWN_FRACTION_PLACES)
_LONG = "long"
_SHORT = "short"


def _fraction(pnl: Decimal, capital: Decimal) -> Decimal:
    return (pnl / capital).quantize(_QUANTUM, rounding=ROUND_HALF_EVEN)


@dataclass(frozen=True)
class TradeBreakdown:
    """``long_*`` / ``short_*``: lifecycle count and summed net P&L per side.
    ``losing_round_trips`` / ``total_loss``: every lifecycle with net P&L below zero, and the
    (non-positive) sum of their net P&L. ``worst``: the ``TRADE_BREAKDOWN_WORST_COUNT`` most
    negative of them, worst first."""

    long_round_trips: int
    long_net_pnl: Decimal
    short_round_trips: int
    short_net_pnl: Decimal
    losing_round_trips: int
    total_loss: Decimal
    first_entry: datetime | None
    last_exit: datetime | None
    worst: tuple[WorstTrade, ...]

    def to_block(self) -> dict[str, object]:  # backtest summary boundary
        return {
            "version": TRADE_BREAKDOWN_VERSION,
            "long": {"round_trips": self.long_round_trips, "net_pnl": str(self.long_net_pnl)},
            "short": {"round_trips": self.short_round_trips, "net_pnl": str(self.short_net_pnl)},
            "losing_round_trips": self.losing_round_trips,
            "total_loss": str(self.total_loss),
            "first_entry": None if self.first_entry is None else self.first_entry.isoformat(),
            "last_exit": None if self.last_exit is None else self.last_exit.isoformat(),
            "worst": [
                {
                    "instrument": w.instrument_id,
                    "side": w.side,
                    "entry": w.entry.isoformat(),
                    "exit": w.exit.isoformat(),
                    "net_pnl": str(w.net_pnl),
                }
                for w in self.worst
            ],
        }

    @classmethod
    def from_block(
        cls,
        block: Mapping[str, object],  # backtest summary boundary
    ) -> TradeBreakdown:
        """Parse :meth:`to_block` output; a missing or malformed field, or a foreign version,
        raises :class:`StoredBlockError` naming the block and field (never the stored value)."""
        name = "trade_breakdown"
        if read_block_field(block, "version", name) != TRADE_BREAKDOWN_VERSION:
            raise StoredBlockError(
                f"unsupported {name} version; this reader understands {TRADE_BREAKDOWN_VERSION}",
                name,
                "version",
            )
        long_side: object = read_block_field(block, "long", name, _mapping)
        short_side: object = read_block_field(block, "short", name, _mapping)
        worst: list[object] = read_block_field(block, "worst", name, _worst_list)
        count, money = bounded_count, stored_money
        return cls(
            long_round_trips=read_block_field(long_side, "round_trips", f"{name}.long", count),
            long_net_pnl=read_block_field(long_side, "net_pnl", f"{name}.long", money),
            short_round_trips=read_block_field(short_side, "round_trips", f"{name}.short", count),
            short_net_pnl=read_block_field(short_side, "net_pnl", f"{name}.short", money),
            losing_round_trips=read_block_field(block, "losing_round_trips", name, count),
            total_loss=read_block_field(block, "total_loss", name, money),
            first_entry=read_block_field(block, "first_entry", name, _optional_datetime),
            last_exit=read_block_field(block, "last_exit", name, _optional_datetime),
            worst=tuple(_worst_trade(w, f"{name}.worst") for w in worst),
        )


def _mapping(raw: object) -> Mapping[str, object]:
    if not is_mapping(raw):
        raise TypeError("not a mapping")
    return raw


def _worst_list(raw: object) -> list[object]:
    """The stored worst trades; the writer keeps at most ``TRADE_BREAKDOWN_WORST_COUNT``."""
    if not isinstance(raw, list) or len(raw) > TRADE_BREAKDOWN_WORST_COUNT:
        raise ValueError("not a bounded list")
    return raw


def _text(raw: object) -> str:
    if not isinstance(raw, str):
        raise TypeError("not a string")
    return raw


def _instrument(raw: object) -> str:
    return bounded_str(raw, TRADE_BREAKDOWN_MAX_INSTRUMENT_CHARS)


def _side(raw: object) -> str:
    if raw not in (_LONG, _SHORT):
        raise ValueError("not a side")
    return str(raw)


def _optional_datetime(raw: object) -> datetime | None:
    return None if raw is None else _datetime(raw)


def _worst_trade(raw: object, block_name: str) -> WorstTrade:
    return WorstTrade(
        instrument_id=read_block_field(raw, "instrument", block_name, _instrument),
        side=read_block_field(raw, "side", block_name, _side),
        entry=read_block_field(raw, "entry", block_name, _datetime),
        exit=read_block_field(raw, "exit", block_name, _datetime),
        net_pnl=read_block_field(raw, "net_pnl", block_name, stored_money),
    )


def _datetime(raw: object) -> datetime:
    parsed = datetime.fromisoformat(_text(raw))
    if parsed.tzinfo is not None:
        # An offset at the edge of the calendar has no UTC day: the conversion raises
        # OverflowError, which the reader refuses, so no later reader meets such a stamp.
        parsed.astimezone(timezone.utc)
    return parsed


def build_trade_breakdown(
    lifecycles: Iterable[PositionLifecycle], initial_capital: Decimal
) -> TradeBreakdown:
    """The breakdown of ``lifecycles``; an empty run yields zero counts, no timestamps."""
    if initial_capital <= _ZERO:
        raise DiagnosticInputError(f"initial_capital must be positive, got {initial_capital!r}")
    items = list(lifecycles)
    for lc in items:
        if lc.direction not in (_LONG, _SHORT):
            raise DiagnosticInputError(f"unknown lifecycle direction {lc.direction!r}")
    longs = [lc for lc in items if lc.direction == _LONG]
    shorts = [lc for lc in items if lc.direction == _SHORT]
    losers = [lc for lc in items if lc.net_pnl < _ZERO]
    worst = heapq.nsmallest(TRADE_BREAKDOWN_WORST_COUNT, losers, key=lambda lc: lc.net_pnl)
    return TradeBreakdown(
        long_round_trips=len(longs),
        long_net_pnl=_fraction(sum((lc.net_pnl for lc in longs), _ZERO), initial_capital),
        short_round_trips=len(shorts),
        short_net_pnl=_fraction(sum((lc.net_pnl for lc in shorts), _ZERO), initial_capital),
        losing_round_trips=len(losers),
        total_loss=_fraction(sum((lc.net_pnl for lc in losers), _ZERO), initial_capital),
        first_entry=min((lc.entry_timestamp for lc in items), default=None),
        last_exit=max((lc.exit_timestamp for lc in items), default=None),
        worst=tuple(
            WorstTrade(
                instrument_id=lc.instrument_id[:TRADE_BREAKDOWN_MAX_INSTRUMENT_CHARS],
                side=lc.direction,
                entry=lc.entry_timestamp,
                exit=lc.exit_timestamp,
                net_pnl=_fraction(lc.net_pnl, initial_capital),
            )
            for lc in worst
        ),
    )
