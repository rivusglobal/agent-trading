"""Backtest Result"""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import List, Optional

from rivus.core.backtesting.bar_snapshot import BarSnapshot
from rivus.core.contracts.portfolio import Trade
from rivus.core.trading.engine.fill.integrity_audit import FillIntegrityAudit
from rivus.core.trading.engine.fill.markout import (
    HorizonMarkoutSummary,
    MakerTakerSummary,
    MarkoutDiagnostics,
)
from rivus.core.trading.recording.recorded_stream import RecordedStream
from rivus.core.trading.recording.types import PortfolioSnapshotRow


@dataclass(frozen=True)
class BacktestResult:
    """Immutable backtest results."""

    # Raw data
    trades: List[Trade]
    portfolio_snapshots: RecordedStream[PortfolioSnapshotRow]

    # Initial state
    initial_capital: Decimal
    start_time: datetime
    end_time: datetime

    # Performance metrics
    total_pnl: Decimal
    total_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate: Optional[float]  # closed positions; see ``EngineResult.win_rate``
    num_trades: int

    # Optional timeline (populated when record_timeline=True)
    timeline: Optional[RecordedStream[BarSnapshot]] = None
    maker_taker_summary: Optional[MakerTakerSummary] = None
    markout_diagnostics: Optional[MarkoutDiagnostics] = None
    fill_integrity_audit: Optional[FillIntegrityAudit] = None

    @property
    def final_equity(self) -> Decimal:
        """Equity at the last recorded snapshot, or the initial capital (streams to the tail:
        ``RecordedStream`` has no random access).
        """
        equity = self.initial_capital
        for row in self.portfolio_snapshots:
            equity = row.portfolio.total_equity
        return equity

    @property
    def total_fees(self) -> Decimal:
        """Total fees paid across all trades."""
        return sum((trade.fees for trade in self.trades), Decimal("0"))

    @classmethod
    def from_engine_result(cls, result) -> "BacktestResult":
        """Create BacktestResult from a unified EngineResult."""
        return cls(
            trades=result.trades,
            portfolio_snapshots=result.portfolio_snapshots,
            initial_capital=result.initial_capital,
            start_time=result.start_time,
            end_time=result.end_time,
            total_pnl=result.total_pnl,
            total_return_pct=result.total_return_pct,
            sharpe_ratio=result.sharpe_ratio,
            max_drawdown_pct=result.max_drawdown_pct,
            win_rate=result.win_rate,
            num_trades=result.num_trades,
            timeline=result.timeline,
            maker_taker_summary=result.maker_taker_summary,
            markout_diagnostics=result.markout_diagnostics,
            fill_integrity_audit=result.fill_integrity_audit,
        )

    def format_summary(self, positions_block: Optional[str] = None) -> str:
        """Render one human-readable backtest report.

        The only win rate is the round-trip one from ``positions_block`` (without it a
        ``none`` line, never a misleading 0%/100%); the ``win_rate`` field is not rendered
        a second time. ``Execution`` shows the raw fill count.
        """
        if positions_block is None:
            positions_section = "Positions (round trips): none"
        else:
            positions_section = positions_block.rstrip("\n")

        s = f"""
Backtest Results
================
Period: {self.start_time} to {self.end_time}
Initial Capital: ${self.initial_capital:,.2f}
Final Equity: ${self.final_equity:,.2f}

Performance:
  Total P&L: ${self.total_pnl:,.2f} ({self.total_return_pct:.2f}%)
  Sharpe Ratio: {self.sharpe_ratio:.3f}
  Max Drawdown: {self.max_drawdown_pct:.2f}%

{positions_section}

Execution:
  Fills (executions): {self.num_trades}
  Total Fees: ${self.total_fees:,.2f}
"""
        mt = self.maker_taker_summary
        if mt is not None and mt.total_classified_fills > 0:
            s += (
                f"  Maker/Taker Fills: {mt.maker_fill_count} maker / {mt.taker_fill_count} taker\n"
                f"  Maker/Taker Fees: ${mt.maker_fees:,.2f} maker / ${mt.taker_fees:,.2f} taker\n"
            )
        mo = self.markout_diagnostics
        if mo is not None and mo.has_samples:
            s += (
                f"\nPost-Fill Markout ({mo.cadence}):\n"
                f"  1m (+60s): {_format_horizon_markout(mo.markout_1m)}\n"
                f"  3m (+180s): {_format_horizon_markout(mo.markout_3m)}\n"
                f"  5m (+300s): {_format_horizon_markout(mo.markout_5m)}\n"
            )
        if self.fill_integrity_audit is not None and self.fill_integrity_audit.has_violations:
            fia = self.fill_integrity_audit
            s += (
                "\nFill Integrity Audit: FAILED "
                f"(beat_bar_range={fia.fills_beating_bar_range}, "
                f"exceeded_volume={fia.bars_exceeding_volume}, "
                f"zero_volume={fia.zero_volume_fills}, "
                f"same_bar={fia.same_bar_decision_fills})\n"
            )
        if self.timeline is not None and not self.timeline.is_empty():
            s += f"\nTimeline: {len(self.timeline)} bars recorded"
        return s.strip()

    def __str__(self) -> str:
        """Summary without round-trip context; callers with it should use
        ``format_summary(positions_block=...)``.
        """
        return self.format_summary(None)


def _format_horizon_markout(summary: HorizonMarkoutSummary) -> str:
    if summary.sample_count == 0 or summary.mean_markout is None:
        return f"n/a (0/{summary.missing_count} sampled)"
    bps_part = (
        f" ({summary.mean_markout_bps:+.1f} bps)" if summary.mean_markout_bps is not None else ""
    )
    total = summary.sample_count + summary.missing_count
    return f"{summary.mean_markout:+.5f}{bps_part} [{summary.sample_count}/{total} fills]"
