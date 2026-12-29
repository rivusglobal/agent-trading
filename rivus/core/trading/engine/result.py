"""Engine Result"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple

from rivus.core.backtesting.bar_snapshot import BarSnapshot
from rivus.core.contracts.portfolio import Portfolio, Position, Trade
from rivus.core.research.analysis.trade.analyzer import TradeAnalyzer
from rivus.core.strategies.pipeline.constraint_resolver import ConstraintAdjustment
from rivus.core.trading.engine.contract.life_fidelity import ContractLifeFidelity
from rivus.core.trading.engine.fill.integrity_audit import FillIntegrityAudit
from rivus.core.trading.engine.fill.markout import (
    MakerTakerSummary,
    MarkoutDiagnostics,
    summarize_maker_taker,
)
from rivus.core.trading.engine.orders.lifecycle_counts import OrderLifecycleCounts
from rivus.core.trading.engine.orders.unresolved import UnresolvedPosition
from rivus.core.trading.engine.perp_funding import PerpFundingSummary
from rivus.core.trading.engine.portfolio.contributions import ContributionSummary
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule
from rivus.core.trading.recording.recorded_stream import RecordedStream
from rivus.core.trading.recording.types import PortfolioSnapshotRow, ScoreRow

if TYPE_CHECKING:
    from rivus.core.backtesting.benchmark_return import BenchmarkReturn
    from rivus.core.backtesting.beta_net_exposure import BetaNetExposure
    from rivus.core.backtesting.strategy_evaluation_diagnostics import EvaluationDiagnosticsLog
    from rivus.core.research.analysis.alpha.evaluator import AlphaEvalResult

# Calendar span required before trailing-3m strategy gates have a producer.
# Shorter runs omit the metrics so a set gate fails loud.
TRAILING_WINDOW_DAYS = 90


@dataclass(frozen=True)
class TrailingWindowMetrics:
    """Sharpe / return / max DD over the last ``TRAILING_WINDOW_DAYS`` of trading."""

    sharpe: float
    return_pct: float
    max_drawdown_pct: float


@dataclass(frozen=True)
class EngineResult:
    """Unified result from any engine run mode.

    After a checkpoint restore ``resolution_store_read_failures`` is a lower bound, never a total.
    """

    trades: List[Trade]
    # A lazy, re-iterable read handle -- never a per-bar list. Unlike
    # ``timeline`` this is never absent: every run records the stream, so the
    # empty case is an empty stream rather than ``None``.
    portfolio_snapshots: RecordedStream[PortfolioSnapshotRow]
    final_portfolio: Portfolio
    initial_capital: Decimal
    start_time: datetime
    end_time: datetime
    # Annualizes the snapshot-return Sharpe; from
    # ``sharpe_annualization.snapshot_periods_per_year`` (primary bar + venue
    # calendar). Required: there is no cadence that is right for every run.
    # None only when a calendar-bound intraday run recorded no trading-period
    # snapshot (no snapshot returns, so no Sharpe to annualize).
    snapshot_periods_per_year: Optional[float]
    # Non-flat positions captured immediately BEFORE the synthetic
    # settlement-close step runs in ``TradingEngine._finalize()``. That step
    # always force-flattens ``final_portfolio``, so ``final_portfolio`` can
    # never be used to detect a real end-of-window open-position violation
    # (independent backtest batch flat-at-boundary invariant) — this field
    # is the only reliable "organically flat vs. force-flattened" signal.
    open_positions_before_settlement: List[Position] = field(default_factory=list)
    # Positions the terminal sweep could not settle (standing order 13): left open at the last
    # mark, outside every realised-P&L claim. Empty means every end-of-run position settled.
    unresolved_positions: Tuple[UnresolvedPosition, ...] = ()
    # Held positions whose venue-resolution record was unusable at a sweep and so stayed open
    # (standing order 13): ``(instrument_id, error type)``, excluding those already listed in
    # ``unresolved_positions``. Reported in the run summary, never only logged.
    unusable_resolutions: Tuple[Tuple[str, str], ...] = ()
    # Venue-resolution store reads that raised a storage error and were stepped over
    # (standing order 13): ``(instrument_id, failed reads, last error type)``. Reported in
    # the run summary's skipped units, never only logged. Empty means no read failed.
    resolution_store_read_failures: Tuple[Tuple[str, int, str], ...] = ()
    # True when the engine was restored from a stateful checkpoint: earlier segments' failures
    # are not carried, so ``resolution_store_read_failures`` is a lower bound and the
    # summary must not state a total.
    resolution_store_read_failures_partial: bool = False
    # Traded markets whose life rests on the venue close (a label, never a gate). None means the
    # engine processed no bar, so there was no run to describe.
    contract_life_fidelity: Optional[ContractLifeFidelity] = None
    pending_orders_expired: int = 0
    pending_orders_filled: int = 0
    signals_generated: int = 0
    # Perp funding as its own P&L line,
    # already included in equity. None means the run did not charge funding,
    # which is a different fact from charged-and-zero.
    perp_funding: Optional[PerpFundingSummary] = None
    # A lazy, re-iterable read handle -- never a per-bar list. None
    # means the run recorded no timeline at all, which is a different fact from
    # a timeline that recorded zero bars; ``RecordedStream`` has no truth value,
    # so callers must say which they mean.
    timeline: Optional[RecordedStream[BarSnapshot]] = None
    # When set, metrics (Sharpe, max DD) exclude warmup snapshots before this date.
    # This prevents flat-equity warmup bars from inflating the Sharpe denominator.
    start_trading_date: Optional[datetime] = None
    # Close of the first bar that is not warmup; None when the run decided none.
    first_decided_time: Optional[datetime] = None
    # Lazy, re-iterable read handles. ``None`` means the run recorded
    # no signal history at all (``record_signal_history=False``); an empty
    # stream means it looked and found nothing. AC6 keeps those two facts
    # distinct, so neither field may be tested for truthiness.
    #
    # Rebalance rankings come only from strategies exposing
    # ``get_last_rebalance_rankings()`` (e.g. CSM) and are deduplicated to
    # actual rebalance bars; signal scores are recorded every non-warmup bar,
    # forward-filled, for ANY strategy.
    rebalance_rankings: Optional[RecordedStream[ScoreRow]] = None
    signal_scores: Optional[RecordedStream[ScoreRow]] = None
    mean_ic: Optional[float] = None
    alpha_eval: Optional["AlphaEvalResult"] = None
    # Informational beta-weighted net exposure,
    # attached by BacktestExecutor after the run. None: not computed or not
    # applicable (single-name universe, streaming run, never held a position).
    beta_net_exposure: Optional["BetaNetExposure"] = None
    # What the strategy reported per evaluation; set by a backtest, None elsewhere.
    strategy_diagnostics: Optional["EvaluationDiagnosticsLog"] = None
    # Informational buy-and-hold benchmark and beta to it, attached by BacktestExecutor.
    benchmark_return: Optional["BenchmarkReturn"] = None
    # Limits the strategy's constructor clamped during the run (clamp-and-warn,
    # never a rejection). Empty means nothing was adjusted; never absent.
    constraint_adjustments: Tuple[ConstraintAdjustment, ...] = ()
    # The per-market fee schedules a VENUE_SCHEDULE run priced its fills from,
    # ordered by condition id. Empty for every other fee model, and for a
    # VENUE_SCHEDULE run that filled nothing; never absent.
    fee_schedules_assumed: Tuple[VenueFeeSchedule, ...] = ()
    # How the run's MARKET and LIMIT orders ended (submitted / filled / expired / pending).
    order_lifecycle: OrderLifecycleCounts = OrderLifecycleCounts()
    # Fill attempts the simulated adapter declined on a thin flat bar, and fills it reduced
    # under the participation cap (stamped by the backtest engine; 0 for paper/live).
    fills_blocked_thin_flat_bar: int = 0
    fills_capped_by_participation: int = 0
    # Binary-instrument orders the simulated adapter declined: slippage took the price to the
    # payout bound (>= 1 buy / <= 0 sell), or the bar price itself was outside [0, 1].
    fills_declined_slip_to_payout_bound: int = 0
    fills_declined_binary_reference_out_of_range: int = 0
    # A-share runs only: MARKET fill attempts refused as limit-locked, by reason
    # (``limit_up_buy`` / ``limit_down_sell``). Empty when nothing was locked or the policy is off.
    a_share_limit_lock_skips: Dict[str, int] = field(default_factory=dict)
    # True when the run admitted orders against PreTradeLimits (always, since the limits
    # are default-on; kept so result summaries record it).
    limits_enforced: bool = False
    # The PreTradeLimits the run was admitted against (``PreTradeLimits.to_dict()``), stamped into
    # the result summary so the effective limits are on record, not only the enforced flag.
    effective_limits: Optional[Dict[str, Any]] = None
    # Deterministic post-fill 1m / 3m / 5m markout diagnostics across the run's fills.
    markout_diagnostics: Optional[MarkoutDiagnostics] = None
    # Simulated fill-integrity audit counters (bar OHLC bounds, bar volume, same-bar lookahead).
    # None for live/non-simulated runs.
    fill_integrity_audit: Optional[FillIntegrityAudit] = None
    # Recurring monthly contribution summary (total contributed, waiting cash, buy count, XIRR).
    # None when no monthly_contribution schedule was configured.
    contribution_summary: Optional[ContributionSummary] = None

    def __post_init__(self) -> None:
        if self.snapshot_periods_per_year is not None and not self.snapshot_periods_per_year > 0:
            raise ValueError(
                f"snapshot_periods_per_year must be positive, got "
                f"{self.snapshot_periods_per_year!r}"
            )

    def _annualization(self) -> float:
        """sqrt(periods per year); only reached when there are snapshot returns."""
        if self.snapshot_periods_per_year is None:
            raise ValueError(
                "snapshot returns exist but snapshot_periods_per_year is None "
                "(None is only valid for a run with no trading-period snapshot)"
            )
        return self.snapshot_periods_per_year**0.5

    @property
    def total_pnl(self) -> Decimal:
        if self.contribution_summary is not None:
            return (
                self.contribution_summary.ending_value - self.contribution_summary.total_contributed
            )
        return self.final_portfolio.total_equity - self.initial_capital

    @property
    def total_return_pct(self) -> float:
        if self.contribution_summary is not None:
            total_in = self.contribution_summary.total_contributed
            if total_in == 0:
                return 0.0
            return float(self.total_pnl / total_in * 100)
        if self.initial_capital == 0:
            return 0.0
        return float(self.total_pnl / self.initial_capital * 100)

    @property
    def num_trades(self) -> int:
        return len(self.trades)

    def trading_snapshots(self) -> Iterator[PortfolioSnapshotRow]:
        """Yield snapshots filtered to the trading period (excluding warmup).

        A generator, not a list: both callers below consume it exactly once and
        in order, so materializing would reintroduce the O(bars) residency
        ``RecordedStream`` exists to remove.
        """
        for row in self.portfolio_snapshots:
            if self.start_trading_date is None or row.timestamp >= self.start_trading_date:
                yield row

    @property
    def sharpe_ratio(self) -> float:
        """Annualized Sharpe over snapshot-to-snapshot returns (x
        sqrt(snapshot_periods_per_year)).
        Single-pass Welford with POPULATION variance (divide by n, not n-1).
        """
        count = 0
        mean = 0.0
        m2 = 0.0
        prev_equity: Optional[Decimal] = None

        for row in self.trading_snapshots():
            equity = row.portfolio.total_equity
            if prev_equity is not None and prev_equity != 0:
                ret = float((equity - prev_equity) / prev_equity)
                count += 1
                delta = ret - mean
                mean += delta / count
                m2 += delta * (ret - mean)
            prev_equity = equity

        if count == 0:
            return 0.0

        std_return = (m2 / count) ** 0.5
        if std_return == 0:
            return 0.0

        return (mean / std_return) * self._annualization()

    @property
    def max_drawdown_pct(self) -> float:
        if self.contribution_summary is not None:
            return self.contribution_summary.time_weighted_max_drawdown_pct
        peak = self.initial_capital
        max_dd = Decimal("0")

        for row in self.trading_snapshots():
            equity = row.portfolio.total_equity
            if equity > peak:
                peak = equity
            if peak > 0:
                dd = (peak - equity) / peak
                if dd > max_dd:
                    max_dd = dd

        return float(max_dd * 100)

    def trailing_window_metrics(
        self, *, days: int = TRAILING_WINDOW_DAYS
    ) -> Optional[TrailingWindowMetrics]:
        """Metrics on the last ``days`` calendar days of trading snapshots.

        Returns ``None`` when the trading span is shorter than ``days`` so a
        set ``min_recent_3m_*`` / ``max_recent_3m_*`` gate cannot silently
        compare a shorter window. Sharpe uses the same Welford +
        ``sqrt(snapshot_periods_per_year)`` annualization as :attr:`sharpe_ratio`. Drawdown
        high-water mark resets at the first equity inside the window.
        """
        if days <= 0:
            raise ValueError(f"trailing window days must be positive, got {days}")

        span = self._trading_span()
        if span is None:
            return None
        first_ts, last_ts = span
        if last_ts - first_ts < timedelta(days=days):
            return None

        cutoff = last_ts - timedelta(days=days)
        first_equity: Optional[Decimal] = None
        last_equity: Optional[Decimal] = None
        peak = Decimal("0")
        max_dd = Decimal("0")
        count = 0
        mean = 0.0
        m2 = 0.0
        prev_equity: Optional[Decimal] = None

        for row in self.trading_snapshots():
            if row.timestamp < cutoff:
                continue
            equity = row.portfolio.total_equity
            if first_equity is None:
                first_equity = equity
                peak = equity
            last_equity = equity
            peak = max(peak, equity)
            if peak > 0:
                max_dd = max(max_dd, (peak - equity) / peak)
            if prev_equity is not None and prev_equity != 0:
                ret = float((equity - prev_equity) / prev_equity)
                count += 1
                delta = ret - mean
                mean += delta / count
                m2 += delta * (ret - mean)
            prev_equity = equity

        if first_equity is None or last_equity is None or first_equity == 0:
            return None

        if count == 0:
            sharpe = 0.0
        else:
            std_return = (m2 / count) ** 0.5
            sharpe = 0.0 if std_return == 0 else (mean / std_return) * self._annualization()

        return TrailingWindowMetrics(
            sharpe=sharpe,
            return_pct=float((last_equity - first_equity) / first_equity * 100),
            max_drawdown_pct=float(max_dd * 100),
        )

    def _trading_span(self) -> Optional[Tuple[datetime, datetime]]:
        """First and last trading-snapshot timestamps, or ``None`` with no trading snapshot."""
        first_ts: Optional[datetime] = None
        last_ts: Optional[datetime] = None
        for row in self.trading_snapshots():
            if first_ts is None:
                first_ts = row.timestamp
            last_ts = row.timestamp
        if first_ts is None or last_ts is None:
            return None
        return first_ts, last_ts

    @property
    def win_rate(self) -> Optional[float]:
        """Percent of closed positions that made money after fees, not of fills; None when
        nothing closed. Same units as ``TradeAnalyzer``, which defines a closed position.

        Funding payments are not counted. Positions still open at the end of a backtest are
        marked closed there and are counted."""
        summary = TradeAnalyzer().analyze(self.trades, self.initial_capital).summary
        return summary.win_rate if summary.total_trades else None

    @property
    def total_fees(self) -> Decimal:
        return sum((t.fees for t in self.trades), Decimal("0"))

    @property
    def maker_taker_summary(self) -> MakerTakerSummary:
        """Maker vs taker fill counts, notional, and fee split across ``self.trades``."""
        return summarize_maker_taker(self.trades)

    @property
    def maker_fees(self) -> Decimal:
        return self.maker_taker_summary.maker_fees

    @property
    def taker_fees(self) -> Decimal:
        return self.maker_taker_summary.taker_fees
