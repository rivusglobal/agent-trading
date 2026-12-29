"""TradingEngine methods moved verbatim from ``trading_engine.py``: engine_finalize."""

import logging
from datetime import datetime, timezone
from decimal import Decimal
from typing import (
    List,
    Optional,
    Tuple,
)

from rivus.core.backtesting.bar_snapshot import BarSnapshot
from rivus.core.backtesting.run.timeline import TIMELINE_ROW_GROUP_SNAPSHOTS
from rivus.core.contracts.portfolio import Position
from rivus.core.market_data import paths as market_paths
from rivus.core.market_data.bars.bar_builder import (
    Frequency,
)
from rivus.core.strategies.pipeline.constraint_resolver import (
    collect_constraint_adjustments,
)
from rivus.core.trading.engine.orders.unresolved import UnresolvedPosition
from rivus.core.trading.engine.portfolio.contributions import (
    MIN_MONTHLY_CONTRIBUTION_CASH,
    ContributionSummary,
    compute_xirr_pct,
)
from rivus.core.trading.engine.result import EngineResult
from rivus.core.trading.engine.settlement import _END_OF_BACKTEST_SETTLEMENT
from rivus.core.trading.engine.sharpe_annualization import (
    snapshot_periods_per_year,
)
from rivus.core.trading.engine.trading_engine_state import TradingEngineState
from rivus.core.trading.recording.timeline_promoter import promote_timeline
from rivus.core.trading.recording.types import PortfolioSnapshotRow, RecordedStreamKind

logger = logging.getLogger(__name__)


class EngineFinalize(TradingEngineState):
    def _record_terminal_timeline_row(self) -> None:
        """Append the post-settlement equity point to the timeline.

        One extra row, appended only when settlement changed the book: same timestamp as the last
        bar, ``bar_index`` one past it (so ``from_parquet``'s by-index reconstruction does not merge
        it into the last bar). Settlement trades stay out of ``trades_filled``: they live in
        ``EngineResult.trades`` / round trips. Called inside ``_finalize``'s ``is_closed`` guard, so
        exactly once.
        """
        last = self._last_timeline_snapshot
        if not self._config.record_timeline or last is None:
            return
        portfolio = self._tracker.portfolio
        if (
            portfolio.total_equity == last.equity
            and portfolio.positions == last.portfolio.positions
        ):
            return
        self._recorder.record_timeline(
            BarSnapshot(
                timestamp=last.timestamp,
                bar_index=last.bar_index + 1,
                bar=last.bar,
                signals_generated=[],
                signals_suppressed=[],
                suppression_reasons=[],
                trades_filled=[],
                pending_orders=[],
                orders_expired=[],
                portfolio=portfolio,
                equity=portfolio.total_equity,
                is_warmup=last.is_warmup,
            )
        )

    def _finalize(self) -> EngineResult:
        """Finalize and return results."""
        # Resolved before any side effect below: an empty or mixed-calendar
        # universe raises here, not after the recorder is closed and the
        # timeline promoted.
        self._note_universe_calendars()
        sharpe_periods_per_year = snapshot_periods_per_year(
            Frequency(self._config.primary_frequency),
            self._universe_calendars,
            self._trading_snapshots,
            self._trading_session_days,
        )
        self._flush_hold_evaluations()
        self._flush_paused_evaluations()
        # Expire remaining pending orders and notify the adapter (see
        # fill_semantics.md) — a GTC MARKET order or protective STOP force-cleared
        # here still needs venue release, not just local eviction.
        expired_orders = [e.order for e in self._exchange.expire_all()]
        self._cancel_expired_orders(expired_orders)

        # Final mark-to-market
        open_positions_before_settlement: List[Position] = []
        unresolved_positions: Tuple[UnresolvedPosition, ...] = ()
        cash_before_settlement = self._tracker.cash
        equity_before_settlement = self._tracker.equity
        if self._end_time:
            prices = self._get_latest_prices()
            self._tracker.mark_to_market(prices, self._end_time)
            cash_before_settlement = self._tracker.cash
            equity_before_settlement = self._tracker.equity

            # Terminal closes are fills on the last primary bar. Restore the
            # caller's index so a re-entrant finalize cannot clear a bar step
            # that is still recording.
            previous_fill_bar_index = self._fill_bar_index
            self._fill_bar_index = self._bars_processed - 1 if self._bars_processed else None
            try:
                # Exception: an independent child may redeem a position
                # only when there is proof of a real 0/1 outcome at or before its
                # configured exclusive endpoint. Future and unresolved positions
                # intentionally remain open for the flat-at-boundary snapshot.
                self._record_independent_batch_boundary_settlement_closes()

                # Snapshot non-flat positions BEFORE the synthetic settlement
                # close below force-flattens the portfolio. This is
                # the only reliable signal for an independent backtest batch's
                # flat-at-boundary invariant — ``final_portfolio`` is always flat
                # by construction after the settlement step and cannot be used
                # to distinguish "organically flat" from "force-flattened".
                open_positions_before_settlement = [
                    position
                    for position in self._tracker.portfolio.positions.values()
                    if not position.is_flat
                ]

                # Record a synthetic closing Trade for every open
                # position at backtest end. This realizes the unrealized P&L into a
                # CLOSED trade so held-to-settlement positions appear as round-trips
                # (no longer silently dropped by the trade analyzer) and round-trip
                # P&L matches the equity curve. total_equity is UNCHANGED for a
                # converged binary payout (fees = 0): cash rises by the
                # position notional, the position is removed (pure accounting
                # identity). Any other mark close is a liquidation and lowers
                # total_equity by its fees_bps fee. Recorded BEFORE the final snapshot so the
                # snapshot reflects flat positions + realized cash. Paper/live are
                # already flat at _finalize → this loop is a no-op.
                unresolved_positions = self._record_settlement_closes(prices)
            finally:
                self._fill_bar_index = previous_fill_bar_index

            # Final snapshot, recorded exactly once. ``_finalize`` is
            # re-entrant on purpose -- ``get_result()`` calls it, and callers
            # do so more than once -- and until the recorder redesign the terminal snapshot
            # was appended again on every re-entry, silently duplicating the
            # last equity point and perturbing Sharpe and max drawdown. The
            # recorder's closed flag is the run's own "writes are over" signal,
            # so the guard is that fact rather than a second copy of it.
            # Not counted by ``_note_snapshot_for_sharpe``: the annualization was
            # fixed at the top of ``_finalize``; at most one period of drift, intraday only.
            if not self._recorder.is_closed:
                self._recorder.record_portfolio_snapshot(
                    PortfolioSnapshotRow(
                        timestamp=self._end_time, portfolio=self._tracker.portfolio
                    )
                )
                self._last_snapshot_time = self._end_time
                self._record_terminal_timeline_row()

        # Drain and close every sink. This is the last write of the run: after
        # it the spilled Parquet files have footers and can be read back.
        streams = self._recorder.close()
        timeline = streams[RecordedStreamKind.TIMELINE] if self._config.record_timeline else None

        # Auto-save timeline to Parquet if configured. Promotion RE-ENCODES the
        # four published files one chunk at a time from the recorded snapshots
        #: the spill's schema is a private, lossless one, so there is
        # nothing to copy — and it shares the row-group writer with
        # ``BacktestTimeline.to_parquet``, which is what keeps the published
        # artifact byte-identical to what it has always been.
        # ``is_empty()`` is load-bearing, not defensive: the old guard was
        # ``if self._timeline and ...``, and ``BacktestTimeline``'s truthiness
        # was ``len() > 0``, so a run that recorded zero bars never published
        # and never called ``get_storage_backend()`` (which raises without
        # ``S3_BUCKET``). Spelling it out keeps that behavior exactly while
        # making "empty" and "absent" separately visible.
        if timeline is not None and not timeline.is_empty() and self._config.timeline_output_path:
            promote_timeline(
                timeline,
                self._config.timeline_output_path,
                backend=market_paths.get_storage_backend(),
                chunk_rows=TIMELINE_ROW_GROUP_SNAPSHOTS,
                order_tables=self._config.record_order_tables,
            )

        now = datetime.now(timezone.utc)

        contribution_summary = self._build_contribution_summary(
            cash_before_settlement=cash_before_settlement,
            equity_before_settlement=equity_before_settlement,
            end_time=self._end_time or now,
        )

        book = self._exchange.snapshot()
        return EngineResult(
            a_share_limit_lock_skips=(
                {} if self._a_share_policy is None else dict(self._a_share_policy.limit_lock_skips)
            ),
            trades=list(self._trades),
            portfolio_snapshots=streams[RecordedStreamKind.PORTFOLIO_SNAPSHOTS],
            final_portfolio=self._tracker.portfolio,
            initial_capital=self._config.initial_capital,
            start_time=self._start_time or now,
            first_decided_time=self._first_decided_time,
            end_time=self._end_time or now,
            snapshot_periods_per_year=sharpe_periods_per_year,
            start_trading_date=self._config.start_trading_date,
            pending_orders_expired=book.skipped_limit_orders + book.skipped_stop_orders,
            pending_orders_filled=(
                book.limit_order_fills + book.stop_order_fills + book.market_order_fills
            ),
            signals_generated=self._signals_generated,
            perp_funding=None if self._perp_funding is None else self._perp_funding.summary(),
            timeline=timeline,
            # None means "this run did not record signal history at all", which
            # AC6 requires stay distinguishable from "recorded, zero rows". The
            # old ``list(...) or None`` conflated the two, so a strategy that
            # produced no scores was indistinguishable from a run configured
            # not to look.
            rebalance_rankings=(
                streams[RecordedStreamKind.REBALANCE_RANKINGS]
                if self._config.record_signal_history
                else None
            ),
            signal_scores=(
                streams[RecordedStreamKind.SIGNAL_SCORES]
                if self._config.record_signal_history
                else None
            ),
            open_positions_before_settlement=open_positions_before_settlement,
            unresolved_positions=unresolved_positions,
            contract_life_fidelity=(
                None if self._end_time is None else self._contract_life_fidelity(self._end_time)
            ),
            unusable_resolutions=self._unusable_resolutions_for_result(unresolved_positions),
            resolution_store_read_failures_partial=self._resolution_read_failures_partial,
            resolution_store_read_failures=tuple(
                (instrument_id, count, error_type)
                for instrument_id, (count, error_type) in sorted(
                    self._resolution_store_read_failures.items()
                )
            ),
            constraint_adjustments=(
                collect_constraint_adjustments(self._strategy)
                + tuple(self._limit_adjustments.values())
                + book.cash_refusals
            ),
            limits_enforced=True,
            effective_limits=self._config.limits.to_dict(),
            order_lifecycle=book.order_lifecycle,
            markout_diagnostics=self._markout_tracker.summary(),
            fill_integrity_audit=(
                self._fill_integrity_auditor.snapshot() if self._adapter.is_simulated else None
            ),
            contribution_summary=contribution_summary,
        )

    def _build_contribution_summary(
        self,
        *,
        cash_before_settlement: Decimal,
        equity_before_settlement: Decimal,
        end_time: datetime,
    ) -> Optional[ContributionSummary]:
        monthly = self._config.monthly_contribution
        if monthly is None:
            return None
        contributions = self._tracker.contributions
        inflows: List[Tuple[datetime, Decimal]] = []
        if self._config.initial_capital > 0:
            seed_ts = self._first_decided_time or self._start_time or end_time
            inflows.append((seed_ts, self._config.initial_capital))
        inflows.extend((entry.timestamp, entry.amount) for entry in contributions)
        avg_waiting = (
            self._idle_cash_sum / Decimal(self._idle_cash_steps)
            if self._idle_cash_steps > 0
            else Decimal("0")
        )
        num_buys = sum(
            1
            for trade in self._trades
            if trade.quantity > 0 and trade.reason != _END_OF_BACKTEST_SETTLEMENT
        )
        mwr_pct = compute_xirr_pct(inflows, equity_before_settlement, end_time)
        ordered_points = tuple(
            point for _, point in sorted(self._monthly_points.items(), key=lambda kv: kv[0])
        )
        return ContributionSummary(
            monthly_contribution=monthly,
            total_contributed=self._tracker.total_contributed,
            ending_value=equity_before_settlement,
            cash_remaining=(
                Decimal("0")
                if cash_before_settlement < MIN_MONTHLY_CONTRIBUTION_CASH
                else cash_before_settlement
            ),
            max_cash_waiting=self._max_idle_cash,
            max_cash_waiting_date=self._max_idle_cash_date,
            avg_cash_waiting=avg_waiting,
            num_buys=num_buys,
            money_weighted_return_pct=mwr_pct,
            time_weighted_max_drawdown_pct=self._tw_max_dd * 100.0,
            contributions=contributions,
            monthly_points=ordered_points,
        )
