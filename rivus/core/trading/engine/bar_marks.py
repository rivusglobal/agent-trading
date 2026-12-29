"""TradingEngine methods moved verbatim from ``trading_engine.py``: bar_marks."""

import bisect
import logging
from datetime import datetime
from decimal import Decimal
from functools import partial
from typing import (
    Dict,
    List,
    Optional,
    Sequence,
)

from rivus.core.backtesting.lazy_market_bars import LazyMarketBars
from rivus.core.backtesting.market_context import (
    LAZY_EXECUTION_FEEDBACK,
    ExecutionFeedbackSnapshot,
    ExecutionFillSnapshot,
    ExecutionOrderStatusSnapshot,
    ExecutionPendingOrderSnapshot,
    MarketContext,
)
from rivus.core.backtesting.retention_ledger import RetentionLedger
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Trade
from rivus.core.contracts.signal import Signal, SignalOrderType
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.bars.bar_builder import (
    Bar,
    Frequency,
    bar_end_instant,
)
from rivus.core.market_data.catalog.canonical import EQUITY_INSTRUMENT_PREFIXES
from rivus.core.trading.engine.config import VALID_FREQUENCIES
from rivus.core.trading.engine.constant import (
    ENGINE_MARKS_MAX_COUNT,
    ENGINE_MARKS_MAX_POSITIONS,
)
from rivus.core.trading.engine.held_mark import HeldMark
from rivus.core.trading.engine.mark_snapshot import EngineMarkSnapshot
from rivus.core.trading.engine.market.mark_types import MarkSource
from rivus.core.trading.engine.settlement import (
    _as_utc,
)
from rivus.core.trading.engine.trading_engine_state import TradingEngineState

logger = logging.getLogger(__name__)

_EXECUTION_FEEDBACK_RECENT_FILL_LIMIT = 100


def _materialize_execution_feedback(
    open_orders: Sequence[PendingOrder],
    recent_trades: Sequence[Trade],
) -> ExecutionFeedbackSnapshot:
    """Materialize the immutable execution read model from frozen order/trade snapshots."""
    pending_orders = tuple(
        ExecutionPendingOrderSnapshot(
            order_id=order.order_id,
            signal_id=order.signal.signal_id,
            strategy_id=order.signal.strategy_id,
            instrument_id=order.instrument_id,
            quantity=order.quantity,
            order_type=(
                order.order_type.value
                if isinstance(order.order_type, SignalOrderType)
                else str(order.order_type)
            ),
            created_bar_timestamp=order.created_bar_timestamp,
            price=order.limit_price,
            trigger_price=order.trigger_price,
            ttl_bars=order.ttl_bars,
            bars_elapsed=order.bars_elapsed,
            reduce_only=order.reduce_only,
            reason=order.signal.reason,
        )
        for order in open_orders
    )
    recent_fills = tuple(
        ExecutionFillSnapshot(
            trade_id=trade.trade_id,
            instrument_id=trade.instrument_id,
            timestamp=trade.timestamp,
            quantity=trade.quantity,
            price=trade.price,
            fees=trade.fees,
            fill_type=trade.fill_type,
            requested_price=trade.requested_price,
            slippage_bps=trade.slippage_bps,
            fill_proportion=trade.fill_proportion,
            reason=trade.reason,
        )
        for trade in recent_trades
    )
    pending_statuses = tuple(
        ExecutionOrderStatusSnapshot(
            order_id=order.order_id,
            instrument_id=order.instrument_id,
            status="pending",
            timestamp=order.created_bar_timestamp,
            order_type=(
                order.order_type.value
                if isinstance(order.order_type, SignalOrderType)
                else str(order.order_type)
            ),
            quantity=order.quantity,
            reason=order.signal.reason,
        )
        for order in open_orders
    )
    fill_statuses = tuple(
        ExecutionOrderStatusSnapshot(
            order_id=trade.trade_id,
            instrument_id=trade.instrument_id,
            status="filled",
            timestamp=trade.timestamp,
            order_type=trade.fill_type,
            quantity=trade.quantity,
            trade_id=trade.trade_id,
            reason=trade.reason,
        )
        for trade in recent_trades
    )
    return ExecutionFeedbackSnapshot(
        pending_orders=pending_orders,
        recent_fills=recent_fills,
        order_statuses=pending_statuses + fill_statuses,
    )


class EngineBarMarks(TradingEngineState):
    def _store_bar(self, bar: Bar) -> None:
        """Store a bar in historical data at the bar's own cadence.

        Used by callers that always hold a frequency-bearing
        ``rivus.core.market_data.bars.bar_builder.Bar`` (paper/live reference bars stored
        outside the primary strategy-evaluation path). Primary bars go
        through ``process_step`` -> ``_store_bar_at_frequency``, which
        resolves frequency from engine config instead, because primary
        bars may be plain ``market_data_client.Bar`` objects with no
        ``.frequency`` field (historical/backtest replay).
        """
        self._store_bar_at_frequency(bar, bar.frequency.value)

    def _warn_unknown_prefix(self, instrument_id: str) -> None:
        """Warn once per prefix that is neither a venue's nor an equity's: nothing can then say
        whether it settles at 0 or 1, so it is sized as an ordinary asset."""
        prefix = instrument_id.partition(":")[0]
        if any(seen.partition(":")[0] == prefix for seen in self._historical_bars):
            return
        known = require_venue_descriptors().declared_prefixes() | EQUITY_INSTRUMENT_PREFIXES
        if prefix.lower() not in known:
            logger.warning(
                "unknown instrument prefix %r (%s): sized as an ordinary asset. If it settles "
                "at 0 or 1, register a venue descriptor listing it in binary_settlement_prefixes.",
                prefix,
                instrument_id,
            )

    def _store_bar_at_frequency(self, bar: Bar, freq: str) -> None:
        """Store a bar in historical data at an explicitly-resolved frequency."""
        instrument_id = bar.instrument_id

        inst_bars = self._historical_bars.get(instrument_id)
        if inst_bars is None:
            self._warn_unknown_prefix(instrument_id)
            inst_bars = {}
            self._historical_bars[instrument_id] = inst_bars
            # New instrument key — invalidate the full-instruments cache. Only
            # a new-KEY insert needs this; appending to an existing instrument's
            # per-frequency bar list below does not change the key set.
            self._instrument_universe_version += 1
        inst_ts = self._bar_timestamps.get(instrument_id)
        if inst_ts is None:
            inst_ts = {}
            self._bar_timestamps[instrument_id] = inst_ts

        bars_list = inst_bars.get(freq)
        if bars_list is None:
            bars_list = []
            inst_bars[freq] = bars_list
        ts_list = inst_ts.get(freq)
        if ts_list is None:
            ts_list = []
            inst_ts[freq] = ts_list

        bars_list.append(bar)
        self._bar_store_version += 1
        if bar.volume > 0 and instrument_id in self._life_extended_ids:
            self._last_volume_bar[instrument_id] = max(
                bar.timestamp, self._last_volume_bar.get(instrument_id, bar.timestamp)
            )
        # The parallel index stores end/actionable instants (start-aligned
        # bars): as-of and lookback cuts compare against end_ts, so a bar is
        # only visible once its interval has completed — no lookahead.
        ts_list.append(bar.end_ts if type(bar) is Bar else bar_end_instant(bar, Frequency(freq)))

        # Trim to the effective per-frequency read cap, not the raw
        # max_historical_bars scalar: a strategy declaring deeper warmup for
        # this frequency must not have its own history trimmed out from under
        # it before the read cap ever gets a chance to serve it. A frequency
        # absent from the map (should not happen — the map is built from
        # ``self._config.frequencies``, the same allowlist every stored frequency
        # belongs to. Indexed directly rather than defaulted: a missing key means
        # that invariant is broken, and silently reverting to the plain ceiling
        # would resurrect exactly the truncation the per-frequency cap closes. Fail loudly.
        max_bars = self._effective_read_cap_by_frequency[freq]
        if len(bars_list) > max_bars * 2:
            inst_bars[freq] = bars_list[-max_bars:]
            inst_ts[freq] = ts_list[-max_bars:]

    def _frequency_probe_order(self) -> List[str]:
        """Frequencies to probe for a price, primary first then all valid ones.

        The primary frequency is tried first so sub-minute event-driven
        contracts (e.g. ``"15s"`` NBA moneyline bars) resolve a price even
        when they are the only cadence present. The remaining valid
        frequencies cover the common crypto cadences. Deduped so the primary
        frequency is not probed twice. Shared by ``_get_latest_prices``,
        ``_get_held_prices``, and ``_get_execution_price`` so they stay in sync automatically.

        The order depends only on the immutable config primary frequency and the
        module-level ``VALID_FREQUENCIES``, so it is computed once and cached.
        """
        cached = self._frequency_probe_order_cache
        if cached is not None:
            return cached
        order: List[str] = []
        seen: set[str] = set()
        for freq in (self._config.primary_frequency, *VALID_FREQUENCIES):
            if freq in seen:
                continue
            seen.add(freq)
            order.append(freq)
        self._frequency_probe_order_cache = order
        return order

    def _get_latest_prices(self) -> Dict[str, Decimal]:
        """Get latest prices for ALL instruments from bar history.

        Used by the once-per-run final-settlement mark-to-market (``_finalize``).
        The per-bar hot path uses ``_get_held_prices`` instead — see its docstring
        for why the two produce the same marks for held instruments. Held instruments with no
        stored bar are marked from the live book mid under the same condition as
        ``_get_held_prices``.
        """
        prices: Dict[str, Decimal] = {}
        probe_order = self._frequency_probe_order()
        for instrument_id, freq_bars in self._historical_bars.items():
            if instrument_id in self._basis_mismatched_instruments:
                continue
            # Try frequencies primary-first, then finest to coarsest.
            for freq in probe_order:
                if freq in freq_bars and freq_bars[freq]:
                    prices[instrument_id] = Decimal(str(freq_bars[freq][-1].close))
                    break
        self._mark_unbarred_held_from_book(prices)
        return prices

    def _get_held_prices(self) -> Dict[str, Decimal]:
        """Latest bar prices for CURRENTLY-HELD instruments only."""
        prices: Dict[str, Decimal] = {}
        probe_order = self._frequency_probe_order()
        for instrument_id in self._tracker.held_instrument_ids():
            if instrument_id in self._basis_mismatched_instruments:
                continue
            freq_bars = self._historical_bars.get(instrument_id)
            if freq_bars is None:
                continue
            for freq in probe_order:
                if freq in freq_bars and freq_bars[freq]:
                    prices[instrument_id] = Decimal(str(freq_bars[freq][-1].close))
                    break
        self._mark_unbarred_held_from_book(prices)
        return prices

    def held_mark_snapshot(self) -> EngineMarkSnapshot:
        """Where each held position's mark would come from now, plus the unpriced-skip total.

         Read-only and uncounted: it repeats ``_get_held_prices``' lookup order (stored bar, then
         the live book mid when a reader is installed, else unpriced) without recording a skip.
        A naive stored timestamp is read as UTC, the engine's clock, so one cannot
         drop the whole summary at the parent. The unpriced total saturates at the published
         cap. Call it under the engine state lock.
        """
        probe_order = self._frequency_probe_order()
        marks: list[HeldMark] = []
        for instrument_id in self._tracker.held_instrument_ids():
            bar = None
            for freq in probe_order:
                freq_bars = self._historical_bars.get(instrument_id, {})
                if freq_bars.get(freq):
                    bar = freq_bars[freq][-1]
                    break
            if bar is not None:
                marks.append(HeldMark(instrument_id, MarkSource.STORED_BAR, _as_utc(bar.timestamp)))
            elif self._book_quote is not None and self._book_mid_price(instrument_id) is not None:
                book_time = self._current_books[instrument_id].timestamp
                marks.append(HeldMark(instrument_id, MarkSource.BOOK_MID, _as_utc(book_time)))
            else:
                marks.append(HeldMark(instrument_id, MarkSource.UNPRICED, None))
        marks.sort(key=lambda mark: (mark.source is not MarkSource.UNPRICED, mark.instrument_id))
        return EngineMarkSnapshot(
            held_count=len(marks),
            marks=tuple(marks[:ENGINE_MARKS_MAX_POSITIONS]),
            unpriced_skips=min(self._unpriced_skips, ENGINE_MARKS_MAX_COUNT),
        )

    def _mark_unbarred_held_from_book(self, prices: Dict[str, Decimal]) -> None:
        """Price each held instrument that has no stored bar from the live book mid.

        Only an engine with a book-quote reader (paper realtime) does this: a backtest, eval or
        live engine keeps its bar-only marks. A held instrument with neither bar nor quote is
        left out of ``prices`` and counted as a skip. A bar-less held instrument of a strategy
        that uses protective exits and has no armed state is reported as stop-less. The book mid
        carries no freshness bound (paper only).
        """
        if self._book_quote is None:
            return
        for instrument_id in self._tracker.held_instrument_ids():
            if instrument_id in prices:
                continue
            if self._protective_exit_participating and not self._protective_exit.has_state(
                instrument_id
            ):
                self._flag_unguarded_quote_only(instrument_id)
            mid = self._book_mid_price(instrument_id)
            if mid is None:
                self._record_unpriced_skip(instrument_id, "mark_to_market")
            else:
                prices[instrument_id] = Decimal(str(mid))

    def _record_unpriced_skip(self, instrument_id: str, site: str) -> None:
        """Count and log one instrument skipped this step for want of any price.

        Price lookup order: stored bar, live book quote, then this skip.
        """
        if self._unpriced_step != self._bars_processed:
            self._unpriced_step = self._bars_processed
            self._unpriced_seen = set()
        if instrument_id in self._unpriced_seen:
            return
        self._unpriced_seen.add(instrument_id)
        self._unpriced_skips += 1
        logger.warning(
            "instrument_unpriced_skipped",
            extra={
                "instrument_id": instrument_id,
                "site": site,
                "unpriced_skips": self._unpriced_skips,
            },
        )

    def _flag_unguarded_quote_only(self, instrument_id: str) -> None:
        """ERROR once per instrument: a held, bar-less position has no OHLC to arm a stop from."""
        if instrument_id in self._unguarded_quote_only:
            return
        self._unguarded_quote_only.add(instrument_id)
        logger.error(
            "quote_only_position_without_protective_stop",
            extra={"instrument_id": instrument_id},
        )

    def _prior_sealed_bar(self, instrument_id: str, before_timestamp: datetime) -> Optional[Bar]:
        """Most-recently-stored sealed bar strictly before ``before_timestamp``.

        Used as the causal reference bar for execution-policy pricing when
        evaluating pending orders on the execution bar ending at ``before_timestamp``,
        so limit pricing never sees the execution bar's own OHLC.
        """
        freq_bars = self._historical_bars.get(instrument_id)
        freq_timestamps = self._bar_timestamps.get(instrument_id)
        if not freq_bars or not freq_timestamps:
            return None
        primary = self._config.primary_frequency
        primary_bars = freq_bars.get(primary)
        primary_ts = freq_timestamps.get(primary)
        if primary_bars and primary_ts:
            idx = bisect.bisect_left(primary_ts, before_timestamp) - 1
            if idx >= 0:
                return primary_bars[idx]
        best: Optional[Bar] = None
        best_end: Optional[datetime] = None
        for freq, bars in freq_bars.items():
            timestamps = freq_timestamps.get(freq)
            if not bars or not timestamps:
                continue
            idx = bisect.bisect_left(timestamps, before_timestamp) - 1
            if idx < 0:
                continue
            candidate_end = timestamps[idx]
            if best_end is None or candidate_end > best_end:
                best_end = candidate_end
                best = bars[idx]
        return best

    def _latest_bar_or_none(self, instrument_id: str, timestamp: datetime) -> Optional[Bar]:
        """Most-recently-stored bar for ``instrument_id`` as of ``timestamp``.

        Returns ``None`` instead of raising, so the realtime protective-exit loop tolerates history
        evicted after settlement.
        """
        freq_bars = self._historical_bars.get(instrument_id)
        freq_timestamps = self._bar_timestamps.get(instrument_id)
        best: Optional[Bar] = None
        if freq_bars and freq_timestamps:
            for freq, bars in freq_bars.items():
                timestamps = freq_timestamps.get(freq)
                if not bars or not timestamps:
                    continue
                idx = bisect.bisect_right(timestamps, timestamp) - 1
                if idx < 0:
                    continue
                candidate = bars[idx]
                if best is None or candidate.timestamp > best.timestamp:
                    best = candidate
        return best

    def _bar_as_of(self, instrument_id: str, timestamp: datetime) -> Bar:
        """Instrument's most recent stored bar with end instant <= ``timestamp``, across every
        frequency.

        Do NOT reuse the ``_frequency_probe_order`` precedent (``freq_bars[freq][-1]``): backtests
        pre-seed reference series at non-primary frequencies, so the last element is the end of the
        whole run (lookahead). Each frequency's end-instant index is bisected and the max taken.

        Raises ``RuntimeError`` if none qualifies (an invariant violation; never substituted).
        """
        freq_bars = self._historical_bars.get(instrument_id)
        best = self._latest_bar_or_none(instrument_id, timestamp)
        if best is None:
            raise RuntimeError(
                f"No stored bar found for instrument {instrument_id!r} as of "
                f"{timestamp!r} (checked frequencies: "
                f"{sorted((freq_bars or {}).keys())})"
            )
        return best

    def _book_mid_price(self, instrument_id: str) -> Optional[float]:
        """Return the current order-book mid for ``instrument_id`` from engine state.

        Reads the engine-internal ``_current_books`` (not any strategy-facing
        context). Mirrors ``MarketContext.get_mid_price`` exactly: a valid two-sided
        book's ``(best_bid + best_ask) / 2``; ``None`` when the book is missing,
        invalid, or one-sided.
        """
        book = self._current_books.get(instrument_id)
        if not book or not book.is_valid:
            return None
        if not book.bids or not book.asks:
            return None
        best_bid = book.bids[0][0]
        best_ask = book.asks[0][0]
        return (best_bid + best_ask) / 2.0

    def _get_execution_price(
        self,
        signal: Signal,
    ) -> Optional[Decimal]:
        """Get execution price from ENGINE-INTERNAL pricing state.

        Reads the engine's own order books and bar cache — never a strategy-facing
        context. Order-book mid first; else the latest sealed bar close, probing
        frequencies primary-first.
        """
        return self._execution_price_for(signal.instrument_id)

    def _execution_price_for(self, instrument_id: str) -> Optional[Decimal]:
        """Engine-internal price of one instrument (see ``_get_execution_price``)."""
        mid_price = self._book_mid_price(instrument_id)
        if mid_price is not None:
            return Decimal(str(mid_price))

        # Fallback to latest bar close, probing frequencies primary-first.
        freq_bars = self._historical_bars.get(instrument_id)
        if freq_bars is not None:
            for freq in self._frequency_probe_order():
                bars = freq_bars.get(freq)
                if bars:
                    return Decimal(str(bars[-1].close))

        return None

    def _cached_full_instruments(self) -> List[str]:
        """Sorted ``full_instruments`` list for the current instrument universe.

        Invalidated by a version counter, not dict length: instruments can be evicted mid-run.
        """
        cache_key = self._instrument_universe_version
        cache = self._full_instruments_cache
        if cache is not None and cache[0] == cache_key:
            return cache[1]
        full_instruments = sorted(
            (set(self._historical_bars.keys()) | set(self._current_books.keys()))
            - self._reference_instrument_ids
        )
        self._full_instruments_cache = (cache_key, full_instruments)
        return full_instruments

    def _build_market_context(self, timestamp: datetime) -> MarketContext:
        """Build market context at given timestamp. No lookahead.

        The snapshot holds a lazy ``LazyMarketBars`` view: the as-of bisect and read cap run only
        for the (instrument, frequency) a strategy actually reads via ``get_bars``.

        The per-frequency cap applied is ``self._effective_read_cap_by_frequency``
        rather than the raw ``max_historical_bars`` scalar, so a
        strategy declaring deeper warmup for a frequency is never truncated
        below that declaration; ``max_bars`` remains the fallback ceiling for any
        frequency the map omits.
        """
        lazy_bars = LazyMarketBars(
            historical_bars=self._historical_bars,
            bar_timestamps=self._bar_timestamps,
            timestamp=timestamp,
            max_bars=self._config.max_historical_bars,
            max_bars_by_frequency=self._effective_read_cap_by_frequency,
        )

        # Defensive copy of ``contract_specs``: ``MarketContext`` is a frozen
        # dataclass, but ``Dict`` values are mutable. If a future concurrent path
        # mutated ``self._contract_specs`` after a snapshot was handed to a
        # strategy, the strategy would observe the change. ``contract_specs``
        # values are frozen so a shallow copy suffices.
        with self._contract_specs_lock:
            contract_specs = dict(self._contract_specs)
        # Capture frozen order/trade tuples now so lazy materialization stays
        # faithful to this step's snapshot even if the context outlives the step.
        open_orders = self._exchange.open_orders()
        recent_trades = tuple(self._trades[-_EXECUTION_FEEDBACK_RECENT_FILL_LIMIT:])
        return MarketContext(
            timestamp=timestamp,
            portfolio=self._tracker.portfolio,
            bars=lazy_bars,
            books=self._current_books,
            initial_capital=self._config.initial_capital,
            portfolio_value_source=self._portfolio_value_source,
            execution=LAZY_EXECUTION_FEEDBACK,
            contract_specs=contract_specs,
            reference_instrument_ids=self._reference_instrument_ids,
            basket_client=self._basket_client,
            unresolved_instrument_queries=self._unresolved_instrument_queries,
            full_instrument_ids=self._member_instruments(),
            retention_ledger=RetentionLedger(
                # Rebuilt per snapshot: ``_bar_timestamps`` is reassigned, not
                # mutated, by engine construction and checkpoint restore.
                retained_timestamps=self._bar_timestamps,
                evicted_before=self._evicted_history_before,
            ),
            read_cap_by_frequency=self._effective_read_cap_by_frequency,
            _execution_builder=partial(_materialize_execution_feedback, open_orders, recent_trades),
        )

    def _build_execution_feedback_snapshot(self) -> ExecutionFeedbackSnapshot:
        """Build the immutable execution read model handed to strategies."""
        return _materialize_execution_feedback(
            self._exchange.open_orders(),
            tuple(self._trades[-_EXECUTION_FEEDBACK_RECENT_FILL_LIMIT:]),
        )
