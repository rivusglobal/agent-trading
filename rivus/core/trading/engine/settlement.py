"""TradingEngine methods moved verbatim from ``trading_engine.py``: settlement."""

import logging
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import (
    Dict,
    List,
    Optional,
    Tuple,
)

from rivus.core.contracts.portfolio import Position, Trade
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.errors.code import CodedError, stored_class_name
from rivus.core.prediction_markets.contracts.errors import ResolutionTokenMismatchError
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.venue_resolution import VenueResolution
from rivus.core.prediction_markets.data.venue_resolution_store import VenueResolutionUnreadableError
from rivus.core.prediction_markets.instrument_convention import (
    is_game_state_instrument,
    is_per_game_bar_instrument,
)
from rivus.core.trading.engine.constant import (
    BINARY_PAYOUT_PRICE_TOLERANCE,
    EVENT_RESOLUTION_STORE_RECHECK,
    FOUND_RESOLUTION_CACHE_TTL,
    SETTLEMENT_SYSTEMIC_MIN_POSITIONS,
)
from rivus.core.trading.engine.contract.life_fidelity import ContractLifeFidelity, life_extended
from rivus.core.trading.engine.contract.life_types import LifeFidelityRun
from rivus.core.trading.engine.contract.settlement import (
    SettlementDecision,
    SettlementDecisionKind,
)
from rivus.core.trading.engine.direction_settlement import (
    DirectionSettlementUnavailableError,
    is_direction_contract,
    is_venue_settled_event_contract,
    settlement_close_price,
)
from rivus.core.trading.engine.error.errors import NbaGameSpecMissingError, NoUsableItemsError
from rivus.core.trading.engine.market.mark_types import MarkCloseKind
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.orders.unresolved import UnresolvedPosition, UnresolvedReason
from rivus.core.trading.engine.orders.untradable_order_sweep import (
    UntradableSweepHaltedError,
    plan_untradable_sweep,
)
from rivus.core.trading.engine.read.storage_read_errors_hook import require_storage_read_errors
from rivus.core.trading.engine.risk.pre_trade_admission import (
    is_binary_prediction_instrument,
)
from rivus.core.trading.engine.skipped.item import SkippedItem
from rivus.core.trading.engine.skipped.types import SkippedItemKind
from rivus.core.trading.engine.trading_engine_state import TradingEngineState

logger = logging.getLogger(__name__)

# Tolerance band around the binary settlement values {0, 1} for
# prediction-market contracts. A held-to-settlement prediction-market close
# whose price is NOT within this tolerance of 0 or 1 is flagged (warn-only) as
# a likely settlement-bar data gap — the position was MTM'd at an intermediate
# price instead of the binary outcome. Never raises; never drops the trade.
_SETTLEMENT_PRICE_TOLERANCE = Decimal("0.05")

# Minimum gap between "direction_settlement_pending" warnings for the SAME
# position. The process-wide LogThrottleFilter keys on (name,
# levelno, msg) only — every stuck position shares one key — so it cannot
# space out repeats for one position without starving every other key on the
# same call. This is a per-position dedup on top of it, not a replacement.
_DIRECTION_SETTLEMENT_PENDING_LOG_INTERVAL = timedelta(minutes=10)

# Reason label recorded on the synthetic Trade emitted at backtest end for
# every position that is still open.  Named constant avoids
# magic-string repetition across _record_settlement_closes / tests.
_END_OF_BACKTEST_SETTLEMENT = "end_of_backtest_settlement"

# The reason label for a settlement taken from the venue's own reported
# payout. Kept distinct from ``_END_OF_BACKTEST_SETTLEMENT`` so trade logs can
# tell a real redemption apart from the unchanged legacy mark-settlement path
# that still covers crypto and non-direction instruments. There is deliberately
# no "unresolved" label any more: an expired direction contract with no ingested
# resolution raises instead of settling at a second authority.
_RESOLUTION_SETTLEMENT = "resolution_settlement"

# Skipped items that are about a held position and end with it.
_ENDS_WITH_POSITION = frozenset(
    {SkippedItemKind.RESOLUTION_RECORD, SkippedItemKind.MARKET_UNSETTLED}
)


def _corrupt_resolution_errors() -> tuple[type[CodedError], ...]:
    """The two typed per-position settlement faults the realtime sweep steps over."""

    return (VenueResolutionUnreadableError, ResolutionTokenMismatchError)


# The decision for any position with no venue-settled spec at the
# endpoint — the unchanged mark close (backtest) / left open (realtime).
_SETTLE_AT_MARK = SettlementDecision(SettlementDecisionKind.SETTLE_AT_MARK, None, None, None)


def _as_utc(moment: datetime) -> datetime:
    """``moment`` as an aware UTC instant; a naive one is taken to already be UTC."""
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


def _life_extended_ids(specs: Dict[str, PredictionContractSpec]) -> frozenset[str]:
    return frozenset(
        instrument_id
        for instrument_id, spec in specs.items()
        if is_venue_settled_event_contract(spec) and life_extended(spec)
    )


class EngineSettlement(TradingEngineState):
    def _settlement_decision(
        self, instrument_id: str, settlement_end: datetime
    ) -> SettlementDecision:
        """The one settlement decision every sweep routes through.

        - ``direction`` contract: still active at ``settlement_end`` -> ``SETTLE_AT_MARK``; expired
          with a stored venue resolution -> ``SETTLE_AT_RESOLUTION`` stamped at ``expiry``; expired
          without one -> ``PENDING``.
        - A generic Polymarket event (``is_venue_settled_event_contract``): ``SETTLE_AT_RESOLUTION``
          whenever a resolution is stored at sweep time, whatever its ``resolved_at`` (owner
          decision: settlement is not gated by the window or the endDate). The close is stamped at
          ``min(resolved_at, settlement_end)`` so it is never in the future, but never before the
          position's last fill; a resolution after the endpoint is counted in its own bucket
          (``_note_payout_settlement``). No stored resolution -> ``SETTLE_AT_MARK`` with the spec
          attached so the terminal sweep can name the miss. Never ``PENDING``: unresolved events are
          common and a raise would fail ordinary runs. Other non-direction subtypes (threshold, ath)
          take the last branch.
        - Everything else -> ``SETTLE_AT_MARK`` with no spec.
        """
        with self._contract_specs_lock:
            spec = self._contract_specs.get(instrument_id)
            game_spec = self._nba_game_specs.get(instrument_id)
        if spec is None:
            if game_spec is None:
                return _SETTLE_AT_MARK
            # A per-game NBA moneyline always resolves: absence at a sweep that
            # reached this position is a missing ingest, never a price to settle at.
            resolution = self._venue_resolution_for(game_spec, settlement_end)
            if resolution is None:
                return SettlementDecision(SettlementDecisionKind.PENDING, game_spec, None, None)
            return self._event_resolution_decision(
                instrument_id, game_spec, resolution, settlement_end
            )
        if is_direction_contract(spec):
            if spec.expiry > settlement_end:
                return _SETTLE_AT_MARK
            resolution = self._venue_resolution_for(spec, settlement_end)
            if resolution is None:
                return SettlementDecision(SettlementDecisionKind.PENDING, spec, None, None)
            return SettlementDecision(
                SettlementDecisionKind.SETTLE_AT_RESOLUTION, spec, resolution, spec.expiry
            )
        if not is_venue_settled_event_contract(spec):
            return _SETTLE_AT_MARK
        resolution = self._venue_resolution_for(spec, settlement_end)
        if resolution is None:
            return SettlementDecision(SettlementDecisionKind.SETTLE_AT_MARK, spec, None, None)
        return self._event_resolution_decision(instrument_id, spec, resolution, settlement_end)

    def _event_resolution_decision(
        self,
        instrument_id: str,
        spec: PredictionContractSpec,
        resolution: VenueResolution,
        settlement_end: datetime,
    ) -> SettlementDecision:
        """``SETTLE_AT_RESOLUTION`` for an event held in ``instrument_id``.

        Never in the future, and never before the position's own last fill: a
        close stamped ahead of its entry mislabels the round trip for every
        reader that orders trades by timestamp (trade analyzer).
        """
        settlement_time = min(resolution.resolved_at, settlement_end)
        last_fill = self._last_trade_time(instrument_id)
        if last_fill is not None and last_fill > settlement_time:
            settlement_time = last_fill
        return SettlementDecision(
            SettlementDecisionKind.SETTLE_AT_RESOLUTION, spec, resolution, settlement_time
        )

    def register_nba_game_spec(self, spec: PredictionContractSpec) -> None:
        """Realtime: register one held per-game NBA moneyline so the sweep can settle it.

        A backtest registers every (already resolved) game up front through
        ``RunSpec.nba_game_specs``; a paper/live engine holds games that are still
        unresolved, so the out-of-band ``VenueResolutionPoller`` registers each one
        when it first sees a position in it. Idempotent. The settlement sweep stays
        network-free: it only reads the registered spec and the stored resolution.
        """
        with self._contract_specs_lock:
            self._nba_game_specs[spec.instrument_id] = spec

    def nba_game_specs_snapshot(self) -> Dict[str, PredictionContractSpec]:
        """Lock-consistent copy of the registered per-game NBA moneyline specs."""
        with self._contract_specs_lock:
            return dict(self._nba_game_specs)

    def _settle_resolved_positions(self, now: datetime) -> None:
        """Close each held venue-resolved position whose resolution is at or before ``now``.

        The one mid-run settlement step, run from ``process_step`` in every mode and
        for every venue-resolved contract type (a per-game NBA moneyline, an expired
        direction contract, a generic Polymarket event). Without it a resolved
        position stays open to the terminal sweep and, under the always-on pre-trade
        limits, counts as gross exposure and ties up cash for the rest of the run.

        The decision is ``_settlement_decision`` and the close is the
        fee-free ``_record_resolution_settlement_close`` at the decision's stamped
        time and the venue payout, never a mark. A position with
        no stored resolution (``PENDING`` or still active) stays open here; one whose
        resolution is stored but dated after ``now`` also stays open (no look-ahead).

        Reads are bounded: a direction contract is read only once expired, an event or
        game with no stored resolution is re-read at most once per
        ``EVENT_RESOLUTION_STORE_RECHECK`` of step time, and a found resolution is
        cached (``_venue_resolution_for``).

        Faults, per position (standing order 13). A corrupt or mismatched record
        leaves the position open and is re-read one recheck later; on a paper/live
        engine it is quarantined on ``skipped_ledger`` like the realtime sweep, in a
        backtest it is named in ``_unusable_resolutions`` for the terminal report. A
        storage I/O error is the same on a paper/live engine (retried one recheck
        later) and propagates in a backtest, where skipping it would make cash and
        later entries depend on a flaky store.

        Pending orders of every contract actually settled (or resolved with nothing
        held) are cancelled AFTER all settlements, so a failing cancel can never leave
        a position unsettled and the buy notional they reserve stops clipping other
        instruments' entries. A HELD cancel (``OrderCancelHeldError``) is parked in
        ``_cancel_held_orders`` and retried every bar; an adapter that cannot confirm a
        cancel still raises ``RuntimeError`` (loud venue/local divergence), but only
        once every position has been settled.
        """
        held = [
            p.instrument_id for p in self._tracker.portfolio.positions.values() if not p.is_flat
        ]
        pending_only = sorted({o.instrument_id for o in self._exchange.open_orders()} - set(held))
        resolved: List[str] = []
        for instrument_id in [*held, *pending_only]:
            with self._contract_specs_lock:
                spec = self._contract_specs.get(instrument_id)
                is_game = instrument_id in self._nba_game_specs
            is_direction = spec is not None and is_direction_contract(spec)
            if spec is not None and is_direction:
                if spec.expiry > now:
                    continue
            elif not is_game and not (spec is not None and is_venue_settled_event_contract(spec)):
                continue
            if self._absence_cached(instrument_id, now):
                continue
            try:
                if not self._settle_if_resolved(instrument_id, is_direction, now):
                    continue
            except _corrupt_resolution_errors() as exc:
                self._event_resolution_absent_checked_at[instrument_id] = now
                if self._realtime_resolution_handling:
                    self._quarantine_settlement(instrument_id, exc, now)
                else:
                    self._log_unusable_resolution(instrument_id, exc)
                continue
            except require_storage_read_errors() as exc:
                if not self._realtime_resolution_handling:
                    raise
                self._event_resolution_absent_checked_at[instrument_id] = now
                logger.warning(
                    "event_resolution_store_read_failed",
                    extra={
                        "instrument_id": instrument_id,
                        "error_type": stored_class_name(exc),
                        "retry_after_seconds": EVENT_RESOLUTION_STORE_RECHECK.total_seconds(),
                    },
                )
                continue
            self._event_resolution_absent_checked_at.pop(instrument_id, None)
            self.skipped_ledger.clear(SkippedItemKind.RESOLUTION_RECORD, instrument_id)
            resolved.append(instrument_id)
        self._cancel_resolved_pending_orders(resolved)

    def _release_untradable_orders(self, now: datetime) -> None:
        """Cancel resting orders on an instrument that left the tradable universe.

        Untradable = expired or resolved (in the universe, not active) or removed (seen before,
        no longer in the universe). Off unless ``untradable_sweep`` is configured. Fails closed:
        an empty universe cancels nothing; a family over its bound raises
        ``UntradableSweepHaltedError`` with nothing cancelled. A cancel counts only when the
        adapter confirms it (``_cancel_pending_orders_for_instrument``); a HELD cancel stays parked.
        """
        policies = self._config.untradable_sweep
        if not policies:
            return
        open_orders = self._exchange.open_orders()
        universe = self._engine_universe(now)
        if not universe.full_instruments:
            logger.error("untradable_sweep_universe_empty", extra={"open_orders": len(open_orders)})
            return
        removed = self._sweep_seen_instruments - set(universe.full_instruments)
        self._sweep_seen_instruments |= set(universe.full_instruments)
        untradable = removed | (set(universe.full_instruments) - set(universe.active_instruments))
        held = {
            p.instrument_id for p in self._tracker.portfolio.positions.values() if not p.is_flat
        }
        halted: UntradableSweepHaltedError | None = None
        try:
            planned = plan_untradable_sweep(open_orders, untradable, held, policies)
        except UntradableSweepHaltedError as exc:
            halted = exc
        if halted is not None:
            logger.error(
                "untradable_sweep_halted",
                extra={
                    "family": halted.family,
                    "candidates": halted.candidates,
                    "open_orders": halted.open_orders,
                },
            )
            raise halted
        planned_ids = {o.order_id for o in planned}
        for instrument_id in sorted({o.instrument_id for o in planned}):
            try:
                cancelled = self._cancel_pending_orders_for_instrument(
                    instrument_id, order_filter=lambda o: o.order_id in planned_ids
                )
                logger.info(
                    "untradable_pending_orders_cancelled",
                    extra={"instrument_id": instrument_id, "cancelled_orders": cancelled},
                )
            except OrderCancelHeldError:
                logger.warning(
                    "untradable_pending_order_cancel_held", extra={"instrument_id": instrument_id}
                )

    def _cancel_resolved_pending_orders(self, resolved: List[str]) -> None:
        """Cancel the pending orders of every instrument settled (or resolved) this step."""
        for instrument_id in resolved:
            with suppress(OrderCancelHeldError):
                cancelled = self._cancel_pending_orders_for_instrument(instrument_id)
                if cancelled:
                    logger.info(
                        "resolved_game_pending_orders_cancelled",
                        extra={"instrument_id": instrument_id, "cancelled_orders": cancelled},
                    )

    def _settle_if_resolved(self, instrument_id: str, is_direction: bool, now: datetime) -> bool:
        """Close the held position when its stored resolution is due; False leaves it open."""
        decision = self._settlement_decision(instrument_id, now)
        if decision.kind is not SettlementDecisionKind.SETTLE_AT_RESOLUTION:
            if not is_direction or not self._realtime_resolution_handling:
                self._event_resolution_absent_checked_at[instrument_id] = now
            return False
        resolution = decision.resolution
        if resolution is None or resolution.resolved_at > now:
            return False
        position = self._tracker.portfolio.get_position(instrument_id)
        if position is not None and not position.is_flat:
            self._record_resolution_settlement_close(position, decision)
            self._note_payout_settlement(decision)
        return True

    def _note_resolution_store_read_failure(self, instrument_id: str, error_name: str) -> None:
        """Count one failed venue-resolution store read (storage error or unreadable record)."""
        count, _ = self._resolution_store_read_failures.get(instrument_id, (0, ""))
        self._resolution_store_read_failures[instrument_id] = (count + 1, error_name)

    def _log_unusable_resolution(self, instrument_id: str, exc: CodedError) -> None:
        """Name one held position whose resolution record cannot be read or applied."""
        self._unusable_resolutions.setdefault(instrument_id, exc.code)
        logger.warning(
            "backtest_settlement_resolution_unusable",
            extra={"instrument_id": instrument_id, "error_type": exc.code},
        )

    def _unusable_resolutions_for_result(
        self, unresolved_positions: Tuple[UnresolvedPosition, ...]
    ) -> Tuple[Tuple[str, str], ...]:
        """The unusable-record entries that still describe the final state of the run.

        Leaves out positions already listed unresolved and positions no longer open.
        """
        listed = {p.instrument_id for p in unresolved_positions}
        portfolio = self._tracker.portfolio
        return tuple(
            (instrument_id, error_type)
            for instrument_id, error_type in self._unusable_resolutions.items()
            if instrument_id not in listed
            and (held := portfolio.get_position(instrument_id)) is not None
            and held.quantity != 0
        )

    def _last_trade_time(self, instrument_id: str) -> Optional[datetime]:
        """Timestamp of the most recent recorded trade in ``instrument_id``, if any.

        A linear scan, run only once a stored resolution is found for a held event
        (a handful of times per run), so it is not on any per-bar path.
        """
        for trade in reversed(self._trades):
            if trade.instrument_id == instrument_id:
                return trade.timestamp
        return None

    def _note_payout_settlement(self, decision: SettlementDecision) -> None:
        """Count one terminal-sweep payout close in its in-window/after-window bucket.

        After-window: the venue resolution post-dates the sweep endpoint (direction closes never
        do).
        """
        assert decision.spec is not None and decision.resolution is not None
        assert decision.settlement_time is not None
        if (
            not is_direction_contract(decision.spec)
            and decision.resolution.resolved_at > decision.settlement_time
        ):
            self._run_settled_at_payout_after_window += 1
            return
        self._run_settled_at_payout_in_window += 1

    def _absence_cached(self, instrument_id: str, now: datetime) -> bool:
        """True while a recorded 'no stored resolution' result still stands.

        A backtest store is written before the run and never changes during it, and the
        read is not time-gated (a resolution dated after ``now`` is returned and held back
        by the callers), so a miss stays a miss for the whole run. A realtime miss stands
        for ``EVENT_RESOLUTION_STORE_RECHECK`` of step time, the poller's cadence.
        """
        checked_at = self._event_resolution_absent_checked_at.get(instrument_id)
        if checked_at is None:
            return False
        return (
            not self._realtime_resolution_handling
            or now - checked_at < EVENT_RESOLUTION_STORE_RECHECK
        )

    def _venue_resolution_for(
        self, spec: PredictionContractSpec, now: datetime
    ) -> Optional[VenueResolution]:
        """The venue's ingested resolution for this contract, or ``None``.

        ``None`` means the venue has not resolved this contract yet (or the ingest has not run);
        what each caller does about that differs and is decided at the call site, never here.
        ``now`` is the caller's step time, the clock for the realtime cache expiry.
        Pure storage read, identical in backtest and live.
        """
        if self._venue_resolution_store is None:
            return None
        key = (spec.venue, spec.condition_id)
        cached = self._found_resolutions.get(key)
        if cached is not None:
            found, cached_at = cached
            if (
                not self._realtime_resolution_handling
                or now - cached_at < FOUND_RESOLUTION_CACHE_TTL
            ):
                return found
        try:
            resolution = self._venue_resolution_store.read(
                require_venue_descriptors().intent_venue(spec.venue), spec.condition_id
            )
        except require_storage_read_errors() as exc:
            self._note_resolution_store_read_failure(spec.instrument_id, stored_class_name(exc))
            raise
        except _corrupt_resolution_errors() as exc:
            self._note_resolution_store_read_failure(spec.instrument_id, exc.code)
            raise
        if resolution is not None:
            self._found_resolutions[key] = (resolution, now)
        return resolution

    def _record_resolution_settlement_close(
        self, position: Position, decision: SettlementDecision
    ) -> None:
        """Record one real venue redemption close at the decision's settlement time.

        Fee-free, reason ``resolution_settlement``. The close price is ALWAYS the
        YES token's payout, never the held token's — see ``settlement_close_price``
        for why that is the engine's existing convention rather than a choice
        being made here; a NO position (negative YES quantity) settles correctly
        through the sign of its quantity.
        Trade id: a direction close is ``settlement_<id>_<expiry epoch>``; an event close also
        appends the trade-log length, so a re-entered position gets a distinct id.
        """
        spec = decision.spec
        resolution = decision.resolution
        settlement_time = decision.settlement_time
        assert spec is not None and resolution is not None and settlement_time is not None
        close_price = settlement_close_price(spec, resolution)
        instrument_id = position.instrument_id
        direction = is_direction_contract(spec)
        trade_id = f"settlement_{instrument_id}_{int(settlement_time.timestamp())}"
        if not direction:
            trade_id = f"{trade_id}_{len(self._trades)}"
        logger.info(
            "direction_settlement_resolved" if direction else "event_settlement_resolved",
            extra={
                "instrument_id": instrument_id,
                "underlying": spec.underlying,
                "venue": resolution.venue,
                "condition_id": resolution.condition_id,
                "outcome": resolution.outcome.value,
                "resolved_at": resolution.resolved_at.isoformat(),
                "price": str(close_price),
                "end_time": settlement_time.isoformat(),
            },
        )
        synthetic = Trade(
            trade_id=trade_id,
            instrument_id=instrument_id,
            timestamp=settlement_time,
            quantity=-position.quantity,
            price=close_price,
            fees=Decimal("0"),
            reason=_RESOLUTION_SETTLEMENT,
            fill_type="settlement",
        )
        self._maybe_warn_non_binary_settlement(instrument_id, close_price)
        self._record_trade(synthetic)

    def _record_independent_batch_boundary_settlement_closes(self) -> None:
        """Close only venue-resolved contracts settled by an independent endpoint.

        the outcome comes from ``VenueResolutionStore``, never
        from reference bars. This runs before the pre-settlement snapshot.
        It does not use a current mark, and deliberately leaves future or
        unresolvable contracts open for the invariant to reject (logging
        ``direction_settlement_boundary_unresolved`` when an expired direction
        contract has no stored record).
        """
        settlement_end = self._independent_batch_settlement_end
        if settlement_end is None:
            return
        open_positions = list(self._tracker.portfolio.positions.values())
        for position in open_positions:
            if position.is_flat:
                continue
            try:
                decision = self._settlement_decision(position.instrument_id, settlement_end)
                if decision.kind is SettlementDecisionKind.SETTLE_AT_RESOLUTION:
                    self._record_resolution_settlement_close(position, decision)
            except _corrupt_resolution_errors() as exc:
                # SO-13: one corrupt or mismatched record is a fact about ONE position.
                # It stays open, named, like an unresolvable contract (the downstream
                # flat-at-boundary invariant still decides the window).
                self._log_unusable_resolution(position.instrument_id, exc)
                continue
            if decision.kind is SettlementDecisionKind.SETTLE_AT_RESOLUTION:
                self._note_payout_settlement(decision)
                continue
            if decision.kind is SettlementDecisionKind.SETTLE_AT_MARK:
                continue
            spec = decision.spec
            assert spec is not None
            # Leave the position open for the flat-at-boundary snapshot, but name
            # the miss so operators can tell "no ingested venue resolution"
            # (materialize/backfill gap) from a still-active contract. The
            # reference-bar presence diagnostic that preceded venue-resolution settlement is
            # gone with the proxies; store absence is the remaining failure mode.
            logger.warning(
                "direction_settlement_boundary_unresolved",
                extra={
                    "instrument_id": position.instrument_id,
                    "underlying": spec.underlying,
                    "condition_id": spec.condition_id,
                    "expiry": spec.expiry.isoformat(),
                    "settlement_end": settlement_end.isoformat(),
                    "detail": "venue_resolution_absent",
                },
            )

    def _record_mark_settlement_close(
        self,
        position: Position,
        decision: SettlementDecision,
        prices: Dict[str, Decimal],
        settlement_end: datetime,
    ) -> bool:
        """Close ``position`` at its mark at the run end. True when it is an event closed this
        way (it had no stored venue resolution)."""
        assert self._end_time is not None
        end_epoch = int(self._end_time.timestamp())
        instrument_id = position.instrument_id
        close_quantity = -position.quantity
        if decision.spec is not None:
            logger.warning(
                "event_settlement_at_mark",
                extra={
                    "instrument_id": instrument_id,
                    "condition_id": decision.spec.condition_id,
                    "expiry": decision.spec.expiry.isoformat(),
                    "settlement_end": settlement_end.isoformat(),
                    "detail": "no_stored_venue_resolution",
                },
            )

        # Unchanged mark-close path: byte-identical to the earlier
        # behaviour for crypto, still-active direction contracts, and events
        # with no stored resolution.
        mark_price = prices.get(instrument_id)
        if mark_price is None:
            mark_price = position.current_price
        close_price = Decimal(str(mark_price))
        if self._mark_close_kind(instrument_id, close_price) is MarkCloseKind.BINARY_PAYOUT:
            # A converged binary contract is redeemed, not sold.
            fees = Decimal("0")
        else:
            fees = (
                abs(close_quantity)
                * close_price
                * (Decimal(str(self._config.fees_bps)) / Decimal("10000"))
            )
        reason = _END_OF_BACKTEST_SETTLEMENT

        synthetic = Trade(
            trade_id=f"settlement_{instrument_id}_{end_epoch}",
            instrument_id=instrument_id,
            timestamp=self._end_time,
            quantity=close_quantity,
            price=close_price,
            fees=fees,
            reason=reason,
            # Settlement is engine-generated and has no originating
            # PendingOrder. Keep that provenance distinct from a market fill.
            fill_type="settlement",
        )

        self._maybe_warn_non_binary_settlement(instrument_id, close_price)
        self._record_trade(synthetic)
        return decision.spec is not None

    def _refuse_when_nothing_settled(
        self,
        unresolved: List[UnresolvedPosition],
        settled_count: int,
        pending_spec: Optional[PredictionContractSpec],
        unusable_error: Optional[BaseException],
    ) -> None:
        """Log every unresolved position; raise when nothing usable remains (every end-of-run
        position unresolved and no round trip ever closed)."""
        for skipped in unresolved:
            logger.warning(
                "settlement_position_unresolved",
                extra={
                    "instrument_id": skipped.instrument_id,
                    "reason": skipped.reason.value,
                    "last_mark": str(skipped.last_mark),
                    "quantity": str(skipped.quantity),
                    "unresolved_count": len(unresolved),
                    "settled_count": settled_count,
                },
            )
        if unresolved and settled_count == 0 and not self._has_closed_round_trip():
            if pending_spec is not None:
                raise DirectionSettlementUnavailableError(pending_spec)
            if unusable_error is not None:
                raise unusable_error
            raise NbaGameSpecMissingError(unresolved[0].instrument_id)

    def _record_settlement_closes(
        self, prices: Dict[str, Decimal]
    ) -> Tuple[UnresolvedPosition, ...]:
        """Record end-of-backtest closing trades.

        - ``SETTLE_AT_RESOLUTION`` (an expired direction contract, or a Polymarket
          event with a stored resolution, even one resolved after the endpoint):
          price = the venue's payout on the YES token (0, 1, or 0.5 for a void),
          fees = ``Decimal("0")`` (a real redemption is fee-free), reason =
          "resolution_settlement", never stamped after the endpoint.
        - ``PENDING`` (an expired direction contract with no ingested
          resolution) or a registered-game run holding an unregistered game:
          the position is NOT settled (the mark is not a
          settlement authority, and "not yet" cannot become "yes"). It stays
          open at its last mark and is returned as an ``UnresolvedPosition``
          (standing order 13: one such position never kills the run). The run
          raises ``DirectionSettlementUnavailableError`` only when nothing usable
          remains: every end-of-run position is unresolved and no round trip
          ever closed.
        - A position whose stored resolution is corrupt (``VenueResolutionUnreadableError``)
          or paired with a token on neither leg (``ResolutionTokenMismatchError``) is
          likewise left open and returned with ``RESOLUTION_RECORD_UNUSABLE``; if
          nothing usable remains the original typed fault is raised.
        - ``SETTLE_AT_MARK`` (crypto, still-active direction contracts,
          unregistered instruments, and Polymarket events with no stored
          resolution): the path: price = the mark,
          fees = the standard formula (zero for a converged binary, below), reason =
          "end_of_backtest_settlement". An event closed this way logs ``event_settlement_at_mark``.
          The one change to that path is the fee: a prediction-market close whose
          price has converged to 0/1 (``MarkCloseKind.BINARY_PAYOUT``, only for an
          instrument with no entry in the contract-spec registry) is a
          redemption and carries ``fees = 0``; every other mark close is still
          charged.

        D2: for prediction-market instruments (polymarket/kalshi) whose
        recorded close price is not within ``_SETTLEMENT_PRICE_TOLERANCE`` of
        0 or 1, emit a warn-only ``settlement_close_non_binary`` log (flags a
        settlement-bar data gap). Never raises; never drops the trade.
        """
        assert self._end_time is not None

        # This sweep must never be LESS permissive than the independent-batch
        # boundary sweep that ran moments ago: that one gates on the configured
        # logical endpoint, this one on the last bar actually processed, and a
        # replay that stops short of its endpoint makes the two diverge. A
        # contract expiring in that gap is boundary-eligible yet reads as
        # still-active here, and falls through to the mark close — a
        # second, unnamed settlement authority reached through a bar gap instead
        # of a resolution gap. ``max`` states the invariant
        # directly rather than assuming which clock is later.
        # ``_independent_batch_settlement_end`` is None for every non-independent
        # run, so single-job, stateful, paper and live behaviour is unchanged.
        settlement_end = self._end_time
        if self._independent_batch_settlement_end is not None:
            settlement_end = max(settlement_end, self._independent_batch_settlement_end)

        settled_at_mark = 0
        events_at_mark = 0
        # Snapshot the position list first: ``_record_trade`` mutates the
        # tracker's positions dict, so we must not iterate it live.
        open_positions = list(self._tracker.portfolio.positions.values())
        unresolved: List[UnresolvedPosition] = []
        pending_spec: Optional[PredictionContractSpec] = None
        unusable_error: Optional[BaseException] = None
        for position in open_positions:
            instrument_id = position.instrument_id
            # A run that registered game identities (the closure ran) must hold only
            # registered games. An engine with none registered is an older in-process
            # run and keeps the mark close, for NBA only: a sports game exists
            # only on the closure path, so none registered means the closure never ran and the
            # position is unresolved (a run with nothing else settled fails loudly), never a
            # mark close.
            is_sports_game = is_game_state_instrument(instrument_id)
            if (
                (self._nba_game_specs or is_sports_game)
                and (is_per_game_bar_instrument(instrument_id) or is_sports_game)
                and instrument_id not in self._nba_game_specs
            ):
                unresolved.append(self._unresolved(position, UnresolvedReason.GAME_SPEC_MISSING))
                continue
            try:
                decision = self._settlement_decision(instrument_id, settlement_end)
                if decision.kind is SettlementDecisionKind.SETTLE_AT_RESOLUTION:
                    self._record_resolution_settlement_close(position, decision)
            except _corrupt_resolution_errors() as exc:
                # One corrupt or mismatched record is a fact about ONE position (the
                # same typed faults the realtime sweep quarantines): it stays open.
                self._log_unusable_resolution(instrument_id, exc)
                unresolved.append(
                    self._unresolved(position, UnresolvedReason.RESOLUTION_RECORD_UNUSABLE)
                )
                unusable_error = unusable_error or exc
                continue

            if decision.kind is SettlementDecisionKind.PENDING:
                assert decision.spec is not None
                # Terminal sweep: "not yet" cannot become "yes", and the mark
                # is a second settlement authority.
                unresolved.append(self._unresolved(position, UnresolvedReason.NO_VENUE_RESOLUTION))
                pending_spec = pending_spec or decision.spec
                continue
            if decision.kind is SettlementDecisionKind.SETTLE_AT_RESOLUTION:
                self._note_payout_settlement(decision)
                continue

            if self._record_mark_settlement_close(position, decision, prices, settlement_end):
                events_at_mark += 1
            settled_at_mark += 1

        # Logged only when a venue-settled contract was involved, so a crypto-only
        # run gains no log volume. ``_finalize`` is re-entrant: reset after logging
        # so a re-entry logs only what it newly settles.
        in_window = self._run_settled_at_payout_in_window
        after_window = self._run_settled_at_payout_after_window
        if in_window or after_window or events_at_mark:
            logger.info(
                "settlement_close_summary",
                extra={
                    "settled_at_payout_in_window": in_window,
                    "settled_at_payout_after_window": after_window,
                    "settled_at_mark": settled_at_mark,
                    "end_time": self._end_time.isoformat(),
                },
            )
        settled_count = in_window + after_window + settled_at_mark
        self._life_settled_in_window += in_window
        self._life_settled_after_window += after_window
        self._life_settled_at_mark += events_at_mark
        self._run_settled_at_payout_in_window = 0
        self._run_settled_at_payout_after_window = 0
        self._refuse_when_nothing_settled(unresolved, settled_count, pending_spec, unusable_error)
        return tuple(unresolved)

    def _contract_life_fidelity(self, run_end: datetime) -> ContractLifeFidelity:
        with self._contract_specs_lock:
            specs = dict(self._contract_specs)
        run = LifeFidelityRun(
            traded_instrument_ids=tuple(trade.instrument_id for trade in self._trades),
            last_volume_bar=self._last_volume_bar,
            run_end=run_end,
            settled_at_payout_in_window=self._life_settled_in_window,
            settled_at_payout_after_window=self._life_settled_after_window,
            settled_at_mark=self._life_settled_at_mark,
            carried_partial=self._life_fidelity_partial,
        )
        return ContractLifeFidelity.from_run(run=run, specs=specs)

    def _unresolved(self, position: Position, reason: UnresolvedReason) -> UnresolvedPosition:
        return UnresolvedPosition(
            instrument_id=position.instrument_id,
            quantity=position.quantity,
            last_mark=position.current_price,
            unrealized_pnl=position.unrealized_pnl,
            reason=reason,
        )

    def _has_closed_round_trip(self) -> bool:
        """True when any trade ever reduced a position (a realised outcome exists)."""
        held: Dict[str, Decimal] = {}
        for trade in self._trades:
            before = held.get(trade.instrument_id, Decimal("0"))
            if before * trade.quantity < 0:
                return True
            held[trade.instrument_id] = before + trade.quantity
        return False

    def settle_expired_direction_positions(self, now: datetime) -> List[Trade]:
        """Realtime settlement of open positions in venue-resolved contracts (paper/live never calls
        ``_finalize``, so they would otherwise stay open forever), via the same
        ``_settlement_decision`` as the end-of-backtest sweep.

        ``PENDING`` stays open and is retried (never settled at a mark). ``SETTLE_AT_MARK``
        positions are left open; an event with no stored resolution is re-read at most once per
        ``EVENT_RESOLUTION_STORE_RECHECK``.

        Failures: a storage I/O error on a generic event (``require_storage_read_errors``) is logged
        and retried one recheck later. A corrupt (``VenueResolutionUnreadableError``) or mismatched
        (``ResolutionTokenMismatchError``) record quarantines THAT position (standing order 13):
        left open, put on ``skipped_ledger``, re-read later. Every other error propagates, as does
        the systemic case of two or more positions all quarantined (``NoUsableItemsError``).
        A direction close is stamped at ``expiry``; an event close at ``min(resolved_at, now)``, or
        at the position's last fill if later.
        """
        settled: List[Trade] = []
        open_positions = list(self._tracker.portfolio.positions.values())
        self._prune_flat_quarantines(open_positions)
        for position in open_positions:
            if position.is_flat:
                continue
            instrument_id = position.instrument_id
            # This runs on every market event and clock tick. A held event is
            # re-read at most once per EVENT_RESOLUTION_STORE_RECHECK after a
            # miss (the poller writes no more often than that), instead of a
            # store read per held event per call for the weeks before it resolves.
            checked_at = self._event_resolution_absent_checked_at.get(instrument_id)
            if checked_at is not None and now - checked_at < EVENT_RESOLUTION_STORE_RECHECK:
                continue
            with self._contract_specs_lock:
                spec = self._contract_specs.get(instrument_id)
                is_nba_game = instrument_id in self._nba_game_specs
            decision = self._realtime_settlement_decision(instrument_id, spec, is_nba_game, now)
            if decision is None:
                continue
            if is_nba_game and decision.kind is SettlementDecisionKind.PENDING:
                # A registered per-game NBA moneyline with no stored resolution is the
                # normal state until the game ends and the poller ingests it: re-read at
                # most once per recheck, and log nothing (not a direction expiry).
                self._event_resolution_absent_checked_at[instrument_id] = now
                continue
            if decision.kind is SettlementDecisionKind.SETTLE_AT_MARK:
                if decision.spec is not None:
                    self._event_resolution_absent_checked_at[instrument_id] = now
                continue
            self._event_resolution_absent_checked_at.pop(instrument_id, None)
            if decision.kind is SettlementDecisionKind.PENDING:
                direction_spec = decision.spec
                assert direction_spec is not None
                self._log_direction_settlement_pending(position.instrument_id, direction_spec, now)
                continue
            self._direction_settlement_pending_logged_at.pop(position.instrument_id, None)
            trades_before = len(self._trades)
            try:
                self._record_resolution_settlement_close(position, decision)
            except _corrupt_resolution_errors() as exc:
                self._quarantine_settlement(instrument_id, exc, now)
                continue
            self.skipped_ledger.clear(SkippedItemKind.RESOLUTION_RECORD, instrument_id)
            settled.extend(self._trades[trades_before:])
        self._refuse_when_no_position_is_settleable(settled)
        return settled

    def _realtime_settlement_decision(
        self,
        instrument_id: str,
        spec: Optional[PredictionContractSpec],
        is_nba_game: bool,
        now: datetime,
    ) -> Optional[SettlementDecision]:
        """The settlement decision for one held position, or ``None`` when its record could
        not be read this call (quarantined, or a held event's store read failed)."""
        if is_nba_game or (spec is not None and is_venue_settled_event_contract(spec)):
            # The sanctioned I/O exception to the no-try rule (owner
            # decision): for an event, the decision's only fallible step is
            # the store read, so a storage outage here is treated as "no
            # resolution yet" and retried one recheck window later instead of
            # stopping a live engine on its own heartbeat. Storage I/O and the
            # typed per-position faults (``_corrupt_resolution_errors``) are
            # caught; the latter quarantine the position (standing order 13).
            try:
                decision = self._settlement_decision(instrument_id, now)
            except _corrupt_resolution_errors() as exc:
                self._quarantine_settlement(instrument_id, exc, now)
                return None
            except require_storage_read_errors() as exc:
                self._event_resolution_absent_checked_at[instrument_id] = now
                logger.warning(
                    "event_resolution_store_read_failed",
                    extra={
                        "instrument_id": instrument_id,
                        "condition_id": None if spec is None else spec.condition_id,
                        "error_type": stored_class_name(exc),
                        "error": str(exc),
                        "retry_after_seconds": EVENT_RESOLUTION_STORE_RECHECK.total_seconds(),
                    },
                )
                return None
        else:
            try:
                decision = self._settlement_decision(instrument_id, now)
            except _corrupt_resolution_errors() as exc:
                self._quarantine_settlement(instrument_id, exc, now)
                return None
        return decision

    def _log_direction_settlement_pending(
        self, instrument_id: str, direction_spec: PredictionContractSpec, now: datetime
    ) -> None:
        # NOT a raise, deliberately: Gamma posts a resolution ~1min after
        # expiry, so "no resolution yet" is the normal state for a
        # just-expired contract. Raising here would crash a live engine
        # on its own heartbeat. The position stays open and is retried.
        #
        # Logged at most once per _DIRECTION_SETTLEMENT_PENDING_LOG_INTERVAL
        # per position: a stuck position is re-evaluated every tick, and the
        # process-wide LogThrottleFilter can't space this out on its own — it
        # keys on (name, levelno, msg) alone, so every stuck position shares
        # one key with every other one.
        logged_at = self._direction_settlement_pending_logged_at.get(instrument_id)
        if logged_at is None or now - logged_at >= _DIRECTION_SETTLEMENT_PENDING_LOG_INTERVAL:
            self._direction_settlement_pending_logged_at[instrument_id] = now
            logger.warning(
                "direction_settlement_pending",
                extra={
                    "instrument_id": instrument_id,
                    "underlying": direction_spec.underlying,
                    "condition_id": direction_spec.condition_id,
                    "expiry": direction_spec.expiry.isoformat(),
                    "now": now.isoformat(),
                    "age_seconds": (now - direction_spec.expiry).total_seconds(),
                },
            )

    def _prune_flat_quarantines(self, positions: List[Position]) -> None:
        """Forget a quarantine or an unsettled market whose position is gone.

        A quarantine is NEVER cleared because its record now reads absent or
        PENDING while the position is still open: only a settled close or a flat
        position ends it.
        """
        held = {p.instrument_id for p in positions if not p.is_flat}
        for item in self.skipped_ledger.items():
            if item.kind in _ENDS_WITH_POSITION and item.instrument_id not in held:
                self.skipped_ledger.clear(item.kind, item.item_id)
                self._event_resolution_absent_checked_at.pop(item.instrument_id, None)

    def _quarantine_settlement(self, instrument_id: str, exc: CodedError, now: datetime) -> None:
        """Step over one position whose resolution cannot be read or applied.

        The position stays open and unsettled (no close is invented); the skipped-item ledger turns
        it into an unmanaged-position alert, and it is re-read once per
        ``EVENT_RESOLUTION_STORE_RECHECK``.
        """
        self._event_resolution_absent_checked_at[instrument_id] = now
        self.skipped_ledger.record(
            SkippedItem.create(
                SkippedItemKind.RESOLUTION_RECORD,
                instrument_id,
                instrument_id,
                f"{exc.code} reading the venue resolution record",
            )
        )

    def _refuse_when_no_position_is_settleable(self, settled: List[Trade]) -> None:
        """Keep the loud stop for a systemic fault: every open position quarantined.

        One corrupt record is a per-position fact; two or more open positions all quarantined at
        once is the store or the schema, and the engine stops. Only settlement-eligible
        (prediction-market) positions count: a spot position is not this sweep's business. Positions
        settled earlier in the same call ride on the error (``completed``).
        """
        held = {
            p.instrument_id
            for p in self._tracker.portfolio.positions.values()
            if not p.is_flat and self._is_prediction_market_instrument(p.instrument_id)
        }
        quarantined = {
            item.instrument_id
            for item in self.skipped_ledger.items()
            if item.kind is SkippedItemKind.RESOLUTION_RECORD
        }
        if len(held) >= SETTLEMENT_SYSTEMIC_MIN_POSITIONS and held <= quarantined:
            raise NoUsableItemsError(
                "settle_expired_direction_positions",
                tuple(
                    item
                    for item in self.skipped_ledger.items()
                    if item.kind is SkippedItemKind.RESOLUTION_RECORD
                ),
                tuple(trade.instrument_id for trade in settled),
            )

    @staticmethod
    def _is_prediction_market_instrument(instrument_id: str) -> bool:
        return is_binary_prediction_instrument(instrument_id)

    @staticmethod
    def _is_converged_to_binary(close_price: Decimal) -> bool:
        near_zero = abs(close_price) <= _SETTLEMENT_PRICE_TOLERANCE
        near_one = abs(close_price - Decimal("1")) <= _SETTLEMENT_PRICE_TOLERANCE
        return near_zero or near_one

    def _mark_close_kind(self, instrument_id: str, close_price: Decimal) -> MarkCloseKind:
        """Payout (fee-free) vs real liquidation for a mark close.

        ``BINARY_PAYOUT`` only for a prediction-market instrument with NO entry
        in ``_contract_specs`` (per-game ``polymarket_nba:`` ids, kalshi) whose
        price sits within ``BINARY_PAYOUT_PRICE_TOLERANCE`` of 0 or 1. Keyed on
        the registry, not on ``decision.spec``: ``_settlement_decision`` returns
        a spec-less ``SETTLE_AT_MARK`` for registered direction (still active),
        threshold and ath contracts too, and those are unresolved markets that
        must keep paying (rolling crypto up/down).
        """
        with self._contract_specs_lock:
            registered = instrument_id in self._contract_specs
        if registered or not self._is_prediction_market_instrument(instrument_id):
            return MarkCloseKind.LIQUIDATION
        near_zero = abs(close_price) <= BINARY_PAYOUT_PRICE_TOLERANCE
        near_one = abs(close_price - Decimal("1")) <= BINARY_PAYOUT_PRICE_TOLERANCE
        if near_zero or near_one:
            return MarkCloseKind.BINARY_PAYOUT
        return MarkCloseKind.LIQUIDATION

    def _maybe_warn_non_binary_settlement(self, instrument_id: str, close_price: Decimal) -> None:
        """Warn-only flag for non-binary prediction-market closes."""
        if not self._is_prediction_market_instrument(instrument_id):
            return
        if self._is_converged_to_binary(close_price):
            return
        logger.warning(
            "settlement_close_non_binary",
            extra={
                "instrument_id": instrument_id,
                "close_price": str(close_price),
                "end_time": self._end_time.isoformat() if self._end_time else None,
            },
        )
