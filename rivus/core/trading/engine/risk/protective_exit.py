"""Protective exits: the hard and trailing stops the engine runs for a strategy.

A bar is tested against the stop that stood before it. Its own high or low and the settings the
strategy sends at its close move the stop only for the next bar, because a finished bar does not
show whether its high or its low came first.

The close is known to be the bar's last price. When it is at or through the new stop the exit is
decided there: a real venue gets the order at once, a simulated one fills it at the next open.
"""

import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal
from typing import Dict, Optional

from rivus.core.backtesting.checkpoint_codec import decode_checkpoint_value, encode_checkpoint_value
from rivus.core.contracts.portfolio import Portfolio, Position, Trade
from rivus.core.contracts.protective_exit import ProtectiveExitParams, ProtectiveExitState
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.infra.wire_adapter import JsonObject, is_mapping
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.trading.engine.constant import PROTECTIVE_STOP_ORDER_ID_PREFIX
from rivus.core.trading.engine.evaluated_bar import EvaluatedBar
from rivus.core.trading.engine.execution.adapter import ExecutionAdapter, FillResult
from rivus.core.trading.engine.orders.stop_types import (
    StopFillModel,
    StopFillRequest,
    StopSize,
    whole_exit,
)
from rivus.core.trading.exchange import Order

logger = logging.getLogger(__name__)

_TRAIL_STOP_REASON = "Trail StopLimit"
_HARD_STOP_REASON = "Hard StopLimit"
_ARM_EXIT_REASON = "Trail Arm Exit"


@dataclass(frozen=True)
class EntryBar:
    """The bar a position was entered on. ``high``/``low`` None seed the extremes from the entry
    price (a recovered position has no entry bar)."""

    bar_index: int
    timestamp: datetime
    high: Optional[Decimal] = None
    low: Optional[Decimal] = None
    close: Optional[Decimal] = None


@dataclass(frozen=True)
class StandingStop:
    """The stop in force: its level, its limit leg (None for a market stop) and its label."""

    price: Decimal
    limit_price: Optional[Decimal]
    reason: str


@dataclass(frozen=True)
class _OpenClose:
    """A bar between its two halves; ``bar`` is None for the bar that opened the position."""

    timestamp: datetime
    close: Decimal
    bar: Optional[EvaluatedBar] = None
    params_before: Optional[ProtectiveExitParams] = None
    decides: bool = True


@dataclass(frozen=True)
class ProtectiveExitRecomputeContext:
    """Optional recovery metadata for ``recompute_protective_exit_from_fresh_data``."""

    entry_timestamp: Optional[datetime] = None
    now: Optional[datetime] = None
    bars_since_entry: Optional[int] = None
    arm_exit_emitted: bool = False


_DEFAULT_RECOMPUTE_CONTEXT = ProtectiveExitRecomputeContext()


def recompute_protective_exit_from_fresh_data(
    instrument_id: str,
    position: Position,
    bars: Sequence[Bar],
    strategy_trail_params: Optional[ProtectiveExitParams],
    context: ProtectiveExitRecomputeContext = _DEFAULT_RECOMPUTE_CONTEXT,
) -> ProtectiveExitState:
    """Deterministically recompute ``ProtectiveExitState`` from broker position and fresh bars.

    Never trusts pre-restart prices or stop distances. Anchors ``entry_price``
    and ``position_side`` to the broker-synced ``position``, keeps the original
    ``entry_timestamp`` when known (or clamps conservatively to ``now`` for
    positions newly discovered at the broker), computes ``highest_since_entry``
    and ``lowest_since_entry`` uniformly across ``1d`` and ``1h`` fresh
    split-adjusted bars with ``bar.end_ts > entry_timestamp`` initialized with
    ``[entry_price, current_price]``, and applies ``strategy_trail_params``.
    """
    if position.is_flat:
        raise ValueError(f"cannot recompute protective exit for flat position {instrument_id!r}")
    position_side = 1 if position.quantity > 0 else -1
    entry_price = position.entry_price
    current_price = position.current_price
    resolved_now = context.now if context.now is not None else datetime.now(timezone.utc)
    resolved_entry_ts = (
        context.entry_timestamp if context.entry_timestamp is not None else resolved_now
    )

    highs = [entry_price]
    lows = [entry_price]
    if current_price.is_finite() and current_price > 0:
        highs.append(current_price)
        lows.append(current_price)

    post_entry_bars = [b for b in bars if b.end_ts > resolved_entry_ts]
    for bar in post_entry_bars:
        highs.append(Decimal(str(bar.high)))
        lows.append(Decimal(str(bar.low)))

    highest_since_entry = max(highs)
    lowest_since_entry = min(lows)
    resolved_bars_since_entry = (
        context.bars_since_entry if context.bars_since_entry is not None else len(post_entry_bars)
    )

    trail_stop: Optional[Decimal] = None
    trail_armed = False
    trail_active = False
    if strategy_trail_params is not None and strategy_trail_params.trail_distance >= 0:
        if position_side > 0:
            trail_stop = highest_since_entry - strategy_trail_params.trail_distance
            favorable_move = highest_since_entry - entry_price
        else:
            trail_stop = lowest_since_entry + strategy_trail_params.trail_distance
            favorable_move = entry_price - lowest_since_entry
        if strategy_trail_params.arm_distance >= 0:
            as_of_ts = max((b.end_ts for b in post_entry_bars), default=resolved_now)
            armed = favorable_move >= strategy_trail_params.arm_distance or (
                strategy_trail_params.arm_distance == 0 and not strategy_trail_params.exit_on_arm
            )
            trail_armed = armed and resolved_bars_since_entry > 0
            hold_bars_ok = resolved_bars_since_entry >= strategy_trail_params.min_hold_bars
            hold_time_ok = (
                as_of_ts - resolved_entry_ts
            ).total_seconds() >= strategy_trail_params.min_hold_seconds
            trail_active = trail_armed and hold_bars_ok and hold_time_ok

    return ProtectiveExitState(
        instrument_id=instrument_id,
        entry_price=entry_price,
        position_side=position_side,
        entry_bar_index=0,
        entry_timestamp=resolved_entry_ts,
        highest_since_entry=highest_since_entry,
        lowest_since_entry=lowest_since_entry,
        trail_stop=trail_stop,
        trail_armed=trail_armed,
        trail_active=trail_active,
        arm_exit_emitted=context.arm_exit_emitted,
        bars_since_entry=resolved_bars_since_entry,
        params=strategy_trail_params,
        armed_at_recovery=(strategy_trail_params is None),
        unparameterized_warned=False,
    )


class ProtectiveExitEvaluator:
    """Manages protective exit state and evaluates against bar OHLC."""

    def __init__(
        self,
        stop_fill_model: StopFillModel = StopFillModel.LEGACY_STOP_LIMIT,
        restored_exits: Optional[Dict[str, str]] = None,
        stop_size: StopSize = whole_exit,
    ):
        """``restored_exits``: exits a saved paper book had decided, taken up when the position
        is armed at recovery. ``stop_size``: a venue rule for how much of an exit may trade on a
        bar."""
        self._stop_size = stop_size
        self._stop_fill_model = stop_fill_model
        self._restored_exits = {} if restored_exits is None else restored_exits
        self._states: Dict[str, ProtectiveExitState] = {}
        self._recovered_states: Dict[str, ProtectiveExitState] = {}
        # Why the adapter declined the last triggered stop, per instrument. Read
        # (and cleared) by the engine right after ``evaluate``; not checkpointed.
        self._declines: Dict[str, OrderDeclineReason] = {}
        # Unsigned unfilled size of a partial protective fill, popped right after the fill.
        self._partial_unsold: Dict[str, Decimal] = {}
        self._blocked_by: Dict[str, Optional[Order]] = {}
        # Settings sent during the current step; in force from the next one.
        self._sent_params: Dict[str, ProtectiveExitParams] = {}
        # Bars tested against their standing stop whose close is still to be taken.
        self._open_closes: Dict[str, _OpenClose] = {}
        self._closable_overrides: Dict[str, Decimal] = {}
        self._stop_limit_armed: set[str] = set()
        self._stop_limit_submitted: Dict[str, int] = {}

    def set_closable_quantity(self, instrument_id: str, quantity: Optional[Decimal]) -> None:
        """Override the signed close size of ``evaluate`` for ``instrument_id``."""
        if quantity is None:
            self._closable_overrides.pop(instrument_id, None)
        else:
            self._closable_overrides[instrument_id] = quantity

    def _stop_at(
        self, state: ProtectiveExitState, params: ProtectiveExitParams, price: Decimal, reason: str
    ) -> StandingStop:
        # The market model sends a pure stop (no limit leg).
        if self._stop_fill_model is StopFillModel.MARKET_WORST_OF_BAR:
            return StandingStop(price, None, reason)
        slip = Decimal(str(1 - state.position_side * params.stop_limit_slip_bps / 10000))
        return StandingStop(price, price * slip, reason)

    def take_decline(self, instrument_id: str) -> Optional[OrderDeclineReason]:
        """Pop the adapter's decline reason from the last ``evaluate`` call."""
        return self._declines.pop(instrument_id, None)

    def take_unsold(self, instrument_id: str) -> Optional[Decimal]:
        """Pop the unsigned unfilled size of a partial fill from the last protective exit."""
        return self._partial_unsold.pop(instrument_id, None)

    def take_blocking_order(self, instrument_id: str) -> Optional[Order]:
        """The customer's order that the last exit of the instrument ran into, once."""
        return self._blocked_by.pop(instrument_id, None)

    def take_stop_limit_submitted(self, instrument_id: str) -> int:
        """Pop protective stop-limit submissions recorded on the last evaluation."""
        return self._stop_limit_submitted.pop(instrument_id, 0)

    def export_stop_limit_armed(self) -> list[str]:
        """Active guarded instruments whose simulated stop-limit was already counted."""
        return sorted(self._stop_limit_armed & self._states.keys())

    def restore_stop_limit_armed(self, instrument_ids: Collection[str]) -> None:
        """Restore armed stop-limit deduplication state from a continuation checkpoint."""
        self._stop_limit_armed = set(instrument_ids) & self._states.keys()

    def _note_stop_limit_armed(
        self,
        state: ProtectiveExitState,
        stop: Optional[StandingStop],
        adapter: ExecutionAdapter,
    ) -> None:
        if (
            adapter.is_simulated
            and stop is not None
            and stop.limit_price is not None
            and state.instrument_id not in self._stop_limit_armed
        ):
            self._stop_limit_armed.add(state.instrument_id)
            self._stop_limit_submitted[state.instrument_id] = (
                self._stop_limit_submitted.get(state.instrument_id, 0) + 1
            )

    @property
    def active_instruments(self) -> list:
        return list(self._states.keys())

    def has_state(self, instrument_id: str) -> bool:
        return instrument_id in self._states

    def get_state(self, instrument_id: str) -> Optional[ProtectiveExitState]:
        return self._states.get(instrument_id)

    def _decode_checkpoint_states(self, state: JsonObject) -> Dict[str, ProtectiveExitState]:
        if set(state) != {"states"}:
            raise ValueError("ProtectiveExitEvaluator checkpoint fields do not match schema")
        states = decode_checkpoint_value(state["states"])
        if not is_mapping(states):
            raise ValueError("invalid ProtectiveExitEvaluator checkpoint state")
        decoded: Dict[str, ProtectiveExitState] = {}
        for key, item in states.items():
            if type(item) is not ProtectiveExitState:
                raise ValueError("invalid ProtectiveExitEvaluator checkpoint state")
            decoded[str(key)] = item
        return decoded

    def load_recovered_states(self, state: JsonObject) -> None:
        """Stage persisted protective-exit states for ``on_entry(..., armed_at_recovery=True)``."""
        self._recovered_states = self._decode_checkpoint_states(state)

    def has_recovered_state(self, instrument_id: str) -> bool:
        """True while a pre-restart persisted state for ``instrument_id`` awaits recovery arming."""
        return instrument_id in self._recovered_states

    def clear_recovered_state(self, instrument_id: str) -> None:
        """Drop any unclaimed pre-restart state, and the exit decided for the position it guarded,
        once a fresh post-restart entry opens."""
        self._recovered_states.pop(instrument_id, None)
        self._restored_exits.pop(instrument_id, None)

    def decided_reasons(self) -> Dict[str, str]:
        """Why, per instrument whose exit is decided and fills at its next open (simulated only)."""
        return {
            i: state.decided_exit
            for i, state in self._states.items()
            if state.decided_exit is not None
        }

    def decided_exits(self) -> frozenset[str]:
        return frozenset(self.decided_reasons())

    def is_exit_decided(self, instrument_id: str) -> bool:
        state = self._states.get(instrument_id)
        return state is not None and state.decided_exit is not None

    def withdraw_decision(self, instrument_id: str) -> None:
        self._states[instrument_id].decided_exit = None

    def get_recovered_state(self, instrument_id: str) -> Optional[ProtectiveExitState]:
        """Read-only lookup of a staged pre-restart persisted state."""
        return self._recovered_states.get(instrument_id)

    def recompute_from_fresh_data(
        self,
        instrument_id: str,
        position: Position,
        bars: Sequence[Bar],
        strategy_trail_params: Optional[ProtectiveExitParams],
        context: ProtectiveExitRecomputeContext = _DEFAULT_RECOMPUTE_CONTEXT,
    ) -> ProtectiveExitState:
        """Install a freshly recomputed ``ProtectiveExitState`` and drop stale recovered state."""
        recomputed = recompute_protective_exit_from_fresh_data(
            instrument_id=instrument_id,
            position=position,
            bars=bars,
            strategy_trail_params=strategy_trail_params,
            context=context,
        )
        self._recovered_states.pop(instrument_id, None)
        self._stop_limit_armed.discard(instrument_id)
        self._states[instrument_id] = recomputed
        return recomputed

    def on_entry(
        self,
        instrument_id: str,
        entry_price: Decimal,
        side: int,
        entry_bar: EntryBar,
        armed_at_recovery: bool = False,
    ) -> None:
        """Initialize protective exit state for a new position.

        As in PineScript, highest/lowest-since-entry seed from ``entry_bar``'s high/low when it
        carries them, not just ``entry_price``.

        ``armed_at_recovery`` marks a position seeded by
        ``UnifiedRealtimeEngine._arm_protective_exit_for_recovered_positions``
        rather than a fresh entry. When a persisted state for the same side was
        loaded via ``load_recovered_states``, that state (params, trail extremes,
        and entry anchor) is restored intact instead of resetting to unparameterized.
        ``armed_at_recovery=False`` leaves ``_recovered_states`` untouched so a
        startup reconciliation delta trade cannot wipe persisted stop params before
        recovery arming runs.
        """
        self._stop_limit_armed.discard(instrument_id)
        if armed_at_recovery:
            saved = self._recovered_states.pop(instrument_id, None)
            if saved is not None and saved.position_side == side:
                self._states[instrument_id] = replace(
                    saved,
                    armed_at_recovery=(saved.params is None),
                    decided_exit=self._restored_exits.pop(instrument_id, None),
                )
                logger.debug(
                    f"ProtectiveExit: restored {instrument_id} side={side} "
                    f"entry={saved.entry_price} has_params={saved.params is not None}"
                )
                return
        # A close decides an exit, so ``entry_bar`` carries one only when the entry came before it.
        # RALPH_ITER_47: Use bar extremes if available, else fall back to entry_price
        highest = entry_bar.high if entry_bar.high is not None else entry_price
        lowest = entry_bar.low if entry_bar.low is not None else entry_price
        self._states[instrument_id] = ProtectiveExitState(
            instrument_id=instrument_id,
            entry_price=entry_price,
            position_side=side,
            entry_bar_index=entry_bar.bar_index,
            entry_timestamp=entry_bar.timestamp,
            highest_since_entry=highest,
            lowest_since_entry=lowest,
            armed_at_recovery=armed_at_recovery,
        )
        state = self._states[instrument_id]
        self._adopt_sent_params(state)
        stop = self._standing_stop(state, entry_bar.timestamp)
        if (
            stop is not None
            and entry_bar.close is not None
            and _is_through(state, stop.price, entry_bar.close)
        ):
            state.decided_exit = stop.reason
        # A flip replaces the position: what was left of the old one's bar is not the new one's.
        self._open_closes.pop(instrument_id, None)
        if entry_bar.close is not None and not armed_at_recovery:
            self._open_closes[instrument_id] = _OpenClose(entry_bar.timestamp, entry_bar.close)
        if armed_at_recovery:
            state.decided_exit = self._restored_exits.pop(instrument_id, None)
        logger.debug(
            f"ProtectiveExit: on_entry {instrument_id} side={side} "
            f"entry={entry_price} bar_high={highest} bar_low={lowest}"
        )

    def on_add(self, instrument_id: str, new_avg_price: Decimal) -> None:
        """
        Handle pyramid add.

        PineScript keeps entryPriceLong/Short anchored to the initial entry
        (it only sets entryPrice on first entry), so we intentionally do NOT
        update entry_price here. This keeps arm/hard-stop thresholds stable
        across adds and matches PineScript behavior.
        """
        state = self._states.get(instrument_id)
        if state is None:
            return
        logger.debug(
            f"ProtectiveExit: on_add {instrument_id} new_avg={new_avg_price} "
            f"(entry_price preserved)"
        )

    def apply_split(self, instrument_id: str, ratio: Decimal) -> None:
        """Re-scale active and recovered protective-exit price levels, and the settings sent at
        the last close, for a stock split of ``ratio``."""
        if not ratio.is_finite() or ratio <= 0:
            raise ValueError(f"split ratio must be finite and positive, got {ratio!r}")
        if ratio == Decimal("1"):
            return
        sent = self._sent_params.get(instrument_id)
        if sent is not None:
            self._sent_params[instrument_id] = _params_after_split(sent, ratio)
        for state in (
            self._states.get(instrument_id),
            self._recovered_states.get(instrument_id),
        ):
            if state is not None:
                _scale_state(state, ratio)

    def update_params(
        self,
        instrument_id: str,
        params: ProtectiveExitParams,
    ) -> None:
        """Take the settings the strategy sent at this bar's close, for use from the next bar.

        They are kept for the rest of the step even with no position, so an entry that fills in
        the same step is protected from its next bar. Params persist until replaced: a strategy
        that stops sending them keeps its last stop, one that never sends any has none
        (``evaluate`` logs ``protective_exit_state_unparameterized``).
        """
        self._sent_params[instrument_id] = params

    def _adopt_sent_params(self, state: ProtectiveExitState) -> None:
        params = self._sent_params.get(state.instrument_id)
        if params is None:
            return
        if state.params is None and state.unparameterized_warned:
            logger.info(
                "protective_exit_state_parameterized",
                extra={
                    "instrument_id": state.instrument_id,
                    "bars_since_entry": state.bars_since_entry,
                },
            )
        if _has_negative_distance(params) and not (
            state.params is not None and _has_negative_distance(state.params)
        ):
            logger.warning(
                "protective_exit_negative_distance_is_no_stop",
                extra={
                    "instrument_id": state.instrument_id,
                    "trail_distance": str(params.trail_distance),
                    "arm_distance": str(params.arm_distance),
                    "hard_stop_distance": str(params.hard_stop_distance),
                },
            )
        self._put_in_force(state, params)

    def _put_in_force(self, state: ProtectiveExitState, params: ProtectiveExitParams) -> None:
        state.params = params
        state.unparameterized_warned = False
        if state.trail_stop is None:
            self._tighten_trail(state, params)

    def reached_stop(self, bar: Bar, timestamp: datetime) -> Optional[StandingStop]:
        """The stop that stood before ``bar``, if the bar reaches it. None for a
        decided exit, which fills at the open."""
        state = self._states.get(bar.instrument_id)
        if state is None or state.decided_exit is not None:
            return None
        stop = self._standing_stop(state, timestamp)
        extreme = Decimal(str(bar.low if state.position_side > 0 else bar.high))
        return stop if stop is not None and _is_through(state, stop.price, extreme) else None

    def _maybe_arm_recovered_params(
        self, state: ProtectiveExitState, adapter: ExecutionAdapter
    ) -> None:
        if state.armed_at_recovery and state.params is None and not adapter.is_simulated:
            self._adopt_sent_params(state)

    def evaluate(
        self,
        instrument_id: str,
        bar: Bar,
        timestamp: datetime,
        adapter: ExecutionAdapter,
        portfolio: Portfolio,
    ) -> Optional[Trade]:
        """Exit at the stop that stood before ``bar``, then move the stop for the next bar."""
        trade = self.test_standing_stop(instrument_id, bar, timestamp, adapter, portfolio)
        if trade is not None:
            self._open_closes.pop(instrument_id, None)
            return trade
        return self.take_close(instrument_id, adapter, portfolio)

    def open_closes(self) -> list[str]:
        """Instruments whose bar close of this step is still to be taken."""
        return list(self._open_closes)

    def test_standing_stop(
        self,
        instrument_id: str,
        bar: Bar,
        timestamp: datetime,
        adapter: ExecutionAdapter,
        portfolio: Portfolio,
    ) -> Optional[Trade]:
        """The first half of a bar: fill a decided exit, or exit at the stop that stood before
        ``bar``. The stop moves in ``take_close``, after this bar's settings are sent."""
        self._open_closes.pop(instrument_id, None)
        state = self._states.get(instrument_id)
        if state is None:
            return None

        # Verify position still exists. This check moved AHEAD of the
        # params check so the unparameterized warning below can only fire for an
        # actually-HELD position. Both orderings return None, so no caller sees
        # a behaviour change; the ordering only decides which of the two
        # invariant violations a given state is reported as. State on a FLAT
        # position is the orphaned-state case, already surfaced by
        # ``UnifiedRealtimeEngine.evict_retired_instrument`` — reporting it here
        # as "unprotected" too would be wrong (nothing needs protecting) and
        # would double-report the same leak from a per-bar hot loop.
        position = portfolio.get_position(instrument_id)
        if position is None or position.is_flat:
            return None

        evaluated = EvaluatedBar(
            bar=bar,
            high=Decimal(str(bar.high)),
            low=Decimal(str(bar.low)),
            close=Decimal(str(bar.close)),
            timestamp=timestamp,
        )
        override = self._closable_overrides.get(instrument_id)
        quantity = self._stop_size(
            instrument_id,
            -position.quantity if override is None else override,
            bar,
        )
        if quantity == 0:
            self._closable_overrides.pop(instrument_id, None)
            return None
        decided = state.decided_exit
        if decided is not None:
            self._closable_overrides.pop(instrument_id, None)
            self._take_bar(state, evaluated)
            return self._fill_decided_exit(state, decided, evaluated, adapter, quantity)

        self._maybe_arm_recovered_params(state, adapter)
        is_long = state.position_side > 0
        pending = _OpenClose(timestamp, evaluated.close, evaluated, state.params)
        stop_before = self._standing_stop(state, timestamp)
        self._note_stop_limit_armed(state, stop_before, adapter)
        self._open_closes[instrument_id] = pending

        if stop_before is not None and _is_through(
            state, stop_before.price, evaluated.low if is_long else evaluated.high
        ):
            trade = self._exit_at_stop(state, stop_before, evaluated, adapter, quantity)
            # What the bar did not fill of a simulated stop: a close through the stop still decides.
            self._open_closes[instrument_id] = replace(pending, decides=adapter.is_simulated)
            if not adapter.is_simulated or trade is not None:
                self._closable_overrides.pop(instrument_id, None)
            return trade
        return None

    def take_close(
        self, instrument_id: str, adapter: ExecutionAdapter, portfolio: Portfolio
    ) -> Optional[Trade]:
        """The second half of a bar: take its settings and best price into the stop, then decide
        an exit if the close is through it. A real venue gets the exit order at once."""
        pending = self._open_closes.pop(instrument_id, None)
        state = self._states.get(instrument_id)
        position = portfolio.get_position(instrument_id)
        if pending is None or state is None or position is None or position.is_flat:
            return None
        timestamp = pending.timestamp
        evaluated = pending.bar
        if evaluated is None:
            self._closable_overrides.pop(instrument_id, None)
            # The opening bar: only its close can decide, and only in simulation.
            self._adopt_sent_params(state)
            stop = self._standing_stop(state, timestamp)
            if stop is not None and _is_through(state, stop.price, pending.close):
                state.decided_exit = stop.reason
            return None
        quantity = self._stop_size(
            instrument_id, self._resolve_close_quantity(instrument_id, position), evaluated.bar
        )
        if quantity == 0:
            return None
        params_before = pending.params_before
        restored_stop = None
        if state.armed_at_recovery and state.params is None:
            # The position and its stop stood before the restart; only the settings were lost. This
            # holds for the first bar that brings settings again, however late.
            self._adopt_sent_params(state)
            params_before = state.params
            restored_stop = self._standing_stop(state, timestamp)
            self._note_stop_limit_armed(state, restored_stop, adapter)
        self._take_bar(state, evaluated)
        if not pending.decides:
            return None
        if restored_stop is not None and _is_through(
            state,
            restored_stop.price,
            evaluated.low if state.position_side > 0 else evaluated.high,
        ):
            trade = self._exit_at_stop(state, restored_stop, evaluated, adapter, quantity)
            if trade is not None or not adapter.is_simulated:
                return trade
            # A simulated stop-limit the bar did not fill: a close through the stop still decides.
        if params_before is not None and self._arm_exit_due(state, params_before, timestamp):
            return self._exit_on_arm(state, evaluated, adapter, quantity)

        params = state.params
        if params is None:
            self._warn_if_recovered_without_stop(state, position)
            return None
        return self._exit_at_close(state, params, evaluated, adapter, quantity)

    def _exit_at_close(
        self,
        state: ProtectiveExitState,
        params: ProtectiveExitParams,
        evaluated: EvaluatedBar,
        adapter: ExecutionAdapter,
        quantity: Decimal,
    ) -> Optional[Trade]:
        timestamp = evaluated.timestamp
        stop = self._standing_stop(state, timestamp)
        if stop is not None and _is_through(state, stop.price, evaluated.close):
            if not adapter.is_simulated:
                return self._exit_at_stop(state, stop, evaluated, adapter, quantity)
            state.decided_exit = stop.reason
        elif self._arm_exit_due(state, params, timestamp):
            if not adapter.is_simulated:
                return self._exit_on_arm(state, evaluated, adapter, quantity)
            state.decided_exit = _ARM_EXIT_REASON
        return None

    def _resolve_close_quantity(self, instrument_id: str, position: Position) -> Decimal:
        override = self._closable_overrides.pop(instrument_id, None)
        return -position.quantity if override is None else override

    def _warn_if_recovered_without_stop(
        self, state: ProtectiveExitState, position: Position
    ) -> None:
        # A held position with no params has NO stop of
        # any kind. ``params`` is never reset once set (see
        # ``update_params``), so reaching this branch means the strategy
        # has NEVER emitted TRAIL for this position — there is no "was
        # parameterized, then stopped" case in this codebase today. That
        # makes this a genuine invariant violation for exactly one
        # population: a position armed by the recovery pass
        # (``armed_at_recovery``), which by construction expects a
        # follow-up TRAIL signal. Every other strategy that simply never
        # uses TRAIL — most of the fleet — leaves every held position
        # permanently unparameterized by design (see ``update_params``'s
        # docstring); warning about THAT is a false positive, and at
        # per-bar-per-instrument frequency it is also what produced a
        # floods the logs.
        #
        # The ``> 1`` gate still keeps the recovery-arming detection
        # truthful rather than noisy: a fresh entry's params legitimately
        # arrive on the NEXT bar (``bars_since_entry`` == 1).
        # ``unparameterized_warned`` makes it edge-triggered — one WARNING
        # when the position enters the unprotected state, one INFO in
        # ``_adopt_sent_params`` if it ever clears — instead of once per bar
        # for as long as it persists.
        if (
            state.bars_since_entry > 1
            and state.armed_at_recovery
            and not state.unparameterized_warned
        ):
            state.unparameterized_warned = True
            logger.warning(
                "protective_exit_state_unparameterized",
                extra={
                    "instrument_id": state.instrument_id,
                    "bars_since_entry": state.bars_since_entry,
                    "side": state.position_side,
                    "quantity": str(position.quantity),
                },
            )

    def on_exit(self, instrument_id: str) -> None:
        """Clear state when position is closed."""
        self._stop_limit_armed.discard(instrument_id)
        if instrument_id in self._states:
            del self._states[instrument_id]
            logger.debug(f"ProtectiveExit: on_exit {instrument_id}")

    def tick(self, paused_instruments: Collection[str] = ()) -> None:
        """Start a step: put the last step's settings in force and count one more bar held."""
        # A step cut short by a failing strategy leaves its closes untaken.
        self._open_closes.clear()
        self._put_sent_params_in_force()
        for instrument_id, state in self._states.items():
            if instrument_id in paused_instruments:
                continue
            state.bars_since_entry += 1

    def _put_sent_params_in_force(self) -> None:
        for state in self._states.values():
            self._adopt_sent_params(state)
        self._sent_params.clear()

    def export_checkpoint_state(self) -> dict[str, object]:
        self._put_sent_params_in_force()
        return {"states": encode_checkpoint_value(self._states)}

    def export_saved_state(self, held: Optional[Collection[str]] = None) -> JsonObject:
        """The states as the next step starts from them, for the durable store of a running bot.
        A save falls inside a step, so nothing here changes. Decided exits are saved with the
        pending orders only, which an image that does not know them reads too. When ``held`` is
        given, any still-unclaimed recovered state for a held instrument is included so a save
        during startup split reconciliation preserves it before recovery arming runs."""
        states: Dict[str, ProtectiveExitState] = {}
        if held is not None:
            for i, state in self._recovered_states.items():
                if i in held:
                    states[i] = self._at_next_step(state)
        for i, state in self._states.items():
            states[i] = self._at_next_step(state)
        return {"states": encode_checkpoint_value(states)}

    def _at_next_step(self, state: ProtectiveExitState) -> ProtectiveExitState:
        coming = replace(state, decided_exit=None)
        params = self._sent_params.get(state.instrument_id)
        if params is not None:
            self._put_in_force(coming, params)
        return coming

    def restore_checkpoint_state(self, state: JsonObject) -> None:
        self._states = self._decode_checkpoint_states(state)
        self._sent_params.clear()
        self._stop_limit_armed.clear()
        self._stop_limit_submitted.clear()

    def _take_bar(self, state: ProtectiveExitState, evaluated: EvaluatedBar) -> None:
        """Move the stop on: this bar's settings, then its best price."""
        self._adopt_sent_params(state)
        params = state.params
        if params is None:
            return
        is_long = state.position_side > 0
        if is_long and evaluated.high > state.highest_since_entry:
            state.highest_since_entry = evaluated.high
        elif not is_long and evaluated.low < state.lowest_since_entry:
            state.lowest_since_entry = evaluated.low
        else:
            return
        self._tighten_trail(state, params)

    def _tighten_trail(self, state: ProtectiveExitState, params: ProtectiveExitParams) -> None:
        if params.trail_distance < 0:
            return
        if state.position_side > 0:
            trail = max(state.highest_since_entry, state.entry_price) - params.trail_distance
            state.trail_stop = trail if state.trail_stop is None else max(state.trail_stop, trail)
        else:
            trail = min(state.lowest_since_entry, state.entry_price) + params.trail_distance
            state.trail_stop = trail if state.trail_stop is None else min(state.trail_stop, trail)

    def _trail_active(
        self, state: ProtectiveExitState, params: ProtectiveExitParams, timestamp: datetime
    ) -> bool:
        """Whether the trail is armed by the best price so far and its minimum hold is over."""
        if params.trail_distance < 0 or params.arm_distance < 0:
            return False
        favorable_move = (
            state.highest_since_entry - state.entry_price
            if state.position_side > 0
            else state.entry_price - state.lowest_since_entry
        )
        # Without an arm distance the trail stands from the entry, also while the best price is
        # worse than the entry price. An exit at the arm price needs that price.
        armed = favorable_move >= params.arm_distance or (
            params.arm_distance == 0 and not params.exit_on_arm
        )
        state.trail_armed = armed and state.bars_since_entry > 0
        held_seconds = (timestamp - state.entry_timestamp).total_seconds()
        state.trail_active = (
            state.trail_armed
            and state.bars_since_entry >= params.min_hold_bars
            and held_seconds >= params.min_hold_seconds
        )
        return state.trail_active

    def _standing_stop(
        self, state: ProtectiveExitState, timestamp: datetime
    ) -> Optional[StandingStop]:
        """The tighter of the hard stop and the active trail; the minimum hold gates only the
        trail."""
        params = state.params
        if params is None:
            return None
        is_long = state.position_side > 0
        hard_stop: Optional[Decimal] = None
        if params.hard_stop_distance >= 0:
            hard_stop = state.entry_price - state.position_side * params.hard_stop_distance
        trail_stop = state.trail_stop if self._trail_active(state, params, timestamp) else None
        if trail_stop is not None and (
            hard_stop is None or (trail_stop >= hard_stop if is_long else trail_stop <= hard_stop)
        ):
            return self._stop_at(state, params, trail_stop, _TRAIL_STOP_REASON)
        if hard_stop is None:
            return None
        return self._stop_at(state, params, hard_stop, _HARD_STOP_REASON)

    def _arm_exit_due(
        self, state: ProtectiveExitState, params: ProtectiveExitParams, timestamp: datetime
    ) -> bool:
        return (
            params.exit_on_arm
            and not state.arm_exit_emitted
            and self._trail_active(state, params, timestamp)
        )

    def _exit_at_stop(
        self,
        state: ProtectiveExitState,
        stop: StandingStop,
        evaluated: EvaluatedBar,
        adapter: ExecutionAdapter,
        quantity: Decimal,
    ) -> Optional[Trade]:
        if quantity == 0:
            return None
        result = adapter.try_fill_stop_order(
            StopFillRequest(
                instrument_id=state.instrument_id,
                order_id=f"{PROTECTIVE_STOP_ORDER_ID_PREFIX}{state.instrument_id}",
                quantity=quantity,
                stop_price=stop.price,
                # Live sends a market order: an exit that protects a position must not wait there.
                limit_price=stop.limit_price if adapter.is_simulated else None,
            ),
            evaluated.bar,
            evaluated.timestamp,
        )
        if not (adapter.is_simulated or result.filled or result.declined):
            result = replace(result, declined=OrderDeclineReason.STOP_NOT_FILLED)
        return self._booked(state, result, stop.reason, evaluated)

    def _exit_on_arm(
        self,
        state: ProtectiveExitState,
        evaluated: EvaluatedBar,
        adapter: ExecutionAdapter,
        quantity: Decimal,
    ) -> Optional[Trade]:
        """Market exit at this bar's close: the bar reached the arm price before it closed."""
        if quantity == 0:
            return None
        result = adapter.try_fill_market_order_on_close(
            state.instrument_id,
            f"protective-exit-arm:{state.instrument_id}",
            quantity,
            evaluated.bar,
            evaluated.timestamp,
        )
        # A partial fill stays eligible: the next bar sizes the exit from what is left.
        if result.filled and not result.partial:
            state.arm_exit_emitted = True
        return self._booked(state, result, _ARM_EXIT_REASON, evaluated)

    def _fill_decided_exit(
        self,
        state: ProtectiveExitState,
        reason: str,
        evaluated: EvaluatedBar,
        adapter: ExecutionAdapter,
        quantity: Decimal,
    ) -> Optional[Trade]:
        """Market exit at this bar's open, wherever it is: the last close already decided it."""
        if quantity == 0:
            return None
        # The on-close call skips execution policies and intent routing, as every protective exit
        # does; pricing it at the open is the only difference.
        at_open = replace(evaluated.bar, close=evaluated.bar.open)
        result = adapter.try_fill_market_order_on_close(
            state.instrument_id,
            f"{PROTECTIVE_STOP_ORDER_ID_PREFIX}{state.instrument_id}",
            quantity,
            at_open,
            evaluated.timestamp,
        )
        return self._booked(state, result, reason, evaluated)

    def _booked(
        self,
        state: ProtectiveExitState,
        result: FillResult,
        reason: str,
        evaluated: EvaluatedBar,
    ) -> Optional[Trade]:
        """The labelled fill, or None with the decline kept. Reaching the stop is not an exit: the
        adapter can decline, so only a fill is logged as one."""
        self._blocked_by[state.instrument_id] = result.blocked_by
        if result.declined is not None:
            self._declines[state.instrument_id] = result.declined
        detail = {
            "instrument_id": state.instrument_id,
            "side": state.position_side,
            "reason": reason,
            "timestamp": evaluated.timestamp.isoformat(),
            "entry_price": str(state.entry_price),
            "trail_stop": str(state.trail_stop),
            "bar_volume": str(evaluated.bar.volume),
        }
        if not result.filled or result.trade is None:
            logger.debug("protective_exit_condition_met_without_fill", extra=detail)
            return None
        if result.partial and abs(result.remaining_quantity) > 0:
            self._partial_unsold[state.instrument_id] = abs(result.remaining_quantity)
        logger.info(
            "protective_exit_filled", extra={**detail, "fill_price": str(result.trade.price)}
        )
        return replace(
            result.trade,
            reason=reason,
            fill_type="market" if reason == _ARM_EXIT_REASON else "stop",
        )


def _scale_state(state: ProtectiveExitState, ratio: Decimal) -> None:
    state.entry_price = state.entry_price / ratio
    state.highest_since_entry = state.highest_since_entry / ratio
    state.lowest_since_entry = state.lowest_since_entry / ratio
    if state.trail_stop is not None:
        state.trail_stop = state.trail_stop / ratio
    if state.params is not None:
        state.params = _params_after_split(state.params, ratio)


def _params_after_split(params: ProtectiveExitParams, ratio: Decimal) -> ProtectiveExitParams:
    return replace(
        params,
        trail_distance=params.trail_distance / ratio,
        arm_distance=params.arm_distance / ratio,
        hard_stop_distance=params.hard_stop_distance / ratio,
    )


def _has_negative_distance(params: ProtectiveExitParams) -> bool:
    return min(params.trail_distance, params.arm_distance, params.hard_stop_distance) < 0


def _is_through(state: ProtectiveExitState, stop: Decimal, price: Decimal) -> bool:
    return price <= stop if state.position_side > 0 else price >= stop
