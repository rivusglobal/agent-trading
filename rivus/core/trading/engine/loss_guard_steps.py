"""The strategy loss limits: per trade, overall, and daily. One check for backtest, paper and live.

Checked at the end of every bar. A close is a market order at that bar's close, the only exit a
live engine, which sees finished bars, can make; so simulated runs exit the same way.
"""

import logging
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable, List, Mapping, Optional, Set

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Position
from rivus.core.contracts.signal import Signal, SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.trading.engine.account_comparison import closable_position_quantity
from rivus.core.trading.engine.constant import LOSS_LIMIT_ORDER_ID_PREFIX
from rivus.core.trading.engine.orders.errors import OrderCancelHeldError
from rivus.core.trading.engine.orders.loss_guard_fence import (
    LOSS_GUARD_SYNC_REQUIRED_ENV,
    LossGuardSyncPort,
    LossGuardSyncUnavailableError,
)
from rivus.core.trading.engine.risk.pre_trade_limits import (
    PreTradeLimits,
    default_pre_trade_limits,
)
from rivus.core.trading.engine.step_recording import _StepOutcome
from rivus.core.trading.engine.trading_engine_state import TradingEngineState
from rivus.core.trading.execution.settlement_currency import require_one_currency
from rivus.core.trading.live.state_records import StateCorruptionError

if TYPE_CHECKING:
    from rivus.core.trading.live.io import StateStore

logger = logging.getLogger(__name__)


class LossStop(StrEnum):
    OVERALL = "overall_loss_limit"
    DAILY = "daily_loss_limit"


TRADE_LOSS_REASON = "Loss limit per trade"
_LOST_STATE = (
    "Stopped: the saved state of the loss limits {}. The bot does not trade on with fresh "
    "limits. Stop it and start a new one."
)
#: Set by the server for a run it already saw keeping a loss limit: it must find its state.
LOSS_GUARD_RAN_ENV = "RIVUS_LOSS_GUARD_RAN"
#: Set by the server for a restarted live run whose loss-limit state could not be carried over:
#: if the state file is missing on disk, open no new positions while letting the strategy close.
LOSS_GUARD_LIVE_CLOSE_ONLY_ENV = "RIVUS_LOSS_GUARD_LIVE_CLOSE_ONLY"
#: How many closes a run keeps for its owner's messages.
LOSS_CLOSES_KEPT = 100
_STOP_REASONS = {
    LossStop.OVERALL: "Overall loss limit",
    LossStop.DAILY: "Daily loss stop",
}


@dataclass
class LossGuardState:
    """What a restart must not forget. ``day`` is the UTC day a bar opens on."""

    day: Optional[date] = None
    day_start_equity: Optional[Decimal] = None
    last_equity: Optional[Decimal] = None
    overall_stopped: bool = False
    daily_stopped: bool = False
    #: ``{instrument: limit name}``: closes a limit still owes. One stays owed until the
    #: position is flat: past a price recovery, a new UTC day, a refused or partial fill.
    closing: Mapping[str, str] = field(default_factory=dict)
    #: The run that saved this: a new run does not inherit an old run's stop.
    run: Optional[str] = None
    #: Live bot restarted without its saved loss-limit record: opens no new positions; strategy
    #: may still close existing open positions until the owner stops it or confirms.
    close_only: bool = False
    #: True once this state was durably acknowledged by the server sync channel.
    server_synced: bool = False

    @property
    def stop(self) -> Optional[LossStop]:
        if self.overall_stopped:
            return LossStop.OVERALL
        return LossStop.DAILY if self.daily_stopped else None

    def to_dict(self) -> dict[str, object]:
        return {
            "day": None if self.day is None else self.day.isoformat(),
            "day_start_equity": _text(self.day_start_equity),
            "last_equity": _text(self.last_equity),
            "overall_stopped": self.overall_stopped,
            "daily_stopped": self.daily_stopped,
            "closing": dict(self.closing),
            "run": self.run,
            "close_only": self.close_only,
            "server_synced": self.server_synced,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "LossGuardState":
        day = data["day"]
        return cls(
            day=None if day is None else date.fromisoformat(str(day)),
            day_start_equity=_decimal(data["day_start_equity"]),
            last_equity=_decimal(data["last_equity"]),
            overall_stopped=data["overall_stopped"] is True,
            daily_stopped=data["daily_stopped"] is True,
            closing=_owed(data["closing"]),
            run=None if data["run"] is None else str(data["run"]),
            close_only=data.get("close_only") is True,
            server_synced=data.get("server_synced") is True,
        )


def _text(value: Optional[Decimal]) -> Optional[str]:
    return None if value is None else str(value)


def _decimal(value: object) -> Optional[Decimal]:
    return None if value is None else Decimal(str(value))


def _owed(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        raise TypeError(f"not the closes owed: {value!r}")
    return {str(instrument): str(reason) for instrument, reason in value.items()}


def _current_run() -> Optional[str]:
    return read_process_env("RIVUS_ENGINE_ID") or None


def has_loss_limit(limits: Optional[PreTradeLimits]) -> bool:
    return limits is not None and any(
        value is not None
        for value in (
            limits.max_trade_loss_pct,
            limits.max_overall_loss_pct,
            limits.max_daily_loss_pct,
        )
    )


def _trade_loss_reached(position: Position, bar: Bar, pct: Decimal) -> bool:
    if position.quantity > 0:
        return Decimal(str(bar.low)) <= position.entry_price * (1 - pct)
    return Decimal(str(bar.high)) >= position.entry_price * (1 + pct)


def _same_position(earlier: Optional[Position], now: Position) -> bool:
    """Held before this step's fills on the side it is held now."""
    return (
        earlier is not None and not earlier.is_flat and (earlier.quantity > 0) == (now.quantity > 0)
    )


def _close_only_cancel_ids(
    orders: tuple[PendingOrder, ...],
    held: Decimal,
    *,
    is_closing: Callable[[str], bool],
    is_engine_owned: Callable[[str], bool],
) -> frozenset[str]:
    """Order IDs among ``orders`` that may not survive in close-only mode.

    When flat, every resting order is cancelled. While holding a position, only engine-owned
    sub-minimum top-ups, opposite-side ``reduce_only`` stops, and opposite-side orders recorded
    as closing when queued (up to ``abs(held)``) may stay open.
    """
    if held == 0:
        return frozenset(order.order_id for order in orders)
    remaining = abs(held)
    cancel: list[str] = []
    for order in orders:
        if is_engine_owned(order.order_id):
            continue
        if order.quantity == 0:
            cancel.append(order.order_id)
            continue
        opposite = (order.quantity > 0) != (held > 0)
        if order.reduce_only:
            if not opposite:
                cancel.append(order.order_id)
            continue
        if not opposite or not is_closing(order.order_id):
            cancel.append(order.order_id)
            continue
        size = abs(order.quantity)
        if size > remaining:
            cancel.append(order.order_id)
            continue
        remaining -= size
    return frozenset(cancel)


class EngineLossGuardSteps(TradingEngineState):
    _loss_unchecked: frozenset[str] = frozenset()
    _loss_closes: tuple[dict[str, str], ...] = ()
    #: ``{instrument: limit name}``: owed closes whose failure the owner was already told.
    _loss_failed: Mapping[str, str] = MappingProxyType({})
    _loss_sync: Optional[LossGuardSyncPort] = None

    def bind_loss_guard_sync(self, sync: Optional[LossGuardSyncPort]) -> None:
        """Attach the parent persistence link used to sync loss-limit state."""
        self._loss_sync = sync

    @property
    def loss_closes(self) -> list[dict[str, str]]:
        """What the limits sent and what filled, oldest first: the owner is told each."""
        return list(self._loss_closes)

    def _note_loss_close(
        self,
        instrument_id: str,
        reason: str,
        sent: Decimal,
        filled: Decimal,
        step_cut: datetime,
    ) -> None:
        # A close that keeps failing is one message, not one per bar.
        if filled == 0 and self._loss_failed.get(instrument_id) == reason:
            return
        failed = {i: r for i, r in self._loss_failed.items() if i != instrument_id}
        self._loss_failed = failed if filled else {**failed, instrument_id: reason}
        close = {
            "close_id": f"{instrument_id}@{step_cut.isoformat()}",
            "limit": reason,
            "instrument_id": instrument_id,
            "side": "sell" if sent < 0 else "buy",
            "sent": str(abs(sent)),
            "filled": str(filled),
        }
        self._loss_closes = (*self._loss_closes, close)[-LOSS_CLOSES_KEPT:]

    @property
    def loss_limits_record_lost(self) -> bool:
        """True when a restarted live bot lost its loss-limit record and runs close-only."""
        return self._loss_state.close_only

    def _is_instrument_close_only(self, instrument_id: str) -> bool:
        comparison = self._account_comparisons.comparison(instrument_id)
        return self._loss_state.close_only or (
            comparison is not None and comparison.blocks_opening()
        )

    def _close_only_quantity(self, instrument_id: str, qty: Decimal) -> Optional[Decimal]:
        """Cap ``qty`` so it only shrinks an open position, or None when it would open/add."""
        if not self._is_instrument_close_only(instrument_id):
            return qty
        position = self._tracker.portfolio.get_position(instrument_id)
        if position is None or position.is_flat:
            return None
        pos_qty = position.quantity
        if qty < 0 and pos_qty > 0:
            return max(qty, -pos_qty)
        if qty > 0 and pos_qty < 0:
            return min(qty, -pos_qty)
        return None

    def cancel_close_only_entries(self) -> int:
        """Cancel resting orders that may not stay open in close-only mode.

        Safe to call at startup (after portfolio seeding and venue reconciliation) and on every
        bar step. ``OrderCancelHeldError`` is suppressed per instrument so one held venue cancel
        does not block cancelling other instruments' resting entries.
        """
        self._exchange.set_close_only(self._loss_state.close_only)
        if not self._loss_state.close_only:
            return 0
        cancelled = 0
        for instrument_id in sorted(self._exchange.open_order_instruments()):
            position = self._tracker.portfolio.get_position(instrument_id)
            held = Decimal("0") if position is None or position.is_flat else position.quantity
            cancel_ids = _close_only_cancel_ids(
                self._exchange.orders_for_instrument(instrument_id),
                held,
                is_closing=self._exchange.is_closing_order,
                is_engine_owned=self._exchange.is_engine_owned,
            )
            if not cancel_ids:
                continue

            def _should_cancel(order: PendingOrder, ids: frozenset[str] = cancel_ids) -> bool:
                return order.order_id in ids

            with suppress(OrderCancelHeldError):
                cancelled += self._cancel_pending_orders_for_instrument(
                    instrument_id,
                    order_filter=_should_cancel,
                )
        return cancelled

    def _signals_past_loss_stop(self, signals: List[Signal], out: _StepOutcome) -> List[Signal]:
        """A stopped run takes no strategy order; each is recorded with the limit's name."""
        stop = self._loss_state.stop
        if stop is None:
            return signals
        out.suppressed_signals.extend(signals)
        out.suppression_reasons.extend(stop.value for _ in signals)
        return []

    def _save_loss_step(self) -> None:
        """The next UTC day's daily loss counts from here: after closes and funding."""
        self._loss_state.last_equity = self._tracker.equity
        if self._loss_state.closing:
            self._end_loss_closes()
        if self._loss_guard_active():
            self._persist_loss_state()

    def _loss_guard_active(self) -> bool:
        """A saved stop or an owed close holds even if this run's config lost the limit."""
        return (
            has_loss_limit(self._config.limits)
            or self._loss_state.stop is not None
            or bool(self._loss_state.closing)
        )

    def recover_loss_guard(
        self,
        store: "StateStore",
        *,
        sync: Optional[LossGuardSyncPort] = None,
    ) -> None:
        """Take up the limits where the last process left them, or refuse to run.

        A missing or damaged record would hand a stopped bot a fresh limit.
        """
        if sync is not None:
            self._loss_sync = sync
        sync_required = bool((read_process_env(LOSS_GUARD_SYNC_REQUIRED_ENV) or "").strip())
        if sync_required and has_loss_limit(self._config.limits) and self._loss_sync is None:
            raise LossGuardSyncUnavailableError(
                "loss-guard server sync is required for this run, but no sync port is bound"
            )
        run = _current_run()
        saved = store.recover_loss_guard_state()
        restored = None
        if saved is not None:
            try:
                restored = LossGuardState.from_dict(saved)
            except (KeyError, TypeError, ValueError, ArithmeticError) as error:
                raise StateCorruptionError(_LOST_STATE.format("cannot be read")) from error
        live_close_only = bool(read_process_env(LOSS_GUARD_LIVE_CLOSE_ONLY_ENV))
        same_run = restored is not None and restored.run == run
        if same_run and restored is not None:
            if live_close_only and not restored.server_synced:
                self._enter_live_close_only(run, store, prior=restored)
                return
            if sync_required and has_loss_limit(self._config.limits) and not restored.server_synced:
                raise StateCorruptionError(_LOST_STATE.format("was not saved to the server"))
            self._loss_state = restored
            self._exchange.set_close_only(self._loss_state.close_only)
            return
        # Another run's record says nothing about this one; only the server's word does then.
        another_run = restored is not None
        if live_close_only:
            self._enter_live_close_only(run, store)
            return
        if read_process_env(LOSS_GUARD_RAN_ENV) or (
            not another_run and store.loss_guard_was_saved()
        ):
            raise StateCorruptionError(_LOST_STATE.format("is missing"))
        self._loss_state.run = run
        if has_loss_limit(self._config.limits):
            if self._loss_sync is not None:
                self._sync_loss_state_strict()
            store.save_loss_guard_state(self._loss_state.to_dict())

    def _enter_live_close_only(
        self,
        run: Optional[str],
        store: "StateStore",
        *,
        prior: Optional[LossGuardState] = None,
    ) -> None:
        self._loss_state = (
            LossGuardState(run=run, close_only=True)
            if prior is None
            else replace(prior, run=run, close_only=True, server_synced=False)
        )
        self._exchange.set_close_only(True)
        store.save_loss_guard_state(self._loss_state.to_dict())

    def _sync_loss_state_strict(self) -> None:
        """Initial startup push: raises ``LossGuardSyncUnavailableError`` on failure."""
        if self._loss_sync is None:
            return
        payload = {**self._loss_state.to_dict(), "server_synced": True}
        self._loss_sync.persist(payload)
        self._loss_state.server_synced = True

    def _persist_loss_state(self) -> None:
        if self._loss_sync is not None:
            payload = {**self._loss_state.to_dict(), "server_synced": True}
            try:
                self._loss_sync.persist(payload)
            except LossGuardSyncUnavailableError as exc:
                self._loss_state.server_synced = False
                logger.exception("loss_guard_state_sync_failed", extra={"reason": str(exc)})
            else:
                self._loss_state.server_synced = True
        if self._state:
            self._state.save_loss_guard_state(self._loss_state.to_dict())

    def _collect_owed_loss_closes(
        self,
        limits: PreTradeLimits,
        bars: Mapping[str, Bar],
        held: Mapping[str, Position],
        before_fills: Mapping[str, Position],
    ) -> dict[str, str]:
        stop = self._loss_state.stop
        # A close belongs to one position and ends with it: a later one here is a new one.
        owed = {
            i: reason
            for i, reason in self._loss_state.closing.items()
            if i in held and _same_position(before_fills.get(i), held[i])
        }
        if stop is not None:
            for instrument_id in held:
                owed.setdefault(instrument_id, _STOP_REASONS[stop])
        pct = None if self._loss_state.close_only else limits.max_trade_loss_pct
        if pct is not None:
            for instrument_id, position in self._judged_positions(held, before_fills).items():
                bar = bars.get(instrument_id)
                if bar is not None and _trade_loss_reached(position, bar, pct):
                    owed.setdefault(instrument_id, TRADE_LOSS_REASON)
        return owed

    def _run_loss_guard(
        self,
        step_bars: List[Bar],
        step_cut: datetime,
        out: _StepOutcome,
        before_fills: Mapping[str, Position],
    ) -> Set[str]:
        """Close what has reached a loss limit; returns the instruments that must take no new
        order this step. ``before_fills`` are the positions this step's bar found held."""
        close_only = self._loss_state.close_only
        if close_only and self._loss_state.stop is None and not self._loss_state.closing:
            return set()
        if not self._loss_guard_active():
            return set()
        limits = self._config.limits or default_pre_trade_limits()
        bars = {b.instrument_id: b for b in step_bars}
        held = {
            instrument_id: position
            for instrument_id, position in sorted(self._tracker.portfolio.positions.items())
            if not position.is_flat
        }
        self._note_unchecked_loss(set(held), set(bars))
        # This step's fills left their positions at the fill price; judge at the bar close.
        self._tracker.mark_to_market(self._get_held_prices(), step_cut)
        before = (self._loss_state.stop, dict(self._loss_state.closing))
        if not close_only:
            self._update_account_loss(limits, set(bars) | set(held))
        stop = self._loss_state.stop
        owed = self._collect_owed_loss_closes(limits, bars, held, before_fills)
        self._loss_state.closing = owed
        # Saved before anything is sent: a crash here must not forget a reached limit.
        if (self._loss_state.stop, owed) != before:
            self._persist_loss_state()
        to_cancel = set(owed)
        if stop is not None:
            to_cancel |= set(self._exchange.open_order_instruments())
        for instrument_id in sorted(to_cancel):
            # A HELD cancel is parked and re-cancelled every bar; the close goes ahead.
            with suppress(OrderCancelHeldError):
                self._cancel_pending_orders_for_instrument(instrument_id)
        for instrument_id, reason in sorted(owed.items()):
            bar = bars.get(instrument_id)
            if bar is None or self._without_bars(instrument_id):
                continue
            if self._is_off_session_equity(instrument_id, bar):
                continue
            self._close_for_loss(instrument_id, bar, step_cut, reason, out)
        self._end_loss_closes()
        return set(owed)

    def _end_loss_closes(self) -> None:
        """Forget the close of a position that is gone, before anything can open another."""
        positions = self._tracker.portfolio.positions
        left = {
            i: reason
            for i, reason in self._loss_state.closing.items()
            if (position := positions.get(i)) is not None and not position.is_flat
        }
        self._loss_failed = {i: r for i, r in self._loss_failed.items() if i in left}
        if left != self._loss_state.closing:
            self._loss_state.closing = left
            self._persist_loss_state()

    def _judged_positions(
        self, held: Mapping[str, Position], before_fills: Mapping[str, Position]
    ) -> Mapping[str, Position]:
        """What this bar's low and high may be held against. A venue fills after the bar it
        answers has ended, so there only what was held before the fill, at its average then."""
        if not self._adapter.fills_after_bar:
            return held
        return {
            instrument_id: earlier
            for instrument_id, position in held.items()
            if (earlier := before_fills.get(instrument_id)) is not None
            and _same_position(earlier, position)
        }

    def _closable_quantity(self, position: Position, bar: Optional[Bar] = None) -> Decimal:
        """How much a loss limit or protective exit may close now: the one shared rule."""
        qty = closable_position_quantity(
            position.quantity,
            self._account_comparisons.comparison(position.instrument_id),
        )
        if qty == 0:
            return Decimal("0")
        if self._a_share_policy is not None and bar is not None:
            return self._a_share_stop_size(position.instrument_id, qty, bar)
        return qty

    def _update_account_loss(self, limits: PreTradeLimits, instruments: Set[str]) -> None:
        overall, daily = limits.max_overall_loss_pct, limits.max_daily_loss_pct
        state = self._loss_state
        day = self._step_open.date()
        new_day = day != state.day
        if new_day:
            # A daily stop ends with its day, whether or not the run still has the limit.
            state.daily_stopped = False
        if overall is None and daily is None:
            state.day = day
            return
        require_one_currency(sorted(instruments))
        start = self._config.initial_capital
        if new_day:
            state.day = day
            state.day_start_equity = start if state.last_equity is None else state.last_equity
        equity = self._tracker.equity
        if overall is not None and equity <= start * (1 - overall) and not state.overall_stopped:
            state.overall_stopped = True
            self._log_loss_stop(LossStop.OVERALL, equity, start)
        if (
            daily is not None
            and state.day_start_equity is not None
            and equity <= state.day_start_equity * (1 - daily)
            and not state.daily_stopped
        ):
            state.daily_stopped = True
            self._log_loss_stop(LossStop.DAILY, equity, state.day_start_equity)

    def _log_loss_stop(self, stop: LossStop, equity: Decimal, measured_from: Decimal) -> None:
        logger.warning(
            "loss_limit_reached",
            extra={"limit": stop.value, "equity": str(equity), "from": str(measured_from)},
        )

    def _note_unchecked_loss(self, held: Set[str], arrived: Set[str]) -> None:
        """A held position with no price this bar is not "no loss": say so, once per gap."""
        unchecked = frozenset(
            instrument_id
            for instrument_id in held
            if instrument_id not in arrived or self._without_bars(instrument_id)
        )
        for instrument_id in sorted(unchecked - self._loss_unchecked):
            logger.warning("loss_limit_not_checked", extra={"instrument_id": instrument_id})
        self._loss_unchecked = unchecked

    def _close_for_loss(
        self,
        instrument_id: str,
        bar: Bar,
        step_cut: datetime,
        reason: str,
        out: _StepOutcome,
    ) -> None:
        """Market-close one position. A declined or partial close is retried next bar."""
        position = self._tracker.portfolio.get_position(instrument_id)
        if position is None or position.is_flat:
            return
        sent = self._closable_quantity(position, bar)
        if sent == 0:
            if (
                closable_position_quantity(
                    position.quantity,
                    self._account_comparisons.comparison(instrument_id),
                )
                == 0
            ):
                blocked = self._protective_exit_not_submitted(
                    instrument_id,
                    OrderDeclineReason.HOLDINGS_UNRECONCILED,
                    self._protective_exits_not_submitted.get(instrument_id),
                )
                out.exits_not_submitted[instrument_id] = blocked
                self._protective_exits_not_submitted[instrument_id] = blocked
                self._note_loss_close(instrument_id, reason, Decimal("0"), Decimal("0"), step_cut)
            return
        result = self._adapter.try_fill_market_order_on_close(
            instrument_id,
            f"{LOSS_LIMIT_ORDER_ID_PREFIX}{instrument_id}",
            sent,
            bar,
            step_cut,
        )
        if result.declined is not None:
            out.exits_not_submitted[instrument_id] = self._protective_exit_not_submitted(
                instrument_id,
                result.declined,
                self._protective_exits_not_submitted.get(instrument_id),
            )
        filled = Decimal(0) if result.trade is None else abs(result.trade.quantity)
        self._note_loss_close(instrument_id, reason, sent, filled, step_cut)
        if result.trade is None:
            logger.warning(
                "loss_limit_close_not_filled",
                extra={"instrument_id": instrument_id, "limit": reason},
            )
            return
        trade = replace(result.trade, reason=reason, fill_type=SignalOrderType.MARKET.value)
        self._audit_simulated_fill(trade, bar, allow_same_bar=True)
        out.fills.append(trade)
        self._record_trade(trade)
        if self._adapter.is_simulated:
            self._emit_simulated_synthetic_exit_telemetry(
                f"{LOSS_LIMIT_ORDER_ID_PREFIX}{instrument_id}:{trade.trade_id}",
                trade,
                signal_id=f"{LOSS_LIMIT_ORDER_ID_PREFIX}{instrument_id}",
                bar=bar,
            )
