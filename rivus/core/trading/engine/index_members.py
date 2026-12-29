"""Who may trade today in the engine: per-date index membership (and how a leaver is sold), and the
spans where an instrument has no bars (and how a delisted one is closed).

Every method is a no-op for a run without ``EngineConfig.universe_membership`` or
``EngineConfig.untradable_spans``.
"""

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Dict, List, Tuple

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Trade
from rivus.core.contracts.signal import Signal, SignalType
from rivus.core.contracts.untradable_span import UntradableReason, UntradableSpan
from rivus.core.trading.engine.constant import SUB_MINIMUM_TOP_UP_REASON
from rivus.core.trading.engine.trading_engine_state import TradingEngineState

_DELISTED_CLOSE = "delisted_close"


class EngineIndexMembers(TradingEngineState):
    def _spans_of(self, instrument_id: str) -> List[UntradableSpan]:
        return [
            span
            for span in self._config.untradable_spans
            if span.instrument_id == instrument_id
            and span.frequency == self._config.primary_frequency
        ]

    def _without_bars(self, instrument_id: str) -> bool:
        """True inside one of the name's empty spans, unless a bar of it arrived this step; a
        delisted name stays out whatever arrives."""
        return any(
            span.covers(self._step_open)
            and (span.reason is UntradableReason.DELISTED or instrument_id not in self._step_ids)
            for span in self._spans_of(instrument_id)
        )

    def _retire_before_fills(self, step_cut: datetime) -> List[Trade]:
        """Retire what may no longer fill before this step fills; returns the delisting closes."""
        self._cancel_non_member_entries()
        return self._retire_untradable(step_cut)

    def _retire_untradable(self, step_cut: datetime) -> List[Trade]:
        """Before this step fills: cancel each order that waited across an empty span (it must not
        fill at the price after it), and close a delisted position at its last price."""
        if not self._config.untradable_spans:
            return []

        def waited_across(order: PendingOrder) -> bool:
            return any(
                span.start <= self._step_open
                and (span.end is None or order.created_bar_timestamp < span.end)
                for span in self._spans_of(order.instrument_id)
            )

        for instrument_id in sorted({o.instrument_id for o in self._exchange.open_orders()}):
            self._cancel_pending_orders_for_instrument(instrument_id, order_filter=waited_across)
        closes: List[Trade] = []
        for instrument_id, position in sorted(self._tracker.portfolio.positions.items()):
            if position.is_flat or not any(
                span.reason is UntradableReason.DELISTED and span.covers(self._step_open)
                for span in self._spans_of(instrument_id)
            ):
                continue
            price = Decimal(str(position.current_price))
            last = self._bar_as_of(instrument_id, step_cut)
            age_days = (step_cut - self._bar_end_instant(last, self._config.primary_frequency)).days
            trade = Trade(
                trade_id=f"delisted_{instrument_id}_{int(step_cut.timestamp())}",
                instrument_id=instrument_id,
                timestamp=step_cut,
                quantity=-position.quantity,
                price=price,
                fees=abs(position.quantity) * price * Decimal(str(self._config.fees_bps)) / 10000,
                reason=f"{_DELISTED_CLOSE} (price {age_days}d old)",
                fill_type="settlement",
            )
            self._record_trade(trade)
            closes.append(trade)
        return closes

    def _outside_index(self, instrument_id: str) -> bool:
        """True when this run has index membership and the name is not a member today."""
        membership = self._config.universe_membership
        return (
            membership is not None
            and instrument_id not in self._hedge_instrument_ids
            and not membership.is_member(instrument_id, self._membership_day)
        )

    def _split_untradable(
        self, signals: List[Signal]
    ) -> Tuple[List[Signal], List[Tuple[Signal, str]]]:
        """``(tradable, (withheld signal, reason))``."""
        tradable: List[Signal] = []
        withheld: List[Tuple[Signal, str]] = []
        for signal in signals:
            if self._outside_index(signal.instrument_id):
                withheld.append((signal, "not_index_member"))
            elif signal.instrument_id in self._basis_mismatched_instruments:
                withheld.append((signal, "equity_price_basis_mismatch"))
            elif self._without_bars(signal.instrument_id):
                withheld.append((signal, "no_bar_data"))
            else:
                tradable.append(signal)
        return tradable, withheld

    def _members_of(self, scores: Dict[str, float]) -> Dict[str, float]:
        reference_ids = self._reference_instrument_ids
        if (
            self._config.universe_membership is None
            and not self._config.untradable_spans
            and not reference_ids
        ):
            return scores
        return {
            name: value
            for name, value in scores.items()
            if name not in reference_ids
            and not self._outside_index(name)
            and not self._without_bars(name)
        }

    def _member_instruments(self) -> List[str]:
        instruments = self._cached_full_instruments()
        if self._config.universe_membership is None and not self._config.untradable_spans:
            return instruments
        return [
            name
            for name in instruments
            if not self._outside_index(name) and not self._without_bars(name)
        ]

    def _cancel_non_member_entries(self) -> None:
        """No new exposure: before this step fills, keep only a non-member's pure reductions."""
        if self._config.universe_membership is None:
            return
        for instrument_id in {o.instrument_id for o in self._exchange.open_orders()}:
            if self._outside_index(instrument_id):
                self._cancel_all_but_reductions(instrument_id)

    def _cancel_all_but_reductions(self, instrument_id: str) -> None:
        """A flip goes too; the engine's own top-up-and-sell buy is part of an exit and stays."""
        position = self._tracker.portfolio.get_position(instrument_id)
        held = Decimal("0") if position is None else position.quantity

        def adds_exposure(order: PendingOrder) -> bool:
            if order.signal.reason == SUB_MINIMUM_TOP_UP_REASON:
                return False
            return order.quantity * held >= 0 or abs(order.quantity) > abs(held)

        self._cancel_pending_orders_for_instrument(instrument_id, order_filter=adds_exposure)

    def _leaver_exits(self, timestamp: datetime, paused: bool) -> List[Signal]:
        """A flat target for every held non-member, re-emitted each step until it is flat."""
        if paused or self._config.universe_membership is None:
            return []
        return [
            Signal(
                signal_id=f"index-leaver-{uuid.uuid4().hex[:8]}",
                strategy_id=type(self._strategy).__name__,
                instrument_id=instrument_id,
                timestamp=timestamp,
                signal_type=SignalType.TARGET_WEIGHT,
                value=Decimal("0"),
                confidence=1.0,
                reason="index_leaver_exit",
            )
            for instrument_id, position in sorted(self._tracker.portfolio.positions.items())
            if not position.is_flat
            and instrument_id not in self._basis_mismatched_instruments
            and self._outside_index(instrument_id)
            and not self._without_bars(instrument_id)
        ]
