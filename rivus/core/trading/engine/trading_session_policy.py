"""TradingEngine methods moved verbatim from ``trading_engine.py``: trading_session_policy."""

import logging
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import (
    Optional,
)

from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Trade
from rivus.core.contracts.signal import Signal, SignalOrderType
from rivus.core.contracts.types import PositionBasis, TimestampSemantic
from rivus.core.market_data.bars.bar_builder import (
    FREQUENCY_DELTAS,
    Bar,
    Frequency,
)
from rivus.core.market_data.trading_calendar import (
    is_calendar_bound_instrument,
    is_trading_session,
    resolve_market_calendar,
)
from rivus.core.trading.engine.trading_engine_state import TradingEngineState
from rivus.core.trading.execution.a_share_policy import (
    SHANGHAI_TZ,
    AShareOrderIntent,
    shanghai_day,
)

logger = logging.getLogger(__name__)


class EngineTradingSessionPolicy(TradingEngineState):
    def _is_off_session_equity(self, instrument_id: str, bar: Bar) -> bool:
        """The one session gate of backtest, paper and live.

        True when ``instrument_id`` is a calendar-bound equity (US-equity ``XNYS`` / A-share
        ``XSHG``) and the bar OPENS on a date that is not a session. A bar belongs to the date
        it opens on: a daily bar closes at the next midnight, a Saturday for every Friday.

        Fails loud: a ``ValueError`` for an equity whose calendar cannot be resolved
        propagates; there is no default calendar.
        """
        if not is_calendar_bound_instrument(instrument_id):
            return False
        return not is_trading_session(instrument_id, bar.timestamp)

    def _check_trading_session(
        self,
        signal: Signal,
        current_bar: Bar,
    ) -> Optional[str]:
        """Consult the exchange calendar for a new equity order.

        Returns None when the order is allowed (see ``_is_off_session_equity``
        for the exact conditions), or the ``off_session`` suppression string
        when the instrument is an equity and the bar date is not a session — so
        the order is skipped before it is queued or submitted, with a structured
        ``order_skipped_off_session`` log event.
        """
        if not self._is_off_session_equity(signal.instrument_id, current_bar):
            return None

        logger.info(
            "order_skipped_off_session",
            extra={
                "instrument_id": signal.instrument_id,
                "timestamp": self._bar_end_instant(
                    current_bar, self._config.primary_frequency
                ).isoformat(),
                "calendar": resolve_market_calendar(signal.instrument_id).value,
                "signal_value": str(signal.value),
                "order_type": signal.order_type.value,
            },
        )
        return "off_session"

    def _a_share_session_day(self, trade: Trade) -> date:
        """The Shanghai session a fill traded in, for the T+1 ledger.

        A simulated fill is stamped at bar CLOSE, so the session is read from the bar's start.
        Any other timestamp is the execution instant itself.
        """
        if trade.timestamp_semantic is TimestampSemantic.BUCKET_CLOSE:
            bar_span = FREQUENCY_DELTAS[Frequency(self._config.primary_frequency)]
            return shanghai_day(trade.timestamp - bar_span)
        return shanghai_day(trade.timestamp)

    def _a_share_market_fill_gate(self, order: PendingOrder, bar: Bar) -> Optional[str]:
        """Refuse a MARKET fill at a limit-locked open: no buy at limit-up, no sell at
        limit-down. Each refusal is a counted, reasoned skip (SO-13); the order stays
        queued for the next bar. No reference close yet (first bar, or the first bar after a
        restore) means there is no band to be locked against."""
        if self._a_share_policy is None:
            raise RuntimeError("A-share market fill gate installed without the A-share policy")
        prev_close = self._a_share_prev_close.get(order.instrument_id)
        fill_price = Decimal(str(bar.open))
        lock = self._a_share_policy.check_market_fill(
            order.instrument_id,
            order.quantity,
            fill_price,
            prev_close,
            now=bar.timestamp,
        )
        if lock is None:
            return None
        self._a_share_policy.record_limit_lock(
            order.instrument_id,
            order.order_id,
            lock,
            f"open {fill_price} vs prev_close {prev_close}",
        )
        return f"a_share_limit_locked:{lock.value}"

    def _a_share_stop_size(self, instrument_id: str, quantity: Decimal, bar: Bar) -> Decimal:
        """At most the shares a simulated exit may sell on ``bar``: those bought in its session
        settle the next day. The stop stays for the rest."""
        if self._a_share_policy is None:
            raise RuntimeError("A-share stop size installed without the A-share policy")
        if quantity >= 0 or not self._adapter.is_simulated:
            return quantity
        bought = self._a_share_policy.shares_bought_on(instrument_id, shanghai_day(bar.timestamp))
        settled = self._tracker.get_position_quantity(instrument_id) - bought
        return max(quantity, -max(settled, Decimal("0")))

    def _a_share_checked_stop_quantity(
        self,
        instrument_id: str,
        qty: Decimal,
        trades_from: datetime,
        sizing_basis: Optional[PositionBasis],
    ) -> Decimal:
        """A simulated STOP sell is reduce-only and trimmed to sellable shares at fill time, so a
        stop for the whole position (including shares bought today or still being bought) must not
        be refused while any settled shares can already be sold."""
        if (
            self._a_share_policy is None
            or not self._adapter.is_simulated
            or qty >= 0
            or qty != qty.to_integral_value()
        ):
            return qty
        position = self._portfolio_after_decided_exits().get_position(instrument_id)
        held = position.quantity if position is not None else Decimal("0")
        committed = sizing_basis.committed_quantity if sizing_basis is not None else held
        if -qty > committed:
            return qty
        bought = self._a_share_policy.shares_bought_on(instrument_id, shanghai_day(trades_from))
        sellable = held - bought
        if sellable <= 0:
            return qty
        return max(qty, -sellable)

    def _check_a_share_policy(
        self,
        signal: Signal,
        qty: Decimal,
        order_type: SignalOrderType,
        current_bar: Bar,
        sizing_basis: Optional[PositionBasis] = None,
    ) -> Optional[str]:
        """Consult the A-share policy for an intended order.

        Returns None when the policy is disabled or the order is allowed, or a
        ``a_share_rejected:<reason>`` suppression string when the order violates
        an A-share market rule. Only LIMIT orders carry a price-band check;
        MARKET and STOP orders map to the policy's MARKET type (band skipped).
        """
        if self._a_share_policy is None:
            return None

        if order_type == SignalOrderType.LIMIT:
            a_share_order_type = SignalOrderType.LIMIT
            limit_price = signal.limit_price
        else:
            a_share_order_type = SignalOrderType.MARKET
            limit_price = None

        prev_close = Decimal(str(current_bar.close))
        # An order sent at the close or later trades in a later session.
        trades_from = self._bar_end_instant(current_bar, self._config.primary_frequency)
        if trades_from.astimezone(SHANGHAI_TZ).time() >= time(15):
            trades_from += timedelta(days=1)
        checked_qty = (
            self._a_share_checked_stop_quantity(
                signal.instrument_id, qty, trades_from, sizing_basis
            )
            if order_type is SignalOrderType.STOP
            else qty
        )
        intent = AShareOrderIntent(
            instrument_id=signal.instrument_id,
            quantity=checked_qty,
            order_type=a_share_order_type,
            limit_price=limit_price,
        )
        decision = self._a_share_policy.check(
            intent,
            self._portfolio_after_decided_exits(),
            prev_close,
            trades_from,
        )
        if decision.allowed:
            return None
        # A reject decision always carries a reason (see ASharePolicyDecision.reject).
        # Explicit raise, not assert — asserts are stripped under `python -O`.
        if decision.reason is None:
            raise RuntimeError("rejected ASharePolicyDecision must carry a reason")
        return f"a_share_rejected:{decision.reason.value}"
