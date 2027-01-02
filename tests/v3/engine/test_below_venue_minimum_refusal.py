"""Below-venue-minimum order skips surface via OrderRejectionLog on live and paper paths."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Dict, List, Optional

import pytest

from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.execution.adapter import (
    SimulatedAdapter,
    SimulatedFillSettings,
    format_below_venue_minimum_message,
)
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import MarketFillRequest
from rivus.core.trading.engine.venue.constraints_source import StaticVenueConstraints
from rivus.core.trading.engine.venue.order_rules import VenueOrderRules
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    ACCOUNT_EQUITY_UNAVAILABLE_REFUSAL_MESSAGE,
    ExecutionEngine,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)
from rivus.core.trading.live.order_rejection_log import OrderRejectionLog
from rivus.core.trading.realtime.runtime_components import RealtimeRuntimeComponents

_INST = "polymarket:0xabc123"
_T0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
_MIN = Decimal("5")
_BELOW_MIN = Decimal("4.92")
_PRICE = Decimal("0.61")
_EXPECTED_MSG = "Order of 4.92 shares at $0.61 is below the venue minimum of 5 shares"


class _FakeExchange:
    execution_venue = LiveExecutionVenue("polymarket")

    def __init__(self, *, minimum: Decimal = _MIN) -> None:
        self._minimum = minimum
        self.submitted: List[Order] = []

    def submit_order(self, order: Order) -> OrderSubmission:
        self.submitted.append(order)
        return OrderSubmission(
            order_id=order.order_id,
            exchange_order_id=f"venue-{len(self.submitted)}",
            success=True,
            timestamp=_T0,
            sent_at=_T0,
            confirmed_at=_T0,
        )

    def cancel_order(self, order_id: str) -> bool:
        return True

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id=order_id,
            status=OrderStatus.FILLED,
            filled_quantity=Decimal("5"),
            average_fill_price=_PRICE,
        )

    def get_positions(self) -> Dict[str, VenuePosition]:
        return {
            _INST: VenuePosition(
                instrument_id=_INST,
                quantity=Decimal("10"),
                entry_price=_PRICE,
                mark_price=_PRICE,
            )
        }

    def get_fills(self, order_id: str) -> List[Fill]:
        return [Fill(f"fill-{order_id}", order_id, _INST, _T0, Decimal("5"), _PRICE)]

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        return self._minimum

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return ProposalTimeInForce.GTC


@pytest.fixture(autouse=True)
def _deployed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")


def _bar(price: Decimal = _PRICE) -> Bar:
    return Bar(
        instrument_id=_INST,
        timestamp=_T0,
        frequency=Frequency.M_1,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Decimal("1000"),
        is_sealed=True,
    )


def _live_adapter(exchange: _FakeExchange, rejections: OrderRejectionLog) -> LiveAdapter:
    engine = ExecutionEngine(exchange_adapter=exchange, order_rejections=rejections)
    return LiveAdapter(
        execution_engine=engine,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.0,
            poll_interval_seconds=0.0,
            sleeper=lambda _: None,
            clock=time.monotonic,
        ),
    )


def test_live_below_venue_minimum_surfaces_refusal_and_throttles_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    exchange = _FakeExchange(minimum=_MIN)
    rejections = OrderRejectionLog()
    adapter = _live_adapter(exchange, rejections)

    with caplog.at_level(logging.WARNING):
        for i in range(5):
            result = adapter.try_fill_market_order(
                MarketFillRequest(_INST, f"buy-{i}", _BELOW_MIN, reduce_only=False),
                _bar(_PRICE),
                _T0,
            )
            assert result.filled is False
            assert result.declined is OrderDeclineReason.BELOW_VENUE_MINIMUM

    assert exchange.submitted == []
    assert rejections.count == 5
    assert rejections.summary == f"{_INST}: {_EXPECTED_MSG}"
    assert rejections.latest_at is not None
    assert rejections.latest_at.tzinfo == timezone.utc

    warn_logs = [
        r for r in caplog.records if r.message == "live_order_below_venue_minimum_not_submitted"
    ]
    decline_logs = [r for r in caplog.records if r.message == "order_declined_no_retry"]
    assert len(warn_logs) == 1
    assert len(decline_logs) == 1
    assert getattr(warn_logs[0], "quantity", None) == "4.92"
    assert getattr(warn_logs[0], "venue_minimum", None) == "5"
    assert getattr(warn_logs[0], "price", None) == "0.61"
    assert getattr(decline_logs[0], "decline_message", None) == _EXPECTED_MSG

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        ok = adapter.try_fill_market_order(
            MarketFillRequest(_INST, "buy-ok", _MIN, reduce_only=False),
            _bar(_PRICE),
            _T0,
        )
        assert ok.filled is True
        assert len(exchange.submitted) == 1
        assert rejections.count == 5

        again = adapter.try_fill_market_order(
            MarketFillRequest(_INST, "buy-again", _BELOW_MIN, reduce_only=False),
            _bar(_PRICE),
            _T0,
        )
        assert again.filled is False
        assert again.declined is OrderDeclineReason.BELOW_VENUE_MINIMUM
        assert rejections.count == 6

    warn_after = [
        r for r in caplog.records if r.message == "live_order_below_venue_minimum_not_submitted"
    ]
    assert len(warn_after) == 1


def test_live_limit_below_venue_minimum_uses_limit_price() -> None:
    exchange = _FakeExchange(minimum=_MIN)
    rejections = OrderRejectionLog()
    adapter = _live_adapter(exchange, rejections)

    result = adapter.try_fill_limit_order(
        LimitFillRequest(
            instrument_id=_INST,
            order_id="lim-1",
            quantity=_BELOW_MIN,
            limit_price=_PRICE,
            reduce_only=False,
            reference_bar=_bar(Decimal("0.65")),
        ),
        _bar(Decimal("0.65")),
        _T0,
    )

    assert result.filled is False
    assert result.declined is OrderDeclineReason.BELOW_VENUE_MINIMUM
    assert exchange.submitted == []
    assert rejections.count == 1
    assert rejections.summary == f"{_INST}: {_EXPECTED_MSG}"


def test_live_reduce_only_below_venue_minimum_logs_close_decline(
    caplog: pytest.LogCaptureFixture,
) -> None:
    exchange = _FakeExchange(minimum=_MIN)
    rejections = OrderRejectionLog()
    adapter = _live_adapter(exchange, rejections)

    with caplog.at_level(logging.ERROR):
        result = adapter.try_fill_market_order(
            MarketFillRequest(_INST, "sell-small", -_BELOW_MIN, reduce_only=True),
            _bar(_PRICE),
            _T0,
        )

    assert result.filled is False
    assert result.declined is OrderDeclineReason.BELOW_VENUE_MINIMUM
    assert rejections.count == 1
    assert rejections.summary == f"{_INST}: {_EXPECTED_MSG}"
    close_logs = [r for r in caplog.records if r.message == "position_close_declined_persistent"]
    assert len(close_logs) == 1
    assert getattr(close_logs[0], "decline_message", None) == _EXPECTED_MSG


def test_paper_simulated_adapter_below_venue_minimum_surfaces_and_throttles(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rejections = OrderRejectionLog()
    adapter = SimulatedAdapter(
        SimulatedFillSettings(slippage_bps=0.0, fees_maker_bps=0.0, fees_taker_bps=0.0),
        venue_constraints=StaticVenueConstraints(_MIN),
        order_rejections=rejections,
    )

    with caplog.at_level(logging.WARNING):
        for i in range(4):
            result = adapter.try_fill_market_order(
                MarketFillRequest(_INST, f"sim-buy-{i}", _BELOW_MIN, reduce_only=False),
                _bar(_PRICE),
                _T0,
            )
            assert result.filled is False
            assert result.declined is OrderDeclineReason.BELOW_VENUE_MINIMUM

    assert rejections.count == 4
    assert rejections.summary == f"{_INST}: {_EXPECTED_MSG}"
    sim_warns = [r for r in caplog.records if r.message == "sim_order_below_venue_minimum_declined"]
    assert len(sim_warns) == 1
    assert getattr(sim_warns[0], "quantity", None) == "4.92"
    assert getattr(sim_warns[0], "venue_minimum", None) == "5"
    assert getattr(sim_warns[0], "price", None) == "0.61"

    filled = adapter.try_fill_market_order(
        MarketFillRequest(_INST, "sim-buy-ok", _MIN, reduce_only=False),
        _bar(_PRICE),
        _T0,
    )
    assert filled.filled is True
    assert filled.trade is not None
    assert filled.trade.quantity == _MIN
    assert rejections.count == 4

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        close_res = adapter.try_fill_market_order_on_close(
            _INST, "sim-close-small", -_BELOW_MIN, _bar(_PRICE), _T0
        )
        assert close_res.filled is False
        assert close_res.declined is OrderDeclineReason.BELOW_VENUE_MINIMUM
        lim_res = adapter.try_fill_limit_order(
            LimitFillRequest(
                _INST,
                "sim-lim-small",
                _BELOW_MIN,
                _PRICE,
                reduce_only=False,
                reference_bar=_bar(_PRICE),
            ),
            _bar(_PRICE),
            _T0,
        )
        assert lim_res.filled is False
        assert lim_res.declined is OrderDeclineReason.BELOW_VENUE_MINIMUM
        stop_res = adapter.try_fill_stop_order(
            StopFillRequest(_INST, "sim-stop-small", -_BELOW_MIN, _PRICE, None),
            _bar(_PRICE),
            _T0,
        )
        assert stop_res.filled is False
        assert stop_res.declined is OrderDeclineReason.BELOW_VENUE_MINIMUM

    assert rejections.count == 7
    assert rejections.summary == f"{_INST}: {_EXPECTED_MSG}"
    assert (
        len([r for r in caplog.records if r.message == "sim_order_below_venue_minimum_declined"])
        == 1
    )


def test_realtime_paper_components_share_order_rejection_log() -> None:
    components = RealtimeRuntimeComponents.paper(
        fills=SimulatedFillSettings(slippage_bps=0.0, fees_maker_bps=0.0, fees_taker_bps=0.0),
        venue_order_rules=VenueOrderRules(min_order_size=_MIN),
    )

    result = components.execution_adapter.try_fill_market_order(
        MarketFillRequest(_INST, "paper-small", _BELOW_MIN, reduce_only=False),
        _bar(_PRICE),
        _T0,
    )

    assert result.filled is False
    assert result.declined is OrderDeclineReason.BELOW_VENUE_MINIMUM
    assert components.order_rejections.count == 1
    assert components.order_rejections.summary == f"{_INST}: {_EXPECTED_MSG}"


def test_record_admission_refusal_default_message_preserved() -> None:
    exchange = _FakeExchange()
    rejections = OrderRejectionLog()
    engine = ExecutionEngine(exchange_adapter=exchange, order_rejections=rejections)

    engine.record_admission_refusal(
        order_id="eq-1",
        instrument_id=_INST,
        reason=OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE,
        reduce_only=False,
    )
    assert rejections.count == 1
    assert rejections.summary == f"{_INST}: {ACCOUNT_EQUITY_UNAVAILABLE_REFUSAL_MESSAGE}"

    engine.submit_order(
        Order(
            order_id="ok-1",
            instrument_id=_INST,
            order_type=SignalOrderType.MARKET,
            side="buy",
            quantity=_MIN,
            reduce_only=False,
        )
    )
    assert rejections.count == 1


def test_format_below_venue_minimum_message_variants_and_alert_safety() -> None:
    msg = format_below_venue_minimum_message(
        quantity=Decimal("-4.9200"),
        minimum=Decimal("5.00"),
        price=Decimal("0.6100"),
    )
    assert msg == _EXPECTED_MSG
    assert "minimum" in msg.lower()
    for misleading in (
        "balance",
        "margin",
        "insufficient",
        "timeout",
        "error",
        "exception",
        "above 100% of account equity",
    ):
        assert misleading not in msg.lower()

    no_price = format_below_venue_minimum_message(quantity=_BELOW_MIN, minimum=_MIN, price=None)
    assert no_price == "Order of 4.92 shares is below the venue minimum of 5 shares"

    nan_price = format_below_venue_minimum_message(
        quantity=_BELOW_MIN, minimum=_MIN, price=Decimal("NaN")
    )
    assert nan_price == no_price
