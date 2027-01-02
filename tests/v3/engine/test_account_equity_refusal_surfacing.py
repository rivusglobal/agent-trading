"""Account-equity read failures refuse fail-closed and surface via the order-refusal path."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Dict, List, Optional

import pytest

from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.account.equity_ceiling_gate import AccountEquityCeilingGate
from rivus.core.trading.engine.account.types import AccountSnapshot
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.orders.admission import OrderAdmissionRequest
from rivus.core.trading.engine.orders.types import MarketFillRequest
from rivus.core.trading.engine.risk.pre_trade_limits import PreTradeLimits
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)
from rivus.core.trading.live.order_rejection_log import OrderRejectionLog

_INST = "polymarket:0xabc123"
_VENUE = VenueId("polymarket")
_T0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
_LIMITS = PreTradeLimits(
    max_gross_leverage=Decimal("1"),
    instrument_cost_cap_pct=None,
    cash_floor=Decimal("0"),
    collateral=CollateralMode.FULLY_COLLATERALIZED,
)


class _FakeExchange:
    """Minimal exchange stub implementing both ExchangeAdapter and AccountSnapshotReader."""

    execution_venue = LiveExecutionVenue("polymarket")

    def __init__(
        self,
        *,
        snapshot: Optional[AccountSnapshot] = None,
        snapshot_error: Optional[Exception] = None,
        positions: Optional[Dict[str, VenuePosition]] = None,
        submission_decline: Optional[OrderDeclineReason] = None,
    ) -> None:
        self._snapshot = snapshot
        self._snapshot_error = snapshot_error
        self._positions = positions or {}
        self._submission_decline = submission_decline
        self.submitted: List[Order] = []
        self.snapshot_reads = 0

    def read_account_snapshot(self) -> AccountSnapshot:
        self.snapshot_reads += 1
        if self._snapshot_error is not None:
            raise self._snapshot_error
        assert self._snapshot is not None
        return self._snapshot

    def submit_order(self, order: Order) -> OrderSubmission:
        self.submitted.append(order)
        if self._submission_decline is not None:
            return OrderSubmission(
                order_id=order.order_id,
                success=False,
                decline_reason=self._submission_decline,
                error_message="https://api.example.invalid/?apiKey=SUPER_SECRET_TOKEN",
                timestamp=_T0,
            )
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
            status=OrderStatus.OPEN,
            filled_quantity=Decimal("0"),
            average_fill_price=None,
        )

    def get_positions(self) -> Dict[str, VenuePosition]:
        return dict(self._positions)

    def get_fills(self, order_id: str) -> List[Fill]:
        return []

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return ProposalTimeInForce.GTC


@pytest.fixture(autouse=True)
def _deployed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")


def _bar(price: str = "0.50") -> Bar:
    val = Decimal(price)
    return Bar(
        instrument_id=_INST,
        timestamp=_T0,
        frequency=Frequency.M_1,
        open=val,
        high=val,
        low=val,
        close=val,
        volume=Decimal("1000"),
        is_sealed=True,
    )


def _live_adapter(exchange: _FakeExchange, rejections: OrderRejectionLog) -> LiveAdapter:
    engine = ExecutionEngine(exchange_adapter=exchange, order_rejections=rejections)
    gate = AccountEquityCeilingGate(_VENUE, _LIMITS, exchange)
    return LiveAdapter(
        execution_engine=engine,
        order_admission=gate,
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.0,
            poll_interval_seconds=0.0,
            sleeper=lambda _: None,
            clock=time.monotonic,
        ),
    )


def test_balance_read_401_refuses_buy_and_surfaces_via_order_rejection_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    exchange = _FakeExchange(
        snapshot_error=RuntimeError("HTTP 401 Unauthorized https://example.test?token=secret123")
    )
    rejections = OrderRejectionLog()
    adapter = _live_adapter(exchange, rejections)

    with caplog.at_level(logging.ERROR):
        first = adapter.try_fill_market_order(
            MarketFillRequest(_INST, "buy-1", Decimal("10"), reduce_only=False),
            _bar(),
            _T0,
        )
        second = adapter.try_fill_market_order(
            MarketFillRequest(_INST, "buy-2", Decimal("10"), reduce_only=False),
            _bar(),
            _T0,
        )

    assert first.filled is False
    assert first.declined is OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE
    assert second.filled is False
    assert second.declined is OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE
    assert exchange.submitted == []

    assert rejections.count == 2
    assert rejections.summary is not None
    assert rejections.summary.startswith(f"{_INST}: ")
    assert OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE.value in rejections.summary
    assert rejections.latest_at is not None
    assert rejections.latest_at.tzinfo == timezone.utc
    assert "secret123" not in rejections.summary
    assert "example.test" not in rejections.summary
    for misleading in ("balance", "margin", "insufficient", "timeout", "error", "exception"):
        assert misleading not in rejections.summary.lower()

    messages = [r.message for r in caplog.records]
    assert "live_order_refused_account_equity_unavailable" in messages
    assert "order_declined_no_retry" in messages
    unavailable_record = next(
        r for r in caplog.records if r.message == "live_order_refused_account_equity_unavailable"
    )
    assert getattr(unavailable_record, "instrument_id", None) == _INST


def test_exit_passes_without_reading_balance_and_records_no_refusal() -> None:
    exchange = _FakeExchange(
        snapshot_error=RuntimeError("HTTP 401 Unauthorized"),
        positions={
            _INST: VenuePosition(
                instrument_id=_INST,
                quantity=Decimal("10"),
                entry_price=Decimal("0.40"),
                mark_price=Decimal("0.50"),
            )
        },
    )
    rejections = OrderRejectionLog()
    adapter = _live_adapter(exchange, rejections)

    result = adapter.try_fill_market_order(
        MarketFillRequest(_INST, "sell-1", Decimal("-5"), reduce_only=True),
        _bar(),
        _T0,
    )

    assert exchange.snapshot_reads == 0
    assert len(exchange.submitted) == 1
    assert result.declined is not OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE
    assert rejections.count == 0
    assert rejections.summary is None


def test_healthy_balance_read_submits_buy_with_no_refusal() -> None:
    exchange = _FakeExchange(
        snapshot=AccountSnapshot(equity=Decimal("1000"), gross_exposure=Decimal("0"))
    )
    rejections = OrderRejectionLog()
    adapter = _live_adapter(exchange, rejections)

    result = adapter.try_fill_market_order(
        MarketFillRequest(_INST, "buy-ok", Decimal("10"), reduce_only=False),
        _bar(),
        _T0,
    )

    assert exchange.snapshot_reads == 1
    assert len(exchange.submitted) == 1
    assert result.declined is None
    assert rejections.count == 0
    assert rejections.summary is None


def test_execution_engine_decline_records_account_equity_unavailable_without_leaking_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    exchange = _FakeExchange(
        submission_decline=OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE,
    )
    rejections = OrderRejectionLog()
    engine = ExecutionEngine(exchange_adapter=exchange, order_rejections=rejections)

    with caplog.at_level(logging.ERROR):
        submission = engine.submit_order(
            Order(
                order_id="direct-buy",
                instrument_id=_INST,
                side="buy",
                quantity=Decimal("10"),
                order_type=SignalOrderType.MARKET,
                reduce_only=False,
            )
        )

    assert submission.success is False
    assert submission.decline_reason is OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE
    assert rejections.count == 1
    assert rejections.summary is not None
    assert rejections.summary.startswith(f"{_INST}: ")
    assert OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE.value in rejections.summary
    assert "SUPER_SECRET_TOKEN" not in rejections.summary
    assert "api.example.invalid" not in rejections.summary
    decline_logs = [r for r in caplog.records if r.message == "order_declined_no_retry"]
    assert decline_logs
    for record in caplog.records:
        rendered = record.getMessage() + " " + " ".join(str(v) for v in record.__dict__.values())
        assert "SUPER_SECRET_TOKEN" not in rendered
        assert "api.example.invalid" not in rendered


def test_direct_gate_admit_still_fails_closed_for_buy_and_allows_exit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    exchange = _FakeExchange(snapshot_error=RuntimeError("HTTP 401 Unauthorized"))
    gate = AccountEquityCeilingGate(_VENUE, _LIMITS, exchange)

    entry = OrderAdmissionRequest(
        _INST, Decimal("10"), Decimal("0.50"), Decimal("0.50"), False, Decimal("0")
    )
    exit_ = OrderAdmissionRequest(
        _INST, Decimal("-5"), Decimal("0.50"), Decimal("0.50"), False, Decimal("10")
    )

    with caplog.at_level(logging.ERROR):
        assert gate.admit(entry) is OrderDeclineReason.ACCOUNT_EQUITY_UNAVAILABLE
    assert gate.admit(exit_) is None
    assert exchange.snapshot_reads == 1
    record = next(
        r for r in caplog.records if r.message == "live_order_refused_account_equity_unavailable"
    )
    assert getattr(record, "instrument_id", None) == _INST
