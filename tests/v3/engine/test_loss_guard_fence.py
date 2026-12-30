"""Pre-send loss-guard persistence fence tests over real Unix socketpairs."""

from __future__ import annotations

import os
import socket
import threading
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Callable, Optional
from unittest.mock import MagicMock

import pytest

from rivus.adapters.alpaca.live_wiring import alpaca_components
from rivus.adapters.local.state_manager import StateManager
from rivus.adapters.polymarket.market_data import live_components as polymarket_live_mod
from rivus.adapters.polymarket.market_data.live_components import polymarket_live_components
from rivus.adapters.polymarket_us.live_wiring import polymarket_us_components
from rivus.adapters.robinhood.live_wiring import robinhood_components
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio, Position
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER
from rivus.core.infra.config.rivus_config import RivusConfig
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.engine.execution.adapter import FillResult
from rivus.core.trading.engine.execution.live_adapter import LiveAdapter, LiveAdapterPacing
from rivus.core.trading.engine.orders.admission import OrderAdmissionGate, OrderAdmissionRequest
from rivus.core.trading.engine.orders.lease_fence import (
    ENGINE_LEASE_FILE_ENV,
    ENGINE_LEASE_OWNER_UID_ENV,
    LeaseFencedAdmission,
)
from rivus.core.trading.engine.orders.limit_request import LimitFillRequest
from rivus.core.trading.engine.orders.loss_guard_fence import (
    LOSS_GUARD_SYNC_FD_ENV,
    LOSS_GUARD_SYNC_REQUIRED_ENV,
    FdLossGuardSyncClient,
    LossGuardFencedAdmission,
    LossGuardSyncUnavailableError,
    loss_guard_sync_from_env,
    pack_loss_guard_frame,
    recv_loss_guard_frame,
)
from rivus.core.trading.engine.orders.pending_order_queue import (
    PartialRemainderPolicy,
    PendingOrderQueue,
)
from rivus.core.trading.engine.orders.types import MarketFillRequest
from rivus.core.trading.engine.risk.pre_trade_limits import (
    default_pre_trade_limits,
    pre_trade_limits_from_dict,
)
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)
from rivus.core.trading.realtime.runtime_components import (
    EngineWiring,
    LiveVenueSettings,
    RealtimeRuntimeComponents,
    exchange_adapter_components,
)
from rivus_sdk.local import compose_local

_BTC = "coinbase_spot:BTC-USD"
_NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _prod_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow ExecutionEngine to submit to the test exchange stub."""
    monkeypatch.setenv("RIVUS_ENV", "prod")
    monkeypatch.setattr(LiveAdapter, "_END_ORDERS_WAIT_SECONDS", 0.05)


class _AllowAllGate:
    def admit(self, request: OrderAdmissionRequest) -> Optional[OrderDeclineReason]:
        return None


class _RecordingExchange:
    execution_venue = EXCHANGE_ADAPTER

    def __init__(self, events: list[str], *, position_qty: Decimal = Decimal("0")) -> None:
        self._events = events
        self._position_qty = position_qty
        self.submitted: list[Order] = []
        self._orders: dict[str, Order] = {}

    def submit_order(self, order: Order) -> OrderSubmission:
        self._events.append(f"submit:{order.instrument_id}:{order.reduce_only}")
        self.submitted.append(order)
        self._orders[order.order_id] = order
        return OrderSubmission(
            order_id=order.order_id,
            success=True,
            exchange_order_id=order.order_id,
            timestamp=_NOW,
        )

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        order = self._orders.get(order_id)
        if order is None:
            return None
        return OrderStatusUpdate(
            order_id=order.order_id,
            exchange_order_id=order_id,
            status=OrderStatus.FILLED,
            filled_quantity=order.quantity,
            average_fill_price=Decimal("100"),
            timestamp=_NOW,
        )

    def get_fills(self, order_id: str) -> list[Fill]:
        order = self._orders[order_id]
        return [
            Fill(
                fill_id=f"t-{order_id}",
                order_id=order_id,
                instrument_id=order.instrument_id,
                timestamp=_NOW,
                quantity=order.quantity,
                price=Decimal("100"),
                fees=Decimal("0"),
            )
        ]

    def cancel_order(self, order_id: str) -> bool:
        return True

    def get_positions(self) -> dict[str, VenuePosition]:
        if self._position_qty == 0:
            return {}
        return {
            _BTC: VenuePosition(
                instrument_id=_BTC,
                quantity=self._position_qty,
                entry_price=Decimal("100"),
                mark_price=Decimal("100"),
            )
        }

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return ProposalTimeInForce.GTC

    def reconcile_at_startup(self, engine: object, instruments: object = None) -> None:
        return None


def _bar(opened: datetime = _NOW, price: float = 100.0) -> Bar:
    return Bar(
        instrument_id=_BTC,
        timestamp=opened,
        frequency=Frequency.H_1,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=1_000_000.0,
        trade_count=1,
        is_sealed=True,
    )


def _start_parent_relay(
    parent_sock: socket.socket,
    handler: Callable[[dict[str, object]], Optional[dict[str, object]]],
) -> threading.Thread:
    def _serve() -> None:
        try:
            while True:
                req = recv_loss_guard_frame(parent_sock)
                if req is None:
                    return
                reply = handler(req)
                if reply is None:
                    return
                parent_sock.sendall(pack_loss_guard_frame(reply))
        except (OSError, LossGuardSyncUnavailableError):
            return
        finally:
            parent_sock.close()

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    return thread


def _live_adapter_with_gate(
    tmp_path: Path,
    exchange: _RecordingExchange,
    gate: OrderAdmissionGate,
) -> tuple[LiveAdapter, StateManager]:
    state = StateManager(tmp_path / "state")
    adapter = LiveAdapter(
        execution_engine=ExecutionEngine(exchange_adapter=exchange),
        state_manager=state,
        order_admission=gate,
        pacing=LiveAdapterPacing(
            fill_timeout_seconds=0.1,
            poll_interval_seconds=0.01,
            sleeper=lambda _s: None,
            clock=time.monotonic,
        ),
    )
    return adapter, state


def test_entry_waits_for_parent_socketpair_ack_before_venue_submit(tmp_path: Path) -> None:
    events: list[str] = []
    received_states: list[dict[str, object]] = []
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)

    def _ack(req: dict[str, object]) -> dict[str, object]:
        assert req["op"] == "persist_loss_guard"
        state = req["state"]
        assert isinstance(state, dict)
        received_states.append(state)
        events.append("parent_ack")
        return {"id": req["id"], "ok": True}

    relay = _start_parent_relay(parent_sock, _ack)
    client = FdLossGuardSyncClient.from_fd(child_sock.fileno(), timeout_seconds=2.0)
    child_sock.close()
    try:
        exchange = _RecordingExchange(events)
        gate = LossGuardFencedAdmission(
            _AllowAllGate(),
            client,
            required=True,
            state_provider=lambda: {
                "run": "eng-1",
                "overall_stopped": False,
                "daily_stopped": False,
                "close_only": False,
                "closing": {},
            },
        )
        adapter, state = _live_adapter_with_gate(tmp_path, exchange, gate)
        try:
            market_result = adapter.try_fill_market_order(
                MarketFillRequest(_BTC, "ord-mkt", Decimal("1"), reduce_only=False),
                _bar(),
                _NOW + timedelta(hours=1),
            )
            limit_result = adapter.try_fill_limit_order(
                LimitFillRequest(_BTC, "ord-lim", Decimal("1"), Decimal("100"), reduce_only=False),
                _bar(),
                _NOW + timedelta(hours=1),
            )
        finally:
            state.close()

        assert market_result.filled is True
        assert limit_result.filled is True
        assert len(exchange.submitted) == 2
        assert events == [
            "parent_ack",
            f"submit:{_BTC}:False",
            "parent_ack",
            f"submit:{_BTC}:False",
        ]
        assert all(item["server_synced"] is True for item in received_states)
    finally:
        client.close()
        relay.join(timeout=2.0)


@pytest.mark.parametrize("failure_mode", ["error_reply", "eof", "wrong_id", "timeout"])
def test_parent_sync_failure_declines_entry_and_sends_zero_orders(
    tmp_path: Path, failure_mode: str
) -> None:
    events: list[str] = []
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    release_timeout = threading.Event()

    def _handler(req: dict[str, object]) -> Optional[dict[str, object]]:
        if failure_mode == "error_reply":
            return {"id": req["id"], "err": "unavailable", "message": "store unavailable"}
        if failure_mode == "eof":
            return None
        if failure_mode == "wrong_id":
            raw_id = req["id"]
            assert isinstance(raw_id, int)
            return {"id": raw_id + 999, "ok": True}
        release_timeout.wait(timeout=1.0)
        return None

    relay = _start_parent_relay(parent_sock, _handler)
    client = FdLossGuardSyncClient.from_fd(child_sock.fileno(), timeout_seconds=0.15)
    child_sock.close()
    try:
        exchange = _RecordingExchange(events)
        gate = LossGuardFencedAdmission(
            _AllowAllGate(),
            client,
            required=True,
            state_provider=lambda: {
                "run": "eng-2",
                "overall_stopped": False,
                "daily_stopped": False,
                "close_only": False,
                "closing": {},
            },
        )
        adapter, state = _live_adapter_with_gate(tmp_path, exchange, gate)
        try:
            first = adapter.try_fill_market_order(
                MarketFillRequest(_BTC, "ord-1", Decimal("1"), reduce_only=False),
                _bar(),
                _NOW + timedelta(hours=1),
            )
            second = adapter.try_fill_limit_order(
                LimitFillRequest(_BTC, "ord-2", Decimal("1"), Decimal("100"), reduce_only=False),
                _bar(),
                _NOW + timedelta(hours=1),
            )
        finally:
            state.close()

        assert first.filled is False
        assert first.declined is OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED
        assert second.filled is False
        assert second.declined is OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED
        assert exchange.submitted == []
    finally:
        release_timeout.set()
        client.close()
        relay.join(timeout=2.0)


def test_transient_error_reply_recovers_while_broken_link_stays_poisoned() -> None:
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    attempts = 0

    def _handler(req: dict[str, object]) -> dict[str, object]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return {"id": req["id"], "err": "unavailable", "message": "temporary blip"}
        return {"id": req["id"], "ok": True}

    relay = _start_parent_relay(parent_sock, _handler)
    client = FdLossGuardSyncClient.from_fd(child_sock.fileno(), timeout_seconds=1.0)
    child_sock.close()
    try:
        with pytest.raises(LossGuardSyncUnavailableError, match="temporary blip"):
            client.persist({"run": "eng-3"})
        client.persist({"run": "eng-3"})
        assert attempts == 2
    finally:
        client.close()
        relay.join(timeout=2.0)


@pytest.mark.parametrize(
    "blocked_state",
    [
        {"overall_stopped": True, "daily_stopped": False, "close_only": False},
        {"overall_stopped": False, "daily_stopped": True, "close_only": False},
        {"overall_stopped": False, "daily_stopped": False, "close_only": True},
    ],
)
def test_stopped_or_close_only_or_unwired_gate_refuses_new_risk(
    blocked_state: dict[str, object],
) -> None:
    sync = MagicMock()
    req = OrderAdmissionRequest(
        instrument_id=_BTC,
        signed_quantity=Decimal("1"),
        limit_price=Decimal("100"),
        mark_price=Decimal("100"),
        reduce_only=False,
        venue_position=Decimal("0"),
    )
    gate = LossGuardFencedAdmission(
        _AllowAllGate(), sync, required=True, state_provider=lambda: blocked_state
    )
    assert gate.admit(req) is OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED
    sync.persist.assert_not_called()

    unwired = LossGuardFencedAdmission(_AllowAllGate(), sync, required=True)
    assert unwired.admit(req) is OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED
    sync.persist.assert_not_called()

    no_sync = LossGuardFencedAdmission(
        _AllowAllGate(), None, required=True, state_provider=lambda: {}
    )
    assert no_sync.admit(req) is OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED


def test_reduce_only_exit_attempts_sync_and_still_flattens_on_outage(tmp_path: Path) -> None:
    events: list[str] = []
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)

    def _fail(req: dict[str, object]) -> dict[str, object]:
        events.append("parent_fail")
        return {"id": req["id"], "err": "unavailable", "message": "store down"}

    relay = _start_parent_relay(parent_sock, _fail)
    client = FdLossGuardSyncClient.from_fd(child_sock.fileno(), timeout_seconds=1.0)
    child_sock.close()
    try:
        exchange = _RecordingExchange(events, position_qty=Decimal("5"))
        gate = LossGuardFencedAdmission(
            _AllowAllGate(),
            client,
            required=True,
            state_provider=lambda: {
                "run": "eng-exit",
                "overall_stopped": True,
                "daily_stopped": False,
                "close_only": False,
                "closing": {_BTC: "Overall loss limit"},
            },
        )
        adapter, state = _live_adapter_with_gate(tmp_path, exchange, gate)
        try:
            result = adapter.try_fill_market_order_on_close(
                _BTC,
                "loss-limit:BTC",
                Decimal("-5"),
                _bar(),
                _NOW + timedelta(hours=1),
            )
        finally:
            state.close()

        assert result.filled is True
        assert result.declined is None
        assert len(exchange.submitted) == 1
        assert exchange.submitted[0].reduce_only is True
        assert events == ["parent_fail", f"submit:{_BTC}:True"]
    finally:
        client.close()
        relay.join(timeout=2.0)


def test_pending_order_queue_releases_unsaved_entry_and_retains_closing_leg_of_flip() -> None:
    class _DecliningAdapter:
        is_simulated = False
        fills_after_bar = True
        submit_orders_on_decision_step = False

        def __init__(self) -> None:
            self.calls: list[tuple[str, Decimal, bool]] = []

        def try_fill_market_order(
            self,
            request: MarketFillRequest,
            bar: Bar,
            timestamp: datetime,
        ) -> FillResult:
            self.calls.append((request.order_id, request.quantity, request.reduce_only))
            if not request.reduce_only:
                return FillResult(
                    filled=False, declined=OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED
                )
            return FillResult(filled=False)

        def try_fill_limit_order(
            self,
            request: LimitFillRequest,
            bar: Bar,
            timestamp: datetime,
        ) -> FillResult:
            self.calls.append((request.order_id, request.quantity, request.reduce_only))
            return FillResult(filled=False, declined=OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED)

        def try_fill_stop_order(
            self,
            request: object,
            bar: Bar,
            timestamp: datetime,
        ) -> FillResult:
            return FillResult(filled=False)

        def try_fill_market_order_on_close(
            self,
            instrument_id: str,
            order_id: str,
            quantity: Decimal,
            bar: Bar,
            timestamp: datetime,
        ) -> FillResult:
            return FillResult(filled=False)

        def cancel_order(self, order_id: str) -> Optional[FillResult]:
            return None

    adapter = _DecliningAdapter()
    portfolio = Portfolio(cash=Decimal("100000"), timestamp=_NOW)
    queue = PendingOrderQueue(partial_remainder=PartialRemainderPolicy.DROP)

    # 1. Pure entry from flat: released immediately on LOSS_GUARD_STATE_UNSAVED.
    entry_sig = Signal(
        signal_id="s-entry",
        strategy_id="t",
        instrument_id=_BTC,
        timestamp=_NOW,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("10"),
        order_type=SignalOrderType.MARKET,
        confidence=1.0,
    )
    queue.add(
        PendingOrder(
            order_id="entry-1",
            signal=entry_sig,
            instrument_id=_BTC,
            quantity=Decimal("10"),
            order_type=SignalOrderType.MARKET,
            trigger_price=None,
            limit_price=None,
            created_bar_timestamp=_NOW,
            ttl_bars=4,
            signal_bar_price=Decimal("100"),
        )
    )
    queue.try_fill_all(
        _bar(_NOW + timedelta(hours=1)), _NOW + timedelta(hours=2), adapter, portfolio
    )
    assert queue.orders_for_instrument(_BTC) == ()

    # 2. Flip from long +10 to short -5 (order qty -15): kept as a closing order so only the
    #    closing leg (-10, reduce_only=True) retries on the next bar.
    portfolio.positions[_BTC] = Position(
        instrument_id=_BTC,
        quantity=Decimal("10"),
        entry_price=Decimal("100"),
        current_price=Decimal("100"),
    )
    flip_sig = Signal(
        signal_id="s-flip",
        strategy_id="t",
        instrument_id=_BTC,
        timestamp=_NOW + timedelta(hours=2),
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("-5"),
        order_type=SignalOrderType.MARKET,
        confidence=1.0,
    )
    queue.add(
        PendingOrder(
            order_id="flip-1",
            signal=flip_sig,
            instrument_id=_BTC,
            quantity=Decimal("-15"),
            order_type=SignalOrderType.MARKET,
            trigger_price=None,
            limit_price=None,
            created_bar_timestamp=_NOW + timedelta(hours=2),
            ttl_bars=4,
            signal_bar_price=Decimal("100"),
        )
    )
    queue.try_fill_all(
        _bar(_NOW + timedelta(hours=3)), _NOW + timedelta(hours=4), adapter, portfolio
    )
    assert len(queue.orders_for_instrument(_BTC)) == 1
    assert queue.is_closing_order("flip-1") is True

    adapter.calls.clear()
    queue.try_fill_all(
        _bar(_NOW + timedelta(hours=4)), _NOW + timedelta(hours=5), adapter, portfolio
    )
    assert adapter.calls == [("flip-1", Decimal("-10"), True)]


def test_loss_guard_sync_from_env_validation() -> None:
    assert loss_guard_sync_from_env(None, None) == (None, False)
    assert loss_guard_sync_from_env("", "") == (None, False)

    with pytest.raises(LossGuardSyncUnavailableError, match=LOSS_GUARD_SYNC_REQUIRED_ENV):
        loss_guard_sync_from_env(None, "1")
    with pytest.raises(LossGuardSyncUnavailableError, match="integer fd"):
        loss_guard_sync_from_env("not-an-int", None)
    with pytest.raises(LossGuardSyncUnavailableError, match="must be >= 3"):
        loss_guard_sync_from_env("1", None)

    read_fd, write_fd = os.pipe()
    try:
        with pytest.raises(LossGuardSyncUnavailableError, match="not a socket"):
            loss_guard_sync_from_env(str(read_fd), None)
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_runtime_components_live_wires_loss_guard_fence_and_backwards_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(LOSS_GUARD_SYNC_FD_ENV, raising=False)
    monkeypatch.delenv(LOSS_GUARD_SYNC_REQUIRED_ENV, raising=False)
    monkeypatch.delenv(ENGINE_LEASE_FILE_ENV, raising=False)
    monkeypatch.delenv(ENGINE_LEASE_OWNER_UID_ENV, raising=False)

    compose_local()
    state = StateManager(tmp_path / "compat")
    exchange = _RecordingExchange([])
    inner_gate = _AllowAllGate()
    try:
        plain = RealtimeRuntimeComponents.live(
            exchange_adapter=exchange,
            wiring=EngineWiring(state_manager=state, startup_reconciler=lambda _e: None),
            venue=LiveVenueSettings(order_admission=inner_gate),
        )
        assert isinstance(plain.execution_adapter, LiveAdapter)
        assert plain.execution_adapter._order_admission is inner_gate
        assert plain.loss_guard_sync is None

        # Required without fd fails closed at construction.
        monkeypatch.setenv(LOSS_GUARD_SYNC_REQUIRED_ENV, "1")
        with pytest.raises(LossGuardSyncUnavailableError):
            RealtimeRuntimeComponents.live(
                exchange_adapter=exchange,
                wiring=EngineWiring(state_manager=state, startup_reconciler=lambda _e: None),
                venue=LiveVenueSettings(order_admission=inner_gate),
            )

        # With socketpair fd: wraps inner gate and binds state + sync in reconciler.
        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            monkeypatch.setenv(LOSS_GUARD_SYNC_FD_ENV, str(child_sock.fileno()))
            fenced = RealtimeRuntimeComponents.live(
                exchange_adapter=exchange,
                wiring=EngineWiring(state_manager=state, startup_reconciler=lambda _e: None),
                venue=LiveVenueSettings(order_admission=inner_gate),
            )
            assert isinstance(fenced.execution_adapter, LiveAdapter)
            assert isinstance(fenced.execution_adapter._order_admission, LossGuardFencedAdmission)
            assert fenced.loss_guard_sync is not None

            fake_engine = MagicMock()
            fake_engine.loss_guard_state.return_value = {"run": "live-1", "close_only": False}
            fake_engine.account_comparisons = ()
            fake_engine.customer_orders = ()
            assert fenced.startup_reconciler is not None
            fenced.startup_reconciler(fake_engine)
            fake_engine.bind_loss_guard_sync.assert_called_once_with(fenced.loss_guard_sync)
            assert fenced.drain_hook is not None
            fenced.drain_hook(fake_engine)
        finally:
            parent_sock.close()
            child_sock.close()
    finally:
        state.close()


def _assert_live_adapter_fenced(components: RealtimeRuntimeComponents) -> None:
    assert isinstance(components.execution_adapter, LiveAdapter)
    admission = components.execution_adapter._order_admission
    if isinstance(admission, LeaseFencedAdmission):
        admission = admission._inner
    assert isinstance(admission, LossGuardFencedAdmission)
    assert components.loss_guard_sync is not None


def test_all_five_live_venue_builders_inherit_loss_guard_fence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compose_local()
    monkeypatch.delenv(ENGINE_LEASE_FILE_ENV, raising=False)
    monkeypatch.delenv(ENGINE_LEASE_OWNER_UID_ENV, raising=False)
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    monkeypatch.setenv(LOSS_GUARD_SYNC_FD_ENV, str(child_sock.fileno()))
    monkeypatch.setenv(LOSS_GUARD_SYNC_REQUIRED_ENV, "1")

    state = StateManager(tmp_path / "venues")

    class _StubAccountAdapter(_RecordingExchange):
        order_admission = _AllowAllGate()

        def read_account_snapshot(self) -> object:
            raise AssertionError("not called during wiring")

        def poll_holdings_drift(self) -> None:
            return None

    adapter = _StubAccountAdapter([])
    limits = pre_trade_limits_from_dict(
        {**default_pre_trade_limits().to_dict(), "max_trade_loss_pct": "0.05"}
    )

    def _base_config(exchange: str, instruments: list[str]) -> RivusConfig:
        return RivusConfig(
            mode="live",
            exchange=exchange,
            instruments=instruments,
            initial_capital=Decimal("10000"),
            primary_frequency="1h",
            bar_frequencies=["1h"],
            user_id="user-1",
            execution_account_id="acct-1",
            limits=limits,
        )

    runner = MagicMock()
    runner._create_exchange_adapter.return_value = adapter
    runner.venues.named.return_value.owner_account_execution.return_value = adapter

    built: list[RealtimeRuntimeComponents] = []
    try:
        # 1. EXCHANGE_ADAPTER (OKX / Coinbase)
        built.append(
            exchange_adapter_components(_base_config("coinbase", [_BTC]), runner, None, state)
        )
        # 2. ALPACA_EQUITY
        built.append(
            alpaca_components(_base_config("alpaca_paper", ["us_equity:AAPL"]), runner, None, state)
        )
        # 3. POLYMARKET_US
        pm_us_cfg = _base_config("polymarket_us", ["polymarket_us:TEST"])
        pm_us_cfg.venue_declaration_policy = "strict"
        built.append(polymarket_us_components(pm_us_cfg, runner, None, state))
        # 4. ROBINHOOD_EQUITY
        built.append(
            robinhood_components(
                _base_config("robinhood_equity", ["us_equity:AAPL"]), runner, None, state
            )
        )
        # 5. POLYMARKET_DIRECT
        pm_cfg = _base_config("polymarket", ["polymarket:0x1"])

        class _StubPmHooks:
            def __init__(self, *_args: object, **_kwargs: object) -> None:
                self.adapter = adapter

            def startup(self, _engine: object) -> None:
                return None

            def register(self, _instrument: str) -> object:
                return None

            def drain(self, _engine: object) -> None:
                return None

        monkeypatch.setattr(polymarket_live_mod, "_PolymarketLiveHooks", _StubPmHooks)
        pm_direct = polymarket_live_components(
            pm_cfg,
            runner,
            None,
            state,
            coordination_backend=lambda _uid: None,
        )
        built.append(pm_direct)

        assert len(built) == 5
        for components in built:
            _assert_live_adapter_fenced(components)
    finally:
        for components in built:
            if isinstance(components.loss_guard_sync, FdLossGuardSyncClient):
                components.loss_guard_sync.close()
        state.close()
        parent_sock.close()
        child_sock.close()
