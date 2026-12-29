"""Unit tests for private adapter ``cancel_venue_order`` and shutdown drain record cleanup."""

from __future__ import annotations

import os
from collections.abc import Coroutine, Mapping
from decimal import Decimal
from pathlib import Path
from typing import Optional, TypeVar, cast

import pytest

from rivus.adapters.kalshi import live_order_permit as kalshi_permit_mod
from rivus.adapters.kalshi.live_order_permit import KalshiLiveOrderPermit
from rivus.adapters.kalshi.prediction_exchange import KalshiLiveExchangeAdapter
from rivus.adapters.local.brokers.models import BrokerAccount
from rivus.adapters.local.brokers.trading_authorization import TradingAuthorizationStore
from rivus.adapters.local.state_manager import StateManager
from rivus.adapters.polymarket.trading import exchange_adapter as poly_exchange_mod
from rivus.adapters.polymarket.trading.gateway_port import (
    GatewayCancelOrderRequest,
    GatewayMutationOutcome,
    GatewayMutationStatus,
    GatewayReadPayload,
    GatewaySubmitOrderRequest,
    PolymarketMutationGateway,
)
from rivus.adapters.robinhood.market_data_exchange import RobinhoodExchangeAdapter
from rivus.adapters.robinhood.trading.mcp_adapter import RobinhoodMCPAdapter
from rivus.adapters.robinhood.trading.mcp_confirm_broker import RobinhoodMcpConfirmBroker
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.infra.process.env_hook import set_process_env_reader
from rivus.core.trading.brokers.errors import BrokerAuthError
from rivus.core.trading.engine.execution.live_adapter import (
    LiveAdapter,
    LiveAdapterPacing,
    OrderState,
    _RestingVenueOrder,
)
from rivus.core.trading.engine.fee.rate_source import UnmeteredFeeRates
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.venue.own_orders import own_order_tag
from rivus.core.trading.exchange import Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    ExchangeAdapter,
    ExecutionEngine,
    OrderStatusUpdate,
    OrderSubmission,
)
from rivus.core.trading.live.state_records import InFlightOrder


class _FakeRhBroker:
    def __init__(self, rows: list[dict[str, object]], *, auth_error: bool = False) -> None:
        self.rows = rows
        self.auth_error = auth_error
        self.cancelled: list[str] = []

    async def cancel_equity_order(self, order_id: str) -> bool:
        if self.auth_error:
            raise BrokerAuthError("401 Unauthorized")
        self.cancelled.append(order_id)
        for row in self.rows:
            if row["id"] == order_id:
                row["state"] = "cancelled"
        return True

    async def get_equity_orders(self, account_id: Optional[str] = None) -> list[dict[str, object]]:
        del account_id
        if self.auth_error:
            raise BrokerAuthError("401 Unauthorized")
        return list(self.rows)


class _DummyAuthBackend:
    def read(self, _key: str) -> None:
        return None

    def write(self, _key: str, _data: object) -> None:
        return None

    def write_if_absent_with_attrs(
        self, _key: str, _data: object, _extra_attrs: Mapping[str, str | int]
    ) -> bool:
        return True

    def conditional_replace_json(
        self,
        _key: str,
        _data: Mapping[str, object],
        _extra_attrs: dict[str, str],
        _expected_fields: Mapping[str, object],
    ) -> bool:
        return True


def test_robinhood_cancel_venue_order_cancels_strictly_by_id_and_propagates_auth() -> None:
    broker = _FakeRhBroker(
        [
            {"id": "rh-bot-1", "symbol": "AAPL", "side": "buy", "state": "confirmed"},
            {"id": "rh-cust-1", "symbol": "AAPL", "side": "buy", "state": "confirmed"},
        ]
    )
    adapter = RobinhoodExchangeAdapter(
        broker=cast(RobinhoodMCPAdapter, broker),
        account_id="acct-1",
        user_id="alice",
        instrument_ids=["alpaca_equity:AAPL"],
        authorization_store=TradingAuthorizationStore(lambda _u: _DummyAuthBackend()),
    )
    assert adapter.cancel_venue_order("alpaca_equity:AAPL", "rh-bot-1") is True
    assert broker.cancelled == ["rh-bot-1"]
    assert broker.rows[0]["state"] == "cancelled"
    assert broker.rows[1]["state"] == "confirmed"
    assert adapter.cancel_venue_order("alpaca_equity:AAPL", "rh-missing") is False

    broker.auth_error = True
    with pytest.raises(BrokerAuthError):
        adapter.cancel_venue_order("alpaca_equity:AAPL", "rh-bot-1")


def test_robinhood_confirm_broker_cancel_checks_all_accounts_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    rows_by_account: dict[str, list[dict[str, object]]] = {
        "acct-1": [],
        "acct-2": [{"id": "rh-conf-1", "symbol": "AAPL", "side": "buy", "state": "cancelled"}],
    }

    _ResultT = TypeVar("_ResultT")

    class _FakeMcpAdapter:
        def __init__(self, *, token: str, token_provider: object) -> None:
            del token, token_provider

        async def close(self) -> None:
            return None

        async def fetch_accounts(self) -> list[BrokerAccount]:
            return [
                BrokerAccount(
                    account_id="acct-1",
                    account_name="Main",
                    brokerage_name="Robinhood",
                    account_type="individual",
                    is_active=True,
                ),
                BrokerAccount(
                    account_id="acct-2",
                    account_name="Margin",
                    brokerage_name="Robinhood",
                    account_type="margin",
                    is_active=True,
                ),
            ]

        async def cancel_equity_order(self, order_id: str) -> bool:
            calls.append(f"cancel:{order_id}")
            return True

        async def get_equity_orders(
            self, account_id: Optional[str] = None
        ) -> list[dict[str, object]]:
            calls.append(f"orders:{account_id}")
            return list(rows_by_account.get(account_id or "", []))

        @staticmethod
        def run_sync(awaitable: Coroutine[object, object, _ResultT]) -> _ResultT:
            import asyncio

            return asyncio.run(awaitable)

    monkeypatch.setattr(
        "rivus.adapters.robinhood.trading.mcp_confirm_broker.RobinhoodMCPAdapter",
        _FakeMcpAdapter,
    )
    confirm = RobinhoodMcpConfirmBroker(lambda: "tok-1")
    assert confirm.cancel_order("rh-conf-1", account_id=None) is True
    assert "orders:acct-1" in calls
    assert "orders:acct-2" in calls
    assert confirm.cancel_order("rh-missing", account_id=None) is False


def _kalshi_test_permit() -> KalshiLiveOrderPermit:
    return KalshiLiveOrderPermit(
        authorization_id="auth-test-1",
        issued_to="unit-test",
        mint=kalshi_permit_mod._MINT,
    )


def test_kalshi_cancel_own_order_refuses_without_permit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tempfile

    with tempfile.NamedTemporaryFile(prefix="rivus_kalshi_", suffix=".pem", mode="w") as tf:
        tf.write("dummy")
        tf.flush()
        os_path = Path(tf.name)
        os_path.chmod(0o600)
        adapter = KalshiLiveExchangeAdapter(api_key="k-key", key_file=str(os_path), permit=None)
        tag = own_order_tag("eng-kalshi-1")
        looked_up: list[str] = []
        cancelled: list[str] = []

        def _record_lookup(_inst: str, cid: str) -> None:
            looked_up.append(cid)
            return None

        def _record_cancel(ex_id: str) -> bool:
            cancelled.append(ex_id)
            return True

        monkeypatch.setattr(adapter, "get_order_by_client_id", _record_lookup)
        monkeypatch.setattr(adapter, "_cancel_confirmed", _record_cancel)

        assert (
            adapter.cancel_own_order(
                "kalshi:TICKER-1",
                f"{tag}rest",
                "kalshi-ex-1",
                engine_id="eng-kalshi-1",
            )
            is False
        )
        assert adapter.cancel_venue_order("kalshi:TICKER-1", "kalshi-ex-1") is False
        assert adapter.cancel_order(f"{tag}rest") is False
        assert looked_up == []
        assert cancelled == []


def test_kalshi_cancel_own_order_uses_explicit_engine_id_without_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tempfile

    with tempfile.NamedTemporaryFile(prefix="rivus_kalshi_", suffix=".pem", mode="w") as tf:
        tf.write("dummy")
        tf.flush()
        os_path = Path(tf.name)
        os_path.chmod(0o600)
        adapter = KalshiLiveExchangeAdapter(
            api_key="k-key", key_file=str(os_path), permit=_kalshi_test_permit()
        )
        cancelled: list[str] = []
        set_process_env_reader(os.environ.get)
        monkeypatch.delenv("RIVUS_ENGINE_ID", raising=False)
        tag = own_order_tag("eng-kalshi-1")
        records: dict[str, OrderStatusUpdate] = {
            f"{tag}rest": OrderStatusUpdate(
                order_id=f"{tag}rest",
                exchange_order_id="kalshi-ex-1",
                status=OrderStatus.PENDING,
                filled_quantity=Decimal("0"),
                average_fill_price=None,
            ),
            f"{tag}done": OrderStatusUpdate(
                order_id=f"{tag}done",
                exchange_order_id="kalshi-ex-done",
                status=OrderStatus.CANCELLED,
                filled_quantity=Decimal("0"),
                average_fill_price=None,
            ),
        }
        monkeypatch.setattr(adapter, "get_order_by_client_id", lambda _inst, cid: records.get(cid))

        def _record_cancel(ex_id: str) -> bool:
            cancelled.append(ex_id)
            return True

        monkeypatch.setattr(adapter, "_cancel_confirmed", _record_cancel)

        assert (
            adapter.cancel_own_order(
                "kalshi:TICKER-1",
                "customer-order-1",
                "kalshi-ex-cust",
                engine_id="eng-kalshi-1",
            )
            is False
        )
        assert (
            adapter.cancel_own_order(
                "kalshi:TICKER-1",
                f"{tag}missing",
                "kalshi-ex-missing",
                engine_id="eng-kalshi-1",
            )
            is False
        )
        assert cancelled == []
        assert (
            adapter.cancel_own_order(
                "kalshi:TICKER-1",
                f"{tag}done",
                "kalshi-ex-done",
                engine_id="eng-kalshi-1",
            )
            is True
        )
        assert cancelled == []
        assert (
            adapter.cancel_own_order(
                "kalshi:TICKER-1",
                f"{tag}rest",
                "kalshi-ex-1",
                engine_id="eng-kalshi-1",
            )
            is True
        )
        assert cancelled == ["kalshi-ex-1"]


def test_polymarket_gateway_declined_cancel_verifies_via_read_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DecliningGateway:
        def __init__(self, status_payload: str) -> None:
            self._status_payload = status_payload
            self.read_ids: list[str] = []

        def submit_mutation(self, request: GatewaySubmitOrderRequest) -> GatewayMutationOutcome:
            del request
            raise AssertionError("unexpected submit")

        def cancel_mutation(self, request: GatewayCancelOrderRequest) -> GatewayMutationOutcome:
            return GatewayMutationOutcome(
                status=GatewayMutationStatus.DECLINED,
                venue_order_id=request.venue_order_id,
                http_status=400,
                detail="already terminal on venue",
            )

        def read_open_orders(self) -> GatewayReadPayload:
            return GatewayReadPayload(payload=[])

        def read_order(self, venue_order_id: str) -> GatewayReadPayload:
            self.read_ids.append(venue_order_id)
            return GatewayReadPayload(
                payload={
                    "id": venue_order_id,
                    "status": self._status_payload,
                    "size_matched": "0",
                }
            )

        def read_trades_paginated(
            self,
            *,
            maker_address: str | None,
            market: str | None,
            asset_id: str | None,
            cursor: str,
        ) -> GatewayReadPayload:
            del maker_address, market, asset_id, cursor
            return GatewayReadPayload(payload=[])

        def read_balance_allowance(
            self, *, asset_type: str, token_id: str | None
        ) -> GatewayReadPayload:
            del asset_type, token_id
            return GatewayReadPayload(payload={})

        def close(self) -> None:
            return None

    monkeypatch.setattr(poly_exchange_mod, "build_read_only_clob_client", lambda _cls: object())
    cancelled_gw = _DecliningGateway("CANCELLED")
    adapter_done = poly_exchange_mod.PolymarketExchangeAdapter(
        contract_specs=dict,
        fee_rates=UnmeteredFeeRates(),
        mutation_gateway=cast(PolymarketMutationGateway, cancelled_gw),
    )
    assert adapter_done.cancel_venue_order("polymarket:123", "pm-ord-1") is True
    assert cancelled_gw.read_ids == ["pm-ord-1"]

    live_gw = _DecliningGateway("LIVE")
    adapter_live = poly_exchange_mod.PolymarketExchangeAdapter(
        contract_specs=dict,
        fee_rates=UnmeteredFeeRates(),
        mutation_gateway=cast(PolymarketMutationGateway, live_gw),
    )
    assert adapter_live.cancel_venue_order("polymarket:123", "pm-ord-2") is False
    assert live_gw.read_ids == ["pm-ord-2"]


class _RecordingExecutionAdapter:
    """Minimal ExchangeAdapter for LiveAdapter drain record flush verification."""

    def __init__(self) -> None:
        self.cancelled: list[str] = []
        self.resting: set[str] = set()

    def submit_order(self, order: Order) -> OrderSubmission:
        self.resting.add(order.order_id)
        return OrderSubmission(
            order_id=order.order_id, success=True, exchange_order_id=f"ex-{order.order_id}"
        )

    def cancel_order(self, order_id: str) -> bool:
        self.cancelled.append(order_id)
        self.resting.discard(order_id)
        return True

    def get_order_status(self, order_id: str) -> Optional[OrderStatusUpdate]:
        status = OrderStatus.PENDING if order_id in self.resting else OrderStatus.CANCELLED
        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id=f"ex-{order_id}",
            status=status,
            filled_quantity=Decimal("0"),
            average_fill_price=None,
        )

    def get_positions(self) -> dict[str, object]:
        return {}

    def get_fills(self, order_id: str) -> list[object]:
        del order_id
        return []

    def get_order_by_client_id(
        self, instrument_id: str, client_order_id: str
    ) -> Optional[OrderStatusUpdate]:
        del instrument_id, client_order_id
        return None


def test_live_adapter_cancel_all_resting_flushes_cleared_inflight_records(tmp_path: Path) -> None:
    state_mgr = StateManager(tmp_path / "state")
    rec_adapter = _RecordingExecutionAdapter()
    exec_engine = ExecutionEngine(cast(ExchangeAdapter, rec_adapter))
    live = LiveAdapter(
        exec_engine,
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _s: None, clock=lambda: 0.0),
        state_manager=state_mgr,
    )
    order = Order(
        order_id="ord-stop-1",
        instrument_id="okx_spot:BTC-USDT",
        order_type=SignalOrderType.LIMIT,
        side="buy",
        quantity=Decimal("1"),
        limit_price=Decimal("40000"),
    )
    state_mgr.record_inflight_order(
        "ord-stop-1",
        InFlightOrder(
            client_order_id="ord-stop-1",
            instrument_id="okx_spot:BTC-USDT",
            side="buy",
            quantity=Decimal("1"),
            reduce_only=False,
        ),
    )
    rec_adapter.submit_order(order)

    live._resting_venue_orders["ord-stop-1"] = _RestingVenueOrder(
        venue_order_id="ord-stop-1",
        instrument_id="okx_spot:BTC-USDT",
        side="buy",
        quantity=Decimal("1"),
        limit_price=Decimal("40000"),
        reduce_only=False,
        state=OrderState.RESTING,
    )
    assert "ord-stop-1" in state_mgr.recover_inflight_orders()
    unconfirmed = live.cancel_all_resting()
    assert unconfirmed == []
    assert "ord-stop-1" not in state_mgr.recover_inflight_orders()
