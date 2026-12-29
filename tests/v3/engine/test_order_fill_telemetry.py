"""Order and fill telemetry contracts, adapter wiring, invariants, and guardrails."""

from __future__ import annotations

import ast
import json
import logging
import sqlite3
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, NoReturn, Optional, cast
from unittest.mock import MagicMock
from urllib.parse import urlsplit

import pandas as pd
import pytest
import requests
from hypothesis import given
from hypothesis import strategies as st

from rivus.adapters.alpaca.constant import (
    ALPACA_ACTIVITIES_FILL_PATH,
    ALPACA_DATA_BASE_URL,
    ALPACA_ORDERS_PATH,
)
from rivus.adapters.alpaca.trading.exchange import AlpacaExchangeAdapter, AlpacaOwnerAccount
from rivus.adapters.alpaca.types import AlpacaEnv
from rivus.adapters.coinbase.exchange import (
    COINBASE_BBO_CACHE_MAX_AGE_SECONDS,
    COINBASE_BEST_BID_ASK_PATH,
    CoinbaseExchangeAdapter,
    CoinbaseSigningError,
)
from rivus.adapters.coinbase.exchange import (
    _normalize_bbo as _cb_normalize_bbo,
)
from rivus.adapters.okx.market_data.exchange import (
    OKX_ORDER_PATH,
    OKX_TICKER_PATH,
    OKXExchangeAdapter,
    _parse_okx_ms_timestamp,
)
from rivus.adapters.okx.market_data.exchange import (
    _normalize_bbo as _okx_normalize_bbo,
)
from rivus.adapters.polymarket.trading.exchange_adapter import (
    PolymarketExchangeAdapter,
    VenueHolding,
    _parse_polymarket_timestamp,
)
from rivus.adapters.polymarket.trading.exchange_adapter import (
    _normalize_bbo as _pm_normalize_bbo,
)
from rivus.adapters.polymarket.trading.gateway_port import (
    GatewayMutationOutcome,
    GatewayMutationStatus,
)
from rivus.core.backtesting.checkpoint_codec import decode_checkpoint_value, encode_checkpoint_value
from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.contracts.pending_order import PendingOrder
from rivus.core.contracts.portfolio import Portfolio, Trade, apply_trade
from rivus.core.contracts.protective_exit import ProtectiveExitParams
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.types import OrderDeclineReason, ProposalTimeInForce, TimestampSemantic
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.fields.book_quote import BookQuote, BookQuoteState
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import (
    FillResult,
    SimulatedAdapter,
    SimulatedFillSettings,
)
from rivus.core.trading.engine.execution.live_adapter import (
    LiveAdapter,
    LiveAdapterPacing,
    _OrderTelemetrySnapshot,
)
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.orders.pending_order_queue import _upgrade_v2_orders
from rivus.core.trading.engine.orders.stop_types import StopFillRequest
from rivus.core.trading.engine.orders.types import MarketFillRequest, SubmitOrder
from rivus.core.trading.engine.risk.pre_trade_limits import default_pre_trade_limits
from rivus.core.trading.engine.simulation_exchange import SimulationExchange
from rivus.core.trading.engine.structured_logger import (
    FillLiquidity,
    OrderFillTelemetryEvent,
    OrderTelemetryEvent,
    OrderTelemetryStatus,
    StructuredEventType,
    liquidity_from_is_maker,
    log_order_fill_telemetry,
    log_order_telemetry,
    scrub_telemetry_text,
    structured_logger,
)
from rivus.core.trading.engine.trading_engine import TradingEngine
from rivus.core.trading.engine.venue.types import VenueOrderRef
from rivus.core.trading.exchange import Fill, Order, OrderStatus
from rivus.core.trading.live.execution_engine import (
    ExecutionEngine,
    OrderStateUnknownError,
    OrderStatusUpdate,
    OrderSubmission,
    VenuePosition,
)

T0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
T1 = T0 + timedelta(hours=1)
T2 = T1 + timedelta(hours=1)

EXPECTED_ORDER_TELEMETRY_KEYS = {
    "event_type",
    "order_id",
    "client_order_id",
    "exchange_order_id",
    "mode",
    "venue",
    "instrument_id",
    "side",
    "order_type",
    "quantity",
    "limit_price",
    "stop_price",
    "reduce_only",
    "status",
    "decline_reason",
    "signal_id",
    "signal_bar_ts",
    "signal_bar_price",
    "sent_at",
    "confirmed_at",
    "send_best_bid",
    "send_best_ask",
    "send_quote_as_of",
}

EXPECTED_FILL_TELEMETRY_KEYS = {
    "event_type",
    "order_id",
    "fill_id",
    "instrument_id",
    "side",
    "filled_at",
    "price",
    "size",
    "fee",
    "base_fee",
    "liquidity",
}


class _StructuredCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.events: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.events.append(json.loads(record.getMessage()))

    def by_type(self, event_type: StructuredEventType) -> list[dict[str, Any]]:
        return [e for e in self.events if e.get("event_type") == event_type.value]


@pytest.fixture
def capture_structured() -> Iterator[_StructuredCapture]:
    handler = _StructuredCapture()
    previous_level = structured_logger.level
    structured_logger.setLevel(logging.INFO)
    structured_logger.addHandler(handler)
    try:
        yield handler
    finally:
        structured_logger.removeHandler(handler)
        structured_logger.setLevel(previous_level)


def _json_response(status: int, body: object) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode()
    return response


def _bar(instrument_id: str, ts: datetime, ohlc: tuple[float, float, float, float]) -> Bar:
    o, h, low, c = ohlc
    return Bar(
        instrument_id=instrument_id,
        timestamp=ts,
        frequency=Frequency("1h"),
        open=o,
        high=h,
        low=low,
        close=c,
        volume=1000.0,
    )


def _signal(instrument_id: str = "okx_spot:BTC-USDT", ts: datetime = T0) -> Signal:
    return Signal(
        signal_id="sig-1",
        strategy_id="test_strat",
        instrument_id=instrument_id,
        timestamp=ts,
        signal_type=SignalType.TARGET_QUANTITY,
        value=Decimal("2"),
        confidence=1.0,
        order_type=SignalOrderType.MARKET,
    )


def _assert_pure_json_payload(payload: dict[str, Any], expected_keys: set[str]) -> None:
    assert set(payload.keys()) == expected_keys
    round_tripped = json.loads(json.dumps(payload))
    assert round_tripped == payload


# ---------------------------------------------------------------------------
# 1. Core contracts & legacy PendingOrder checkpoint compatibility
# ---------------------------------------------------------------------------


def test_submit_order_and_pending_order_signal_bar_price_and_legacy_checkpoint_decode() -> None:
    sig = _signal()
    submit = SubmitOrder(
        order_id="ord-1",
        signal=sig,
        instrument_id=sig.instrument_id,
        quantity=Decimal("2"),
        order_type=SignalOrderType.MARKET,
        stop_price=None,
        limit_price=None,
        created_bar_end=T0,
        ttl_bars=1,
        signal_bar_price=Decimal("50123.45"),
    )
    pending = submit.to_pending()
    assert pending.signal_bar_price == Decimal("50123.45")

    encoded = encode_checkpoint_value(pending)
    decoded = decode_checkpoint_value(encoded)
    assert isinstance(decoded, PendingOrder)
    assert decoded.signal_bar_price == Decimal("50123.45")

    # Legacy checkpoint JSON lacking signal_bar_price decodes cleanly to None
    assert isinstance(encoded, dict)
    legacy = dict(encoded)
    assert isinstance(legacy["fields"], dict)
    legacy_fields = dict(legacy["fields"])
    legacy_fields.pop("signal_bar_price", None)
    legacy["fields"] = legacy_fields
    decoded_legacy = decode_checkpoint_value(legacy)
    assert isinstance(decoded_legacy, PendingOrder)
    assert decoded_legacy.signal_bar_price is None

    # v2 queue upgrade + decode also decodes legacy PendingOrder lacking signal_bar_price
    upgraded = _upgrade_v2_orders([legacy])
    decoded_v2 = decode_checkpoint_value(upgraded[0])
    assert isinstance(decoded_v2, PendingOrder)
    assert decoded_v2.signal_bar_price is None

    # Non-finite signal_bar_price is rejected
    with pytest.raises(ValueError, match="signal_bar_price"):
        PendingOrder(
            order_id="ord-bad",
            signal=sig,
            instrument_id=sig.instrument_id,
            quantity=Decimal("1"),
            order_type=SignalOrderType.MARKET,
            trigger_price=None,
            limit_price=None,
            created_bar_timestamp=T0,
            ttl_bars=1,
            signal_bar_price=Decimal("NaN"),
        )


def test_fill_order_submission_and_fill_result_contract_defaults_and_validation() -> None:
    fill = Fill(
        fill_id="f-1",
        order_id="o-1",
        instrument_id="okx_spot:BTC-USDT",
        timestamp=T0,
        quantity=Decimal("1"),
        price=Decimal("100"),
    )
    assert fill.is_maker is None
    assert liquidity_from_is_maker(fill.is_maker) is FillLiquidity.UNKNOWN
    assert liquidity_from_is_maker(True) is FillLiquidity.MAKER
    assert liquidity_from_is_maker(False) is FillLiquidity.TAKER

    result = FillResult(filled=False, fill_proportion=Decimal("0"))
    assert result.raw_fills == ()

    sub = OrderSubmission(
        order_id="o-1",
        success=True,
        exchange_order_id="ex-1",
        sent_at=T0,
        confirmed_at=T1,
        best_bid=Decimal("99.9"),
        best_ask=Decimal("100.1"),
        quote_as_of=T0,
    )
    assert sub.sent_at == T0
    assert sub.confirmed_at == T1
    assert sub.best_bid == Decimal("99.9")
    assert sub.best_ask == Decimal("100.1")

    with pytest.raises(ValueError, match="timezone-aware"):
        OrderSubmission(order_id="o-2", success=True, sent_at=datetime(2026, 1, 1, 0, 0))
    with pytest.raises(ValueError, match="finite"):
        OrderSubmission(order_id="o-3", success=True, best_bid=Decimal("NaN"))


# ---------------------------------------------------------------------------
# 2. Secret scrubbing & telemetry sanitization
# ---------------------------------------------------------------------------


def test_scrub_telemetry_text_removes_headers_tokens_and_url_credentials() -> None:
    raw = (
        "HTTP 401 Authorization: Bearer sk_live_secret_token_99999 "
        "CB-ACCESS-SIGN=abc123def456 OK-ACCESS-PASSPHRASE=my_pass "
        "APCA-API-SECRET-KEY=alpaca_secret "
        "https://alice:hunter2@api.example.com/v1?api_key=key123&token=tok456&funder=0xdeadbeef "
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signaturepart12345"
    )
    scrubbed = scrub_telemetry_text(raw)
    assert scrubbed is not None
    for secret in (
        "sk_live_secret_token_99999",
        "abc123def456",
        "my_pass",
        "alpaca_secret",
        "hunter2",
        "key123",
        "tok456",
        "0xdeadbeef",
        "eyJhbGciOiJIUzI1NiJ9",
    ):
        assert secret not in scrubbed
    assert "[REDACTED]" in scrubbed
    assert len(scrub_telemetry_text("x" * 1000) or "") <= 500


# ---------------------------------------------------------------------------
# 3. Paper (SimulatedAdapter / SimulationExchange / TradingEngine)
# ---------------------------------------------------------------------------


class _TwoOrderStrategy(StrategyBase):
    """Bar 0: MARKET buy; Bar 1: passive LIMIT sell."""

    def __init__(self, instrument_id: str) -> None:
        self._inst = instrument_id
        self._step = 0

    def generate_signals(self, context: MarketContext) -> list[Signal]:
        step = self._step
        self._step += 1
        if step == 0:
            return [
                Signal(
                    signal_id="sig-mkt",
                    strategy_id="two_order",
                    instrument_id=self._inst,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=Decimal("2"),
                    confidence=1.0,
                    order_type=SignalOrderType.MARKET,
                )
            ]
        if step == 1:
            return [
                Signal(
                    signal_id="sig-lmt",
                    strategy_id="two_order",
                    instrument_id=self._inst,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=Decimal("0"),
                    confidence=1.0,
                    order_type=SignalOrderType.LIMIT,
                    limit_price=Decimal("105"),
                )
            ]
        return []


def test_paper_engine_emits_order_and_fill_telemetry_with_bbo_and_maker_taker(
    capture_structured: _StructuredCapture,
) -> None:
    inst = "okx_spot:BTC-USDT"
    config = EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency="1h",
        frequencies=["1h"],
        fees_bps=10.0,
        fees_maker_bps=2.0,
        slippage_bps=0.0,
    )
    clock_ticks = iter([T0 + timedelta(seconds=1), T1 + timedelta(seconds=1)])
    exchange = SimulationExchange.for_config(config, placement_clock=lambda: next(clock_ticks))
    adapter = SimulatedAdapter(
        SimulatedFillSettings(fees_maker_bps=2.0, fees_taker_bps=10.0, slippage_bps=0.0)
    )
    engine = TradingEngine(_TwoOrderStrategy(inst), adapter, config, exchange=exchange)

    # First order has BOOK_L2 quote; second order has NO_QUOTE
    quote_t0 = BookQuote(
        state=BookQuoteState.QUOTED,
        best_bid=Decimal("99.5"),
        best_ask=Decimal("100.5"),
        mid=Decimal("100.0"),
        as_of=T0,
    )
    current_quote = {"val": quote_t0}
    engine.set_book_quote_reader(lambda _i: current_quote["val"])

    engine.process_bar(_bar(inst, T0, (99.0, 101.0, 98.0, 100.0)))
    current_quote["val"] = BookQuote.no_quote()
    engine.process_bar(_bar(inst, T1, (100.0, 102.0, 99.5, 101.0)))
    engine.process_bar(_bar(inst, T2, (102.0, 106.0, 101.0, 104.0)))

    order_events = capture_structured.by_type(StructuredEventType.ORDER_TELEMETRY)
    fill_events = capture_structured.by_type(StructuredEventType.ORDER_FILL_TELEMETRY)
    assert len(order_events) == 2
    assert len(fill_events) == 2

    for ev in order_events:
        _assert_pure_json_payload(ev, EXPECTED_ORDER_TELEMETRY_KEYS)
    for ev in fill_events:
        _assert_pure_json_payload(ev, EXPECTED_FILL_TELEMETRY_KEYS)

    mkt_order, lmt_order = order_events
    assert mkt_order["mode"] == "paper"
    assert mkt_order["status"] == "accepted"
    assert mkt_order["signal_id"] == "sig-mkt"
    assert mkt_order["signal_bar_price"] == "100.0"
    assert mkt_order["sent_at"] == (T0 + timedelta(seconds=1)).isoformat()
    assert mkt_order["confirmed_at"] == mkt_order["sent_at"]
    assert mkt_order["send_best_bid"] == "99.5"
    assert mkt_order["send_best_ask"] == "100.5"
    assert mkt_order["send_quote_as_of"] == T0.isoformat()

    assert lmt_order["signal_id"] == "sig-lmt"
    assert lmt_order["signal_bar_price"] == "101.0"
    assert lmt_order["send_best_bid"] is None
    assert lmt_order["send_best_ask"] is None
    assert lmt_order["send_quote_as_of"] is None

    mkt_fill, lmt_fill = fill_events
    assert mkt_fill["order_id"] == mkt_order["order_id"]
    assert mkt_fill["liquidity"] == "taker"
    assert mkt_fill["side"] == "buy"
    assert lmt_fill["order_id"] == lmt_order["order_id"]
    assert lmt_fill["liquidity"] == "maker"
    assert lmt_fill["side"] == "sell"


# ---------------------------------------------------------------------------
# 4. OKX adapter: execType M/T/unknown, sent_at/confirmed_at, BBO
# ---------------------------------------------------------------------------


class _FakeOKXSession(requests.Session):
    def __init__(self, *, fills: list[dict[str, Any]]) -> None:
        super().__init__()
        self._fills = fills

    def request(self, method: str, url: str, *args: object, **kwargs: object) -> requests.Response:
        path = urlsplit(url).path
        if method == "GET" and path == "/api/v5/public/instruments":
            return _json_response(
                200,
                {
                    "code": "0",
                    "data": [{"lotSz": "0.001", "minSz": "0.001", "tickSz": "0.01"}],
                },
            )
        if method == "GET" and path == OKX_TICKER_PATH:
            return _json_response(
                200,
                {
                    "code": "0",
                    "data": [
                        {
                            "last": "50000",
                            "bidPx": "49999.5",
                            "askPx": "50000.5",
                            "ts": "1767225600000",
                        }
                    ],
                },
            )
        if method == "POST" and path == OKX_ORDER_PATH:
            return _json_response(
                200,
                {"code": "0", "data": [{"ordId": "okx-ord-1", "sCode": "0", "sMsg": ""}]},
            )
        if method == "GET" and path == "/api/v5/trade/fills":
            return _json_response(200, {"code": "0", "data": self._fills})
        raise AssertionError(f"Unexpected OKX call: {method} {url}")


def test_okx_adapter_captures_timestamps_bbo_and_exec_type() -> None:
    raw_fills = [
        {
            "tradeId": "okx-t1",
            "instId": "BTC-USDT",
            "instType": "SPOT",
            "fillPx": "50000",
            "fillSz": "0.4",
            "fee": "-0.2",
            "feeCcy": "USDT",
            "ts": "1767225601000",
            "execType": "M",
        },
        {
            "tradeId": "okx-t2",
            "instId": "BTC-USDT",
            "instType": "SPOT",
            "fillPx": "50010",
            "fillSz": "0.6",
            "fee": "-0.5",
            "feeCcy": "USDT",
            "ts": "1767225602000",
            "execType": "T",
        },
        {
            "tradeId": "okx-t3",
            "instId": "BTC-USDT",
            "instType": "SPOT",
            "fillPx": "50020",
            "fillSz": "0.1",
            "fee": "-0.05",
            "feeCcy": "USDT",
            "ts": "1767225603000",
        },
    ]
    session = _FakeOKXSession(fills=raw_fills)
    quote_l2 = BookQuote(
        state=BookQuoteState.QUOTED,
        best_bid=Decimal("50001.0"),
        best_ask=Decimal("50002.0"),
        mid=Decimal("50001.5"),
        as_of=T0,
    )
    adapter = OKXExchangeAdapter("k", "s", "p", http_client=session)
    adapter.set_book_quote_provider(lambda _i: quote_l2)
    order = Order(
        order_id="cl-okx-1",
        instrument_id="okx_spot:BTC-USDT",
        order_type=SignalOrderType.LIMIT,
        side="buy",
        quantity=Decimal("1.1"),
        limit_price=Decimal("50000"),
    )
    sub = adapter.submit_order(order)
    assert sub.success is True
    assert sub.sent_at is not None and sub.confirmed_at is not None
    assert sub.sent_at <= sub.confirmed_at
    assert (sub.best_bid, sub.best_ask, sub.quote_as_of) == (
        Decimal("50001.0"),
        Decimal("50002.0"),
        T0,
    )

    fills = adapter.get_fills("cl-okx-1")
    assert [f.is_maker for f in fills] == [True, False, None]

    # Without book_quote_provider, cached ticker BBO from _spot_last_price is used non-blocking
    adapter2 = OKXExchangeAdapter("k", "s", "p", http_client=session)
    assert adapter2._spot_last_price("BTC-USDT") == Decimal("50000")
    sub2 = adapter2.submit_order(order)
    assert (sub2.best_bid, sub2.best_ask) == (Decimal("49999.5"), Decimal("50000.5"))


# ---------------------------------------------------------------------------
# 5. Coinbase adapter: liquidity_indicator, fail-open BBO & secret scrubbing
# ---------------------------------------------------------------------------


class _FakeCoinbaseSession(requests.Session):
    def __init__(
        self,
        *,
        bbo_reply: requests.Response | Exception,
        fills: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__()
        self._bbo_reply = bbo_reply
        self._fills = fills or []
        self.bbo_calls = 0

    def get(
        self, url: str, *, params: dict[str, str] | None = None, **_kwargs: object
    ) -> requests.Response:
        path = urlsplit(url).path
        if "/products/" in path:
            return _json_response(200, {"base_increment": "0.0001", "price_increment": "0.01"})
        if path == COINBASE_BEST_BID_ASK_PATH:
            self.bbo_calls += 1
            if isinstance(self._bbo_reply, Exception):
                raise self._bbo_reply
            return self._bbo_reply
        if path.endswith("/historical/fills"):
            return _json_response(200, {"fills": self._fills, "cursor": ""})
        return _json_response(200, {"orders": [], "has_next": False, "cursor": ""})

    def post(self, url: str, **_kwargs: object) -> requests.Response:
        return _json_response(200, {"success": True, "success_response": {"order_id": "cb-ord-1"}})


def test_coinbase_bbo_nonblocking_hot_path_provider_cache_and_liquidity_indicator(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bbo_ok = _json_response(
        200,
        {
            "pricebooks": [
                {
                    "product_id": "BTC-USD",
                    "bids": [{"price": "60000.50", "size": "1.0"}],
                    "asks": [{"price": "60001.25", "size": "2.0"}],
                    "time": "2026-06-01T12:00:00Z",
                }
            ]
        },
    )
    cb_fills = [
        {
            "trade_id": "cb-f1",
            "order_id": "cb-ord-1",
            "product_id": "BTC-USD",
            "trade_time": "2026-06-01T12:00:01Z",
            "size": "0.25",
            "price": "60000.50",
            "commission": "0.10",
            "liquidity_indicator": "MAKER",
        },
        {
            "trade_id": "cb-f2",
            "order_id": "cb-ord-1",
            "product_id": "BTC-USD",
            "trade_time": "2026-06-01T12:00:02Z",
            "size": "0.75",
            "price": "60001.25",
            "commission": "0.45",
            "liquidity_indicator": "TAKER",
        },
        {
            "trade_id": "cb-f3",
            "order_id": "cb-ord-1",
            "product_id": "BTC-USD",
            "trade_time": "2026-06-01T12:00:03Z",
            "size": "0.10",
            "price": "60001.50",
            "commission": "0.05",
            "liquidity_indicator": "UNKNOWN_LIQUIDITY_INDICATOR",
        },
    ]
    session = _FakeCoinbaseSession(bbo_reply=bbo_ok, fills=cb_fills)
    adapter = CoinbaseExchangeAdapter(
        token_provider=lambda: "secret_oauth_token_xyz",
        http_client=session,
    )
    order = Order(
        order_id="cl-cb-1",
        instrument_id="coinbase_spot:BTC-USD",
        order_type=SignalOrderType.MARKET,
        side="buy",
        quantity=Decimal("1.1"),
    )

    # 1. Default hot path: zero blocking /best_bid_ask GETs and zero per-order requests.Session()
    def _forbid_session_creation(*_a: object, **_kw: object) -> requests.Session:
        raise AssertionError("submit_order must not create a fresh requests.Session()")

    monkeypatch.setattr(
        "rivus.adapters.coinbase.exchange.requests.Session", _forbid_session_creation
    )
    sub_no_quote = adapter.submit_order(order)
    assert sub_no_quote.success is True
    assert session.bbo_calls == 0
    assert sub_no_quote.best_bid is None and sub_no_quote.best_ask is None
    assert sub_no_quote.sent_at is not None and sub_no_quote.confirmed_at is not None
    assert sub_no_quote.sent_at <= sub_no_quote.confirmed_at

    # 2. Non-blocking book_quote_provider supplies BBO with zero REST BBO calls
    quote_l2 = BookQuote(
        state=BookQuoteState.QUOTED,
        best_bid=Decimal("60010.00"),
        best_ask=Decimal("60011.00"),
        mid=Decimal("60010.50"),
        as_of=T0,
    )
    adapter.set_book_quote_provider(lambda _i: quote_l2)
    sub_l2 = adapter.submit_order(order)
    assert sub_l2.success is True
    assert session.bbo_calls == 0
    assert (sub_l2.best_bid, sub_l2.best_ask, sub_l2.quote_as_of) == (
        Decimal("60010.00"),
        Decimal("60011.00"),
        T0,
    )

    # 3. Opt-in off-hot-path refresh populates local cache reused non-blocking by submit_order
    adapter.set_book_quote_provider(None)
    refreshed = adapter.refresh_best_bid_ask("BTC-USD")
    assert refreshed == (Decimal("60000.50"), Decimal("60001.25"), T0)
    assert session.bbo_calls == 1
    sub_cached = adapter.submit_order(order)
    assert session.bbo_calls == 1
    assert (sub_cached.best_bid, sub_cached.best_ask, sub_cached.quote_as_of) == (
        Decimal("60000.50"),
        Decimal("60001.25"),
        T0,
    )

    fills = adapter.get_fills("cl-cb-1")
    assert [f.is_maker for f in fills] == [True, False, None]

    # 4. Opt-in refresh fails open on timeout & 401 carrying secret token with zero leakage
    for bbo_err in (
        requests.exceptions.ReadTimeout("timeout with Bearer cb_secret_token_999"),
        _json_response(401, {"message": "Authorization: Bearer cb_secret_token_999"}),
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            err_session = _FakeCoinbaseSession(bbo_reply=bbo_err)
            err_adapter = CoinbaseExchangeAdapter(
                token_provider=lambda: "cb_secret_token_999",
                http_client=err_session,
            )
            assert err_adapter.refresh_best_bid_ask("BTC-USD") == (None, None, None)
            sub_err = err_adapter.submit_order(order)
        assert sub_err.success is True
        assert err_session.bbo_calls == 1
        assert sub_err.best_bid is None and sub_err.best_ask is None
        for rec in caplog.records:
            assert "cb_secret_token_999" not in str(rec.getMessage())
            assert "detail" not in rec.__dict__
            assert not rec.exc_info


def test_coinbase_provider_error_logs_error_type_only_and_normalizes_bad_quotes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = _FakeCoinbaseSession(bbo_reply=_json_response(200, {"pricebooks": []}))
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "tok", http_client=session)
    order = Order(
        order_id="cl-cb-bad-1",
        instrument_id="coinbase_spot:BTC-USD",
        order_type=SignalOrderType.MARKET,
        side="buy",
        quantity=Decimal("1.0"),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        adapter.set_book_quote_provider(
            lambda _i: (_ for _ in ()).throw(RuntimeError("unprefixed_raw_cb_secret Bearer short7"))
        )
        sub_prov_err = adapter.submit_order(order)
    assert sub_prov_err.success is True
    assert sub_prov_err.best_bid is None and sub_prov_err.best_ask is None
    cb_prov_recs = [
        rec
        for rec in caplog.records
        if rec.getMessage() == "coinbase_send_bbo_provider_failed_open"
    ]
    assert len(cb_prov_recs) == 1
    assert not hasattr(cb_prov_recs[0], "detail")
    assert not cb_prov_recs[0].exc_info
    assert cb_prov_recs[0].error_type == "RuntimeError"
    for rec in caplog.records:
        assert "unprefixed_raw_cb_secret" not in str(rec.getMessage())
        assert "short7" not in str(rec.getMessage())
        assert "detail" not in rec.__dict__

    adapter.set_book_quote_provider(
        lambda _i: BookQuote(
            state=BookQuoteState.QUOTED,
            best_bid=Decimal("NaN"),
            best_ask=Decimal("60011.00"),
            mid=Decimal("NaN"),
            as_of=datetime(2026, 6, 1, 12, 0),
        )
    )
    sub_bad_quote = adapter.submit_order(order)
    assert sub_bad_quote.success is True
    assert sub_bad_quote.best_bid is None
    assert sub_bad_quote.best_ask == Decimal("60011.00")
    assert sub_bad_quote.quote_as_of is None


def test_coinbase_bbo_read_lane_isolation_lifecycle_and_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_sessions: list[_FakeCoinbaseSession] = []
    closed_sessions: list[_FakeCoinbaseSession] = []
    bbo_ok = _json_response(
        200,
        {
            "pricebooks": [
                {
                    "product_id": "BTC-USD",
                    "bids": [{"price": "60000.50", "size": "1.0"}],
                    "asks": [{"price": "60001.25", "size": "2.0"}],
                    "time": "2026-06-01T12:00:00Z",
                }
            ]
        },
    )

    class _TrackedFakeCoinbaseSession(_FakeCoinbaseSession):
        def close(self) -> None:
            closed_sessions.append(self)
            super().close()

    def _make_session() -> _TrackedFakeCoinbaseSession:
        sess = _TrackedFakeCoinbaseSession(bbo_reply=bbo_ok)
        created_sessions.append(sess)
        return sess

    # Caller-supplied http_client must not be aliased as _bbo_session or closed by close().
    injected = _TrackedFakeCoinbaseSession(bbo_reply=bbo_ok)
    injected_adapter = CoinbaseExchangeAdapter(token_provider=lambda: "tok", http_client=injected)
    assert not hasattr(injected_adapter, "_bbo_session")
    injected_adapter.close()
    assert injected not in closed_sessions

    monkeypatch.setattr("rivus.adapters.coinbase.exchange.requests.Session", _make_session)
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "tok")
    assert not hasattr(adapter, "_bbo_session")
    assert len(created_sessions) == 1
    owned_place_session = created_sessions[0]
    adapter._increments_by_product["BTC-USD"] = adapter._increments("BTC-USD")
    sessions_before_submit = len(created_sessions)
    order = Order(
        order_id="cl-cb-pool-1",
        instrument_id="coinbase_spot:BTC-USD",
        order_type=SignalOrderType.MARKET,
        side="buy",
        quantity=Decimal("1.0"),
    )
    assert adapter.submit_order(order).success is True
    assert adapter.submit_order(order).success is True
    assert len(created_sessions) == sessions_before_submit

    # Off-hot-path refresh runs on the bounded read lane with its own abandonable session
    # and acquires from self._rate_limiter.
    read_calls = 0
    orig_reads_call = adapter._reads.call

    def _count_reads_call(
        fn: Callable[[object], requests.Response], timeout_seconds: float
    ) -> requests.Response:
        nonlocal read_calls
        read_calls += 1
        return orig_reads_call(fn, timeout_seconds)

    acquired_deadlines: list[float | None] = []
    orig_acquire = adapter._rate_limiter.acquire

    def _record_acquire(deadline: float | None) -> None:
        acquired_deadlines.append(deadline)
        orig_acquire(deadline)

    monkeypatch.setattr(adapter._reads, "call", _count_reads_call)
    monkeypatch.setattr(adapter._rate_limiter, "acquire", _record_acquire)
    assert adapter.refresh_best_bid_ask("BTC-USD")[0] == Decimal("60000.50")
    assert read_calls == 1
    assert len(acquired_deadlines) == 1 and acquired_deadlines[0] is not None
    assert created_sessions[-1] is not owned_place_session
    assert created_sessions[-1] in closed_sessions

    # Timeout / rate-limit failure fails open returning (None, None, None).
    def _timeout_acquire(_deadline: float | None) -> None:
        raise requests.exceptions.Timeout("no rate-limit token")

    monkeypatch.setattr(adapter._rate_limiter, "acquire", _timeout_acquire)
    assert adapter.refresh_best_bid_ask("BTC-USD") == (None, None, None)

    # close() closes the adapter-owned place-order session.
    adapter.close()
    assert owned_place_session in closed_sessions


# ---------------------------------------------------------------------------
# 6. Polymarket adapter: two-sided YES BBO, gateway & direct timestamps,
#    deterministic unique per-leg fill_id with real match_time & is_maker
# ---------------------------------------------------------------------------


class _FixedFeeSchedule:
    def fee(self, quantity: Decimal, price: Decimal, is_maker: bool) -> Decimal:
        if is_maker:
            return Decimal("0")
        return (abs(quantity) * price * Decimal("0.01")).quantize(Decimal("0.00001"))


class _FixedFeeSource:
    def schedule_for(self, instrument_id: str) -> _FixedFeeSchedule:
        del instrument_id
        return _FixedFeeSchedule()


class _PolymarketSpec:
    instrument_id = "polymarket:mkt-1"
    yes_token_id = "tok-yes"
    no_token_id = "tok-no"
    tick_size = Decimal("0.01")
    neg_risk = False


def _make_polymarket_adapter(
    monkeypatch: pytest.MonkeyPatch,
    *,
    gateway: object = None,
    book_quote_provider: Optional[Callable[[str], BookQuote]] = None,
) -> tuple[PolymarketExchangeAdapter, MagicMock]:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    spec: Any = _PolymarketSpec()
    fake_client = MagicMock()
    fake_client.seeded_market.return_value = ("0.01", False)
    fake_client.create_order.return_value = MagicMock()
    fake_client.post_order.return_value = {"orderID": "pm-ord-1", "status": "live"}
    fake_client.condition_id.return_value = "cond-1"
    monkeypatch.setattr(
        "rivus.adapters.polymarket.trading.exchange_adapter.build_clob_client",
        lambda _cls: fake_client,
    )
    monkeypatch.setattr(
        "rivus.adapters.polymarket.trading.exchange_adapter.build_read_only_clob_client",
        lambda _cls: fake_client,
    )
    adapter = PolymarketExchangeAdapter(
        contract_specs=lambda: {"polymarket:mkt-1": spec},
        fee_rates=_FixedFeeSource(),
        mutation_gateway=gateway,
        book_quote_provider=book_quote_provider,
    )
    adapter._holdings["polymarket:mkt-1"] = VenueHolding(Decimal("0"), Decimal("0"))
    adapter._min_order_size_by_token.update({"tok-yes": Decimal("1"), "tok-no": Decimal("1")})
    return adapter, fake_client


def test_polymarket_yes_terms_bbo_direct_and_gateway_and_deterministic_unique_legs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Direct MARKET sell (routed as BUY NO token) converts NO book -> YES BBO accurately
    adapter, client = _make_polymarket_adapter(monkeypatch)
    client.order_book.return_value = {
        "bids": [{"price": "0.58", "size": "50"}],
        "asks": [{"price": "0.62", "size": "50"}],
        "min_order_size": "1",
        "timestamp": "1767225600000",
    }
    sell_order = Order(
        order_id="pm-cl-1",
        instrument_id="polymarket:mkt-1",
        order_type=SignalOrderType.MARKET,
        side="sell",
        quantity=Decimal("10"),
    )
    sub = adapter.submit_order(sell_order)
    assert sub.success is True
    assert sub.sent_at is not None and sub.confirmed_at is not None
    assert sub.sent_at <= sub.confirmed_at
    # NO ask 0.62 -> YES bid 0.38; NO bid 0.58 -> YES ask 0.42
    assert sub.best_bid == Decimal("0.38")
    assert sub.best_ask == Decimal("0.42")
    assert sub.quote_as_of == datetime.fromtimestamp(1767225600.0, tz=timezone.utc)

    # 2. Gateway submit_order captures sent_at/confirmed_at and uses current_books BBO
    gateway = MagicMock()
    gateway.submit_mutation.return_value = GatewayMutationOutcome(
        status=GatewayMutationStatus.ACCEPTED,
        http_status=200,
        detail=None,
        venue_order_id="pm-gw-ord-1",
    )
    gw_quote = BookQuote(
        state=BookQuoteState.QUOTED,
        best_bid=Decimal("0.44"),
        best_ask=Decimal("0.46"),
        mid=Decimal("0.45"),
        as_of=T0,
    )
    gw_adapter, _ = _make_polymarket_adapter(
        monkeypatch, gateway=gateway, book_quote_provider=lambda _i: gw_quote
    )
    lmt_order = Order(
        order_id="pm-cl-gw",
        instrument_id="polymarket:mkt-1",
        order_type=SignalOrderType.LIMIT,
        side="buy",
        quantity=Decimal("10"),
        limit_price=Decimal("0.45"),
    )
    gw_sub = gw_adapter.submit_order(lmt_order)
    assert gw_sub.success is True
    assert gw_sub.sent_at is not None and gw_sub.confirmed_at is not None
    assert gw_sub.sent_at <= gw_sub.confirmed_at
    assert (gw_sub.best_bid, gw_sub.best_ask, gw_sub.quote_as_of) == (
        Decimal("0.44"),
        Decimal("0.46"),
        T0,
    )

    # Without current_books and cached min_order_size, gateway limit makes zero extra book calls.
    gw_adapter_no_book, gw_client_no_book = _make_polymarket_adapter(monkeypatch, gateway=gateway)
    gw_sub_no_book = gw_adapter_no_book.submit_order(lmt_order)
    assert gw_sub_no_book.success is True
    assert gw_sub_no_book.best_bid is None and gw_sub_no_book.best_ask is None
    assert gw_client_no_book.order_book.call_count == 0

    # 3. Per-leg fills: sibling maker legs in same trade + taker trade + split leg determinism
    adapter_legs, client_legs = _make_polymarket_adapter(monkeypatch)
    client_legs.order_book.return_value = {
        "bids": [{"price": "0.40", "size": "50"}],
        "asks": [{"price": "0.42", "size": "50"}],
        "min_order_size": "1",
    }
    buy_order = Order(
        order_id="pm-cl-legs",
        instrument_id="polymarket:mkt-1",
        order_type=SignalOrderType.LIMIT,
        side="buy",
        quantity=Decimal("10"),
        limit_price=Decimal("0.45"),
    )
    sub_legs = adapter_legs.submit_order(buy_order)
    assert sub_legs.success is True

    # Two trades: trade-A has TWO sibling maker_orders entries for our order; trade-B is taker
    trades_page = {
        "trades": [
            {
                "id": "trade-A",
                "status": "CONFIRMED",
                "match_time": "1767225610",
                "taker_order_id": "someone-else",
                "price": "0.44",
                "size": "20",
                "maker_orders": [
                    {"order_id": "pm-ord-1", "price": "0.44", "matched_amount": "3"},
                    {"order_id": "other-maker", "price": "0.44", "matched_amount": "12"},
                    {"order_id": "pm-ord-1", "price": "0.43", "matched_amount": "4"},
                ],
            },
            {
                "id": "trade-B",
                "status": "MATCHED",
                "match_time": "1767225620",
                "taker_order_id": "pm-ord-1",
                "price": "0.45",
                "size": "3",
                "maker_orders": [],
            },
        ],
        "next_cursor": "LTE=",
    }
    client_legs.get_trades_paginated.return_value = trades_page
    # First poll: cumulative 5 (consumes maker leg 0 = 3, and 2 of maker leg 2 = 4)
    client_legs.get_order.return_value = {"status": "LIVE", "size_matched": "5"}
    fills_poll_1 = adapter_legs.get_fills("pm-cl-legs")
    # Repeat poll at same cumulative -> identical, idempotent
    fills_poll_1_repeat = adapter_legs.get_fills("pm-cl-legs")
    assert fills_poll_1 == fills_poll_1_repeat

    # Second poll: cumulative 10 (consumes remaining 2 of maker leg 2, plus taker trade-B = 3)
    client_legs.get_order.return_value = {"status": "MATCHED", "size_matched": "10"}
    fills_all = adapter_legs.get_fills("pm-cl-legs")
    assert len(fills_all) == 4
    fill_ids = [f.fill_id for f in fills_all]
    assert len(set(fill_ids)) == 4
    assert fill_ids == [
        "pm-ord-1:trade-A:maker:0",
        "pm-ord-1:trade-A:maker:2",
        "pm-ord-1:trade-A:maker:2:1",
        "pm-ord-1:trade-B:taker:0",
    ]
    assert [f.is_maker for f in fills_all] == [True, True, True, False]
    assert [f.quantity for f in fills_all] == [
        Decimal("3"),
        Decimal("2"),
        Decimal("2"),
        Decimal("3"),
    ]
    assert fills_all[0].timestamp == datetime.fromtimestamp(1767225610.0, tz=timezone.utc)
    assert fills_all[3].timestamp == datetime.fromtimestamp(1767225620.0, tz=timezone.utc)
    # Maker legs have 0 fee; taker leg pays schedule fee
    assert fills_all[0].fees == Decimal("0")
    assert fills_all[3].fees > Decimal("0")


# ---------------------------------------------------------------------------
# 7. Alpaca adapter: activities per-fill, fallback, is_maker=None, optional BBO
# ---------------------------------------------------------------------------


class _FakeAlpacaSession(requests.Session):
    def __init__(self, responses_map: Mapping[tuple[str, str], list[Any]]) -> None:
        super().__init__()
        self._map = {k: list(v) for k, v in responses_map.items()}
        self.hosts: list[str] = []

    def request(self, method: str, url: str, *args: object, **kwargs: object) -> requests.Response:
        parts = urlsplit(url)
        self.hosts.append(f"{parts.scheme}://{parts.netloc}")
        reply = self._map[(method, parts.path)].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_alpaca_activities_per_fill_fallback_unknown_liquidity_and_optional_bbo(
    caplog: pytest.LogCaptureFixture,
) -> None:
    inst = "alpaca_equity:AAPL"
    order_row = {
        "id": "alp-1",
        "client_order_id": "cl-alp-1",
        "symbol": "AAPL",
        "side": "buy",
        "qty": "5",
        "filled_qty": "5",
        "filled_avg_price": "150.4",
        "status": "filled",
        "filled_at": "2026-06-01T12:00:05Z",
        "canceled_at": None,
        "expired_at": None,
        "failed_at": None,
    }
    activities = [
        {
            "id": "act-1",
            "order_id": "alp-1",
            "qty": "2",
            "price": "150.0",
            "transaction_time": "2026-06-01T12:00:01Z",
        },
        {
            "id": "act-other",
            "order_id": "other-order",
            "qty": "99",
            "price": "999.0",
            "transaction_time": "2026-06-01T12:00:02Z",
        },
        {
            "id": "act-2",
            "order_id": "alp-1",
            "qty": "3",
            "price": "150.6667",
            "transaction_time": "2026-06-01T12:00:03Z",
        },
    ]
    fake = _FakeAlpacaSession(
        {
            ("GET", "/v2/stocks/AAPL/quotes/latest"): [
                _json_response(
                    200,
                    {"quote": {"bp": 150.10, "ap": 150.20, "t": "2026-06-01T12:00:00Z"}},
                )
            ],
            ("POST", ALPACA_ORDERS_PATH): [
                _json_response(200, {"id": "alp-1", "client_order_id": "cl-alp-1"})
            ],
            ("GET", f"{ALPACA_ORDERS_PATH}/alp-1"): [
                _json_response(200, order_row),
                _json_response(200, order_row),
            ],
            ("GET", ALPACA_ACTIVITIES_FILL_PATH): [
                _json_response(200, activities),
                # Lagging partial activities -> must fall back to aggregate order fill
                _json_response(200, [activities[0]]),
            ],
        }
    )
    adapter = AlpacaExchangeAdapter(
        account=AlpacaOwnerAccount(
            env=AlpacaEnv.PAPER,
            access_token="alpaca_secret_bearer_token",
            account_number="PA1",
            instrument_ids=(inst,),
            admissions=(),
        ),
        http_client=fake,
        data_base_url=ALPACA_DATA_BASE_URL,
    )
    order = Order(
        order_id="cl-alp-1",
        instrument_id=inst,
        order_type=SignalOrderType.LIMIT,
        side="buy",
        quantity=Decimal("5"),
        limit_price=Decimal("151"),
    )
    sub = adapter.submit_order(order)
    assert sub.success is True
    assert sub.sent_at is not None and sub.confirmed_at is not None
    assert (sub.best_bid, sub.best_ask, sub.quote_as_of) == (
        Decimal("150.1"),
        Decimal("150.2"),
        T0,
    )

    per_fills = adapter.get_fills("cl-alp-1")
    assert [f.fill_id for f in per_fills] == ["act-1", "act-2"]
    assert [f.quantity for f in per_fills] == [Decimal("2"), Decimal("3")]
    assert all(f.is_maker is None for f in per_fills)

    # Lagging activities fall back cleanly to aggregate fill, still is_maker=None
    fallback_fills = adapter.get_fills("cl-alp-1")
    assert len(fallback_fills) == 1
    assert fallback_fills[0].fill_id == "alp-1:5"
    assert fallback_fills[0].quantity == Decimal("5")
    assert fallback_fills[0].is_maker is None

    # Quote auth/egress error fails open and scrubs token from logs
    fake_err = _FakeAlpacaSession(
        {
            ("GET", "/v2/stocks/AAPL/quotes/latest"): [
                _json_response(403, {"message": "Authorization: Bearer alpaca_secret_bearer_token"})
            ],
            ("POST", ALPACA_ORDERS_PATH): [
                _json_response(200, {"id": "alp-2", "client_order_id": "cl-alp-1"})
            ],
        }
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        err_adapter = AlpacaExchangeAdapter(
            account=AlpacaOwnerAccount(
                env=AlpacaEnv.PAPER,
                access_token="alpaca_secret_bearer_token",
                account_number="PA1",
                instrument_ids=(inst,),
                admissions=(),
            ),
            http_client=fake_err,
            data_base_url=ALPACA_DATA_BASE_URL,
        )
        sub_err = err_adapter.submit_order(order)
    assert sub_err.success is True
    assert sub_err.best_bid is None and sub_err.best_ask is None
    for rec in caplog.records:
        assert "alpaca_secret_bearer_token" not in str(rec.getMessage())
        assert "alpaca_secret_bearer_token" not in str(getattr(rec, "detail", ""))


# ---------------------------------------------------------------------------
# 8. LiveAdapter telemetry (accepted, declined, unknown, per-fill) +
#    apply_trade invariance with raw_fills populated
# ---------------------------------------------------------------------------


class _StubExchangeAdapter:
    execution_venue = EXCHANGE_ADAPTER

    def __init__(
        self,
        *,
        submission: OrderSubmission | Exception,
        fills: list[Fill] | None = None,
    ) -> None:
        self._submission = submission
        self._fills = fills or []

    def submit_order(self, order: Order) -> OrderSubmission:
        if isinstance(self._submission, Exception):
            raise self._submission
        return self._submission

    def cancel_order(self, order_id: str) -> bool:
        return True

    def get_order_status(self, order_id: str) -> OrderStatusUpdate:
        filled_qty = sum((f.quantity for f in self._fills), Decimal("0"))
        avg_px = (
            sum((f.quantity * f.price for f in self._fills), Decimal("0")) / filled_qty
            if filled_qty > 0
            else None
        )
        return OrderStatusUpdate(
            order_id=order_id,
            exchange_order_id="ex-1",
            status=OrderStatus.FILLED if filled_qty > 0 else OrderStatus.OPEN,
            filled_quantity=filled_qty,
            average_fill_price=avg_px,
        )

    def get_positions(self) -> dict[str, VenuePosition]:
        return {}

    def get_fills(self, order_id: str) -> list[Fill]:
        return list(self._fills)

    def position_visibility_threshold(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def position_quantum(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def unplaceable_below(self, instrument_id: str) -> Decimal:
        return Decimal("0")

    def limit_time_in_force(self, instrument_id: str) -> ProposalTimeInForce:
        return ProposalTimeInForce.GTC


def test_live_adapter_emits_accepted_declined_unknown_and_per_fill_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    capture_structured: _StructuredCapture,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    inst = "okx_spot:BTC-USDT"
    bar = _bar(inst, T0, (100.0, 101.0, 99.0, 100.5))
    raw_fills = [
        Fill(
            fill_id="f-a",
            order_id="v1",
            instrument_id=inst,
            timestamp=T0 + timedelta(seconds=2),
            quantity=Decimal("0.4"),
            price=Decimal("100"),
            fees=Decimal("0.04"),
            is_maker=True,
        ),
        Fill(
            fill_id="f-b",
            order_id="v1",
            instrument_id=inst,
            timestamp=T0 + timedelta(seconds=3),
            quantity=Decimal("0.6"),
            price=Decimal("101"),
            fees=Decimal("0.12"),
            is_maker=False,
        ),
    ]
    stub_ok = _StubExchangeAdapter(
        submission=OrderSubmission(
            order_id="v1",
            success=True,
            exchange_order_id="ex-ok-1",
            sent_at=T0 + timedelta(seconds=1),
            confirmed_at=T0 + timedelta(seconds=2),
            best_bid=Decimal("100.0"),
            best_ask=Decimal("100.2"),
            quote_as_of=T0 + timedelta(seconds=1),
        ),
        fills=raw_fills,
    )
    live = LiveAdapter(
        ExecutionEngine(stub_ok),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _: None, clock=time.monotonic),
    )
    res = live.try_fill_market_order(
        MarketFillRequest(
            instrument_id=inst, order_id="eng-ord-1", quantity=Decimal("1"), reduce_only=False
        ),
        bar,
        T0,
    )
    assert res.filled is True
    assert res.raw_fills == tuple(raw_fills)

    # Declined submission with secret in error_message gets scrubbed
    stub_declined = _StubExchangeAdapter(
        submission=OrderSubmission(
            order_id="v2",
            success=False,
            decline_reason=OrderDeclineReason.VENUE_REJECTED,
            error_message="denied Authorization: Bearer super_secret_999",
            sent_at=T0,
            confirmed_at=T0 + timedelta(milliseconds=50),
        )
    )
    live_declined = LiveAdapter(
        ExecutionEngine(stub_declined),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _: None, clock=time.monotonic),
    )
    live_declined.try_fill_market_order(
        MarketFillRequest(
            instrument_id=inst, order_id="eng-ord-2", quantity=Decimal("1"), reduce_only=False
        ),
        bar,
        T0,
    )

    # Unknown submission (OrderStateUnknownError) emits status=unknown
    stub_unknown = _StubExchangeAdapter(submission=OrderStateUnknownError("timeout"))
    live_unknown = LiveAdapter(
        ExecutionEngine(stub_unknown),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _: None, clock=time.monotonic),
    )
    live_unknown.try_fill_market_order(
        MarketFillRequest(
            instrument_id=inst, order_id="eng-ord-3", quantity=Decimal("1"), reduce_only=False
        ),
        bar,
        T0,
    )

    orders = capture_structured.by_type(StructuredEventType.ORDER_TELEMETRY)
    fills = capture_structured.by_type(StructuredEventType.ORDER_FILL_TELEMETRY)
    assert [o["status"] for o in orders] == [
        OrderTelemetryStatus.ACCEPTED.value,
        OrderTelemetryStatus.DECLINED.value,
        OrderTelemetryStatus.UNKNOWN.value,
    ]
    for ev in orders:
        _assert_pure_json_payload(ev, EXPECTED_ORDER_TELEMETRY_KEYS)
    assert "super_secret_999" not in str(orders[1]["decline_reason"])
    assert "[REDACTED]" in str(orders[1]["decline_reason"])

    assert len(fills) == 2
    for ev in fills:
        _assert_pure_json_payload(ev, EXPECTED_FILL_TELEMETRY_KEYS)
    assert [f["order_id"] for f in fills] == ["eng-ord-1", "eng-ord-1"]
    assert [f["fill_id"] for f in fills] == ["f-a", "f-b"]
    assert [f["liquidity"] for f in fills] == ["maker", "taker"]


@given(
    quantities=st.tuples(
        st.decimals(min_value=Decimal("0.01"), max_value=Decimal("10"), places=2),
        st.decimals(min_value=Decimal("0.01"), max_value=Decimal("10"), places=2),
    ),
    prices=st.tuples(
        st.decimals(min_value=Decimal("1"), max_value=Decimal("1000"), places=2),
        st.decimals(min_value=Decimal("1"), max_value=Decimal("1000"), places=2),
    ),
    fees=st.tuples(
        st.decimals(min_value=Decimal("0"), max_value=Decimal("5"), places=2),
        st.decimals(min_value=Decimal("0"), max_value=Decimal("5"), places=2),
    ),
    side=st.sampled_from(["buy", "sell"]),
)
def test_apply_trade_accounting_is_strictly_identical_with_raw_fills(
    quantities: tuple[Decimal, Decimal],
    prices: tuple[Decimal, Decimal],
    fees: tuple[Decimal, Decimal],
    side: str,
) -> None:
    q1, q2 = quantities
    p1, p2 = prices
    f1, f2 = fees
    inst = "okx_spot:BTC-USDT"
    fills = [
        Fill(
            fill_id="fill-1",
            order_id="v-1",
            instrument_id=inst,
            timestamp=T0,
            quantity=q1,
            price=p1,
            fees=f1,
            is_maker=True,
        ),
        Fill(
            fill_id="fill-2",
            order_id="v-1",
            instrument_id=inst,
            timestamp=T0 + timedelta(seconds=1),
            quantity=q2,
            price=p2,
            fees=f2,
            is_maker=False,
        ),
    ]
    live = LiveAdapter(
        ExecutionEngine(_StubExchangeAdapter(submission=OrderSubmission("v-1", True, "ex-1"))),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _: None, clock=time.monotonic),
    )
    total_qty = q1 + q2
    result = live._fill_result(fills, VenueOrderRef("v-1", inst, side, total_qty), complete=True)
    assert result.trade is not None
    assert result.raw_fills == tuple(fills)

    # Independent reference aggregate trade without raw_fills
    expected_trade = Trade(
        trade_id="fill-1",
        instrument_id=inst,
        timestamp=T0 + timedelta(seconds=1),
        quantity=total_qty if side == "buy" else -total_qty,
        price=(q1 * p1 + q2 * p2) / total_qty,
        fees=f1 + f2,
        timestamp_semantic=TimestampSemantic.EXCHANGE_TIME,
    )
    base_portfolio = Portfolio(
        cash=Decimal("100000"),
        positions={},
        timestamp=T0,
    )
    after_live = apply_trade(base_portfolio, result.trade, T1)
    after_ref = apply_trade(base_portfolio, expected_trade, T1)
    assert after_live == after_ref


# ---------------------------------------------------------------------------
# 9. Cython 3.2.9 syntax compatibility across all touched production modules
# ---------------------------------------------------------------------------


def test_touched_production_modules_are_cython_329_syntax_safe() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    touched_files = [
        "rivus/core/contracts/pending_order.py",
        "rivus/core/trading/engine/orders/types.py",
        "rivus/core/backtesting/checkpoint_codec.py",
        "rivus/core/trading/exchange.py",
        "rivus/core/trading/live/execution_engine.py",
        "rivus/core/trading/live/place_settlement.py",
        "rivus/core/trading/engine/execution/adapter.py",
        "rivus/core/trading/engine/execution/live_adapter.py",
        "rivus/core/trading/engine/structured_logger.py",
        "rivus/core/trading/engine/signal_sizing.py",
        "rivus/core/trading/engine/simulation_exchange.py",
        "rivus/core/trading/engine/exchange.py",
        "rivus/core/trading/engine/order_booking.py",
        "rivus/core/trading/engine/trading_engine.py",
        "rivus/core/trading/engine/trading_engine_state.py",
        "rivus/core/trading/engine/protective_exit_steps.py",
        "rivus/core/trading/engine/loss_guard_steps.py",
        "rivus/core/trading/engine/confirm/gate_adapter.py",
        "rivus/adapters/okx/market_data/exchange.py",
        "rivus/adapters/coinbase/exchange.py",
        "rivus/adapters/polymarket/trading/exchange_adapter.py",
        "rivus/adapters/alpaca/constant.py",
        "rivus/adapters/alpaca/trading/exchange.py",
    ]
    for rel in touched_files:
        source = (repo_root / rel).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Match), f"{rel} contains match/case (Cython unsafe)"
            assert not isinstance(node, ast.TryStar), f"{rel} contains except* (Cython unsafe)"


# ---------------------------------------------------------------------------
# 10. Regression tests for review findings 1-8
# ---------------------------------------------------------------------------


def test_reg1_telemetry_failure_never_breaks_live_execution_and_runs_after_state_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    inst = "okx_spot:BTC-USDT"
    bar = _bar(inst, T0, (100.0, 101.0, 99.0, 100.5))
    call_order: list[str] = []

    class _FakeStateStore:
        def record_inflight_order(self, _eid: str, _rec: object) -> None:
            call_order.append("record_inflight")

        def name_inflight_order(self, _cid: str, _vid: str) -> None:
            call_order.append("name_inflight")

        def clear_inflight_order(self, _cid: str) -> None:
            call_order.append("clear_inflight")

        def recover_inflight_orders(self) -> dict[str, object]:
            return {}

    raw_fill = Fill("f-1", "v1", inst, T0 + timedelta(seconds=1), Decimal("1"), Decimal("100"))
    stub_ok = _StubExchangeAdapter(
        submission=OrderSubmission("v1", True, "ex-1", sent_at=T0, confirmed_at=T0),
        fills=[raw_fill],
    )
    live = LiveAdapter(
        ExecutionEngine(stub_ok),
        state_manager=cast(Any, _FakeStateStore()),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _: None, clock=time.monotonic),
    )

    def _recording_log_order(event: OrderTelemetryEvent) -> None:
        del event
        call_order.append("emit_order_telemetry")
        raise RuntimeError("telemetry sink down")

    def _failing_log_fill(event: OrderFillTelemetryEvent) -> None:
        del event
        raise RuntimeError("fill telemetry sink down")

    monkeypatch.setattr(
        "rivus.core.trading.engine.execution.live_adapter.log_order_telemetry",
        _recording_log_order,
    )
    monkeypatch.setattr(
        "rivus.core.trading.engine.execution.live_adapter.log_order_fill_telemetry",
        _failing_log_fill,
    )
    live.bind_telemetry_context(
        order_context=lambda _oid: (_ for _ in ()).throw(RuntimeError("ctx boom")),
        book_quote=lambda _i: (_ for _ in ()).throw(RuntimeError("quote boom")),
        mode="live",
    )

    res = live.try_fill_market_order(
        MarketFillRequest(inst, "eng-1", Decimal("1"), reduce_only=False), bar, T0
    )
    assert res.filled is True and res.trade is not None
    assert call_order.index("name_inflight") < call_order.index("emit_order_telemetry")

    # Unknown submit must run _handle_unknown_submit (halt + hold) even if telemetry raises
    stub_unk = _StubExchangeAdapter(submission=OrderStateUnknownError("lost"))
    live_unk = LiveAdapter(
        ExecutionEngine(stub_unk),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _: None, clock=time.monotonic),
    )
    unk_res = live_unk.try_fill_market_order(
        MarketFillRequest(inst, "eng-unk", Decimal("1"), reduce_only=False), bar, T0
    )
    assert unk_res.declined is OrderDeclineReason.ORDER_STATE_UNRESOLVED
    assert "eng-unk" in live_unk._resting_venue_orders
    assert live_unk.halt is not None


def test_reg1_paper_and_exit_telemetry_failure_runs_after_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inst = "okx_spot:BTC-USDT"
    paper_order: list[str] = []
    config = EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency="1h",
        frequencies=["1h"],
        slippage_bps=0.0,
    )
    engine = TradingEngine(
        _TwoOrderStrategy(inst),
        SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config,
        exchange=SimulationExchange.for_config(config, placement_clock=lambda: T0),
    )
    orig_persist = engine._persist_pending_orders

    def _track_persist() -> None:
        paper_order.append("persist_pending")
        orig_persist()

    def _paper_telemetry_boom(ev: OrderTelemetryEvent) -> None:
        del ev
        paper_order.append("emit_paper_telemetry")
        raise RuntimeError("paper telemetry boom")

    monkeypatch.setattr(engine, "_persist_pending_orders", _track_persist)
    monkeypatch.setattr(
        "rivus.core.trading.engine.order_booking.log_order_telemetry",
        _paper_telemetry_boom,
    )
    engine.process_bar(_bar(inst, T0, (99.0, 101.0, 98.0, 100.0)))
    assert paper_order.index("persist_pending") < paper_order.index("emit_paper_telemetry")

    # Simulated protective exit must call confirm_fills_saved() BEFORE telemetry and stay fail-open
    engine.process_bar(_bar(inst, T1, (100.0, 101.0, 99.0, 100.0)))
    assert len(engine.trades) == 1
    engine._protective_exit.update_params(
        inst,
        ProtectiveExitParams(
            instrument_id=inst,
            trail_distance=Decimal("50"),
            arm_distance=Decimal("50"),
            hard_stop_distance=Decimal("5"),
            min_hold_bars=0,
            min_hold_seconds=0,
        ),
    )
    exit_order: list[str] = []
    orig_confirm = engine._exchange.confirm_fills_saved

    def _track_confirm() -> None:
        exit_order.append("confirm_fills_saved")
        orig_confirm()

    def _exit_fill_boom(ev: OrderFillTelemetryEvent) -> None:
        del ev
        exit_order.append("emit_exit_fill_telemetry")
        raise RuntimeError("exit fill telemetry boom")

    monkeypatch.setattr(engine._exchange, "confirm_fills_saved", _track_confirm)
    monkeypatch.setattr(
        "rivus.core.trading.engine.order_booking.log_order_fill_telemetry",
        _exit_fill_boom,
    )
    engine.process_bar(_bar(inst, T2, (99.0, 99.0, 90.0, 91.0)))
    assert len(engine.trades) == 2
    assert "confirm_fills_saved" in exit_order
    assert "emit_exit_fill_telemetry" in exit_order
    assert exit_order.index("confirm_fills_saved") < exit_order.index("emit_exit_fill_telemetry")


def test_reg2_alpaca_nat_quote_timestamp_and_nan_activity_fail_open() -> None:
    inst = "alpaca_equity:AAPL"
    order_row = {
        "id": "alp-nat-1",
        "client_order_id": "cl-nat-1",
        "symbol": "AAPL",
        "side": "buy",
        "qty": "5",
        "filled_qty": "5",
        "filled_avg_price": "150.0",
        "status": "filled",
        "filled_at": "2026-06-01T12:00:05Z",
        "canceled_at": None,
        "expired_at": None,
        "failed_at": None,
    }
    for bad_t in ("", "NaT", "nan"):
        fake = _FakeAlpacaSession(
            {
                ("GET", "/v2/stocks/AAPL/quotes/latest"): [
                    _json_response(200, {"quote": {"bp": 150.1, "ap": 150.2, "t": bad_t}})
                ],
                ("POST", ALPACA_ORDERS_PATH): [
                    _json_response(200, {"id": "alp-nat-1", "client_order_id": "cl-nat-1"})
                ],
                ("GET", f"{ALPACA_ORDERS_PATH}/alp-nat-1"): [
                    _json_response(200, order_row),
                    _json_response(200, order_row),
                ],
                ("GET", ALPACA_ACTIVITIES_FILL_PATH): [
                    _json_response(
                        200,
                        [
                            {
                                "id": "act-nan",
                                "order_id": "alp-nat-1",
                                "qty": "NaN",
                                "price": "150.0",
                                "transaction_time": "2026-06-01T12:00:01Z",
                            }
                        ],
                    ),
                    _json_response(
                        200,
                        [
                            {
                                "id": "act-nat",
                                "order_id": "alp-nat-1",
                                "qty": "5",
                                "price": "150.0",
                                "transaction_time": "NaT",
                            }
                        ],
                    ),
                ],
            }
        )
        adapter = AlpacaExchangeAdapter(
            account=AlpacaOwnerAccount(
                env=AlpacaEnv.PAPER,
                access_token="tok",
                account_number="PA1",
                instrument_ids=(inst,),
                admissions=(),
            ),
            http_client=fake,
            data_base_url=ALPACA_DATA_BASE_URL,
        )
        order = Order(
            order_id="cl-nat-1",
            instrument_id=inst,
            order_type=SignalOrderType.LIMIT,
            side="buy",
            quantity=Decimal("5"),
            limit_price=Decimal("151"),
        )
        sub = adapter.submit_order(order)
        assert sub.success is True
        assert sub.quote_as_of is None or (
            isinstance(sub.quote_as_of, datetime) and not pd.isna(sub.quote_as_of)
        )
        # NaN qty and NaT transaction_time in activities fall back cleanly to aggregate fill
        for _ in range(2):
            fills = adapter.get_fills("cl-nat-1")
            assert len(fills) == 1
            assert fills[0].fill_id == "alp-nat-1:5"


def test_reg3_polymarket_nan_inf_overflow_timestamps_fail_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for bad in ("nan", "NaN", "inf", "-inf", float("nan"), float("inf"), "1e30", 1e30, 10**20):
        assert _parse_polymarket_timestamp(bad) is None

    adapter, client = _make_polymarket_adapter(monkeypatch)
    client.order_book.return_value = {
        "bids": [{"price": "0.40", "size": "50"}],
        "asks": [{"price": "0.42", "size": "50"}],
        "min_order_size": "1",
        "timestamp": "1e30",
    }
    buy = Order(
        order_id="pm-bad-ts",
        instrument_id="polymarket:mkt-1",
        order_type=SignalOrderType.MARKET,
        side="buy",
        quantity=Decimal("10"),
    )
    sub = adapter.submit_order(buy)
    assert sub.success is True
    assert sub.best_bid == Decimal("0.40")
    assert sub.best_ask == Decimal("0.42")

    client.get_trades_paginated.return_value = {
        "trades": [
            {
                "id": "trade-overflow",
                "status": "MATCHED",
                "match_time": "1e30",
                "taker_order_id": "pm-ord-1",
                "price": "0.42",
                "size": "10",
                "maker_orders": [],
            }
        ],
        "next_cursor": "LTE=",
    }
    client.get_order.return_value = {"status": "MATCHED", "size_matched": "10"}
    fills = adapter.get_fills("pm-bad-ts")
    assert len(fills) == 1
    assert fills[0].timestamp.tzinfo is not None


def test_reg4_okx_and_polymarket_normalize_bad_book_quotes_and_okx_ms_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _parse_okx_ms_timestamp("99999999999999999999") is None
    assert _parse_okx_ms_timestamp("100000000000000000") is None

    naive_quote = BookQuote(
        state=BookQuoteState.QUOTED,
        best_bid=Decimal("50000"),
        best_ask=Decimal("50001"),
        mid=Decimal("50000.5"),
        as_of=datetime(2026, 6, 1, 12, 0),
    )
    okx = OKXExchangeAdapter("k", "s", "p", http_client=_FakeOKXSession(fills=[]))
    okx.set_book_quote_provider(lambda _i: naive_quote)
    okx_order = Order(
        order_id="cl-okx-naive",
        instrument_id="okx_spot:BTC-USDT",
        order_type=SignalOrderType.LIMIT,
        side="buy",
        quantity=Decimal("1"),
        limit_price=Decimal("50000"),
    )
    okx_sub = okx.submit_order(okx_order)
    assert okx_sub.success is True
    assert okx_sub.quote_as_of is None

    # Polymarket with naive/NaN quote must not crash OrderSubmission post-POST
    nan_quote = BookQuote(
        state=BookQuoteState.QUOTED,
        best_bid=Decimal("NaN"),
        best_ask=Decimal("0.45"),
        mid=Decimal("NaN"),
        as_of=datetime(2026, 6, 1, 12, 0),
    )
    pm, _ = _make_polymarket_adapter(monkeypatch, book_quote_provider=lambda _i: nan_quote)
    pm_order = Order(
        order_id="pm-naive",
        instrument_id="polymarket:mkt-1",
        order_type=SignalOrderType.LIMIT,
        side="buy",
        quantity=Decimal("10"),
        limit_price=Decimal("0.45"),
    )
    pm_sub = pm.submit_order(pm_order)
    assert pm_sub.success is True
    assert pm_sub.best_bid is None
    assert pm_sub.quote_as_of is None


def test_reg5_scrub_telemetry_text_bypasses_and_adapter_error_scrubbing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = (
        "\x1b[31mERROR\x1b[0m sk-proj-abc123XYZ "
        '{"APCA-API-SECRET-KEY": "alp_sec_99", "OK-ACCESS-SIGN": "ok_sig_88", '
        '"CB-ACCESS-SIGN": "cb_sig_77", "authorization": "Bearer bearer_tok_66"} '
        "https://url_tok_55@api.example.com/v1 wss://ws_tok_44@stream.example.com"
    )
    scrubbed = scrub_telemetry_text(raw)
    assert scrubbed is not None
    for leaked in (
        "[31m",
        "[0m",
        "sk-proj-abc123XYZ",
        "alp_sec_99",
        "ok_sig_88",
        "cb_sig_77",
        "bearer_tok_66",
        "url_tok_55",
        "ws_tok_44",
    ):
        assert leaked not in scrubbed

    # Polymarket _decline_counted never falls back to raw un-scrubbed detail
    pm, _ = _make_polymarket_adapter(monkeypatch)
    pm_declined = pm._decline(
        Order(
            "o-1", "polymarket:mkt-1", SignalOrderType.LIMIT, "buy", Decimal("1"), Decimal("0.5")
        ),
        OrderDeclineReason.VENUE_REJECTED,
        "\x1b[31m\n\t",
    )
    assert pm_declined.error_message == "declined"

    # Coinbase _unsigned and ValueError decline paths scrub secrets
    cb = CoinbaseExchangeAdapter(
        token_provider=lambda: "t",
        http_client=_FakeCoinbaseSession(bbo_reply=_json_response(200, {})),
    )
    unsigned = cb._unsigned(
        Order("o-2", "coinbase_spot:BTC-USD", SignalOrderType.MARKET, "buy", Decimal("1")),
        CoinbaseSigningError("failed with sk-live-secret123"),
    )
    assert unsigned.error_message is not None
    assert "sk-live-secret123" not in unsigned.error_message

    monkeypatch.setattr(
        cb,
        "_build_order_payload",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("bad CB-ACCESS-SIGN: cb_val_secret")),
    )
    val_declined = cb.submit_order(
        Order("o-3", "coinbase_spot:BTC-USD", SignalOrderType.MARKET, "buy", Decimal("1"))
    )
    assert val_declined.success is False
    assert val_declined.error_message is not None
    assert "cb_val_secret" not in val_declined.error_message


def test_reg6_simulated_protective_exit_and_loss_guard_emit_paired_unique_telemetry(
    capture_structured: _StructuredCapture,
) -> None:
    inst = "okx_spot:BTC-USDT"

    class _EntryTwiceStrategy(StrategyBase):
        def __init__(self) -> None:
            self._step = 0

        def generate_signals(self, context: MarketContext) -> list[Signal]:
            step = self._step
            self._step += 1
            if step in (0, 3):
                return [
                    Signal(
                        signal_id=f"sig-entry-{step}",
                        strategy_id="trail",
                        instrument_id=inst,
                        timestamp=context.timestamp,
                        signal_type=SignalType.TARGET_QUANTITY,
                        value=Decimal("10"),
                        confidence=1.0,
                        order_type=SignalOrderType.MARKET,
                    )
                ]
            return []

    config = EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency="1h",
        frequencies=["1h"],
        fees_bps=0.0,
        slippage_bps=0.0,
    )
    engine = TradingEngine(
        _EntryTwiceStrategy(),
        SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config,
        exchange=SimulationExchange.for_config(config, placement_clock=lambda: T0),
    )
    stop_params = ProtectiveExitParams(
        instrument_id=inst,
        trail_distance=Decimal("50"),
        arm_distance=Decimal("50"),
        hard_stop_distance=Decimal("5"),
        min_hold_bars=0,
        min_hold_seconds=0,
    )
    # Two entry + protective-stop exit cycles on the same instrument
    engine.process_bar(_bar(inst, T0, (100.0, 101.0, 99.0, 100.0)))
    engine.process_bar(_bar(inst, T0 + timedelta(hours=1), (100.0, 101.0, 99.0, 100.0)))
    engine._protective_exit.update_params(inst, stop_params)
    engine.process_bar(_bar(inst, T0 + timedelta(hours=2), (99.0, 99.0, 90.0, 91.0)))
    engine.process_bar(_bar(inst, T0 + timedelta(hours=3), (100.0, 101.0, 99.0, 100.0)))
    engine.process_bar(_bar(inst, T0 + timedelta(hours=4), (100.0, 101.0, 99.0, 100.0)))
    engine._protective_exit.update_params(inst, stop_params)
    engine.process_bar(_bar(inst, T0 + timedelta(hours=5), (99.0, 99.0, 90.0, 91.0)))

    order_events = capture_structured.by_type(StructuredEventType.ORDER_TELEMETRY)
    fill_events = capture_structured.by_type(StructuredEventType.ORDER_FILL_TELEMETRY)
    assert len(fill_events) == 4
    order_ids = [e["order_id"] for e in order_events]
    assert len(order_ids) == 4
    assert len(set(order_ids)) == 4
    protective_orders = [e for e in order_events if e["order_id"].startswith("protective-exit-")]
    assert len(protective_orders) == 2
    assert protective_orders[0]["order_id"] != protective_orders[1]["order_id"]
    # Every fill telemetry event must reference an emitted ORDER_TELEMETRY order_id
    for f in fill_events:
        assert f["order_id"] in set(order_ids)

    # Loss-guard simulated close must also emit paired ORDER_TELEMETRY + ORDER_FILL_TELEMETRY
    capture_structured.events.clear()
    lg_config = EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency="1h",
        frequencies=["1h"],
        fees_bps=0.0,
        slippage_bps=0.0,
        limits=replace(default_pre_trade_limits(), max_overall_loss_pct=Decimal("0.05")),
    )

    class _BuyOnceStrategy(StrategyBase):
        def __init__(self) -> None:
            self._done = False

        def generate_signals(self, context: MarketContext) -> list[Signal]:
            if self._done:
                return []
            self._done = True
            return [
                Signal(
                    signal_id="sig-lg",
                    strategy_id="lg",
                    instrument_id=inst,
                    timestamp=context.timestamp,
                    signal_type=SignalType.TARGET_QUANTITY,
                    value=Decimal("50"),
                    confidence=1.0,
                    order_type=SignalOrderType.MARKET,
                )
            ]

    lg_engine = TradingEngine(
        _BuyOnceStrategy(),
        SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        lg_config,
        exchange=SimulationExchange.for_config(lg_config, placement_clock=lambda: T0),
    )
    lg_engine.process_bar(_bar(inst, T0, (100.0, 101.0, 99.0, 100.0)))
    lg_engine.process_bar(_bar(inst, T1, (100.0, 101.0, 99.0, 100.0)))
    lg_engine.process_bar(_bar(inst, T2, (80.0, 81.0, 79.0, 80.0)))
    lg_orders = capture_structured.by_type(StructuredEventType.ORDER_TELEMETRY)
    lg_fills = capture_structured.by_type(StructuredEventType.ORDER_FILL_TELEMETRY)
    assert len(lg_fills) >= 2
    lg_order_ids = [e["order_id"] for e in lg_orders]
    assert len(set(lg_order_ids)) == len(lg_order_ids)
    assert any(oid.startswith("loss-limit:") for oid in lg_order_ids)
    for f in lg_fills:
        assert f["order_id"] in set(lg_order_ids)


def test_reg7_live_adapter_unique_order_id_on_retries_and_bounded_maps(
    monkeypatch: pytest.MonkeyPatch,
    capture_structured: _StructuredCapture,
) -> None:
    monkeypatch.setenv("RIVUS_ENV", "prod")
    inst = "coinbase_spot:BTC-USD"
    submitted: list[Order] = []

    class _RetryVenue:
        execution_venue = EXCHANGE_ADAPTER

        def unplaceable_below(self, _i: str) -> Decimal:
            return Decimal("1")

        def total_position(self, _i: str) -> Decimal:
            return Decimal("10")

        def get_positions(self) -> dict[str, VenuePosition]:
            return {inst: VenuePosition(inst, Decimal("6"), Decimal("100"), Decimal("100"))}

        def submit_order(self, order: Order) -> OrderSubmission:
            submitted.append(order)
            if len(submitted) == 1:
                return OrderSubmission(
                    order_id=order.order_id,
                    success=False,
                    error_message="units on hold",
                    decline_reason=OrderDeclineReason.VENUE_REJECTED,
                    sent_at=T0,
                    confirmed_at=T0,
                )
            return OrderSubmission(
                order_id=order.order_id,
                success=True,
                exchange_order_id="ex-retry",
                sent_at=T0,
                confirmed_at=T0,
            )

        def get_fills(self, order_id: str) -> list[Fill]:
            return [Fill("ex-retry:6", order_id, inst, T0, Decimal("6"), Decimal("100"))]

        def get_order_status(self, order_id: str) -> OrderStatusUpdate:
            return OrderStatusUpdate(
                order_id, "ex-retry", OrderStatus.FILLED, Decimal("6"), Decimal("100")
            )

        def cancel_order(self, _oid: str) -> bool:
            return True

        def position_visibility_threshold(self, _i: str) -> Decimal:
            return Decimal("0")

        def position_quantum(self, _i: str) -> Decimal:
            return Decimal("0")

        def limit_time_in_force(self, _i: str) -> ProposalTimeInForce:
            return ProposalTimeInForce.GTC

    adapter = LiveAdapter(
        ExecutionEngine(cast(Any, _RetryVenue())),
        order_admission=AllAdmissionGates(()),
        pacing=LiveAdapterPacing(sleeper=lambda _: None, clock=lambda: 0.0),
    )
    res = adapter.try_fill_stop_order(
        StopFillRequest(inst, "stop-retry-1", Decimal("-10"), Decimal("95"), None),
        _bar(inst, T0, (94.0, 95.0, 93.0, 94.0)),
        T0,
    )
    assert res.filled is True
    orders = capture_structured.by_type(StructuredEventType.ORDER_TELEMETRY)
    fills = capture_structured.by_type(StructuredEventType.ORDER_FILL_TELEMETRY)
    assert len(orders) == 2
    assert orders[0]["status"] == "declined"
    assert orders[1]["status"] == "accepted"
    assert orders[0]["order_id"] != orders[1]["order_id"]
    assert len(fills) == 1
    assert fills[0]["order_id"] == orders[1]["order_id"]

    # Bounded eviction for lookup dicts
    for idx in range(5000):
        adapter._record_telemetry_order_mapping(f"v-{idx}", f"e-{idx}")
    assert len(adapter._order_id_by_venue_id) <= 4096
    for idx in range(17000):
        adapter._emit_fill_telemetry(
            "e-1",
            "buy",
            Fill(f"f-{idx}", "v-1", inst, T0, Decimal("1"), Decimal("100")),
        )
    assert len(adapter._emitted_fill_telemetry) <= 16384


def test_reg8_structured_logger_skips_non_finite_numeric_fields(
    capture_structured: _StructuredCapture,
) -> None:
    log_order_telemetry(
        OrderTelemetryEvent(
            order_id="o-nan",
            client_order_id=None,
            exchange_order_id=None,
            mode="paper",
            venue="okx_spot",
            instrument_id="okx_spot:BTC-USDT",
            side="buy",
            order_type="market",
            quantity=Decimal("NaN"),
            limit_price=None,
            stop_price=None,
            reduce_only=False,
            status=OrderTelemetryStatus.ACCEPTED,
        )
    )
    log_order_fill_telemetry(
        OrderFillTelemetryEvent(
            order_id="o-nan",
            fill_id="f-nan",
            instrument_id="okx_spot:BTC-USDT",
            side="buy",
            filled_at=T0,
            price=Decimal("Infinity"),
            size=Decimal("1"),
            fee=Decimal("0"),
            base_fee=Decimal("0"),
            liquidity=FillLiquidity.TAKER,
        )
    )
    assert capture_structured.by_type(StructuredEventType.ORDER_TELEMETRY) == []
    assert capture_structured.by_type(StructuredEventType.ORDER_FILL_TELEMETRY) == []


class _CustomTelemetryError(Exception):
    pass


def test_reg9_fail_open_boundaries_isolate_attribute_sqlite_and_custom_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inst = "okx_spot:BTC-USDT"
    errors: tuple[Exception, ...] = (
        AttributeError("missing telemetry attribute"),
        sqlite3.OperationalError("database locked"),
        _CustomTelemetryError("custom sink boom"),
    )

    class _AcceptingVenue:
        execution_venue = EXCHANGE_ADAPTER

        def unplaceable_below(self, _i: str) -> Decimal:
            return Decimal("1")

        def get_positions(self) -> dict[str, VenuePosition]:
            return {inst: VenuePosition(inst, Decimal("6"), Decimal("100"), Decimal("100"))}

        def submit_order(self, order: Order) -> OrderSubmission:
            return OrderSubmission(
                order_id=order.order_id,
                success=True,
                exchange_order_id=f"ex-{order.order_id}",
                sent_at=T0,
                confirmed_at=T0,
            )

        def get_fills(self, order_id: str) -> list[Fill]:
            return [Fill(f"f-{order_id}", order_id, inst, T0, Decimal("6"), Decimal("100"))]

        def get_order_status(self, order_id: str) -> OrderStatusUpdate:
            return OrderStatusUpdate(
                order_id, f"ex-{order_id}", OrderStatus.FILLED, Decimal("6"), Decimal("100")
            )

        def cancel_order(self, _oid: str) -> bool:
            return True

        def position_visibility_threshold(self, _i: str) -> Decimal:
            return Decimal("0")

        def position_quantum(self, _i: str) -> Decimal:
            return Decimal("0")

        def limit_time_in_force(self, _i: str) -> ProposalTimeInForce:
            return ProposalTimeInForce.GTC

    cb_bbo = _json_response(200, {"pricebooks": []})
    cb = CoinbaseExchangeAdapter(
        token_provider=lambda: "tok", http_client=_FakeCoinbaseSession(bbo_reply=cb_bbo)
    )
    okx = OKXExchangeAdapter("k", "s", "p", http_client=_FakeOKXSession(fills=[]))
    pm, _ = _make_polymarket_adapter(monkeypatch)
    cb_order = Order(
        order_id="cb-err",
        instrument_id="coinbase_spot:BTC-USD",
        order_type=SignalOrderType.MARKET,
        side="buy",
        quantity=Decimal("1"),
    )
    okx_order = Order(
        order_id="okx-err",
        instrument_id=inst,
        order_type=SignalOrderType.LIMIT,
        side="buy",
        quantity=Decimal("1"),
        limit_price=Decimal("50000"),
    )
    pm_order = Order(
        order_id="pm-err",
        instrument_id="polymarket:mkt-1",
        order_type=SignalOrderType.LIMIT,
        side="buy",
        quantity=Decimal("10"),
        limit_price=Decimal("0.45"),
    )

    sample_order = Order(
        order_id="ord-1",
        instrument_id=inst,
        order_type=SignalOrderType.MARKET,
        side="buy",
        quantity=Decimal("1"),
    )
    sample_fill = Fill("fill-1", "ex-1", inst, T0, Decimal("1"), Decimal("100"))
    sample_pending = PendingOrder(
        order_id="pend-1",
        signal=_signal(inst, T0),
        instrument_id=inst,
        order_type=SignalOrderType.MARKET,
        quantity=Decimal("1"),
        limit_price=None,
        trigger_price=None,
        reduce_only=False,
        created_bar_timestamp=T0,
        ttl_bars=1,
        signal_bar_price=Decimal("100"),
    )
    sample_trade = Trade(
        trade_id="tr-1",
        instrument_id=inst,
        quantity=Decimal("1"),
        price=Decimal("100"),
        fees=Decimal("0"),
        timestamp=T0,
        timestamp_semantic=TimestampSemantic.EXCHANGE_TIME,
        is_maker=False,
    )
    config = EngineConfig(
        initial_capital=Decimal("10000"),
        primary_frequency="1h",
        frequencies=["1h"],
        slippage_bps=0.0,
    )
    engine = TradingEngine(
        _TwoOrderStrategy(inst),
        SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config,
        exchange=SimulationExchange.for_config(config, placement_clock=lambda: T0),
    )

    for idx, exc in enumerate(errors):

        def _boom(*_a: object, _e: Exception = exc, **_kw: object) -> NoReturn:
            raise _e

        poll_clock = [0.0]

        def _tick(_c: list[float] = poll_clock) -> float:
            _c[0] += 1.0
            return _c[0]

        # LiveAdapter direct telemetry boundaries + post-acceptance _submit_tracked
        live = LiveAdapter(
            ExecutionEngine(cast(Any, _AcceptingVenue())),
            order_admission=AllAdmissionGates(()),
            pacing=LiveAdapterPacing(sleeper=lambda _: None, clock=_tick),
        )
        live.bind_telemetry_context(order_context=_boom, book_quote=_boom, mode="live")
        assert live._read_telemetry_book_quote(inst).state is BookQuoteState.NO_QUOTE
        with monkeypatch.context() as mp:
            mp.setattr(
                "rivus.core.trading.engine.execution.live_adapter.log_order_telemetry", _boom
            )
            mp.setattr(
                "rivus.core.trading.engine.execution.live_adapter.log_order_fill_telemetry", _boom
            )
            live._emit_order_telemetry(
                _OrderTelemetrySnapshot(
                    engine_order_id="e-1",
                    order=sample_order,
                    status=OrderTelemetryStatus.ACCEPTED,
                )
            )
            live._emit_fill_telemetry("e-1", "buy", sample_fill)
            res = live.try_fill_stop_order(
                StopFillRequest(inst, f"stop-fail-open-{idx}", Decimal("-10"), Decimal("95"), None),
                _bar(inst, T0, (94.0, 95.0, 93.0, 94.0)),
                T0,
            )
            assert res.filled is True

        # EngineOrderBooking simulated telemetry boundaries
        engine._book_quote = _boom
        assert engine._telemetry_book_quote(inst).state is BookQuoteState.NO_QUOTE
        with monkeypatch.context() as mp:
            mp.setattr("rivus.core.trading.engine.order_booking.log_order_telemetry", _boom)
            mp.setattr("rivus.core.trading.engine.order_booking.log_order_fill_telemetry", _boom)
            engine._emit_simulated_order_telemetry(sample_pending)
            engine._emit_simulated_fill_telemetry("pend-1", sample_trade)
            engine._emit_simulated_synthetic_exit_telemetry(
                "syn-1", sample_trade, signal_id="sig-syn"
            )

        # Coinbase, OKX, Polymarket provider boundaries
        cb.set_book_quote_provider(_boom)
        assert cb.submit_order(cb_order).success is True
        okx.set_book_quote_provider(_boom)
        assert okx.submit_order(okx_order).success is True
        pm._book_quote_provider = _boom
        assert pm.submit_order(pm_order).success is True


def test_reg10_coinbase_cached_bbo_ttl_and_normalize_bbo_crossed_and_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bbo_ok = _json_response(
        200,
        {
            "pricebooks": [
                {
                    "product_id": "BTC-USD",
                    "bids": [{"price": "60000.50", "size": "1.0"}],
                    "asks": [{"price": "60001.25", "size": "2.0"}],
                    "time": "2026-06-01T12:00:00Z",
                }
            ]
        },
    )
    clock = [100.0]
    monkeypatch.setattr("rivus.adapters.coinbase.exchange.time.monotonic", lambda: clock[0])
    adapter = CoinbaseExchangeAdapter(
        token_provider=lambda: "tok",
        http_client=_FakeCoinbaseSession(bbo_reply=bbo_ok),
    )
    order = Order(
        order_id="cl-cb-ttl-1",
        instrument_id="coinbase_spot:BTC-USD",
        order_type=SignalOrderType.MARKET,
        side="buy",
        quantity=Decimal("1.0"),
    )
    assert adapter.refresh_best_bid_ask("BTC-USD")[0] == Decimal("60000.50")

    # Within TTL the cached BBO is returned.
    clock[0] = 100.0 + COINBASE_BBO_CACHE_MAX_AGE_SECONDS - 0.1
    sub_fresh = adapter.submit_order(order)
    assert (sub_fresh.best_bid, sub_fresh.best_ask) == (Decimal("60000.50"), Decimal("60001.25"))

    # Past TTL the cached BBO is evicted and not served.
    clock[0] = 100.0 + COINBASE_BBO_CACHE_MAX_AGE_SECONDS + 0.1
    sub_stale = adapter.submit_order(order)
    assert sub_stale.best_bid is None and sub_stale.best_ask is None
    assert "BTC-USD" not in adapter._cached_bbo

    # Shared _normalize_bbo rejects zero and crossed quotes, keeps locked and positive quotes.
    for norm in (_cb_normalize_bbo, _okx_normalize_bbo, _pm_normalize_bbo):
        assert norm(Decimal("0"), Decimal("0"), T0) == (None, None, None)
        assert norm(Decimal("0"), Decimal("100"), T0) == (None, Decimal("100"), T0)
        assert norm(Decimal("100"), Decimal("0"), T0) == (Decimal("100"), None, T0)
        assert norm(Decimal("105"), Decimal("100"), T0) == (None, None, None)
        assert norm(Decimal("100"), Decimal("100"), T0) == (Decimal("100"), Decimal("100"), T0)
        assert norm(Decimal("99.5"), Decimal("100.5"), T0) == (
            Decimal("99.5"),
            Decimal("100.5"),
            T0,
        )
