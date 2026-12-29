"""Adapter boundaries that fail loudly instead of swallowing or crashing obscurely."""

from __future__ import annotations

import logging
import os
from decimal import Decimal
from pathlib import Path

import pytest
import requests

from rivus.adapters.local.brokers.trading_authorization import TradingAuthorizationStore
from rivus.adapters.local.http import classify_bar_row_skip_reason
from rivus.adapters.local.rate_limit_retry_get import (
    JsonGetRequest,
    RateLimitRetryEndpoint,
    RateLimitRetryTransport,
    exponential_rate_limit_policy,
    get_retrying_rate_limit,
)
from rivus.adapters.local.state_manager import StateManager
from rivus.adapters.okx.normalizer import OKXNormalizer
from rivus.adapters.polymarket.discovery.ai_events_filter import (
    AiEventsFilter,
    AiEventsFilterError,
)
from rivus.adapters.polymarket.discovery.backtest_submit_intraday_coverage import (
    IntradayCoverageRequestError,
    intraday_coverage_refusal,
)
from rivus.adapters.polymarket_us.orders.order import PolymarketUsOrder
from rivus.adapters.robinhood import market_data_exchange
from rivus.adapters.robinhood.market_data_exchange import RobinhoodExchangeAdapter
from rivus.adapters.robinhood.trading.mcp_adapter import RobinhoodMCPAdapter
from rivus.adapters.robinhood.trading.mcp_confirm_broker import RobinhoodMcpConfirmBroker
from rivus.adapters.robinhood.trading.read_view import RobinhoodReadView
from rivus.adapters.sec.constant import SEC_SUBMISSIONS_CACHE_MAX_DOCUMENTS
from rivus.adapters.sec.xbrl_client import HttpSecXbrlClient
from rivus.core.trading.brokers.errors import BrokerDataError


def _ok_response(body: bytes) -> requests.Response:
    response = requests.Response()
    response.status_code = 200
    response._content = body
    return response


class _RecordingSession(requests.Session):
    def __init__(self, body: bytes) -> None:
        super().__init__()
        self.urls: list[str] = []
        self._body = body

    def get(self, url, **kwargs):
        self.urls.append(url)
        return _ok_response(self._body)


def test_state_manager_close_reports_a_failed_lock_release(tmp_path: Path) -> None:
    manager = StateManager(storage_path=tmp_path, min_disk_space_mb=0)
    os.close(manager._lock_file)
    with pytest.raises(OSError):
        manager.close()
    manager.close()  # the dead descriptor is dropped, not closed twice


@pytest.mark.parametrize(("channel", "item"), [("trades", ["1", "2"]), ("candle1m", {"ts": "1"})])
def test_okx_data_item_of_the_wrong_shape_is_refused(channel: str, item: object) -> None:
    frame = {"arg": {"channel": channel, "instId": "BTC-USDT"}, "data": [item]}
    with pytest.raises(ValueError, match="data item is a"):
        OKXNormalizer().normalize_batch(frame)


def test_a_bar_row_with_a_null_volume_is_not_a_number() -> None:
    with pytest.raises(ValueError, match="float"):
        classify_bar_row_skip_reason({"v": None}, ("v",), check_positive_volume_fields=("v",))


def test_rate_limit_get_hands_the_body_to_the_caller_unconverted() -> None:
    response = get_retrying_rate_limit(
        RateLimitRetryEndpoint(
            vendor="Vendor",
            rate_limit_error=RuntimeError,
            logger=logging.getLogger(__name__),
            backoff_log_event="backoff",
            body_error=None,
        ),
        JsonGetRequest(url="https://vendor.test/x", params={}, subject="x"),
        RateLimitRetryTransport(
            session=_RecordingSession(b"[]"),
            policy=exponential_rate_limit_policy(1, 0.0),
            sleep=lambda _seconds: None,
            pacing=None,
        ),
    )
    assert response.json() == []


def test_sec_overflow_pages_do_not_evict_the_main_submissions_document() -> None:
    session = _RecordingSession(b"{}")
    client = HttpSecXbrlClient(
        user_agent="rivus-test ops@rivus-test.io", session=session, sleep=lambda _seconds: None
    )
    client.fetch_submissions(1)
    for page in range(SEC_SUBMISSIONS_CACHE_MAX_DOCUMENTS):
        client.fetch_submissions_page(f"page-{page}.json")
    client.fetch_submissions(1)
    assert len(session.urls) == SEC_SUBMISSIONS_CACHE_MAX_DOCUMENTS + 1


@pytest.mark.parametrize(
    "field", [{"exclude_keywords": "war"}, {"min_ai_score": None}, {"max_contracts": "5"}]
)
def test_described_events_filter_refuses_a_field_of_the_wrong_type(field: dict) -> None:
    with pytest.raises(AiEventsFilterError):
        AiEventsFilter.from_dict({"asset_class": "described_events", "criteria": "x", **field})


@pytest.mark.parametrize("universes", [{"underlying": "btc"}, ["btc-updown"]])
def test_intraday_coverage_refuses_universes_that_are_not_filter_objects(universes) -> None:
    with pytest.raises(IntradayCoverageRequestError):
        intraday_coverage_refusal({"prediction_universes": universes}, "2026-01-01", "2026-01-02")


def test_polymarket_us_order_refuses_a_non_string_market_slug() -> None:
    raw = {"id": "o1", "quantity": 1, "cumQuantity": 0, "marketSlug": 5}
    with pytest.raises(TypeError, match="marketSlug"):
        PolymarketUsOrder.from_json(raw)


_ROBINHOOD_ACCOUNT = {
    "account_number": "A1",
    "account_name": "Main",
    "account_type": "individual",
}


def _robinhood_answers(monkeypatch, row: dict) -> None:
    async def _tool_envelope(_adapter, name, _arguments=None):
        money = {"equity": "10", "cash": "4", "buying_power": "4"}
        data = {
            "get_accounts": [row],
            "get_portfolio": {**row, **money},
            "get_equity_positions": [],
        }[name]
        return {"result": {"data": data}}

    monkeypatch.setattr(RobinhoodMCPAdapter, "_tool_envelope", _tool_envelope)


def _boot_live_robinhood(monkeypatch) -> RobinhoodExchangeAdapter:
    monkeypatch.setattr(market_data_exchange, "require_trading_authorization", lambda *_: None)
    return RobinhoodExchangeAdapter.from_env(
        user_id="owner-1",
        instrument_ids=["us_equity:AAPL"],
        declared_account_id="A1",
        token_for_user=lambda _user: "fake",
        authorization_store=TradingAuthorizationStore(lambda _user: None),
    )


_NOT_TEXT = [None, True, 42, {"a": 1}, ["x"]]


@pytest.mark.parametrize("value", _NOT_TEXT)
def test_robinhood_account_id_that_is_not_text_is_no_account(monkeypatch, value) -> None:
    _robinhood_answers(monkeypatch, {**_ROBINHOOD_ACCOUNT, "account_number": value})

    with pytest.raises(ValueError, match="account_id"):
        _boot_live_robinhood(monkeypatch)
    assert RobinhoodMcpConfirmBroker(lambda: "fake").account_ids() == ("",)
    with pytest.raises(BrokerDataError):
        RobinhoodReadView(lambda: "fake").accounts()


@pytest.mark.parametrize("value", _NOT_TEXT)
@pytest.mark.parametrize("field", ["account_name", "account_type"])
def test_robinhood_unread_account_fields_never_stop_a_live_engine(
    monkeypatch, field, value
) -> None:
    _robinhood_answers(monkeypatch, {**_ROBINHOOD_ACCOUNT, field: value})

    adapter = _boot_live_robinhood(monkeypatch)
    portfolio = adapter._broker.get_portfolio("A1")
    assert portfolio.balance.cash == Decimal("4")

    # The read view shows the type to a model, so it alone refuses a type that is not text.
    view = RobinhoodReadView(lambda: "fake")
    if field == "account_type":
        with pytest.raises(BrokerDataError):
            view.portfolio("A1")
    else:
        assert view.portfolio("A1").account.account_id == "A1"
