"""Unit tests for OKX exchange fills pagination, status fail-loud, and opt-in demo mode."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from decimal import Decimal
from urllib.parse import parse_qsl, urlsplit

import pytest
import requests

from rivus.adapters.okx.constant import (
    OKX_CODE_ORDER_NOT_FOUND,
    OKX_DEMO_WEBSOCKET_URL,
    OKX_SIMULATED_TRADING_HEADER,
)
from rivus.adapters.okx.market_data import exchange as okx_exchange
from rivus.adapters.okx.market_data.exchange import (
    OKX_BASE_URL,
    OKX_FILLS_PAGE_LIMIT,
    OKX_FILLS_PATH,
    OKX_ORDER_PATH,
    OKXApiError,
    OKXAuthenticationError,
    OKXExchangeAdapter,
)
from rivus.adapters.okx.types import OkxConnection
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.trading.exchange import Order, OrderStatus

_SPOT_INST = "okx_spot:BTC-USDT"
_INST_ID = "BTC-USDT"
_CANCEL_PATH = "/api/v5/trade/cancel-order"
_INSTRUMENTS_PATH = "/api/v5/public/instruments"


def _json_response(body: Mapping[str, object], status: int = 200) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode("utf-8")
    return response


def _fill_row(
    trade_id: str,
    *,
    bill_id: str | None = None,
    fill_sz: str = "0.1",
    fill_px: str = "50000",
    fee: str = "-0.05",
) -> dict[str, str]:
    row: dict[str, str] = {
        "tradeId": trade_id,
        "instId": _INST_ID,
        "instType": "SPOT",
        "fillPx": fill_px,
        "fillSz": fill_sz,
        "fee": fee,
        "feeCcy": "USDT",
        "ts": "1735732800000",
        "execType": "T",
    }
    if bill_id is not None:
        row["billId"] = bill_id
    return row


class _StubOkxSession(requests.Session):
    def __init__(self) -> None:
        super().__init__()
        self.get_replies: dict[str, list[requests.Response | Exception]] = {}
        self.post_replies: dict[str, list[requests.Response | Exception]] = {}
        self.recorded: list[tuple[str, str, dict[str, str], dict[str, str]]] = []

    def get(self, url, **kwargs):
        parts = urlsplit(url)
        params = dict(parse_qsl(parts.query))
        headers = dict(kwargs.get("headers") or {})
        self.recorded.append(("GET", parts.path, params, headers))
        if parts.path == _INSTRUMENTS_PATH:
            return _json_response(
                {
                    "code": "0",
                    "data": [
                        {"instId": _INST_ID, "lotSz": "0.001", "minSz": "0.001", "tickSz": "0.1"}
                    ],
                }
            )
        reply = self.get_replies[parts.path].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def post(self, url, data=None, json=None, **kwargs):
        parts = urlsplit(url)
        headers = dict(kwargs.get("headers") or {})
        self.recorded.append(("POST", parts.path, {}, headers))
        reply = self.post_replies[parts.path].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)


def _tracked_adapter(
    session: _StubOkxSession,
    *,
    simulated: bool = False,
) -> OKXExchangeAdapter:
    connection = (
        OkxConnection(OKX_BASE_URL, 1000, simulated=True)
        if simulated
        else OkxConnection(OKX_BASE_URL, 1000)
    )
    adapter = OKXExchangeAdapter(
        api_key="k",
        api_secret="s",
        passphrase="p",
        connection=connection,
        http_client=session,
    )
    adapter._track_venue_order("ord-1", "venue-1", _INST_ID)
    return adapter


def test_get_fills_single_page_without_bill_id_succeeds() -> None:
    session = _StubOkxSession()
    session.get_replies[OKX_FILLS_PATH] = [
        _json_response(
            {
                "code": "0",
                "msg": "",
                "data": [
                    _fill_row("t-1", fill_sz="0.25", fill_px="40000", fee="-0.2"),
                    _fill_row("t-2", fill_sz="0.75", fill_px="40100", fee="-0.6"),
                ],
            }
        )
    ]
    adapter = _tracked_adapter(session)

    fills = adapter.get_fills("ord-1")

    assert [f.fill_id for f in fills] == ["t-1", "t-2"]
    assert sum((f.quantity for f in fills), Decimal("0")) == Decimal("1.00")
    assert sum((f.fees for f in fills), Decimal("0")) == Decimal("0.8")
    assert len(session.recorded) == 1
    assert session.recorded[0][2] == {"ordId": "venue-1", "limit": str(OKX_FILLS_PAGE_LIMIT)}


def test_get_fills_paginates_across_multiple_pages_and_deduplicates_trade_ids() -> None:
    page1 = [_fill_row(f"t-{i}", bill_id=f"b-{300 - i}", fill_sz="0.01") for i in range(100)]
    page2 = [
        _fill_row("t-99", bill_id="b-201", fill_sz="0.01"),
        *[_fill_row(f"t-{100 + i}", bill_id=f"b-{200 - i}", fill_sz="0.01") for i in range(99)],
    ]
    page3 = [
        _fill_row("t-198", bill_id="b-102", fill_sz="0.01"),
        *[_fill_row(f"t-{199 + i}", bill_id=f"b-{101 - i}", fill_sz="0.01") for i in range(4)],
    ]
    session = _StubOkxSession()
    session.get_replies[OKX_FILLS_PATH] = [
        _json_response({"code": "0", "msg": "", "data": page1}),
        _json_response({"code": "0", "msg": "", "data": page2}),
        _json_response({"code": "0", "msg": "", "data": page3}),
    ]
    adapter = _tracked_adapter(session)

    fills = adapter.get_fills("ord-1")

    assert len(fills) == 203
    assert len({f.fill_id for f in fills}) == 203
    assert sum((f.quantity for f in fills), Decimal("0")) == Decimal("2.03")
    sent_params = [params for _m, path, params, _h in session.recorded if path == OKX_FILLS_PATH]
    assert sent_params == [
        {"ordId": "venue-1", "limit": "100"},
        {"ordId": "venue-1", "limit": "100", "after": "b-201"},
        {"ordId": "venue-1", "limit": "100", "after": "b-102"},
    ]


def test_get_fills_exact_page_boundary_followed_by_empty_page_returns_all_fills() -> None:
    page1 = [_fill_row(f"t-{i}", bill_id=f"b-{100 - i}", fill_sz="0.01") for i in range(100)]
    session = _StubOkxSession()
    session.get_replies[OKX_FILLS_PATH] = [
        _json_response({"code": "0", "msg": "", "data": page1}),
        _json_response({"code": "0", "msg": "", "data": []}),
    ]
    adapter = _tracked_adapter(session)

    fills = adapter.get_fills("ord-1")

    assert len(fills) == 100
    assert sum((f.quantity for f in fills), Decimal("0")) == Decimal("1.00")


@pytest.mark.parametrize("bad_bill_id", [None, "", "   "])
def test_get_fills_raises_on_missing_or_blank_bill_id_when_full_page(
    bad_bill_id: str | None,
) -> None:
    page = [_fill_row(f"t-{i}", bill_id=f"b-{100 - i}") for i in range(99)]
    page.append(_fill_row("t-99", bill_id=bad_bill_id))
    session = _StubOkxSession()
    session.get_replies[OKX_FILLS_PATH] = [_json_response({"code": "0", "msg": "", "data": page})]
    adapter = _tracked_adapter(session)

    with pytest.raises(OKXApiError, match="billId"):
        adapter.get_fills("ord-1")


def test_get_fills_raises_on_repeating_bill_id_cursor() -> None:
    page1 = [_fill_row(f"t-{i}", bill_id="stuck-cursor") for i in range(100)]
    page2 = [_fill_row(f"t-{100 + i}", bill_id="stuck-cursor") for i in range(100)]
    session = _StubOkxSession()
    session.get_replies[OKX_FILLS_PATH] = [
        _json_response({"code": "0", "msg": "", "data": page1}),
        _json_response({"code": "0", "msg": "", "data": page2}),
    ]
    adapter = _tracked_adapter(session)

    with pytest.raises(OKXApiError, match="repeated billId cursor"):
        adapter.get_fills("ord-1")

    assert len(session.recorded) == 2


def test_get_fills_raises_when_page_cap_exceeded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(okx_exchange, "OKX_FILLS_MAX_PAGES", 2)
    page1 = [_fill_row(f"t-{i}", bill_id=f"b-1-{i}") for i in range(100)]
    page2 = [_fill_row(f"t-{100 + i}", bill_id=f"b-2-{i}") for i in range(100)]
    session = _StubOkxSession()
    session.get_replies[OKX_FILLS_PATH] = [
        _json_response({"code": "0", "msg": "", "data": page1}),
        _json_response({"code": "0", "msg": "", "data": page2}),
    ]
    adapter = _tracked_adapter(session)

    with pytest.raises(OKXApiError, match="exceeded 2 pages"):
        adapter.get_fills("ord-1")


def test_get_order_status_returns_none_for_untracked_not_found_and_empty_success() -> None:
    session = _StubOkxSession()
    adapter = _tracked_adapter(session)

    assert adapter.get_order_status("untracked") is None
    assert session.recorded == []

    session.get_replies[OKX_ORDER_PATH] = [
        _json_response(
            {"code": OKX_CODE_ORDER_NOT_FOUND, "msg": "Order does not exist", "data": []}
        ),
        _json_response({"code": "0", "msg": "", "data": []}),
    ]
    assert adapter.get_order_status("ord-1") is None
    assert adapter.get_order_status("ord-1") is None


def test_get_order_status_returns_parsed_update_on_success() -> None:
    session = _StubOkxSession()
    session.get_replies[OKX_ORDER_PATH] = [
        _json_response(
            {
                "code": "0",
                "msg": "",
                "data": [
                    {
                        "instType": "SPOT",
                        "instId": _INST_ID,
                        "ordId": "venue-1",
                        "state": "filled",
                        "accFillSz": "0.4",
                        "avgPx": "50123.5",
                    }
                ],
            }
        )
    ]
    adapter = _tracked_adapter(session)

    status = adapter.get_order_status("ord-1")

    assert status is not None
    assert status.status is OrderStatus.FILLED
    assert status.filled_quantity == Decimal("0.4")
    assert status.average_fill_price == Decimal("50123.5")


@pytest.mark.parametrize(
    ("code", "msg", "exc_type"),
    [
        ("50001", "Service temporarily unavailable", OKXApiError),
        ("50013", "System busy", OKXApiError),
        ("50111", "Invalid OK-ACCESS-KEY", OKXAuthenticationError),
    ],
)
def test_get_order_status_raises_api_error_on_non_not_found_code(
    code: str, msg: str, exc_type: type[OKXApiError]
) -> None:
    session = _StubOkxSession()
    session.get_replies[OKX_ORDER_PATH] = [_json_response({"code": code, "msg": msg, "data": []})]
    adapter = _tracked_adapter(session)

    with pytest.raises(exc_type) as exc_info:
        adapter.get_order_status("ord-1")

    assert exc_info.value.code == code


def test_get_order_status_raises_request_exception_on_transport_error() -> None:
    session = _StubOkxSession()
    session.get_replies[OKX_ORDER_PATH] = [
        requests.exceptions.ConnectionError("dns failed"),
        requests.exceptions.ConnectionError("dns failed"),
        requests.exceptions.ConnectionError("dns failed"),
    ]
    adapter = _tracked_adapter(session)

    with pytest.raises(requests.exceptions.RequestException):
        adapter.get_order_status("ord-1")


@pytest.mark.parametrize("simulated", [False, True])
def test_okx_simulated_header_sent_on_get_and_post_only_when_enabled(simulated: bool) -> None:
    session = _StubOkxSession()
    session.get_replies[OKX_ORDER_PATH] = [
        _json_response(
            {"code": OKX_CODE_ORDER_NOT_FOUND, "msg": "Order does not exist", "data": []}
        )
    ]
    session.post_replies[OKX_ORDER_PATH] = [
        _json_response(
            {
                "code": "0",
                "msg": "",
                "data": [{"clOrdId": "ord-2", "ordId": "venue-2", "sCode": "0", "sMsg": ""}],
            }
        )
    ]
    session.post_replies[_CANCEL_PATH] = [
        _json_response({"code": "0", "msg": "", "data": [{"ordId": "venue-2", "sCode": "0"}]})
    ]
    adapter = _tracked_adapter(session, simulated=simulated)
    assert adapter.simulated is simulated

    adapter.get_order_status("ord-1")
    submission = adapter.submit_order(
        Order(
            order_id="ord-2",
            instrument_id=_SPOT_INST,
            order_type=SignalOrderType.MARKET,
            side="buy",
            quantity=Decimal("0.01"),
        )
    )
    assert submission.success is True
    assert adapter.cancel_order("ord-2") is True

    methods_seen = {method for method, _path, _params, _headers in session.recorded}
    assert methods_seen == {"GET", "POST"}
    for _method, _path, _params, headers in session.recorded:
        if simulated:
            assert headers.get(OKX_SIMULATED_TRADING_HEADER) == "1"
        else:
            assert OKX_SIMULATED_TRADING_HEADER not in headers


def test_okx_demo_websocket_url_uses_port_443() -> None:
    parts = urlsplit(OKX_DEMO_WEBSOCKET_URL)
    assert (parts.scheme, parts.hostname, parts.port or 443, parts.path) == (
        "wss",
        "wspap.okx.com",
        443,
        "/ws/v5/public",
    )
