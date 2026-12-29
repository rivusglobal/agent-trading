"""CoinbaseExchangeAdapter.get_order_status returns None only when missing and raises on errors."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import pytest
import requests

from rivus.adapters.coinbase.exchange import (
    CoinbaseApiError,
    CoinbaseAuthenticationError,
    CoinbaseExchangeAdapter,
    CoinbaseRateLimitError,
)
from rivus.core.trading.exchange import OrderStatus
from rivus.core.trading.execution.call_abandonment import CallAbandonment


def _json_response(
    status_code: int,
    payload: object,
    *,
    headers: dict[str, str] | None = None,
) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response._content = json.dumps(payload).encode("utf-8")
    if headers:
        response.headers.update(headers)
    return response


def _raw_response(status_code: int, body: bytes) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response._content = body
    return response


class _StubSession(requests.Session):
    def __init__(self, outcome: requests.Response | Exception) -> None:
        super().__init__()
        self._outcome = outcome
        self.calls: list[str] = []

    def get(self, url: str | bytes, **_kwargs: object) -> requests.Response:
        self.calls.append(url.decode("utf-8") if isinstance(url, bytes) else url)
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


def _tracked_adapter(
    outcome: requests.Response | Exception,
    *,
    order_id: str = "client-1",
    exchange_order_id: str = "cb-ord-1",
) -> tuple[CoinbaseExchangeAdapter, _StubSession]:
    session = _StubSession(outcome)
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "test-token", http_client=session)
    adapter._order_id_map[order_id] = exchange_order_id
    return adapter, session


def test_untracked_order_returns_none_without_http_call() -> None:
    session = _StubSession(_json_response(500, {"message": "should not be called"}))
    adapter = CoinbaseExchangeAdapter(token_provider=lambda: "test-token", http_client=session)

    assert adapter.get_order_status("unknown-order") is None
    assert session.calls == []


def test_http_404_not_found_returns_none() -> None:
    adapter, session = _tracked_adapter(
        _json_response(404, {"error": "NOT_FOUND", "message": "Order not found"})
    )

    assert adapter.get_order_status("client-1") is None
    assert len(session.calls) == 1


@pytest.mark.parametrize(
    "payload",
    [{"order": {}}, {"order": None}],
    ids=["empty_order_object", "null_order"],
)
def test_explicit_empty_or_null_order_payload_returns_none(payload: dict[str, Any]) -> None:
    adapter, _ = _tracked_adapter(_json_response(200, payload))

    assert adapter.get_order_status("client-1") is None


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"error": "unexpected"},
        [],
        "not-an-object",
        None,
    ],
    ids=["empty_object", "missing_order_key", "list_body", "string_body", "null_body"],
)
def test_missing_order_key_or_non_mapping_payload_raises(payload: object) -> None:
    adapter, _ = _tracked_adapter(_json_response(200, payload))

    with pytest.raises(CoinbaseApiError) as raised:
        adapter.get_order_status("client-1")

    assert raised.value.status_code == 200


@pytest.mark.parametrize(
    "bad_order",
    [[], "bad", 123, False],
    ids=["list_order", "string_order", "int_order", "bool_order"],
)
def test_non_mapping_order_value_raises(bad_order: object) -> None:
    adapter, _ = _tracked_adapter(_json_response(200, {"order": bad_order}))

    with pytest.raises(CoinbaseApiError) as raised:
        adapter.get_order_status("client-1")

    assert raised.value.status_code == 200


@pytest.mark.parametrize(
    "raw_body",
    [b"{not json", b""],
    ids=["invalid_json", "empty_body"],
)
def test_malformed_json_propagates_loudly(raw_body: bytes) -> None:
    adapter, _ = _tracked_adapter(_raw_response(200, raw_body))

    with pytest.raises(json.JSONDecodeError):
        adapter.get_order_status("client-1")


def test_valid_order_status_returns_update() -> None:
    adapter, _ = _tracked_adapter(
        _json_response(
            200,
            {
                "order": {
                    "status": "FILLED",
                    "filled_size": "0.25",
                    "average_filled_price": "50123.45",
                }
            },
        )
    )

    update = adapter.get_order_status("client-1")

    assert update is not None
    assert update.order_id == "client-1"
    assert update.exchange_order_id == "cb-ord-1"
    assert update.status is OrderStatus.FILLED
    assert update.filled_quantity == Decimal("0.25")
    assert update.average_fill_price == Decimal("50123.45")


@pytest.mark.parametrize(
    ("status_code", "payload", "expected_exc"),
    [
        (400, {"error": "INVALID_ARGUMENT", "message": "bad order id"}, CoinbaseApiError),
        (401, {"error": "UNAUTHORIZED", "message": "invalid token"}, CoinbaseAuthenticationError),
        (429, {"error": "RATE_LIMIT", "message": "too many requests"}, CoinbaseRateLimitError),
        (500, {"error": "INTERNAL", "message": "server error"}, CoinbaseApiError),
    ],
    ids=["http_400", "http_401", "http_429", "http_500"],
)
def test_non_404_api_errors_raise(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    payload: dict[str, Any],
    expected_exc: type[CoinbaseApiError],
) -> None:
    monkeypatch.setattr(CallAbandonment, "pause", lambda self, _seconds: None)
    headers = {"Retry-After": "0"} if status_code == 429 else None
    adapter, _ = _tracked_adapter(_json_response(status_code, payload, headers=headers))

    with pytest.raises(expected_exc) as raised:
        adapter.get_order_status("client-1")

    assert raised.value.status_code == status_code


@pytest.mark.parametrize(
    "transport_error",
    [
        requests.exceptions.ConnectionError("connection reset"),
        requests.exceptions.Timeout("read timed out"),
    ],
    ids=["connection_error", "timeout"],
)
def test_request_exception_raises(
    monkeypatch: pytest.MonkeyPatch,
    transport_error: requests.exceptions.RequestException,
) -> None:
    monkeypatch.setattr(CallAbandonment, "pause", lambda self, _seconds: None)
    adapter, _ = _tracked_adapter(transport_error)

    with pytest.raises(type(transport_error)):
        adapter.get_order_status("client-1")
