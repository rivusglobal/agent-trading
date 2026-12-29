"""URL-encoding and bounded pagination invariants for ``PolymarketClobClient``."""

from __future__ import annotations

import base64
from urllib.parse import quote

import pytest
from polymarket._internal.hmac import build_hmac_signature

from rivus.adapters.polymarket.trading import signing
from rivus.adapters.polymarket.trading.client import PolymarketClobClient
from rivus.adapters.polymarket.trading.constant import (
    CLOB_INITIAL_CURSOR,
    CLOB_MAX_LIST_PAGES,
    CLOB_OPEN_ORDERS_PATH,
    CLOB_ORDER_STATUS_PATH,
    POLYMARKET_TRADES_END_CURSOR,
)
from rivus.adapters.polymarket.trading.errors import PolymarketClobError
from rivus.core.trading.brokers.types import FunderSignatureType

_HOST = "https://clob.polymarket.com"
_KEY = "0x" + "11" * 32
_FUNDER = "0x" + "2" * 40
_SECRET = base64.urlsafe_b64encode(b"s" * 32).decode()


def _client() -> PolymarketClobClient:
    client = PolymarketClobClient(
        host=_HOST,
        key=_KEY,
        signature_type=FunderSignatureType.PROXY,
        funder=_FUNDER,
    )
    client.set_api_creds(signing.api_creds("api-key", _SECRET, "pass"))
    return client


@pytest.mark.parametrize(
    "order_id",
    [
        "ord/../../auth/api-keys",
        "../other",
        "ord?asset_id=1&next_cursor=MA==",
        "ord#fragment",
        "ord/sub?q=1#frag",
    ],
)
def test_get_order_percent_encodes_path_and_signs_exact_quoted_path(
    order_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client()
    sent: list[tuple[str, dict[str, str] | None]] = []

    def fake_get(
        endpoint: str,
        headers: dict[str, str] | None = None,
        params: dict[str, object] | None = None,
    ) -> dict[str, object]:
        sent.append((endpoint, headers))
        return {"id": order_id, "status": "LIVE"}

    monkeypatch.setattr(client, "_get", fake_get)
    monkeypatch.setattr(signing.time, "time", lambda: 1_798_000_000.0)

    try:
        result = client.get_order(order_id)
    finally:
        client.close()

    expected_path = f"{CLOB_ORDER_STATUS_PATH}{quote(order_id, safe='')}"
    expected_sig = build_hmac_signature(
        secret=_SECRET,
        timestamp=1_798_000_000,
        method="GET",
        path=expected_path,
        body=None,
    )
    assert result == {"id": order_id, "status": "LIVE"}
    assert len(sent) == 1
    endpoint, headers = sent[0]
    assert endpoint == f"{_HOST}{expected_path}"
    assert headers is not None
    assert headers["POLY_SIGNATURE"] == expected_sig


@pytest.mark.parametrize("bad_order_id", ["", "   ", ".", ".."])
def test_get_order_rejects_empty_or_dot_segment_order_ids(
    bad_order_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client()
    called = False

    def fail_if_called(*args: object, **kwargs: object) -> dict[str, object]:
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(client, "_get", fail_if_called)

    try:
        with pytest.raises(PolymarketClobError):
            client.get_order(bad_order_id)
    finally:
        client.close()
    assert not called


def test_all_pages_walks_multi_page_cursor_until_end_cursor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client()
    cursors: list[str] = []
    pages: dict[str, dict[str, object]] = {
        CLOB_INITIAL_CURSOR: {"data": [{"id": "o1"}, {"id": "o2"}], "next_cursor": "MQ=="},
        "MQ==": {"data": [{"id": "o3"}], "next_cursor": POLYMARKET_TRADES_END_CURSOR},
    }

    def fake_page(path: str, params: dict[str, object], cursor: str) -> dict[str, object]:
        assert path == CLOB_OPEN_ORDERS_PATH
        cursors.append(cursor)
        return pages[cursor]

    monkeypatch.setattr(client, "_page", fake_page)

    try:
        rows = client.get_open_orders()
    finally:
        client.close()

    assert cursors == [CLOB_INITIAL_CURSOR, "MQ=="]
    assert rows == [{"id": "o1"}, {"id": "o2"}, {"id": "o3"}]


@pytest.mark.parametrize(
    "bad_page",
    [
        {"next_cursor": POLYMARKET_TRADES_END_CURSOR},
        {"data": None, "next_cursor": POLYMARKET_TRADES_END_CURSOR},
        {"data": {"id": "not-a-list"}, "next_cursor": POLYMARKET_TRADES_END_CURSOR},
        {"data": "not-a-list", "next_cursor": POLYMARKET_TRADES_END_CURSOR},
    ],
)
def test_all_pages_rejects_missing_or_non_list_data(
    bad_page: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client()
    monkeypatch.setattr(client, "_page", lambda path, params, cursor: bad_page)

    try:
        with pytest.raises(PolymarketClobError, match="malformed"):
            client.get_open_orders()
    finally:
        client.close()


@pytest.mark.parametrize(
    "bad_page",
    [
        {"data": []},
        {"data": [], "next_cursor": None},
        {"data": [], "next_cursor": ""},
        {"data": [], "next_cursor": 123},
    ],
)
def test_all_pages_rejects_missing_or_invalid_next_cursor(
    bad_page: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client()
    monkeypatch.setattr(client, "_page", lambda path, params, cursor: bad_page)

    try:
        with pytest.raises(PolymarketClobError, match="malformed"):
            client.get_open_orders()
    finally:
        client.close()


@pytest.mark.parametrize(
    "sequence",
    [
        [{"data": [{"id": "o1"}], "next_cursor": CLOB_INITIAL_CURSOR}],
        [
            {"data": [{"id": "o1"}], "next_cursor": "MQ=="},
            {"data": [{"id": "o2"}], "next_cursor": "Mg=="},
            {"data": [{"id": "o3"}], "next_cursor": "MQ=="},
        ],
    ],
)
def test_all_pages_rejects_repeated_or_cyclic_cursor(
    sequence: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client()
    calls = 0

    def fake_page(path: str, params: dict[str, object], cursor: str) -> dict[str, object]:
        nonlocal calls
        page = sequence[calls]
        calls += 1
        return page

    monkeypatch.setattr(client, "_page", fake_page)

    try:
        with pytest.raises(PolymarketClobError, match="repeated"):
            client.get_open_orders()
    finally:
        client.close()
    assert calls == len(sequence)


def test_all_pages_enforces_page_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client()
    calls = 0

    def fake_page(path: str, params: dict[str, object], cursor: str) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return {"data": [{"id": f"o-{calls}"}], "next_cursor": f"cursor-{calls}"}

    monkeypatch.setattr(client, "_page", fake_page)

    try:
        with pytest.raises(PolymarketClobError, match=f"{CLOB_MAX_LIST_PAGES} pages"):
            client.get_open_orders()
    finally:
        client.close()
    assert calls == CLOB_MAX_LIST_PAGES
