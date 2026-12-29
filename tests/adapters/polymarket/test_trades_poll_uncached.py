"""The venue caches an identical /trades URL for 300 s, which delayed live bars by minutes."""

from __future__ import annotations

import asyncio
from typing import Any

from rivus.adapters.polymarket.market_data.client import PolymarketDataClient

_NOW = 1772903000
# Envelope and row fields of the Data API v2; every value is made up.
_ROW = {
    "side": "BUY",
    "token_id": "111",
    "condition_id": "0xc",
    "size": 100.0,
    "price": 0.9,
    "timestamp": _NOW - 3,
    "transaction_hash": "0xabc",
    "proxy_wallet": "0x1111111111111111111111111111111111111111",
    "outcome_index": 0,
}


class _Response:
    status_code = 200
    headers: dict[str, str] = {}

    def raise_for_status(self) -> None:
        return None

    def json(self) -> object:
        return {"data": [_ROW], "pagination": {"has_more": False, "next_cursor": None}}


class _Session:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def get(self, url: str, params: dict[str, Any], timeout: float) -> _Response:
        self.sent.append(dict(params))
        return _Response()


def test_two_polls_of_one_window_send_different_urls_with_the_same_filters() -> None:
    client = PolymarketDataClient(clock=lambda: _NOW)
    session = _Session()
    client._session = session

    polls = [asyncio.run(client.get_trades("0xc", "111", _NOW - 300, _NOW)) for _ in range(2)]

    first, second = session.sent
    assert first.pop("_") != second.pop("_")
    assert first == second == {"condition": "0xc", "taker_only": "true", "limit": 1000}
    assert [float(t.price) for t in polls[0]] == [0.9]
