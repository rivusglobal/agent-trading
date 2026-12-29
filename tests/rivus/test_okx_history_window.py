"""An OKX history request returns every bar of its window once, on the current share basis."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from rivus.adapters.okx import client as okx_client_module
from rivus.adapters.okx.client import OKXClient
from rivus.core.market_data.constant import PRICE_SPLITS_BY_SYMBOL
from rivus.core.market_data.history_seeder import HistorySeeder

_HOUR_MS = 3_600_000
_END = datetime(2026, 12, 1, tzinfo=timezone.utc)


class _Venue:
    """OKX candle endpoints: newest first, older than ``after``, at most one page."""

    def __init__(self, url: str, params: dict[str, str]) -> None:
        deep = url.endswith("/history-candles")
        page = min(int(params["limit"]), 100 if deep else 300)
        newest = (int(params["after"]) - 1) // _HOUR_MS * _HOUR_MS
        oldest_kept = 0 if deep else int(_END.timestamp() * 1000) - 1440 * _HOUR_MS
        self._rows = [
            [str(ts), "10", "10", "10", "10", "1", "1", "10", "1"]
            for ts in range(newest, newest - page * _HOUR_MS, -_HOUR_MS)
            if ts >= oldest_kept
        ]
        self.status_code = 200

    def json(self) -> dict[str, object]:
        return {"code": "0", "data": self._rows}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> OKXClient:
    monkeypatch.setattr(
        okx_client_module.requests, "get", lambda url, params, timeout: _Venue(url, params)
    )
    client = OKXClient()
    monkeypatch.setattr(client._history_candles_limiter, "wait", lambda: None)
    monkeypatch.setattr(client._rate_limiter, "wait", lambda: None)
    return client


@pytest.mark.parametrize("count", [1, 100, 299, 300, 365, 720, 2000])
def test_every_bar_asked_for_arrives_exactly_once(client: OKXClient, count: int) -> None:
    start = _END - count * timedelta(hours=1)
    bars = client.get_historical_bars("okx_spot:BTC-USDT", start, _END, "1h")

    # A bar belongs to the window its END falls in: the first opens one hour before ``start``.
    assert [bar.timestamp for bar in bars] == [
        start + (i - 1) * timedelta(hours=1) for i in range(count)
    ]


def test_warmup_is_on_the_share_basis_backtests_use(
    client: OKXClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    switch = datetime.now(timezone.utc) - timedelta(hours=5)
    monkeypatch.setitem(PRICE_SPLITS_BY_SYMBOL, "SPLITCO", ((switch, 8.0),))
    instrument = "okx_perp:SPLITCO-USDT-SWAP"

    seeded = HistorySeeder(client).seed([instrument], ["1h"], {"1h": 10})[instrument]["1h"]

    assert len(seeded) == 10
    ends_before = [bar.close for bar in seeded if bar.timestamp + timedelta(hours=1) <= switch]
    assert ends_before == [10 / 8] * len(ends_before) != []
    assert seeded[-1].close == 10.0
