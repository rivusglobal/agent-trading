"""Vendor listing probes: the listing date is the vendor's, a vendor miss names its reason."""

from __future__ import annotations

import datetime as dt
import os
from types import SimpleNamespace
from typing import cast

import pytest

from rivus.adapters.okx.listing_metadata import OkxListingMetadata
from rivus.adapters.tencent.bars import AShareBarFetchSource
from rivus.adapters.tencent.listing_metadata import TencentListingMetadata
from rivus.adapters.tiingo.adapter import TiingoIexBarFetchSource
from rivus.adapters.tiingo.listing_metadata import TiingoListingMetadata
from rivus.core.market_data.catalog.listing_metadata import ListingProbeError
from rivus.core.market_data.fetch.errors import TransientVenueError, VenueRateLimitError

UTC = dt.timezone.utc


class _Response:
    def __init__(self, status_code=200, payload=None, content=b"", headers=None):
        self.status_code = status_code
        self.ok = status_code < 400
        self._payload = payload
        self.content = content
        self.text = ""
        self.headers = dict(headers or {})

    def json(self):
        return self._payload

    def raise_for_status(self):
        assert self.ok


class _Session:
    def __init__(self, *responses):
        self._responses = list(responses)
        self.urls = []
        self.params = []
        self.headers = []

    def get(self, url, **kwargs):
        self.urls.append(url)
        self.params.append(kwargs.get("params"))
        self.headers.append(kwargs.get("headers"))
        return self._responses.pop(0)


def _bar(day: str):
    return SimpleNamespace(timestamp=dt.datetime.fromisoformat(day).replace(tzinfo=UTC))


def test_tiingo_listing_date_is_the_vendor_start_date_not_the_first_probe_bar(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("POLYGON_KEY", "poly-k")
    meta = {
        "name": "Apple Inc",
        "exchangeCode": "NASDAQ",
        "startDate": "1980-12-12",
        "endDate": "2026-12-10",
    }
    session = _Session(
        _Response(payload=meta),
        _Response(payload={"results": {"events": []}}),
    )
    probe = TiingoListingMetadata("k", session=session)
    probe._bars = cast(
        TiingoIexBarFetchSource,
        SimpleNamespace(fetch_window=lambda *a: [_bar("2026-12-09"), _bar("2026-12-10")]),
    )

    result = probe.probe("AAPL")

    assert (result.name, result.listing_date, result.last_bar_date) == (
        "Apple Inc",
        dt.date(1980, 12, 12),
        dt.date(2026, 12, 10),
    )
    assert result.exchange == "Q"
    assert session.headers == [
        {"Authorization": "Token k"},
        {"Authorization": "Bearer poly-k"},
    ]


def test_tiingo_unknown_ticker_names_the_reason():
    probe = TiingoListingMetadata("k", session=_Session(_Response(status_code=404)))

    with pytest.raises(ListingProbeError, match="no ticker 'ZZZZ'"):
        probe.probe("ZZZZ")


def test_tiingo_ticker_without_a_recent_bar_is_refused():
    meta = {
        "name": "Gone Co",
        "exchangeCode": "NYSE",
        "startDate": "2001-01-02",
        "endDate": "2020-01-01",
    }
    probe = TiingoListingMetadata("k", session=_Session(_Response(payload=meta)))
    probe._bars = cast(TiingoIexBarFetchSource, SimpleNamespace(fetch_window=lambda *a: []))

    with pytest.raises(ListingProbeError, match="no daily bar"):
        probe.probe("GONE")


def test_okx_listing_date_is_the_list_time_in_utc():
    list_time = int(dt.datetime(2023, 5, 4, 12, tzinfo=UTC).timestamp() * 1000)
    newest, older = (
        int(dt.datetime(2026, 12, day, tzinfo=UTC).timestamp() * 1000) for day in (10, 9)
    )
    session = _Session(
        _Response(payload={"code": "0", "data": [{"state": "live", "listTime": str(list_time)}]}),
        _Response(
            payload={
                "code": "0",
                "data": [[str(newest), "1", "2", "0.5", "1"], [str(older), "1", "2", "0.5", "1"]],
            }
        ),
    )

    result = OkxListingMetadata(session).probe("PEPE-USDT-SWAP")

    assert (result.name, result.listing_date, result.last_bar_date) == (
        "PEPE/USDT perpetual swap",
        dt.date(2023, 5, 4),
        dt.date(2026, 12, 10),
    )
    assert result.exchange == "OKX"
    assert session.params[1] == {"instId": "PEPE-USDT-SWAP", "bar": "1D", "limit": "3"}


def test_okx_unknown_swap_is_refused_before_any_candle_request():
    session = _Session(_Response(payload={"code": "0", "data": []}))

    with pytest.raises(ListingProbeError, match="no live swap"):
        OkxListingMetadata(session).probe("NOPE-USDT-SWAP")


def test_tencent_listing_date_is_the_first_daily_bar_of_the_first_month():
    quote = ('v_sh600519="1~贵州茅台~600519' + "~1" * 40 + '";').encode("gbk")
    probe = TencentListingMetadata(session=_Session(_Response(content=quote)))
    calls = []
    starts = []
    ends = []

    def fetch_window(instrument_id, start, end, frequency):
        calls.append(frequency)
        starts.append(start)
        ends.append(end)
        return {
            ("1d", 0): [_bar("2026-12-03"), _bar("2026-12-10")],
            ("1M", 1): [_bar("2001-08-31"), _bar("2001-09-28")],
            ("1d", 2): [_bar("2001-08-27"), _bar("2001-08-28")],
        }[(frequency, len(calls) - 1)]

    probe._bars = cast(AShareBarFetchSource, SimpleNamespace(fetch_window=fetch_window))

    result = probe.probe("600519.SH")

    assert result.name == "贵州茅台"
    assert result.delisting_date is None
    assert result.listing_date == dt.date(2001, 8, 27)
    assert result.last_bar_date == dt.date(2026, 12, 10)
    assert result.exchange == "SH"
    assert ends[0] - starts[0] == dt.timedelta(days=14)
    assert starts[2] == dt.datetime(2001, 8, 1, tzinfo=UTC)
    assert ends[2] == dt.datetime(2001, 9, 1, tzinfo=UTC)


def test_fetch_instrument_ids_carry_the_vendor_prefix():
    assert TiingoListingMetadata("k").fetch_instrument_id("AAPL") == "tiingo_iex:AAPL"
    assert OkxListingMetadata().fetch_instrument_id("PEPE-USDT-SWAP") == "okx_perp:PEPE-USDT-SWAP"
    assert TencentListingMetadata().fetch_instrument_id("600519.SH").endswith(":600519.SH")


def test_tiingo_missing_start_date_is_refused():
    meta = {"name": "No Start", "exchangeCode": "NYSE", "startDate": None}
    probe = TiingoListingMetadata("k", session=_Session(_Response(payload=meta)))

    with pytest.raises(ListingProbeError, match="no start date"):
        probe.probe("NOST")


def test_okx_symbol_without_swap_suffix_is_refused():
    with pytest.raises(ListingProbeError, match="must end in"):
        OkxListingMetadata(_Session()).probe("PEPE-USDT")


def test_okx_non_live_swap_is_refused():
    session = _Session(
        _Response(payload={"code": "0", "data": [{"state": "suspend", "listTime": "0"}]})
    )

    with pytest.raises(ListingProbeError, match="no live swap"):
        OkxListingMetadata(session).probe("OLD-USDT-SWAP")


def test_okx_error_code_is_refused_with_vendor_message():
    session = _Session(_Response(payload={"code": "51001", "msg": "Instrument ID error"}))

    with pytest.raises(ListingProbeError, match="51001 Instrument ID error"):
        OkxListingMetadata(session).probe("BAD-USDT-SWAP")


def test_okx_live_swap_without_a_candle_is_refused():
    session = _Session(
        _Response(payload={"code": "0", "data": [{"state": "live", "listTime": "0"}]}),
        _Response(payload={"code": "0", "data": []}),
    )

    with pytest.raises(ListingProbeError, match="no daily candle"):
        OkxListingMetadata(session).probe("NEW-USDT-SWAP")


def test_tencent_symbol_without_exchange_suffix_is_refused():
    with pytest.raises(ListingProbeError) as refused:
        TencentListingMetadata(session=_Session()).probe("600519")

    assert refused.value.__cause__ is not None


def test_tencent_missing_quote_is_refused():
    probe = TencentListingMetadata(session=_Session(_Response(content=b"v_pv_none_match=1;")))

    with pytest.raises(ListingProbeError, match="no quote") as refused:
        probe.probe("600519.SH")

    assert refused.value.__cause__ is not None


def test_tencent_suspended_stock_without_a_recent_bar_is_refused():
    quote = ('v_sh600519="1~贵州茅台~600519' + "~1" * 40 + '";').encode("gbk")
    probe = TencentListingMetadata(session=_Session(_Response(content=quote)))
    probe._bars = cast(AShareBarFetchSource, SimpleNamespace(fetch_window=lambda *a: []))

    with pytest.raises(ListingProbeError, match="no daily bar"):
        probe.probe("600519.SH")


@pytest.mark.parametrize(
    ("exchange_code", "expected_seed_code"),
    [("NYSE ARCA", "P"), ("NYSE AMERICAN", "A"), ("BATS", "Z")],
)
def test_tiingo_primary_etf_exchanges_map_to_seed_codes(
    exchange_code: str, expected_seed_code: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLYGON_KEY", "poly-k")
    meta = {
        "name": "Schwab US Dividend Equity ETF",
        "exchangeCode": exchange_code,
        "startDate": "2011-10-20",
        "endDate": "2026-12-23",
    }
    probe = TiingoListingMetadata(
        "k",
        session=_Session(
            _Response(payload=meta),
            _Response(payload={"results": {"events": []}}),
        ),
    )
    probe._bars = cast(
        TiingoIexBarFetchSource,
        SimpleNamespace(fetch_window=lambda *a: [_bar("2026-12-23")]),
    )

    result = probe.probe("SCHD")

    assert result.exchange == expected_seed_code
    assert result.listing_date == dt.date(2011, 10, 20)


def test_tiingo_renamed_ticker_uses_polygon_rename_date_not_predecessor_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POLYGON_KEY", "poly-k")
    meta = {
        "name": "Meta Platforms Inc",
        "exchangeCode": "NASDAQ",
        "startDate": "2012-05-18",
        "endDate": "2026-12-23",
    }
    session = _Session(
        _Response(payload=meta),
        _Response(
            payload={
                "results": {
                    "events": [
                        {"date": "2012-05-18", "ticker_change": {"ticker": "FB"}},
                        {"date": "2022-06-09", "ticker_change": {"ticker": "META"}},
                    ]
                }
            }
        ),
    )
    probe = TiingoListingMetadata("k", session=session)
    probe._bars = cast(
        TiingoIexBarFetchSource,
        SimpleNamespace(fetch_window=lambda *a: [_bar("2026-12-23")]),
    )

    result = probe.probe("META")

    assert result.listing_date == dt.date(2022, 6, 9)
    assert result.listing_date != dt.date(2012, 5, 18)


def test_tiingo_listing_probe_refuses_when_rename_detection_key_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("POLYGON_KEY", raising=False)
    monkeypatch.delenv("MASSIVE_KEY", raising=False)
    meta = {
        "name": "Meta Platforms Inc",
        "exchangeCode": "NASDAQ",
        "startDate": "2012-05-18",
        "endDate": "2026-12-23",
    }
    probe = TiingoListingMetadata("k", session=_Session(_Response(payload=meta)))
    probe._bars = cast(
        TiingoIexBarFetchSource,
        SimpleNamespace(fetch_window=lambda *a: [_bar("2026-12-23")]),
    )

    with pytest.raises(ListingProbeError, match="POLYGON_KEY"):
        probe.probe("META")


def test_tiingo_exchange_without_a_seed_code_is_refused():
    meta = {"name": "Odd Co", "exchangeCode": "PINK", "startDate": "2001-01-02", "endDate": None}
    probe = TiingoListingMetadata("k", session=_Session(_Response(payload=meta)))

    with pytest.raises(ListingProbeError, match="no seed exchange code"):
        probe.probe("ODD")


@pytest.mark.parametrize(
    ("raw_symbol", "expected_polygon_ticker", "old_ticker", "rename_day"),
    [
        ("meta", "META", "FB", dt.date(2022, 6, 9)),
        ("NEW-B", "NEW.B", "OLD.B", dt.date(2024, 6, 3)),
    ],
)
def test_tiingo_rename_detection_normalizes_lowercase_and_hyphen_tickers(
    raw_symbol: str,
    expected_polygon_ticker: str,
    old_ticker: str,
    rename_day: dt.date,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("POLYGON_KEY", raising=False)
    monkeypatch.delenv("MASSIVE_KEY", raising=False)
    meta = {
        "name": "Renamed Co",
        "exchangeCode": "NASDAQ",
        "startDate": "2010-01-04",
        "endDate": "2026-12-23",
    }
    session = _Session(
        _Response(payload=meta),
        _Response(
            payload={
                "results": {
                    "events": [
                        {"date": "2010-01-04", "ticker_change": {"ticker": old_ticker}},
                        {
                            "date": rename_day.isoformat(),
                            "ticker_change": {"ticker": expected_polygon_ticker},
                        },
                    ]
                }
            }
        ),
    )
    probe = TiingoListingMetadata("k", session=session, polygon_api_key="explicit-poly-k")
    probe._bars = cast(
        TiingoIexBarFetchSource,
        SimpleNamespace(fetch_window=lambda *a: [_bar("2026-12-23")]),
    )

    result = probe.probe(raw_symbol)

    assert result.listing_date == rename_day
    assert session.urls[1] == (
        f"https://api.polygon.io/vX/reference/tickers/{expected_polygon_ticker}/events"
    )
    assert session.headers[1] == {"Authorization": "Bearer explicit-poly-k"}
    assert "POLYGON_KEY" not in os.environ
    assert "MASSIVE_KEY" not in os.environ


def test_tiingo_polygon_rate_limit_and_server_error_raise_typed_transient_faults() -> None:
    meta = {
        "name": "Meta Platforms Inc",
        "exchangeCode": "NASDAQ",
        "startDate": "2012-05-18",
        "endDate": "2026-12-23",
    }
    rate_limited = TiingoListingMetadata(
        "k",
        session=_Session(
            _Response(payload=meta),
            _Response(status_code=429, headers={"Retry-After": "12"}),
        ),
        polygon_api_key="explicit-poly-k",
    )
    rate_limited._bars = cast(
        TiingoIexBarFetchSource,
        SimpleNamespace(fetch_window=lambda *a: [_bar("2026-12-23")]),
    )
    with pytest.raises(VenueRateLimitError) as rl_exc:
        rate_limited.probe("META")
    assert rl_exc.value.http_status == 429
    assert rl_exc.value.retry_after_seconds == 12.0

    server_err = TiingoListingMetadata(
        "k",
        session=_Session(
            _Response(payload=meta),
            _Response(status_code=503),
        ),
        polygon_api_key="explicit-poly-k",
    )
    server_err._bars = cast(
        TiingoIexBarFetchSource,
        SimpleNamespace(fetch_window=lambda *a: [_bar("2026-12-23")]),
    )
    with pytest.raises(TransientVenueError) as se_exc:
        server_err.probe("META")
    assert se_exc.value.http_status == 503
