"""A-share multiplicative total-return bar adapter tests (Tencent raw + Sina hfq.js)."""

from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace

import pytest
from numpy.testing import assert_allclose

from rivus.adapters.tencent import bars
from rivus.adapters.tencent.bars import (
    ASHARE_FACTOR_URL_TEMPLATE,
    AShareBarFetchSource,
    AshareHistoryPayloadError,
    PacedSession,
    _bar_from_qfq_row,
)
from rivus.core.market_data.bars.ashare_volume_rebase import RequestBudgetExhaustedError
from rivus.core.market_data.fetch.errors import VenueRateLimitError

_INSTRUMENT = "ashare_equity:600519.SH"
_UTC = dt.timezone.utc


def _rows(first: dt.date, count: int) -> list[list[str]]:
    return [
        [(first + dt.timedelta(days=n)).isoformat(), "10", "10", "10", "10", "1"]
        for n in range(count)
    ]


def _stock_hfq_js(code: str, events: list[tuple[str, float]]) -> str:
    data = [{"d": d, "f": f"{f:.16f}"} for d, f in events]
    return f"var {code}hfq={json.dumps({'total': len(data), 'data': data})}\n/* sig */"


def _etf_hfq_js(code: str, events: list[tuple[str, float, float]]) -> str:
    data = [{"d": d, "f": "1", "s": f"{s:.16f}", "u": f"{u:.16f}"} for d, s, u in events]
    return f"var {code}hfq={json.dumps({'total': len(data), 'data': data})}\n/* sig */"


def _session(
    rows_by_request: list[list[list[str]]],
    *,
    code: str = "sh600519",
    factor_js: str | None = None,
) -> SimpleNamespace:
    answers = iter(rows_by_request)
    hfq_text = factor_js or _stock_hfq_js(code, [("1900-01-01", 1.0)])

    def get(
        url: str, params: dict[str, str] | None = None, timeout: float = 0.0
    ) -> SimpleNamespace:
        del timeout
        if "hfq.js" in url:
            return SimpleNamespace(status_code=200, ok=True, text=hfq_text, headers={})
        assert params is not None
        parts = params["param"].split(",")
        assert len(parts) == 6 and parts[5] == "", f"expected 6-field param: {params['param']!r}"
        payload = {"data": {code: {"day": next(answers)}}}
        return SimpleNamespace(status_code=200, ok=True, text="", headers={}, json=lambda: payload)

    return SimpleNamespace(get=get)


def test_a_long_window_is_requested_in_spans_the_vendor_cap_cannot_truncate() -> None:
    start = dt.datetime(1997, 9, 24, tzinfo=_UTC)
    end = dt.datetime(2026, 12, 9, tzinfo=_UTC)

    spans = bars._request_spans(start, end)

    assert spans[0][0] == start and spans[-1][1] == end
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))
    for first, last in spans:
        sessions_at_most = (last - first).days  # every calendar day, a bound on sessions
        assert sessions_at_most < bars.ASHARE_VENDOR_ROW_CAP * 1.5
        assert (last - first).days * 5 / 7 < bars.ASHARE_VENDOR_ROW_CAP


def test_a_response_at_the_vendor_cap_is_refused_not_stored_short() -> None:
    capped = _rows(dt.date(2003, 7, 16), bars.ASHARE_VENDOR_ROW_CAP)
    source = AShareBarFetchSource(_session([capped]))

    with pytest.raises(AshareHistoryPayloadError, match="oldest rows were dropped"):
        source.fetch_window(
            _INSTRUMENT,
            dt.datetime(2003, 1, 1, tzinfo=_UTC),
            dt.datetime(2003, 12, 31, tzinfo=_UTC),
            "1d",
        )


def test_a_response_under_the_cap_is_returned_whole() -> None:
    source = AShareBarFetchSource(_session([_rows(dt.date(2003, 1, 2), 200)]))

    got = source.fetch_window(
        _INSTRUMENT,
        dt.datetime(2003, 1, 1, tzinfo=_UTC),
        dt.datetime(2003, 12, 31, tzinfo=_UTC),
        "1d",
    )

    assert len(got) == 200
    assert got[0].timestamp.date() == dt.date(2003, 1, 2)


def _volume_session(code: str, volume: str) -> SimpleNamespace:
    payload = {"data": {code: {"day": [["2026-12-11", "10", "10", "10", "10", volume]]}}}
    hfq_text = _stock_hfq_js(code, [("1900-01-01", 1.0)])

    def get(
        url: str, params: dict[str, str] | None = None, timeout: float = 0.0
    ) -> SimpleNamespace:
        del params, timeout
        if "hfq.js" in url:
            return SimpleNamespace(status_code=200, ok=True, text=hfq_text, headers={})
        return SimpleNamespace(status_code=200, ok=True, text="", headers={}, json=lambda: payload)

    return SimpleNamespace(get=get)


@pytest.mark.parametrize(
    ("instrument", "tencent_code", "vendor_volume", "shares"),
    [
        ("ashare_equity:600519.SH", "sh600519", "49000.000", 4_900_000.0),
        ("ashare_equity:000001.SZ", "sz000001", "1700000.000", 170_000_000.0),
        ("ashare_equity:300750.SZ", "sz300750", "550000.000", 55_000_000.0),
        ("ashare_equity:510300.SH", "sh510300", "10900000.000", 1_090_000_000.0),
        ("ashare_equity:159915.SZ", "sz159915", "62000000.000", 6_200_000_000.0),
        ("ashare_equity:688981.SH", "sh688981", "64000000.000", 64_000_000.0),
    ],
)
def test_volume_is_stored_in_shares_whatever_unit_the_board_reports(
    instrument: str, tencent_code: str, vendor_volume: str, shares: float
) -> None:
    source = AShareBarFetchSource(_volume_session(tencent_code, vendor_volume))

    (bar,) = source.fetch_window(
        instrument,
        dt.datetime(2026, 12, 11, tzinfo=_UTC),
        dt.datetime(2026, 12, 12, tzinfo=_UTC),
        "1d",
    )

    assert bar.volume == shares


def _quote_text(code: str, bid_size: str, ask_size: str) -> bytes:
    fields = [""] * 40
    fields[9], fields[10], fields[19], fields[20] = "4.067", bid_size, "4.068", ask_size
    fields[30] = "20261211161456"
    return f'v_{code}="{"~".join(fields)}";\n'.encode("gbk")


@pytest.mark.parametrize("code", ["sh510300", "sh688981"])
def test_quote_sizes_are_in_shares_on_every_board(code: str) -> None:
    session = SimpleNamespace(
        get=lambda url, timeout: SimpleNamespace(
            status_code=200, ok=True, text="", content=_quote_text(code, "114", "45")
        )
    )
    instrument = f"ashare_equity:{code[2:]}.SH"

    quote = bars.AShareQuoteProvider(session).get_latest_quote(instrument)

    assert (quote.bid_size, quote.ask_size) == (11_400, 4_500)


def test_an_empty_span_in_the_middle_never_ends_the_history() -> None:
    empty: list[list[str]] = []
    first, last = _rows(dt.date(2008, 1, 2), 300), _rows(dt.date(2011, 1, 4), 300)
    source = AShareBarFetchSource(_session([first, empty, last]))

    got = source.fetch_window(
        _INSTRUMENT,
        dt.datetime(2008, 1, 1, tzinfo=_UTC),
        dt.datetime(2012, 6, 1, tzinfo=_UTC),
        "1d",
    )

    assert len(got) == 600
    assert got[0].timestamp.date() == dt.date(2008, 1, 2)
    assert got[-1].timestamp.date() == dt.date(2011, 1, 4) + dt.timedelta(days=299)


@pytest.mark.parametrize(
    "body",
    [
        '<script>location.href="https://waf.tencent.com/501page.html"</script>',
        '<script>location.href="https://WAF.TENCENT.COM/block"</script>',
        "501 Not Implemented",
    ],
)
def test_http_501_firewall_block_raises_venue_rate_limit_error(body: str) -> None:
    session = SimpleNamespace(
        get=lambda url, params, timeout: SimpleNamespace(
            status_code=501, ok=False, text=body, headers={}
        )
    )
    source = AShareBarFetchSource(session)

    with pytest.raises(VenueRateLimitError, match="blocked by the Tencent firewall") as exc_info:
        source.fetch_window(
            _INSTRUMENT,
            dt.datetime(2015, 1, 1, tzinfo=_UTC),
            dt.datetime(2019, 7, 1, tzinfo=_UTC),
            "1d",
        )

    assert exc_info.value.http_status == 501


def test_2015_to_2019_daily_window_chunks_under_640_cap_and_dedupes_edge_dates() -> None:
    start = dt.datetime(2015, 1, 1, tzinfo=_UTC)
    end = dt.datetime(2019, 7, 1, tzinfo=_UTC)
    spans = bars._request_spans(start, end)
    assert len(spans) == 3

    seen_params: list[str] = []
    seen_factor_urls: list[str] = []
    chunk_rows = [
        [
            ["2015-01-05", "10.0", "10.5", "10.8", "9.9", "1000.0"],
            ["2017-03-10", "20.0", "20.5", "20.8", "19.9", "2000.0"],
        ],
        [
            ["2017-03-10", "20.0", "20.6", "20.9", "19.9", "2100.0"],
            ["2019-05-17", "30.0", "30.5", "30.8", "29.9", "3000.0"],
        ],
        [
            ["2019-06-28", "31.0", "31.5", "31.8", "30.9", "3100.0"],
            ["2019-07-01", "32.0", "32.5", "32.8", "31.9", "3200.0"],
        ],
    ]
    answers = iter(chunk_rows)
    hfq_text = _stock_hfq_js("sh600519", [("1900-01-01", 1.0)])

    def _get(
        url: str, params: dict[str, str] | None = None, timeout: float = 0.0
    ) -> SimpleNamespace:
        del timeout
        if "hfq.js" in url:
            seen_factor_urls.append(url)
            return SimpleNamespace(status_code=200, ok=True, text=hfq_text, headers={})
        assert params is not None
        seen_params.append(params["param"])
        payload = {"data": {"sh600519": {"day": next(answers)}}}
        return SimpleNamespace(status_code=200, ok=True, text="", headers={}, json=lambda: payload)

    got = AShareBarFetchSource(SimpleNamespace(get=_get)).fetch_window(
        _INSTRUMENT, start, end, "1d"
    )

    assert len(seen_params) == 3
    assert all(p.endswith(f",{bars.ASHARE_HISTORY_COUNT},") for p in seen_params)
    assert all(len(p.split(",")) == 6 for p in seen_params)
    assert seen_factor_urls == [ASHARE_FACTOR_URL_TEMPLATE.format(code="sh600519")]
    assert [b.timestamp.date() for b in got] == [
        dt.date(2015, 1, 5),
        dt.date(2017, 3, 10),
        dt.date(2019, 5, 17),
        dt.date(2019, 6, 28),
    ]
    assert got[1].close == pytest.approx(20.6)
    assert got[0].volume == pytest.approx(100_000.0)


def test_multiplicative_qfq_exact_returns_on_600519_ex_and_non_ex_dates_and_latest_raw() -> None:
    """Non-ex-date equals raw return, the ex-date (dividend 4.0 and split 1.1) equals the exact
    total return, and the latest bar equals the raw price. Prices and factors are made up."""
    raw_rows = [
        ["2015-05-04", "205.000", "200.000", "206.000", "198.000", "50000.0"],
        ["2015-05-05", "200.000", "190.000", "201.000", "189.000", "60000.0"],
        ["2015-07-16", "198.000", "200.000", "202.000", "196.000", "45000.0"],
        ["2015-07-17", "178.000", "180.000", "182.000", "176.000", "56000.0"],
        ["2026-12-11", "1000.000", "1010.000", "1020.000", "990.000", "30000.0"],
    ]
    hfq_events = [
        ("2026-06-26", 8.0),
        ("2015-07-17", 6.0 * 1.1 * 200.0 / 196.0),
        ("2014-06-25", 6.0),
        ("1900-01-01", 1.0),
    ]
    # Single chunk mock for targeted dates
    source = AShareBarFetchSource(
        _session([raw_rows], code="sh600519", factor_js=_stock_hfq_js("sh600519", hfq_events))
    )
    # Use a single-span helper via monkeypatch-free short range or verify via scaling directly:
    got = source.fetch_window(
        "ashare_equity:600519.SH",
        dt.datetime(2015, 5, 1, tzinfo=_UTC),
        dt.datetime(2015, 7, 20, tzinfo=_UTC),
        "1d",
    )
    by_day = {b.timestamp.date(): b for b in got}
    # 1. Non-ex-date return matches raw return to machine precision (zero additive drift).
    raw_non_ex = 190.0 / 200.0 - 1.0
    adj_non_ex = by_day[dt.date(2015, 5, 5)].close / by_day[dt.date(2015, 5, 4)].close - 1.0
    assert_allclose(adj_non_ex, raw_non_ex, rtol=1e-12, atol=1e-14)
    # 2. Ex-dividend/split date (D=4.0, split=1.1) matches exact total return.
    expected_ex_tr = (180.0 * 1.1) / (200.0 - 4.0) - 1.0
    adj_ex_tr = by_day[dt.date(2015, 7, 17)].close / by_day[dt.date(2015, 7, 16)].close - 1.0
    assert_allclose(adj_ex_tr, expected_ex_tr, rtol=1e-9, atol=1e-11)
    # 3. Every price strictly positive and OHLC ordering preserved; scaled historical bars record
    #    their multiplicative price_scale_factor while keeping volume in raw shares.
    for bar in got:
        assert bar.open > 0 and bar.high > 0 and bar.low > 0 and bar.close > 0
        assert bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high
    assert by_day[dt.date(2015, 5, 4)].price_scale_factor == pytest.approx(6.0 / 8.0)
    assert by_day[dt.date(2015, 5, 4)].volume == pytest.approx(5_000_000.0)
    assert by_day[dt.date(2015, 7, 17)].price_scale_factor == pytest.approx(
        (6.0 * 1.1 * 200.0 / 196.0) / 8.0
    )

    # 4. Latest bar after newest ex-date equals raw price identically (multiplier == 1.0).
    latest_source = AShareBarFetchSource(
        _session([raw_rows[-1:]], code="sh600519", factor_js=_stock_hfq_js("sh600519", hfq_events))
    )
    (latest_bar,) = latest_source.fetch_window(
        "ashare_equity:600519.SH",
        dt.datetime(2026, 12, 11, tzinfo=_UTC),
        dt.datetime(2026, 12, 12, tzinfo=_UTC),
        "1d",
    )
    assert (latest_bar.open, latest_bar.high, latest_bar.low, latest_bar.close) == (
        1000.0,
        1020.0,
        990.0,
        1010.0,
    )
    assert latest_bar.price_scale_factor is None


def test_multiplicative_qfq_fixes_000408_negative_prices_and_zero_drift() -> None:
    """Additive qfq can drive an old price negative and drifts; multiplicative adjustment stays
    >0 with 0 drift."""
    raw_rows = [
        ["2020-09-02", "10.000", "10.200", "10.400", "9.900", "50000.0"],
        ["2020-09-15", "9.600", "9.500", "9.700", "9.400", "40000.0"],
        ["2020-09-16", "9.400", "9.200", "9.500", "9.100", "42000.0"],
    ]
    hfq_events = [
        ("2026-09-04", 7.5),
        ("2020-01-01", 6.0),
        ("1900-01-01", 1.0),
    ]
    source = AShareBarFetchSource(
        _session([raw_rows], code="sz000408", factor_js=_stock_hfq_js("sz000408", hfq_events))
    )
    got = source.fetch_window(
        "ashare_equity:000408.SZ",
        dt.datetime(2020, 9, 1, tzinfo=_UTC),
        dt.datetime(2020, 9, 20, tzinfo=_UTC),
        "1d",
    )
    by_day = {b.timestamp.date(): b for b in got}
    assert by_day[dt.date(2020, 9, 2)].close > 6.0
    raw_ret = 9.2 / 9.5 - 1.0
    adj_ret = by_day[dt.date(2020, 9, 16)].close / by_day[dt.date(2020, 9, 15)].close - 1.0
    assert_allclose(adj_ret, raw_ret, rtol=1e-12, atol=1e-14)


def test_etf_multiplicative_adjustment_handles_cash_dividends_and_splits() -> None:
    """sh510300 (dividends) and sh510500 (split + post-window dividends) produce exact
    multiplicative total returns."""
    # In-window dividend: sh510300 on 2026-01-19 (D = 0.600 - 0.500 = 0.1).
    etf_rows = [
        ["2026-01-15", "4.000", "4.020", "4.030", "3.990", "10000.0"],
        ["2026-01-16", "4.050", "4.000", "4.060", "3.980", "12000.0"],
        ["2026-01-19", "3.900", "3.910", "3.950", "3.880", "11000.0"],
    ]
    etf_hfq = _etf_hfq_js(
        "sh510300",
        [
            ("2026-01-19", 1.0, 0.600),
            ("2025-06-18", 1.0, 0.500),
            ("1900-01-01", 1.0, 0.0),
        ],
    )
    source = AShareBarFetchSource(_session([etf_rows], code="sh510300", factor_js=etf_hfq))
    got = source.fetch_window(
        "ashare_equity:510300.SH",
        dt.datetime(2026, 1, 15, tzinfo=_UTC),
        dt.datetime(2026, 1, 20, tzinfo=_UTC),
        "1d",
    )
    by_day = {b.timestamp.date(): b for b in got}
    # Non-ex-date 15->16 exact raw return.
    assert_allclose(
        by_day[dt.date(2026, 1, 16)].close / by_day[dt.date(2026, 1, 15)].close - 1.0,
        4.000 / 4.020 - 1.0,
        rtol=1e-12,
    )
    # Ex-date 16->19 exact dividend-reinvested return: 3.91 / (4.0 - 0.1) - 1.
    assert_allclose(
        by_day[dt.date(2026, 1, 19)].close / by_day[dt.date(2026, 1, 16)].close - 1.0,
        3.910 / (4.000 - 0.1) - 1.0,
        rtol=1e-12,
    )
    # Latest post-ex bar matches raw identically.
    assert by_day[dt.date(2026, 1, 19)].close == pytest.approx(3.910)

    # Post-window dividend + split (sh510500): window 2022-08-25..2022-08-30 crosses split
    # 0.5 -> 0.6 (1.2x), with later dividend on 2024-05-17 (D=0.1).
    split_rows = [
        ["2022-08-25", "7.000", "7.100", "7.200", "6.900", "10000.0"],
        ["2022-08-29", "6.000", "6.100", "6.200", "5.900", "12000.0"],
    ]
    pre_ex_div_rows = [
        ["2024-05-16", "5.100", "5.000", "5.200", "4.900", "10000.0"],
    ]
    hfq_500 = _etf_hfq_js(
        "sh510500",
        [
            ("2024-05-17", 0.6, 0.1),
            ("2022-08-26", 0.6, 0.0),
            ("2015-04-15", 0.5, 0.0),
            ("1900-01-01", 1.0, 0.0),
        ],
    )
    source_500 = AShareBarFetchSource(
        _session([split_rows, pre_ex_div_rows], code="sh510500", factor_js=hfq_500)
    )
    got_500 = source_500.fetch_window(
        "ashare_equity:510500.SH",
        dt.datetime(2022, 8, 25, tzinfo=_UTC),
        dt.datetime(2022, 8, 30, tzinfo=_UTC),
        "1d",
    )
    split_ratio = 0.6 / 0.5
    div_ratio = 5.0 / (5.0 - 0.1)
    assert_allclose(got_500[1].close, 6.100 / div_ratio, rtol=1e-12)
    assert_allclose(got_500[0].close, 7.100 / (split_ratio * div_ratio), rtol=1e-12)


@pytest.mark.parametrize(
    "bad_row",
    [
        ["2020-09-02", "-0.053", "-1.163", "0.100", "-1.200", "100.0"],
        ["2020-09-02", "0.000", "1.000", "1.000", "0.000", "100.0"],
    ],
)
def test_non_positive_price_raises_loudly_and_is_never_silently_skipped(
    bad_row: list[str],
) -> None:
    good_row = ["2020-09-03", "8.100", "8.200", "8.300", "8.000", "100.0"]
    source = AShareBarFetchSource(_session([[bad_row, good_row]], code="sz000408"))

    with pytest.raises(AshareHistoryPayloadError, match="non-positive OHLC price"):
        source.fetch_window(
            "ashare_equity:000408.SZ",
            dt.datetime(2020, 9, 1, tzinfo=_UTC),
            dt.datetime(2020, 9, 5, tzinfo=_UTC),
            "1d",
        )
    with pytest.raises(AshareHistoryPayloadError, match="non-positive OHLC price"):
        _bar_from_qfq_row("ashare_equity:000408.SZ", bad_row)


def test_zero_adjustment_factor_payload_returns_unadjusted_raw_bars() -> None:
    """CDRs / new listings with zero corporate actions return explicit total=0, data=[]."""
    raw_rows = [
        ["2026-12-24", "35.170", "34.650", "35.250", "34.340", "8232588.000"],
        ["2026-12-25", "34.650", "35.430", "35.750", "34.370", "12173430.000"],
    ]
    zero_factor_js = 'var sh689009hfq={"total":0, "data":[]}\n/* sig */'
    source = AShareBarFetchSource(_session([raw_rows], code="sh689009", factor_js=zero_factor_js))

    got = source.fetch_window(
        "ashare_equity:689009.SH",
        dt.datetime(2026, 12, 24, tzinfo=_UTC),
        dt.datetime(2026, 12, 26, tzinfo=_UTC),
        "1d",
    )

    assert [b.timestamp.date() for b in got] == [dt.date(2026, 12, 24), dt.date(2026, 12, 25)]
    assert_allclose(
        [got[0].open, got[0].high, got[0].low, got[0].close, got[0].volume],
        [35.17, 35.25, 34.34, 34.65, 8_232_588.0],
        rtol=0.0,
        atol=1e-12,
    )
    assert_allclose(
        [got[1].open, got[1].high, got[1].low, got[1].close, got[1].volume],
        [34.65, 35.75, 34.37, 35.43, 12_173_430.0],
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "bad_factor_js",
    [
        'var sh600519hfq={"total":1,"data":[]}',
        'var sh600519hfq={"total":-1,"data":[]}',
        'var sh600519hfq={"total":false,"data":[]}',
        'var sh600519hfq={"total":"0","data":[]}',
        'var sh600519hfq={"data":[]}',
        'var sh600519hfq={"total":0}',
        'var sh689009hfq={"total":0,"data":[]}',
        "var sh600519hfq=",
        'var sh600519hfq={"total":0,"data":',
        "var sh600519hfq=[]",
        '<script>location.href="https://waf.tencent.com/501page.html"</script>',
        "<html><body>501 Not Implemented</body></html>",
        'var sh600519hfq={"total":1,"data":[{"d":"2026-06-26","f":"0.0"}]}',
        'var sh600519hfq={"total":1,"data":[{"d":"2026-06-26","f":"-1.5"}]}',
        "not a factor payload",
    ],
)
def test_invalid_or_empty_factor_payload_raises_instead_of_falling_back_to_raw(
    bad_factor_js: str,
) -> None:
    rows = [["2026-12-11", "1538.0", "1542.0", "1550.0", "1530.0", "30000.0"]]
    source = AShareBarFetchSource(_session([rows], code="sh600519", factor_js=bad_factor_js))

    with pytest.raises(AshareHistoryPayloadError):
        source.fetch_window(
            _INSTRUMENT,
            dt.datetime(2026, 12, 11, tzinfo=_UTC),
            dt.datetime(2026, 12, 12, tzinfo=_UTC),
            "1d",
        )


def test_paced_session_backs_off_on_501_and_enforces_request_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [0.0]
    slept: list[float] = []

    def _sleep(seconds: float) -> None:
        slept.append(seconds)
        clock[0] += seconds

    statuses = iter([501, 200, 200])
    monkeypatch.setattr(
        "requests.Session.get",
        lambda _self, _url, **_kw: SimpleNamespace(ok=next(statuses) < 400),
    )
    session = PacedSession(5.0, 3, sleep=_sleep, clock=lambda: clock[0])

    for _ in range(3):
        session.get("https://example.invalid")
    with pytest.raises(RequestBudgetExhaustedError):
        session.get("https://example.invalid")

    assert slept == [10.0, 8.0]


@pytest.mark.parametrize(
    ("frequency", "period"),
    [("1d", "day"), ("1w", "week"), ("1M", "month")],
)
def test_fqkline_param_sends_six_comma_fields_with_empty_fq_type_for_every_period(
    frequency: str, period: str
) -> None:
    seen: list[str] = []
    hfq_text = _stock_hfq_js("sz000001", [("1900-01-01", 1.0)])

    def _get(
        url: str, params: dict[str, str] | None = None, timeout: float = 0.0
    ) -> SimpleNamespace:
        del timeout
        if "hfq.js" in url:
            return SimpleNamespace(status_code=200, ok=True, text=hfq_text, headers={})
        assert params is not None
        seen.append(params["param"])
        payload = {
            "code": 0,
            "msg": "",
            "data": {"sz000001": {period: [["2024-01-05", "9.20", "9.30", "9.35", "9.15", "100"]]}},
        }
        return SimpleNamespace(status_code=200, ok=True, text="", headers={}, json=lambda: payload)

    got = AShareBarFetchSource(SimpleNamespace(get=_get)).fetch_window(
        "ashare_equity:000001.SZ",
        dt.datetime(2024, 1, 1, tzinfo=_UTC),
        dt.datetime(2024, 1, 10, tzinfo=_UTC),
        frequency,
    )

    assert len(got) == 1
    assert seen == [f"sz000001,{period},2024-01-01,2024-01-10,{bars.ASHARE_HISTORY_COUNT},"]


def test_nonzero_tencent_vendor_code_raises_payload_error() -> None:
    bad_payload = {"code": 1, "msg": "bad params", "data": {"sz000001": {"version": "16"}}}

    def _get(
        url: str, params: dict[str, str] | None = None, timeout: float = 0.0
    ) -> SimpleNamespace:
        del url, params, timeout
        return SimpleNamespace(
            status_code=200, ok=True, text="", headers={}, json=lambda: bad_payload
        )

    source = AShareBarFetchSource(SimpleNamespace(get=_get))
    with pytest.raises(AshareHistoryPayloadError, match="code=1.*bad params"):
        source.fetch_window(
            "ashare_equity:000001.SZ",
            dt.datetime(2024, 1, 1, tzinfo=_UTC),
            dt.datetime(2024, 1, 10, tzinfo=_UTC),
            "1d",
        )
