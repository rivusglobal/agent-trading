"""Tiingo IEX 1h bars carry the split basis of the Tiingo daily bar of their day."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest
import requests

from rivus.adapters.tiingo import adapter
from rivus.adapters.tiingo.adapter import (
    TIINGO_INTRADAY_DAYS_PER_REQUEST,
    TiingoIexBarFetchSource,
)
from rivus.adapters.tiingo.constant import TIINGO_IEX_HISTORY_START
from rivus.core.market_data.bars.sources.us_equity_bar_source import TIINGO_PAID_PLAN_CONFIRMED


class _Response:
    ok = True
    status_code = 200

    def __init__(self, rows):
        self._rows = rows

    def json(self):
        return self._rows


class _Vendor:
    """Raw IEX hours and EOD days; IEX answers with only its newest 10,000 rows."""

    def __init__(self, daily, hourly):
        self._daily, self._hourly = daily, hourly
        self.iex_requests: list[tuple[str, str]] = []

    def get(self, url, *, params, headers, timeout):
        is_iex = "/iex/" in url
        if is_iex:
            self.iex_requests.append((params["startDate"], params["endDate"]))
        rows = self._hourly if is_iex else self._daily
        inside = [r for r in rows if params["startDate"] <= r["date"][:10] <= params["endDate"]]
        return _Response(inside[-10_000:] if is_iex else inside)


def _day(date, price, factor, *, split=1.0, volume=1_000_000):
    """An EOD row: ``factor`` is what the vendor's ``adjVolume`` says about that day."""
    return {
        "date": f"{date}T00:00:00.000Z",
        "open": price,
        "high": price,
        "low": price,
        "close": price,
        "volume": volume,
        "adjVolume": volume * factor,
        "splitFactor": split,
    }


def _hour(date, price, hour=15, volume=1000):
    return {
        "date": f"{date}T{hour}:00:00.000Z",
        "open": price,
        "high": price * 1.01,
        "low": price * 0.99,
        "close": price,
        "volume": volume,
    }


def _fetch(vendor, frequency, start, end):
    source = TiingoIexBarFetchSource(api_key="k", session=vendor)
    return source.fetch_window("tiingo_iex:X", start, end, frequency)


def _utc(*ymd):
    return datetime(*ymd).replace(tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("before", "after", "factor", "raw_before", "raw_after"),
    [
        # AAPL, 4-for-1 on 2020-08-31.
        ("2020-08-28", "2020-08-31", 4.0, 500.0, 125.0),
        # A 1-for-4 reverse split, as UNG had on 2024-01-24.
        ("2024-01-23", "2024-01-24", 0.25, 5.0, 20.0),
    ],
)
def test_hours_before_a_split_agree_with_the_daily_bar(
    before, after, factor, raw_before, raw_after
):
    vendor = _Vendor(
        daily=[_day(before, raw_before, factor), _day(after, raw_after, 1.0, split=factor)],
        hourly=[_hour(before, raw_before), _hour(after, raw_after)],
    )
    start = _utc(*map(int, before.split("-")))
    end = _utc(*map(int, after.split("-"))) + timedelta(days=1)

    hours = _fetch(vendor, "1h", start, end)
    days = _fetch(vendor, "1d", start, end)

    assert [b.close for b in hours] == pytest.approx([b.close for b in days])
    assert [b.close for b in hours] == pytest.approx([raw_before / factor, raw_after])
    assert hours[0].high == pytest.approx(raw_before * 1.01 / factor)
    assert [b.volume for b in hours] == pytest.approx([1000 * factor, 1000])
    assert [b.split_factor for b in hours] == pytest.approx([factor, 1.0])


def test_a_day_without_a_published_daily_bar_has_no_hours():
    vendor = _Vendor(
        daily=[_day("2026-12-21", 100.0, 1.0)],
        hourly=[_hour("2026-12-21", 100.0), _hour("2026-12-22", 25.0)],
    )

    hours = _fetch(vendor, "1h", _utc(2026, 12, 21), _utc(2026, 12, 23))

    assert [b.close for b in hours] == [100.0]


def test_a_window_longer_than_one_answer_is_returned_whole():
    assert TIINGO_PAID_PLAN_CONFIRMED is True
    dates = [(_utc(2018, 1, 1) + timedelta(days=i)).date().isoformat() for i in range(2000)]
    vendor = _Vendor(
        daily=[_day(d, 10.0, 1.0) for d in dates],
        hourly=[_hour(d, 10.0, hour=h) for d in dates for h in range(14, 21)],
    )

    hours = _fetch(vendor, "1h", _utc(2018, 1, 1), _utc(2023, 7, 1))

    stamps = [b.timestamp for b in hours]
    assert len(stamps) == 14_000 == len(set(stamps))
    max_days = TIINGO_INTRADAY_DAYS_PER_REQUEST["60min"]
    assert max_days == 1400
    assert len(vendor.iex_requests) == 2
    for start_s, end_s in vendor.iex_requests:
        span_days = (date.fromisoformat(end_s) - date.fromisoformat(start_s)).days + 1
        assert 1 <= span_days <= max_days


def test_full_history_from_2016_12_12_chunks_in_1400_day_spans_and_adjusts_splits():
    assert TIINGO_IEX_HISTORY_START == _utc(2016, 12, 12)
    end = _utc(2026, 12, 23)
    vendor = _Vendor(
        daily=[
            _day("2016-12-12", 400.0, 4.0),
            _day("2020-10-12", 120.0, 1.0, split=4.0),
            _day("2026-12-22", 250.0, 1.0),
        ],
        hourly=[
            _hour("2016-12-12", 400.0),
            _hour("2020-10-12", 120.0),
            _hour("2026-12-22", 250.0),
        ],
    )

    hours = _fetch(vendor, "1h", TIINGO_IEX_HISTORY_START, end)

    assert vendor.iex_requests == [
        ("2016-12-12", "2020-10-11"),
        ("2020-10-12", "2024-08-11"),
        ("2024-08-12", "2026-12-23"),
    ]
    assert [(b.timestamp.date().isoformat(), b.close, b.split_factor) for b in hours] == [
        ("2016-12-12", pytest.approx(100.0), pytest.approx(4.0)),
        ("2020-10-12", pytest.approx(120.0), pytest.approx(1.0)),
        ("2026-12-22", pytest.approx(250.0), pytest.approx(1.0)),
    ]


def test_unconfirmed_plan_serves_a_day_without_a_daily_bar_as_the_vendor_sends_it(monkeypatch):
    monkeypatch.setattr(adapter, "TIINGO_PAID_PLAN_CONFIRMED", False)
    vendor = _Vendor(
        daily=[_day("2026-12-21", 100.0, 1.0)],
        hourly=[_hour("2026-12-21", 100.0), _hour("2026-12-22", 25.0)],
    )

    hours = _fetch(vendor, "1h", _utc(2026, 12, 21), _utc(2026, 12, 23))

    assert [(b.close, b.split_factor) for b in hours] == [(100.0, 1.0), (25.0, None)]


def test_unconfirmed_plan_requests_full_window_in_one_span(monkeypatch):
    monkeypatch.setattr(adapter, "TIINGO_PAID_PLAN_CONFIRMED", False)
    vendor = _Vendor(
        daily=[_day("2016-12-12", 400.0, 4.0)],
        hourly=[_hour("2016-12-12", 400.0)],
    )

    _fetch(vendor, "1h", TIINGO_IEX_HISTORY_START, _utc(2026, 12, 23))

    assert vendor.iex_requests == [("2016-12-12", "2026-12-23")]


class _LiveVendor(_Vendor):
    """``_Vendor`` that also answers the splits list (``None``: the request fails)."""

    def __init__(self, daily, hourly, splits=()):
        super().__init__(daily, hourly)
        self._splits = None if splits is None else list(splits)

    def get(self, url, *, params, headers, timeout):
        if not url.endswith("/splits"):
            return super().get(url, params=params, headers=headers, timeout=timeout)
        if self._splits is None:
            raise requests.ConnectionError("splits down")
        return _Response(self._splits)


def _live_closes(vendor, now, **kwargs):
    source = TiingoIexBarFetchSource(api_key="k", session=vendor, clock=lambda: now)
    bars = source.fetch_window(
        "tiingo_iex:X", _utc(2026, 12, 21), _utc(2026, 12, 25), "1h", **kwargs
    )
    return [b.close for b in bars]


# 2026-12-21 has a daily row; neither 12-22 nor 12-23 has one.
_DAILY = [_day("2026-12-21", 100.0, 1.0)]
_HOURS = [_hour("2026-12-21", 100.0), _hour("2026-12-22", 101.0), _hour("2026-12-23", 102.0)]


@pytest.mark.parametrize(
    "now",
    [
        _utc(2026, 12, 23, 16),
        # 22:00 ET on the 23rd: already the 24th in UTC.
        _utc(2026, 12, 24, 3),
    ],
)
def test_live_feed_serves_only_todays_hours_without_a_daily_bar(now):
    assert _live_closes(_LiveVendor(_DAILY, _HOURS), now, live_feed=True) == [100.0, 102.0]


def test_a_stored_history_fetch_serves_no_hours_without_a_daily_bar():
    assert _live_closes(_LiveVendor(_DAILY, _HOURS), _utc(2026, 12, 23, 16)) == [100.0]


@pytest.mark.parametrize(
    ("ex_date", "status", "expected"),
    [
        ("2026-12-23", "a", [100.0]),
        ("2026-12-23T00:00:00.000Z", "a", [100.0]),
        ("2026-12-23", "c", [100.0, 102.0]),
        ("2027-01-15", "a", [100.0, 102.0]),
    ],
)
def test_live_feed_drops_todays_hours_on_an_ex_split_day(ex_date, status, expected):
    vendor = _LiveVendor(_DAILY, _HOURS, splits=[{"exDate": ex_date, "splitStatus": status}])

    assert _live_closes(vendor, _utc(2026, 12, 23, 16), live_feed=True) == expected


def test_a_published_split_day_takes_the_daily_basis_on_the_live_feed_too():
    vendor = _LiveVendor(
        daily=[_day("2026-12-21", 100.0, 4.0), _day("2026-12-23", 25.0, 1.0, split=4.0)],
        hourly=[_hour("2026-12-21", 100.0), _hour("2026-12-23", 25.0)],
    )

    assert _live_closes(vendor, _utc(2026, 12, 23, 23), live_feed=True) == [25.0, 25.0]


def test_live_feed_fails_when_the_splits_list_cannot_be_read():
    with pytest.raises(requests.ConnectionError):
        _live_closes(
            _LiveVendor(_DAILY, _HOURS, splits=None), _utc(2026, 12, 23, 16), live_feed=True
        )
