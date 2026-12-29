"""Regression tests for dropping inconsistent raw OHLC rows in Tiingo bar fetches."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import cast

import pytest
import requests

from rivus.adapters.local.http import (
    BAR_ROW_SKIPPED_EVENT,
    BarRowSkipReason,
    classify_bar_row_skip_reason,
)
from rivus.adapters.tiingo.adapter import (
    TIINGO_OHLC_FIELDS,
    TiingoIexBarFetchSource,
)
from rivus.core.market_data.clients.bar_row_skip_collector import collect_skipped_bar_rows
from rivus.core.market_data.clients.models.bar import Bar
from rivus.core.research.features.bar.validation import BarValidationError, validate_bars


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


def _daily_row(
    day: str,
    ohlc: tuple[float, float, float, float],
    *,
    factor: float = 1.0,
    split: float = 1.0,
    volume: float = 1_000_000.0,
) -> dict[str, object]:
    open_px, high_px, low_px, close_px = ohlc
    return {
        "date": f"{day}T00:00:00.000Z",
        "open": open_px,
        "high": high_px,
        "low": low_px,
        "close": close_px,
        "volume": volume,
        "adjClose": close_px / factor,
        "adjVolume": volume * factor,
        "splitFactor": split,
        "divCash": 0.0,
    }


def _hourly_row(
    ts: str,
    ohlc: tuple[float, float, float, float],
    *,
    volume: float = 5_000.0,
) -> dict[str, object]:
    open_px, high_px, low_px, close_px = ohlc
    return {
        "date": ts,
        "open": open_px,
        "high": high_px,
        "low": low_px,
        "close": close_px,
        "volume": volume,
    }


@dataclass(frozen=True)
class _EtfDefectCase:
    symbol: str
    split_factor: float
    daily_day: str
    daily_ohlc: tuple[float, float, float, float]
    defective_rows: tuple[dict[str, object], ...]
    clean_row: dict[str, object]


class _FakeResponse:
    ok = True
    status_code = 200

    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def json(self) -> list[dict[str, object]]:
        return self._rows


class _FakeTiingoSession:
    def __init__(
        self,
        daily_rows: list[dict[str, object]],
        hourly_rows: list[dict[str, object]],
    ) -> None:
        self._daily_rows = daily_rows
        self._hourly_rows = hourly_rows

    def get(
        self,
        url: str,
        *,
        params: dict[str, str],
        headers: dict[str, str] | None = None,
        timeout: int = 20,
    ) -> _FakeResponse:
        del headers, timeout
        rows = self._hourly_rows if "/iex/" in url else self._daily_rows
        inside = [
            row
            for row in rows
            if not isinstance(row.get("date"), str)
            or params["startDate"] <= str(row["date"])[:10] <= params["endDate"]
        ]
        return _FakeResponse(inside)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            {"open": 124.98, "high": 125.01, "low": 124.59, "close": 124.585},
            BarRowSkipReason.INCONSISTENT_OHLC,
        ),
        (
            {"open": 123.06, "high": 123.11, "low": 123.00, "close": 123.12},
            BarRowSkipReason.INCONSISTENT_OHLC,
        ),
        (
            {"open": 105.0, "high": 104.0, "low": 100.0, "close": 102.0},
            BarRowSkipReason.INCONSISTENT_OHLC,
        ),
        (
            {"open": 99.5, "high": 104.0, "low": 100.0, "close": 102.0},
            BarRowSkipReason.INCONSISTENT_OHLC,
        ),
        (
            {"open": 101.0, "high": 100.0, "low": 102.0, "close": 101.0},
            BarRowSkipReason.INCONSISTENT_OHLC,
        ),
        ({"open": 124.98, "high": 125.01, "low": 124.585, "close": 124.59}, None),
        ({"open": 18.08, "high": 18.08, "low": 18.08, "close": 18.08}, None),
        ({"open": math.nan, "high": 10.0, "low": 9.0, "close": 9.5}, None),
        ({"open": 10.0, "high": math.inf, "low": 9.0, "close": 9.5}, None),
        ({"open": 10.0, "high": 11.0, "low": -math.inf, "close": 9.5}, None),
    ],
)
def test_classify_bar_row_skip_reason_ohlc_invariants(
    row: dict[str, object], expected: BarRowSkipReason | None
) -> None:
    reason = classify_bar_row_skip_reason(
        row,
        TIINGO_OHLC_FIELDS,
        check_ohlc_fields=TIINGO_OHLC_FIELDS,
    )
    assert reason is expected


def test_classify_bar_row_skip_reason_leaves_ohlc_unchecked_by_default() -> None:
    inconsistent = {"open": 123.06, "high": 123.11, "low": 123.00, "close": 123.12}
    assert classify_bar_row_skip_reason(inconsistent, TIINGO_OHLC_FIELDS) is None


@pytest.mark.parametrize("bad_value", [None, True, "not-a-number"])
def test_classify_bar_row_skip_reason_raises_on_non_numeric_ohlc(bad_value: object) -> None:
    row: dict[str, object] = {"open": 10.0, "high": 11.0, "low": 9.0, "close": bad_value}
    with pytest.raises(ValueError, match="float"):
        classify_bar_row_skip_reason(row, TIINGO_OHLC_FIELDS, check_ohlc_fields=TIINGO_OHLC_FIELDS)


_ETF_2018_DEFECT_CASES: tuple[_EtfDefectCase, ...] = (
    _EtfDefectCase(
        symbol="GLD",
        split_factor=1.0,
        daily_day="2018-04-30",
        daily_ohlc=(124.80, 125.10, 124.40, 124.60),
        defective_rows=(
            _hourly_row(
                "2018-04-30T19:00:00.000Z",
                (124.98, 125.01, 124.59, 124.585),
                volume=129_196.0,
            ),
        ),
        clean_row=_hourly_row(
            "2018-04-30T15:00:00.000Z", (124.85, 125.05, 124.70, 124.95), volume=8_000.0
        ),
    ),
    _EtfDefectCase(
        symbol="GLD",
        split_factor=1.0,
        daily_day="2018-06-05",
        daily_ohlc=(123.05, 123.20, 122.90, 123.10),
        defective_rows=(
            _hourly_row(
                "2018-06-05T17:00:00.000Z",
                (123.06, 123.11, 123.00, 123.12),
                volume=10_867.0,
            ),
        ),
        clean_row=_hourly_row(
            "2018-06-05T15:00:00.000Z", (123.00, 123.15, 122.95, 123.06), volume=6_500.0
        ),
    ),
    _EtfDefectCase(
        symbol="SLV",
        split_factor=1.0,
        daily_day="2018-05-01",
        daily_ohlc=(15.20, 15.25, 15.15, 15.21),
        defective_rows=(
            _hourly_row(
                "2018-05-01T17:00:00.000Z",
                (15.185, 15.210, 15.170, 15.215),
                volume=16_300.0,
            ),
        ),
        clean_row=_hourly_row(
            "2018-05-01T15:00:00.000Z", (15.19, 15.22, 15.16, 15.185), volume=4_200.0
        ),
    ),
    _EtfDefectCase(
        symbol="USO",
        split_factor=0.125,
        daily_day="2018-05-09",
        daily_ohlc=(14.30, 14.45, 14.20, 14.38),
        defective_rows=(
            _hourly_row(
                "2018-05-09T19:00:00.000Z",
                (14.365, 14.370, 14.355, 14.375),
                volume=47_690.0,
            ),
        ),
        clean_row=_hourly_row(
            "2018-05-09T15:00:00.000Z", (14.31, 14.40, 14.25, 14.365), volume=16_000.0
        ),
    ),
    _EtfDefectCase(
        symbol="UNG",
        split_factor=0.25,
        daily_day="2018-05-08",
        daily_ohlc=(22.25, 22.40, 22.15, 22.32),
        defective_rows=(
            _hourly_row(
                "2018-05-08T19:00:00.000Z",
                (22.290, 22.325, 22.270, 22.330),
                volume=5_061.0,
            ),
        ),
        clean_row=_hourly_row(
            "2018-05-08T15:00:00.000Z", (22.26, 22.35, 22.20, 22.29), volume=8_000.0
        ),
    ),
    _EtfDefectCase(
        symbol="DBC",
        split_factor=1.0,
        daily_day="2018-05-25",
        daily_ohlc=(18.08, 18.12, 18.02, 18.06),
        defective_rows=(
            _hourly_row(
                "2018-05-25T14:00:00.000Z",
                (18.080, 18.080, 18.070, 18.065),
                volume=5_100.0,
            ),
        ),
        clean_row=_hourly_row(
            "2018-05-25T16:00:00.000Z", (18.07, 18.10, 18.04, 18.06), volume=3_100.0
        ),
    ),
)


@pytest.mark.parametrize("case", _ETF_2018_DEFECT_CASES)
def test_tiingo_1h_drops_2018_etf_inconsistent_ohlc_rows_and_passes_validate_bars(
    caplog: pytest.LogCaptureFixture,
    case: _EtfDefectCase,
) -> None:
    year, month, day = (int(part) for part in case.daily_day.split("-"))
    start = _utc(year, month, day, 0)
    end = _utc(year, month, day, 23)
    instrument_id = f"tiingo_iex:{case.symbol}"
    session = _FakeTiingoSession(
        daily_rows=[_daily_row(case.daily_day, case.daily_ohlc, factor=case.split_factor)],
        hourly_rows=[case.clean_row, *case.defective_rows],
    )
    source = TiingoIexBarFetchSource(api_key="test-key", session=cast(requests.Session, session))

    with caplog.at_level(logging.WARNING), collect_skipped_bar_rows() as skipped:
        bars = source.fetch_window(instrument_id, start, end, "1h")

    assert len(bars) == 1
    bar = bars[0]
    assert bar.open == pytest.approx(float(str(case.clean_row["open"])) / case.split_factor)
    assert bar.high == pytest.approx(float(str(case.clean_row["high"])) / case.split_factor)
    assert bar.low == pytest.approx(float(str(case.clean_row["low"])) / case.split_factor)
    assert bar.close == pytest.approx(float(str(case.clean_row["close"])) / case.split_factor)
    assert bar.volume == pytest.approx(float(str(case.clean_row["volume"])) * case.split_factor)
    assert bar.split_factor == pytest.approx(case.split_factor)

    validate_bars(bars, instrument_id, "1h", start, end)
    assert skipped == {BarRowSkipReason.INCONSISTENT_OHLC.value: len(case.defective_rows)}

    warning_records = [rec for rec in caplog.records if rec.message == BAR_ROW_SKIPPED_EVENT]
    assert len(warning_records) == 1
    assert warning_records[0].__dict__["skipped_by_reason"] == {
        BarRowSkipReason.INCONSISTENT_OHLC.value: len(case.defective_rows)
    }


def test_tiingo_1h_drops_uso_2018_defect_while_preserving_1_for_8_split_continuity() -> None:
    daily_rows = [
        _daily_row("2018-06-08", (13.34, 13.42, 13.25, 13.30), factor=0.125),
        _daily_row("2020-04-28", (2.195, 2.245, 2.13, 2.135), factor=0.125),
        _daily_row("2020-04-29", (17.60, 18.20, 17.47, 17.76), factor=1.0, split=0.125),
    ]
    hourly_rows = [
        _hourly_row("2018-06-08T14:00:00.000Z", (13.335, 13.395, 13.300, 13.280), volume=152_050.0),
        _hourly_row("2020-04-28T19:00:00.000Z", (2.135, 2.145, 2.130, 2.135), volume=128_874.0),
        _hourly_row("2020-04-29T14:00:00.000Z", (17.60, 18.20, 17.47, 18.00), volume=28_361.0),
    ]
    start = _utc(2018, 6, 8, 0)
    end = _utc(2020, 4, 30, 0)
    session = _FakeTiingoSession(daily_rows=daily_rows, hourly_rows=hourly_rows)
    source = TiingoIexBarFetchSource(api_key="test-key", session=cast(requests.Session, session))

    with collect_skipped_bar_rows() as skipped:
        bars = source.fetch_window("tiingo_iex:USO", start, end, "1h")

    assert [bar.timestamp for bar in bars] == [_utc(2020, 4, 28, 19), _utc(2020, 4, 29, 14)]
    assert [bar.close for bar in bars] == pytest.approx([17.08, 18.00])
    assert [bar.split_factor for bar in bars] == pytest.approx([0.125, 1.0])
    assert skipped == {BarRowSkipReason.INCONSISTENT_OHLC.value: 1}
    validate_bars(bars, "tiingo_iex:USO", "1h", start, end)


def test_tiingo_1h_drops_ung_2018_defect_while_preserving_1_for_4_split_continuity() -> None:
    daily_rows = [
        _daily_row("2018-05-09", (22.33, 22.38, 22.30, 22.34), factor=0.25),
        _daily_row("2024-01-23", (5.00, 5.05, 4.995, 5.04), factor=0.25),
        _daily_row("2024-01-24", (20.54, 20.845, 20.51, 20.76), factor=1.0, split=0.25),
    ]
    hourly_rows = [
        _hourly_row("2018-05-09T14:00:00.000Z", (22.335, 22.345, 22.330, 22.320), volume=1_400.0),
        _hourly_row("2024-01-23T20:00:00.000Z", (5.00, 5.05, 4.995, 5.04), volume=40_273.0),
        _hourly_row("2024-01-24T15:00:00.000Z", (20.54, 20.845, 20.51, 20.76), volume=12_575.0),
    ]
    start = _utc(2018, 5, 9, 0)
    end = _utc(2024, 1, 25, 0)
    session = _FakeTiingoSession(daily_rows=daily_rows, hourly_rows=hourly_rows)
    source = TiingoIexBarFetchSource(api_key="test-key", session=cast(requests.Session, session))

    with collect_skipped_bar_rows() as skipped:
        bars = source.fetch_window("tiingo_iex:UNG", start, end, "1h")

    assert [bar.timestamp for bar in bars] == [_utc(2024, 1, 23, 20), _utc(2024, 1, 24, 15)]
    assert [bar.close for bar in bars] == pytest.approx([20.16, 20.76])
    assert [bar.split_factor for bar in bars] == pytest.approx([0.25, 1.0])
    assert skipped == {BarRowSkipReason.INCONSISTENT_OHLC.value: 1}
    validate_bars(bars, "tiingo_iex:UNG", "1h", start, end)


def test_tiingo_1h_does_not_count_out_of_window_inconsistent_spillover_row() -> None:
    daily_rows = [
        _daily_row("2018-04-30", (15.39, 15.42, 15.35, 15.38)),
        _daily_row("2018-05-01", (15.19, 15.22, 15.16, 15.20)),
    ]
    hourly_rows = [
        _hourly_row("2018-04-30T15:00:00.000Z", (15.38, 15.41, 15.37, 15.39), volume=3_000.0),
        _hourly_row("2018-05-01T17:00:00.000Z", (15.185, 15.210, 15.170, 15.215), volume=16_300.0),
    ]
    start = _utc(2018, 4, 30, 0)
    end = _utc(2018, 5, 1, 0)
    session = _FakeTiingoSession(daily_rows=daily_rows, hourly_rows=hourly_rows)
    source = TiingoIexBarFetchSource(api_key="test-key", session=cast(requests.Session, session))

    with collect_skipped_bar_rows() as skipped:
        bars = source.fetch_window("tiingo_iex:SLV", start, end, "1h")

    assert [bar.timestamp for bar in bars] == [_utc(2018, 4, 30, 15)]
    assert skipped == {}
    validate_bars(bars, "tiingo_iex:SLV", "1h", start, end)


def test_tiingo_daily_drops_inconsistent_ohlc_and_ignores_lookback_window_defects() -> None:
    daily_rows = [
        _daily_row("2018-04-20", (124.98, 125.01, 124.59, 124.585)),
        _daily_row("2018-05-01", (124.50, 125.00, 124.10, 124.80)),
        _daily_row("2018-05-02", (124.80, 124.90, 124.20, 124.95)),
    ]
    start = _utc(2018, 5, 1, 0)
    end = _utc(2018, 5, 4, 0)
    session = _FakeTiingoSession(daily_rows=daily_rows, hourly_rows=[])
    source = TiingoIexBarFetchSource(api_key="test-key", session=cast(requests.Session, session))

    with collect_skipped_bar_rows() as skipped:
        bars = source.fetch_window("tiingo_iex:GLD", start, end, "1d")

    assert [bar.timestamp for bar in bars] == [_utc(2018, 5, 1, 0)]
    assert bars[0].close == pytest.approx(124.80)
    assert skipped == {BarRowSkipReason.INCONSISTENT_OHLC.value: 1}
    validate_bars(bars, "tiingo_iex:GLD", "1d", start, end)


def test_validate_bars_still_rejects_inconsistent_ohlc_directly() -> None:
    bad_bar = Bar(
        instrument_id="tiingo_iex:GLD",
        timestamp=_utc(2018, 4, 30, 19),
        open=124.98,
        high=125.01,
        low=124.59,
        close=124.585,
        volume=129_196.0,
    )
    with pytest.raises(BarValidationError, match="low above min"):
        validate_bars([bad_bar], "tiingo_iex:GLD", "1h", _utc(2018, 4, 30, 0), _utc(2018, 5, 1, 0))
