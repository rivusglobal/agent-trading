"""Cumulative ``split_factor`` contract for ``YFinanceEquityBarFetchSource``."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from rivus.adapters.sec.xbrl_source import xbrl_field_definitions
from rivus.adapters.yfinance import adapter
from rivus.adapters.yfinance.adapter import YFinanceEquityBarFetchSource
from rivus.core.market_data.bars.bar_builder import Bar as EnrichedBar
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.bars.provider import BarProvider
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.field.writer import write_field_series
from rivus.core.market_data.fields.split_adjustment import (
    factors_from_bars,
    write_finra_split_metadata,
)
from rivus.core.market_data.fields.types import CarryRoute


def _daily_frame(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    """Build a Yahoo-shaped daily DataFrame from ``(YYYY-MM-DD, close, stock_split)``."""
    index = pd.DatetimeIndex([day for day, _, _ in rows]).tz_localize("America/New_York")
    closes = [close for _, close, _ in rows]
    return pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Volume": [1_000_000.0] * len(rows),
            "Dividends": [0.0] * len(rows),
            "Stock Splits": [split for _, _, split in rows],
        },
        index=index,
    )


def _install_fake_ticker(
    monkeypatch: pytest.MonkeyPatch,
    frame: pd.DataFrame,
    captured: dict[str, object] | None = None,
) -> None:
    class _FakeTicker:
        def __init__(self, symbol: str) -> None:
            if captured is not None:
                captured["symbol"] = symbol

        def history(self, **kwargs: object) -> pd.DataFrame:
            if captured is not None:
                captured["kwargs"] = dict(kwargs)
            return frame

    monkeypatch.setattr(adapter.yf, "Ticker", _FakeTicker)


def test_no_splits_gives_unit_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _daily_frame([("2024-05-01", 100.0, 0.0), ("2024-05-02", 101.0, 0.0)])
    captured: dict[str, object] = {}
    _install_fake_ticker(monkeypatch, frame, captured)

    bars = YFinanceEquityBarFetchSource().fetch_window(
        "yfinance_equity:AMT",
        datetime(2024, 5, 1, tzinfo=UTC),
        datetime(2024, 5, 3, tzinfo=UTC),
        "1d",
    )

    assert [b.split_factor for b in bars] == [1.0, 1.0]
    kwargs = cast(dict[str, object], captured["kwargs"])
    assert kwargs["actions"] is True
    assert kwargs["end"] is None


def test_multi_split_cumulative_factor_and_ex_date_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mirrors AAPL: 7:1 on 2014-06-09 and 4:1 on 2020-08-31.
    frame = _daily_frame(
        [
            ("2014-06-06", 23.05, 0.0),
            ("2014-06-09", 23.42, 7.0),
            ("2020-08-28", 124.81, 0.0),
            ("2020-08-31", 129.04, 4.0),
            ("2020-09-01", 134.18, 0.0),
        ]
    )
    _install_fake_ticker(monkeypatch, frame)

    bars = YFinanceEquityBarFetchSource().fetch_window(
        "yfinance_equity:AAPL",
        datetime(2014, 6, 1, tzinfo=UTC),
        datetime(2020, 9, 2, tzinfo=UTC),
        "1d",
    )

    assert [(b.timestamp.date(), b.split_factor) for b in bars] == [
        (date(2014, 6, 6), 28.0),
        (date(2014, 6, 9), 4.0),
        (date(2020, 8, 28), 4.0),
        (date(2020, 8, 31), 1.0),
        (date(2020, 9, 1), 1.0),
    ]


def test_historical_window_includes_post_end_splits_and_ignores_post_end_bad_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Caller asks only for 2019, while Yahoo's end=None response carries the 2020-08-31 4:1 split
    # AND a corrupt post-end row that must not affect the 2019 window's BarRowTally.
    frame = _daily_frame(
        [
            ("2019-01-02", 39.48, 0.0),
            ("2019-01-03", 35.55, 0.0),
            ("2020-08-31", 129.04, 4.0),
            ("2026-12-11", float("nan"), 0.0),
        ]
    )
    _install_fake_ticker(monkeypatch, frame)

    bars = YFinanceEquityBarFetchSource().fetch_window(
        "yfinance_equity:AAPL",
        datetime(2019, 1, 1, tzinfo=UTC),
        datetime(2020, 1, 1, tzinfo=UTC),
        "1d",
    )

    assert [(b.timestamp.date(), b.split_factor) for b in bars] == [
        (date(2019, 1, 2), 4.0),
        (date(2019, 1, 3), 4.0),
    ]


def test_reverse_split_and_fractional_spinoff_factors(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _daily_frame(
        [
            ("2014-10-31", 39.54, 0.0),
            ("2014-11-03", 40.84, 1.398),
            ("2024-06-07", 50.0, 0.0),
            ("2024-06-10", 50.5, 0.1),
        ]
    )
    _install_fake_ticker(monkeypatch, frame)

    bars = YFinanceEquityBarFetchSource().fetch_window(
        "yfinance_equity:TEST",
        datetime(2014, 10, 1, tzinfo=UTC),
        datetime(2024, 6, 15, tzinfo=UTC),
        "1d",
    )

    assert [b.split_factor for b in bars] == pytest.approx([0.1398, 0.1, 0.1, 1.0])


def test_missing_stock_splits_column_fails_loud_on_daily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _daily_frame([("2024-05-01", 100.0, 0.0)]).drop(columns=["Stock Splits"])
    _install_fake_ticker(monkeypatch, frame)

    with pytest.raises(ValueError, match="Stock Splits"):
        YFinanceEquityBarFetchSource().fetch_window(
            "yfinance_equity:AAPL",
            datetime(2024, 5, 1, tzinfo=UTC),
            datetime(2024, 5, 2, tzinfo=UTC),
            "1d",
        )


def test_invalid_stock_split_ratio_fails_loud(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _daily_frame([("2024-05-01", 100.0, -2.0)])
    _install_fake_ticker(monkeypatch, frame)

    with pytest.raises(ValueError, match="invalid stock split ratio"):
        YFinanceEquityBarFetchSource().fetch_window(
            "yfinance_equity:AAPL",
            datetime(2024, 5, 1, tzinfo=UTC),
            datetime(2024, 5, 2, tzinfo=UTC),
            "1d",
        )


def test_intraday_leaves_split_factor_none_and_keeps_end_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = pd.DatetimeIndex(["2025-12-01 09:30:00-05:00"]).tz_convert("America/New_York")
    frame = pd.DataFrame(
        {"Open": [100.0], "High": [101.0], "Low": [99.0], "Close": [100.5], "Volume": [5000.0]},
        index=index,
    )
    captured: dict[str, object] = {}
    _install_fake_ticker(monkeypatch, frame, captured)
    end = datetime(2025, 12, 2, tzinfo=UTC)

    bars = YFinanceEquityBarFetchSource().fetch_window(
        "yfinance_equity:AAPL", datetime(2025, 12, 1, tzinfo=UTC), end, "1h"
    )

    assert len(bars) == 1
    assert bars[0].split_factor is None
    kwargs = cast(dict[str, object], captured["kwargs"])
    assert kwargs["actions"] is False
    assert kwargs["end"] == end


def test_yfinance_daily_bars_drive_split_adjustment_preserving_market_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # NVDA 10:1 split on 2024-06-10: raw close was $1148.25 (2.46B shares -> $2.825T mcap),
    # split-adjusted close is $114.825.
    frame = _daily_frame(
        [
            ("2024-05-29", 114.825, 0.0),
            ("2024-06-07", 120.888, 0.0),
            ("2024-06-10", 121.790, 10.0),
            ("2024-08-28", 125.610, 0.0),
        ]
    )
    _install_fake_ticker(monkeypatch, frame)
    fetched = YFinanceEquityBarFetchSource().fetch_window(
        "yfinance_equity:NVDA",
        datetime(2024, 5, 1, tzinfo=UTC),
        datetime(2024, 9, 1, tzinfo=UTC),
        "1d",
    )
    enriched = [
        EnrichedBar(
            instrument_id="yfinance_equity:NVDA",
            timestamp=b.timestamp,
            frequency=Frequency.D_1,
            open=b.open,
            high=b.high,
            low=b.low,
            close=b.close,
            volume=b.volume,
            split_factor=float(b.split_factor) if b.split_factor is not None else math.nan,
        )
        for b in fetched
    ]

    class _Provider:
        def get_bars(self, instrument_id: str, lookback: int, frequency: str) -> list[EnrichedBar]:
            del lookback, frequency
            return enriched if instrument_id == "yfinance_equity:NVDA" else []

    provider = cast(BarProvider, _Provider())
    factors = factors_from_bars(provider, "yfinance_equity:NVDA")
    assert factors.factor_for_interval(date(2024, 5, 29), date(2024, 8, 28)) == pytest.approx(10.0)
    assert factors.factor_for_interval(date(2024, 8, 28), date(2024, 8, 28)) == pytest.approx(1.0)

    write_finra_split_metadata(
        tmp_path, "NVDA", [date(2024, 5, 31), date(2024, 6, 14)], [date(2024, 6, 14)]
    )
    store = FieldStore(
        {d.name: d for d in xbrl_field_definitions()},
        location=FieldStoreLocation(root=tmp_path),
        policy=FieldSeriesPolicy(bar_provider=provider, carry_route=CarryRoute.ENGINE),
    )
    t_pre = datetime(2024, 5, 29, 16, tzinfo=UTC)
    t_post = datetime(2024, 8, 28, 16, tzinfo=UTC)
    write_field_series(
        store,
        "NVDA",
        "xbrl_shares_outstanding",
        [FieldObservation(t_pre, 2.46e9), FieldObservation(t_post, 24.53e9)],
    )
    write_field_series(
        store,
        "NVDA",
        "xbrl_book_value_ps",
        [FieldObservation(t_pre, 20.0), FieldObservation(t_post, 2.37)],
    )

    asof = datetime(2024, 8, 28, 20, tzinfo=UTC)
    adj_shares = [
        o.value
        for o in store.read_raw("yfinance_equity:NVDA", "xbrl_shares_outstanding", None, asof)
    ]
    adj_bvps = [
        o.value for o in store.read_raw("yfinance_equity:NVDA", "xbrl_book_value_ps", None, asof)
    ]

    assert adj_shares == pytest.approx([24.6e9, 24.53e9])
    assert adj_bvps == pytest.approx([2.0, 2.37])
    assert float(enriched[0].close) * adj_shares[0] == pytest.approx(1148.25 * 2.46e9)
    assert adj_bvps[0] / float(enriched[0].close) == pytest.approx(20.0 / 1148.25)
    assert not store.split_factor_unknown("yfinance_equity:NVDA", "xbrl_book_value_ps", asof, "1d")
