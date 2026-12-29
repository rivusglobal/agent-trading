from datetime import UTC, datetime

import pandas as pd
import pytest

from rivus.adapters.yfinance import adapter
from rivus.adapters.yfinance.adapter import YFinanceEquityBarFetchSource
from rivus.core.research.features.bar.validation import validate_bars

# 09:30 and 10:30 New York on 2025-12-01 (EST, UTC-5): Yahoo's own hourly labels.
_NY_STAMPS = ["2025-12-01 09:30:00-05:00", "2025-12-01 10:30:00-05:00"]


class _Ticker:
    def __init__(self, symbol: str) -> None:
        del symbol

    def history(self, **kwargs: object) -> pd.DataFrame:
        del kwargs
        index = pd.DatetimeIndex(_NY_STAMPS).tz_convert("America/New_York")
        return pd.DataFrame(
            {
                "Open": [163.2, 163.3],
                "High": [164.0, 164.8],
                "Low": [162.5, 163.2],
                "Close": [163.3, 164.4],
                "Volume": [39515.0, 28653.0],
            },
            index=index,
        )


def test_hourly_bars_are_utc_and_pass_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter.yf, "Ticker", _Ticker)
    start, end = datetime(2025, 12, 1, tzinfo=UTC), datetime(2025, 12, 2, tzinfo=UTC)

    bars = YFinanceEquityBarFetchSource().fetch_window("yfinance_equity:COKE", start, end, "1h")

    assert [b.timestamp for b in bars] == [
        datetime(2025, 12, 1, 14, 30, tzinfo=UTC),
        datetime(2025, 12, 1, 15, 30, tzinfo=UTC),
    ]
    validate_bars(bars, "us_equity:COKE", "1h", start, end)


def test_daily_bars_keep_session_date_not_utc_converted(monkeypatch: pytest.MonkeyPatch) -> None:
    class _TokyoTicker(_Ticker):
        def history(self, **kwargs: object) -> pd.DataFrame:
            frame = super().history(**kwargs)
            frame.index = pd.DatetimeIndex(
                ["2025-12-01 00:00:00+09:00", "2025-12-02 00:00:00+09:00"]
            )
            frame["Stock Splits"] = [0.0, 0.0]
            return frame

    monkeypatch.setattr(adapter.yf, "Ticker", _TokyoTicker)
    start, end = datetime(2025, 12, 1, tzinfo=UTC), datetime(2025, 12, 3, tzinfo=UTC)

    bars = YFinanceEquityBarFetchSource().fetch_window("yfinance_equity:COKE", start, end, "1d")

    assert [b.timestamp for b in bars] == [
        datetime(2025, 12, 1, tzinfo=UTC),
        datetime(2025, 12, 2, tzinfo=UTC),
    ]
    assert [b.split_factor for b in bars] == [1.0, 1.0]
