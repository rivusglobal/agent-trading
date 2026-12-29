"""Every return field of the price summary holds what its name says."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from rivus.adapters.yfinance.fundamentals_adapter import YFinanceFundamentalsAdapter

_END = date(2026, 12, 23)


def _year_of_weekdays(end: date = _END, base: float = 100.0, step: float = 1.0) -> pd.DataFrame:
    """Made-up daily prices, one per weekday; each day's price is unique."""
    days = pd.bdate_range(end - timedelta(days=364), end, tz="America/New_York")
    close = base + step * np.arange(len(days), dtype=float)
    return pd.DataFrame(
        {"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1000.0}, index=days
    )


def _with_empty_newest_close(df: pd.DataFrame) -> pd.DataFrame:
    newest = df.iloc[[-1]].set_axis([df.index[-1] + timedelta(days=1)])
    return pd.concat([df, newest.assign(Close=np.nan)])


def _since(df: pd.DataFrame, day: date) -> float:
    """Percent change from the last close on or before ``day`` to the newest close."""
    base = df["Close"][df.index.date <= day].iloc[-1]
    return round((df["Close"].iloc[-1] / base - 1) * 100, 2)


@pytest.fixture(params=[False, True], ids=["complete", "empty-newest-close"])
def vendor(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    """Serve the made-up year through ``yfinance``; returns the rows that have a close."""
    import yfinance

    priced = _year_of_weekdays()
    served = _with_empty_newest_close(priced) if request.param else priced

    class Ticker:
        def __init__(self, symbol: str) -> None:
            pass

        def history(self, **kwargs: object) -> pd.DataFrame:
            return served

    monkeypatch.setattr(yfinance, "Ticker", Ticker)
    monkeypatch.setattr(YFinanceFundamentalsAdapter, "_sector_etf_cache", {})
    return priced


def test_summary_returns_hold_what_their_names_say(vendor: pd.DataFrame) -> None:
    adapter = YFinanceFundamentalsAdapter()
    summary = adapter.summarize_price_history(adapter.get_price_history("MSFT"), 252)
    whole = round((vendor["Close"].iloc[-1] / vendor["Close"].iloc[0] - 1) * 100, 2)

    assert summary["period_end"] == str(_END)
    assert summary["close"] == vendor["Close"].iloc[-1]
    assert summary["period_return_pct"] == whole
    assert summary["return_1y_pct"] == whole
    assert summary["return_90d_pct"] == _since(vendor, _END - timedelta(days=90))


def test_volatility_is_annualized_over_the_markets_own_year() -> None:
    frame = _year_of_weekdays()
    daily = frame["Close"].pct_change().std() * 100
    for days_per_year in (252, 365):
        summary = YFinanceFundamentalsAdapter.summarize_price_history(frame, days_per_year)
        assert summary["annualized_volatility_pct"] == pytest.approx(
            daily * np.sqrt(days_per_year), abs=0.01
        )


def test_sector_returns_count_calendar_days(vendor: pd.DataFrame) -> None:
    returns = YFinanceFundamentalsAdapter().get_sector_etf_returns("XLK")

    assert returns == {
        "sector_30d_return": _since(vendor, _END - timedelta(days=30)),
        "sector_90d_return": _since(vendor, _END - timedelta(days=90)),
    }


def test_technical_returns_span_their_trading_days(vendor: pd.DataFrame) -> None:
    adapter = YFinanceFundamentalsAdapter()
    indicators = adapter.get_technical_indicators(adapter.get_price_history("MSFT"))
    close = vendor["Close"]

    assert indicators["ret_5d_pct"] == round((close.iloc[-1] / close.iloc[-6] - 1) * 100, 2)
    assert indicators["ret_20d_pct"] == round((close.iloc[-1] / close.iloc[-21] - 1) * 100, 2)


def test_a_short_history_has_no_year_or_quarter_return() -> None:
    summary = YFinanceFundamentalsAdapter.summarize_price_history(
        _year_of_weekdays().iloc[-20:], 252
    )

    assert "period_return_pct" in summary
    assert "return_1y_pct" not in summary
    assert "return_90d_pct" not in summary


def test_calendar_returns_do_not_drift_across_spring_dst() -> None:
    spring_end = date(2026, 4, 15)
    frame = _year_of_weekdays(end=spring_end)
    summary = YFinanceFundamentalsAdapter.summarize_price_history(frame, 252)

    assert summary["return_90d_pct"] == _since(frame, spring_end - timedelta(days=90))


def test_sector_relative_strength_uses_calendar_days(monkeypatch: pytest.MonkeyPatch) -> None:
    import yfinance

    sector_df = _with_empty_newest_close(_year_of_weekdays(step=2.0))
    sp500_df = _with_empty_newest_close(_year_of_weekdays(step=1.0))

    class Ticker:
        def __init__(self, symbol: str) -> None:
            self._symbol = symbol
            self.info = {"sector": "Technology", "industry": "Software"}

        def history(self, **kwargs: object) -> pd.DataFrame:
            return sp500_df if self._symbol == "^GSPC" else sector_df

    monkeypatch.setattr(yfinance, "Ticker", Ticker)
    monkeypatch.setattr(YFinanceFundamentalsAdapter, "_sector_etf_cache", {})

    result = YFinanceFundamentalsAdapter().get_sector("MSFT")
    sec_clean = sector_df.iloc[:-1]
    sp_clean = sp500_df.iloc[:-1]
    expected_sec_30 = _since(sec_clean, _END - timedelta(days=30))
    expected_sec_90 = _since(sec_clean, _END - timedelta(days=90))
    expected_sp_30 = _since(sp_clean, _END - timedelta(days=30))
    expected_sp_90 = _since(sp_clean, _END - timedelta(days=90))

    assert result["sector_30d_return"] == expected_sec_30
    assert result["sector_90d_return"] == expected_sec_90
    assert result["sp500_30d_return"] == expected_sp_30
    assert result["sp500_90d_return"] == expected_sp_90
    assert result["relative_strength_30d"] == round(expected_sec_30 - expected_sp_30, 2)
    assert result["relative_strength_90d"] == round(expected_sec_90 - expected_sp_90, 2)
