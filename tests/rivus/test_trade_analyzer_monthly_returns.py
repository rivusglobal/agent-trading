"""TradeAnalyzer custom month_key bucketing for daily bar closes."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from decimal import Decimal

import pytest
from numpy.testing import assert_allclose

from rivus.core.contracts.portfolio import Trade
from rivus.core.research.analysis.trade.analyzer import TradeAnalyzer

_CAPITAL = Decimal("100000")


def _fill(
    trade_id: str,
    timestamp: datetime,
    quantity: str,
    price: str,
) -> Trade:
    return Trade(
        trade_id=trade_id,
        instrument_id="us_equity:TSLA",
        timestamp=timestamp,
        quantity=Decimal(quantity),
        price=Decimal(price),
        fees=Decimal("0"),
    )


def _daily_month_key(ts: datetime) -> str:
    utc = ts if ts.tzinfo is None else ts.astimezone(timezone.utc)
    if utc.time() == time(0):
        return (utc - timedelta(days=1)).strftime("%Y-%m")
    return utc.strftime("%Y-%m")


def test_trade_analyzer_month_key_shifts_daily_month_and_year_ends_while_default_stays_raw() -> (
    None
):
    fills = [
        _fill("e1", datetime(2026, 6, 25, 0, 0, tzinfo=timezone.utc), "100", "100"),
        # June 30, 2026 daily bar close stamped 2026-07-01 00:00 UTC (+2000 PnL = +2%).
        _fill("x1", datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc), "-100", "120"),
        _fill("e2", datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc), "100", "100"),
        # Dec 31, 2026 daily bar close stamped 2027-01-01 00:00 UTC (-1000 PnL = -1%).
        _fill("x2", datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc), "-100", "90"),
    ]

    default_report = TradeAnalyzer().analyze(fills, _CAPITAL)
    assert list(default_report.monthly_returns) == ["2026-07", "2027-01"]
    assert_allclose(default_report.monthly_returns["2026-07"], 2.0, atol=1e-9)
    assert_allclose(default_report.monthly_returns["2027-01"], -1.0, atol=1e-9)

    daily_report = TradeAnalyzer().analyze(fills, _CAPITAL, month_key=_daily_month_key)
    assert list(daily_report.monthly_returns) == ["2026-06", "2026-12"]
    assert_allclose(daily_report.monthly_returns["2026-06"], 2.0, atol=1e-9)
    assert_allclose(daily_report.monthly_returns["2026-12"], -1.0, atol=1e-9)


def test_trade_analyzer_zero_initial_capital_returns_empty_monthly_returns() -> None:
    fills = [
        _fill("e1", datetime(2026, 6, 25, 0, 0, tzinfo=timezone.utc), "10", "100"),
        _fill("x1", datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc), "-10", "120"),
        _fill("e2", datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc), "10", "100"),
        _fill("x2", datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc), "-10", "90"),
    ]

    report = TradeAnalyzer().analyze(fills, Decimal("0"))
    assert report.monthly_returns == {}
    assert report.summary.total_trades == 2
    assert report.summary.total_pnl == Decimal("100")
    assert report.summary.win_rate == 50.0
    assert report.equity_curve[-1][1] == Decimal("100")
    assert len(report.drawdown_curve) == len(report.equity_curve)

    daily_report = TradeAnalyzer().analyze(fills, Decimal("0"), month_key=_daily_month_key)
    assert daily_report.monthly_returns == {}


@pytest.mark.parametrize(
    "bad_capital",
    [Decimal("-1"), Decimal("-0.01"), Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
def test_trade_analyzer_rejects_negative_or_non_finite_initial_capital(
    bad_capital: Decimal,
) -> None:
    with pytest.raises(ValueError, match="initial_capital must be finite and >= 0"):
        TradeAnalyzer().analyze([], bad_capital)
