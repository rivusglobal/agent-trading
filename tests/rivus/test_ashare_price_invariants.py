"""Equity positive-price validation and multiplicative qfq basis-restatement invariants."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from rivus.core.market_data.client import Bar
from rivus.core.market_data.qfq_basis_restatement import detect_qfq_basis_restatement
from rivus.core.research.features.bar.validation import BarValidationError, validate_bars

_UTC = timezone.utc
_START = datetime(2020, 9, 1, tzinfo=_UTC)
_DAY = datetime(2020, 9, 2, tzinfo=_UTC)
_END = datetime(2020, 9, 5, tzinfo=_UTC)


@pytest.mark.parametrize(
    "instrument_id",
    [
        "ashare_equity:000408.SZ",
        "us_equity:AAPL",
        "tiingo_iex:AAPL",
        "alpaca_equity:AAPL",
    ],
)
@pytest.mark.parametrize(
    "ohlc",
    [
        (-0.053, 0.100, -1.200, -1.163),
        (0.0, 1.0, 0.0, 0.5),
    ],
)
def test_validate_bars_rejects_non_positive_equity_prices(
    instrument_id: str, ohlc: tuple[float, float, float, float]
) -> None:
    open_, high_, low_, close_ = ohlc
    bar = Bar(instrument_id, _DAY, open_, high_, low_, close_, 1000.0)

    with pytest.raises(BarValidationError, match="non-positive equity price"):
        validate_bars([bar], instrument_id, "1d", _START, _END)


def test_validate_bars_still_allows_zero_price_for_prediction_market_settlement() -> None:
    bar = Bar("polymarket:0xabc", _DAY, 0.0, 0.0, 0.0, 0.0, 10.0)

    validate_bars([bar], "polymarket:0xabc", "1d", _START, _END)


def test_detect_qfq_basis_restatement_flags_multiplicative_dividend_and_legacy_negative_bar() -> (
    None
):
    day = date(2020, 9, 2)
    # 1. Small 0.5% multiplicative dividend shifts all OHLC by exact constant ratio 0.995.
    stored_pos = {day: (100.0, 105.0, 98.0, 102.0)}
    fetched_div = {day: tuple(p * 0.995 for p in stored_pos[day])}
    change = detect_qfq_basis_restatement("ashare_equity:600519.SH", "1d", stored_pos, fetched_div)
    assert change is not None
    assert change.sample_date == day
    assert change.rel_diff == pytest.approx(0.005)

    # 2. Legacy negative additive-qfq bar against positive multiplicative fetch triggers resync.
    stored_neg = {day: (-0.053, 0.100, -1.200, -1.163)}
    fetched_mult = {day: (6.545, 6.802, 6.513, 6.666)}
    legacy = detect_qfq_basis_restatement("ashare_equity:000408.SZ", "1d", stored_neg, fetched_mult)
    assert legacy is not None
    assert legacy.sample_date == day
    assert legacy.rel_diff == 1.0

    # 3. Single-field positive corruption still returns None (refused as SERIES_CONFLICT).
    fetched_corrupt = {day: (200.0, 200.0, 98.0, 102.0)}
    assert (
        detect_qfq_basis_restatement("ashare_equity:600519.SH", "1d", stored_pos, fetched_corrupt)
        is None
    )
