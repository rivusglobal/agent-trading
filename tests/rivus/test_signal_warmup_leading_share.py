from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pytest

from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.research.analysis import signal_warmup
from rivus.core.research.analysis.signal_row_key import SignalRowKey
from rivus.core.research.analysis.signal_warmup import summarize_warmup
from rivus.core.research.analysis.warmup.thresholds import WarmupThresholds
from rivus.core.research.analysis.warmup.types import WarmupDeclaration

# pandas via the module under test: a new test file importing it directly trips the lint runner's
# missing-stubs mypy error (import-untyped), which is keyed by file and so always reads as new.
pd = signal_warmup.pd
START = pd.Timestamp("2026-07-20", tz="UTC")
END = START + pd.Timedelta(days=3)
HOUR = pd.Timedelta(hours=1)


def _summary(first_bar_hours: int, first_row_hours: int) -> dict[str, Any]:
    bars = pd.date_range(START + first_bar_hours * HOUR, END, freq="1h")
    rows = pd.date_range(START + first_row_hours * HOUR, END, freq="1h")
    signal = pd.DataFrame({"a": np.arange(len(rows), dtype=float)}, index=rows)
    return summarize_warmup(
        signal,
        bars_by_instrument={"a": list(bars)},
        declaration=WarmupDeclaration(
            lookback_bars=1,
            bar_frequency=Frequency("1h"),
            row_key=next(iter(SignalRowKey)),
            window_start=START,
            window_end=END,
        ),
        thresholds=WarmupThresholds(
            max_interior_gap_bars=1,
            min_valid_instruments=1,
            large_gap=timedelta(days=1),
            large_gap_span_fraction=0.02,
        ),
    )


def test_a_day_late_first_bar_is_reported_as_missing_data_not_warmup() -> None:
    out = _summary(first_bar_hours=24, first_row_hours=25)
    assert out["leading_no_bar_share"] == pytest.approx(1 / 3)
    assert out["leading_unpopulated_share"] == pytest.approx(25 / 72)
    assert out["earliest_bar"] == (START + 24 * HOUR).isoformat()


def test_bars_from_the_start_leave_no_leading_no_bar_share() -> None:
    out = _summary(first_bar_hours=0, first_row_hours=1)
    assert out["leading_no_bar_share"] == 0.0
    assert out["leading_unpopulated_share"] == pytest.approx(1 / 72)


def test_bars_before_the_window_clamp_the_share_to_zero() -> None:
    out = _summary(first_bar_hours=-5, first_row_hours=1)
    assert out["leading_no_bar_share"] == 0.0


def test_a_signal_with_no_values_has_no_first_populated_row() -> None:
    rows = pd.date_range(START, END, freq="1h")
    out = summarize_warmup(
        pd.DataFrame({"a": np.nan}, index=rows),
        bars_by_instrument={"a": list(rows)},
        declaration=WarmupDeclaration(
            lookback_bars=1,
            bar_frequency=Frequency("1h"),
            row_key=next(iter(SignalRowKey)),
            window_start=START,
            window_end=END,
        ),
        thresholds=WarmupThresholds(
            max_interior_gap_bars=1,
            min_valid_instruments=1,
            large_gap=timedelta(days=1),
            large_gap_span_fraction=0.02,
        ),
    )
    assert out["first_populated"] is None
    assert out["leading_unpopulated_share"] is None
