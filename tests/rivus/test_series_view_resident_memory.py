"""Frozen bar series views: equal reads, compact bytes per bar, refusal past the budget."""

from __future__ import annotations

import tracemalloc
from datetime import datetime, timedelta, timezone

import pytest

from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.fields.constant import BUILTIN_BAR_FIELD_TO_BAR_ATTR
from rivus.core.market_data.fields.field import series_view
from rivus.core.market_data.fields.field.series_view import (
    ProviderBarViews,
    SeriesViewsTooLargeError,
    _bar_view,
)

T0 = datetime(2025, 10, 22, tzinfo=timezone.utc)
STEP = timedelta(seconds=15)
GAME_BARS = 6_000
N_SERIES = 40


def _bars(inst: str, k: int) -> list[Bar]:
    start = T0 + timedelta(days=k)
    return [
        Bar(
            instrument_id=inst,
            timestamp=start + n * STEP,
            frequency=Frequency.S_15,
            open=0.4 + n * 1e-5,
            high=0.5 + n * 1e-5,
            low=0.3 + n * 1e-5,
            close=0.45 + n * 1e-5,
            volume=float(n % 7),
            trade_count=n % 5,
            vwap=0.44,
            quote_volume=float(n),
            base_volume=float(n) + 0.5,
        )
        for n in range(GAME_BARS)
    ]


class _Provider:
    def __init__(self, n: int) -> None:
        self.n = n

    def get_bars(self, instrument_id: str, lookback: int, frequency: str) -> list[Bar]:
        return _bars(instrument_id, int(instrument_id[1:]))


def test_frozen_views_match_per_field_build() -> None:
    views = ProviderBarViews(_Provider(1), frozen=True)
    bars = _bars("g0", 0)
    for name in BUILTIN_BAR_FIELD_TO_BAR_ATTR:
        got, want = views.view("g0", "15s", name), _bar_view(bars, name)
        assert got is not None
        assert got.timestamps == want.timestamps
        assert list(got.values) == list(want.values)
        assert (got.traded_bars, got.uncovered_traded_bars) == (
            want.traded_bars,
            want.uncovered_traded_bars,
        )


def test_resident_bytes_per_bar_stay_compact() -> None:
    views = ProviderBarViews(_Provider(N_SERIES), frozen=True)
    names = list(BUILTIN_BAR_FIELD_TO_BAR_ATTR)
    tracemalloc.start()
    try:
        for k in range(N_SERIES):
            for name in names:
                views.view(f"g{k}", "15s", name)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    per_bar = peak / (N_SERIES * GAME_BARS)
    # lists of per-field datetimes and floats plus retained Bars cost ~1100 B/bar
    assert per_bar < 250


def test_views_beyond_the_budget_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(series_view, "MAX_RESIDENT_VIEW_BYTES", GAME_BARS * 200)
    views = ProviderBarViews(_Provider(2), frozen=True)
    views.view("g0", "15s", "close")
    with pytest.raises(SeriesViewsTooLargeError, match="2 series holding 12000 bars"):
        views.view("g1", "15s", "close")
