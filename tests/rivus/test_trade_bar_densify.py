"""Dense prediction-market trade-bar alignment shares ``bar_builder.bucket_start_for_timestamp``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from rivus.core.market_data.bars.bar_builder import bucket_start_for_timestamp
from rivus.core.market_data.client import Bar
from rivus.core.prediction_markets.data import trade_bar_densify
from rivus.core.prediction_markets.data.trade_bar_densify import (
    DensifyCarryState,
    densify_trade_bars,
    densify_trade_day_slice,
)
from rivus.core.prediction_markets.data.types import DensifyDaySlice


def test_trade_bar_densify_shares_bar_builder_bucket_start_and_preserves_grid() -> None:
    assert trade_bar_densify.bucket_start_for_timestamp is bucket_start_for_timestamp

    day1 = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    day2 = day1 + timedelta(days=1)
    first_trade_ts = day1 + timedelta(hours=23)
    second_trade_ts = day2 + timedelta(hours=1)
    sparse = [
        Bar(
            instrument_id="polymarket:test-contract",
            timestamp=first_trade_ts,
            open=0.40,
            high=0.45,
            low=0.38,
            close=0.42,
            volume=120.0,
        ),
        Bar(
            instrument_id="polymarket:test-contract",
            timestamp=second_trade_ts,
            open=0.42,
            high=0.50,
            low=0.41,
            close=0.48,
            volume=80.0,
        ),
    ]

    dense_full = densify_trade_bars(sparse, day1, day2 + timedelta(hours=3), "1h")
    assert [b.timestamp for b in dense_full] == [
        day1 + timedelta(hours=23),
        day2,
        day2 + timedelta(hours=1),
        day2 + timedelta(hours=2),
    ]
    assert dense_full[1].open == dense_full[1].close == 0.42
    assert dense_full[1].volume == 0.0
    assert dense_full[3].open == dense_full[3].close == 0.48
    assert dense_full[3].volume == 0.0

    part1, carry = densify_trade_day_slice(
        [sparse[0]],
        DensifyDaySlice("polymarket:test-contract", day1, day2, "1h", None),
        DensifyCarryState(),
    )
    part2, _ = densify_trade_day_slice(
        [sparse[1]],
        DensifyDaySlice("polymarket:test-contract", day2, day2 + timedelta(hours=3), "1h", None),
        carry,
    )
    assert [(b.timestamp, b.close, b.volume) for b in part1 + part2] == [
        (b.timestamp, b.close, b.volume) for b in dense_full
    ]
