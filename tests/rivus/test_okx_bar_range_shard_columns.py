"""A bar-range backfill edit never loses what the stored shard already holds: quote_volume and
base_volume of stored rows, extra columns, and the series epoch stamp."""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from rivus.adapters.okx.bar_range_backfill import shards
from rivus.adapters.okx.bar_range_backfill.candle import Candle
from rivus.adapters.okx.bar_range_backfill.types import ShardSpan
from rivus.core.market_data.bars.timestamp_convention import (
    read_series_epoch,
    stamped_feather_bytes,
)

INSTRUMENT = "okx_perp:BTC-USDT-SWAP"
MONTH = "202609"
START = datetime(2026, 9, 1, tzinfo=timezone.utc)
SPAN = ShardSpan(MONTH, INSTRUMENT, START, START + timedelta(hours=5), "1h")
EPOCH = 7


def _candle(hour: int) -> Candle:
    price = 100.0 + hour
    return Candle(
        START + timedelta(hours=hour), price, price + 1, price - 1, price + 0.5,
        volume=10.0 + hour, base_volume=10.0 + hour, quote_volume=1000.0 + hour,
    )  # fmt: skip


def _stored(hours: list[int], quote: dict[int, float], base: dict[int, float]) -> bytes:
    rows = [
        {
            "timestamp": c.ts, "open": c.open, "high": c.high, "low": c.low, "close": c.close,
            "volume": c.base_volume, "quote_volume": quote.get(h, np.nan),
            "base_volume": base.get(h, np.nan), "instrument_id": INSTRUMENT, "extra": f"x{h}",
        }
        for h in hours
        for c in [_candle(h)]
    ]  # fmt: skip
    return stamped_feather_bytes(pd.DataFrame(rows), epoch=EPOCH)


def _frame(data: bytes) -> pd.DataFrame:
    frame = pd.read_feather(io.BytesIO(data))
    return frame.set_index(pd.to_datetime(frame["timestamp"], utc=True))


@pytest.fixture(autouse=True)
def _epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shards, "current_series_epoch", lambda _key: EPOCH)  # coordination store


def test_fill_missing_keeps_stored_quote_and_base_volume_and_inserts_the_hole() -> None:
    stored = _stored([0, 1, 3, 4], {0: 5.0, 1: 6.0, 3: 7.0}, {0: 50.0, 1: 60.0, 3: 70.0})
    edit = shards.fill_missing(stored, [_candle(h) for h in range(5)], SPAN)

    assert edit.new_bytes is not None
    after = _frame(edit.new_bytes)
    before = _frame(stored)
    assert edit.rows_added == 1
    kept = after.loc[before.index, ["volume", "quote_volume", "base_volume", "extra"]]
    pd.testing.assert_frame_equal(kept, before[kept.columns])
    assert after.at[START + timedelta(hours=2), "quote_volume"] == 1002.0
    assert after.at[START + timedelta(hours=2), "base_volume"] == 12.0
    assert read_series_epoch(edit.new_bytes) == EPOCH


def test_join_columns_fills_only_nulls_and_keeps_stored_values_extras_and_epoch() -> None:
    stored = _stored([0, 1, 2], {0: 5.0, 1: np.nan, 2: 7.0}, {0: 50.0, 1: np.nan, 2: np.nan})
    edit = shards.join_columns(stored, [_candle(h) for h in range(3)], SPAN)

    assert edit.new_bytes is not None
    after = _frame(edit.new_bytes)
    assert list(after["quote_volume"]) == [5.0, 1001.0, 7.0]
    assert list(after["base_volume"]) == [50.0, 11.0, 12.0]
    assert list(after["extra"]) == ["x0", "x1", "x2"]
    assert read_series_epoch(edit.new_bytes) == EPOCH
