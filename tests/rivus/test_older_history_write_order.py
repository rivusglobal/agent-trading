"""A write killed part way through an older-history fill leaves the stored bars contiguous."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.market_data.bars import provider as bar_provider
from rivus.core.market_data.bars.bar_resync import ColdStoreMonthBatch, filling_older_history
from rivus.core.market_data.client import Bar
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.research.features.bar import shard_writer
from rivus.core.research.features.bar.shard_writer import BarShardWriter

_MONTHS = (8, 9, 10, 11)


def test_a_killed_older_history_write_keeps_the_newest_months(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    written: list[str] = []
    real = BarShardWriter._write_shard

    def killed_after_one(
        self: BarShardWriter,
        key: str,
        merged: bytes,
        version: str,
        superseded: bytes | None,
    ) -> str | None:
        if written:
            raise KeyboardInterrupt
        written.append(key)
        return real(self, key, merged, version, superseded)

    monkeypatch.setattr(BarShardWriter, "_write_shard", killed_after_one)
    monkeypatch.setattr(shard_writer, "current_series_epoch", lambda key: 0)
    bars = {
        f"2023{m:02d}": [
            Bar("tiingo_iex:S0", datetime(2023, m, 2, tzinfo=timezone.utc), 1, 1, 1, 1, 1)
        ]
        for m in _MONTHS
    }
    batch = ColdStoreMonthBatch(
        keys_by_month={month: f"bar/{month}.feather" for month in bars},
        bars_by_month=bars,
        excluded_tail_bars=0,
        source="tiingo_iex",
    )

    with filling_older_history(), pytest.raises(KeyboardInterrupt):
        bar_provider._write_cold_store_months(
            LocalStorageBackend(str(tmp_path)), SeriesId("tiingo_iex:S0", "1d"), batch
        )

    assert written == ["bar/202311.feather"]
