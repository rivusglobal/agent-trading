"""Staging a series copies its monthly shards together, not one round trip after another."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.market_data.bars import provider as bar_provider
from rivus.core.market_data.bars.timestamp_convention import stamped_feather_bytes
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.research.features.bar.types import BarPrewarmRequest

pd = pytest.importorskip("pandas")

_INSTRUMENT = "us_equity:AAPL"
_MONTHS = 48
_ROUND_TRIP_SECONDS = 0.1


class _RemoteBackend(LocalStorageBackend):
    """A local store whose every object read costs a network round trip."""

    def read_bytes(self, key: str) -> bytes:
        time.sleep(_ROUND_TRIP_SECONDS)
        return super().read_bytes(key)


def _shard(session: datetime) -> bytes:
    columns = {name: [100.0] for name in ("open", "high", "low", "close")}
    frame = pd.DataFrame({"timestamp": [session], **columns, "volume": [1000.0]})
    return stamped_feather_bytes(frame, epoch=0)


def test_a_series_stages_in_far_less_than_one_round_trip_per_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = _RemoteBackend(root_dir=tmp_path / "cold")
    prefix = SeriesId(_INSTRUMENT, "1d").shard_prefix
    names = []
    for month in range(_MONTHS):
        session = datetime(2010 + month // 12, month % 12 + 1, 4, tzinfo=timezone.utc)
        names.append(f"{prefix}{session:%Y%m}_M.feather")
        backend.write_bytes(f"bar/consolidated/{names[-1]}", _shard(session))
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: backend)
    # Both epochs come from the database ledger.
    monkeypatch.setattr(bar_provider, "_series_epoch", lambda *_: 0)
    monkeypatch.setattr(bar_provider, "stored_shard_epoch", lambda *_: None)
    request = BarPrewarmRequest([_INSTRUMENT], "1d", None, {_INSTRUMENT: None})

    started = time.perf_counter()
    bar_provider.snapshot_bars(request, bar_root=tmp_path / "scratch")
    elapsed = time.perf_counter() - started

    assert (
        sorted(p.name for p in (tmp_path / "scratch" / "consolidated").glob("*.feather")) == names
    )
    assert elapsed < _MONTHS * _ROUND_TRIP_SECONDS / 2
