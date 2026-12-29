"""``get_bars_since`` skips only shards that hold months before the one asked for."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.feather as pf
import pytest
from numpy.testing import assert_allclose

from rivus.core.market_data.bars import provider as bar_provider
from rivus.core.market_data.bars.compact_shard import shard_ends_before
from rivus.core.market_data.bars.provider import HistoricalBarProvider
from rivus.core.market_data.bars.timestamp_convention import stamped_feather_bytes
from rivus.core.market_data.series.identity import SeriesId

_PREFIX = "us_equity_AAPL_1d_"
_INSTRUMENT = "okx_spot:BTC-USDT"
_FREQUENCY = "1d"
_SERIES_PREFIX = SeriesId(_INSTRUMENT, _FREQUENCY).shard_prefix


def _isolate_local(monkeypatch: pytest.MonkeyPatch, *, epoch: int = 0) -> None:
    monkeypatch.setattr(bar_provider, "_get_cold_store_backend", lambda: None)
    monkeypatch.setattr(bar_provider, "_s3_bucket_configured", lambda: False)
    monkeypatch.setattr(bar_provider, "_is_gcp_cloud_backend", lambda: False)
    monkeypatch.setattr(bar_provider, "_series_epoch", lambda *_: epoch)
    monkeypatch.delenv("RIVUS_BAR_NO_BACKFILL", raising=False)
    monkeypatch.delenv(bar_provider._BAR_CONVENTION_GATE_ENV, raising=False)


def _bars_frame(rows: list[tuple[datetime, float]]) -> pd.DataFrame:
    stamps = pd.to_datetime([ts for ts, _ in rows], utc=True)
    closes = [close for _, close in rows]
    return pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [c - 1.0 for c in closes],
            "high": [c + 2.0 for c in closes],
            "low": [c - 2.0 for c in closes],
            "close": closes,
            "volume": [10.0 + i for i in range(len(closes))],
        }
    )


def _write_shard(bar_root: Path, suffix: str, rows: list[tuple[datetime, float]]) -> Path:
    consolidated = bar_root / "consolidated"
    consolidated.mkdir(parents=True, exist_ok=True)
    path = consolidated / f"{_SERIES_PREFIX}{suffix}"
    path.write_bytes(stamped_feather_bytes(_bars_frame(rows), epoch=0))
    return path


def _spy_read_table(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    read_names: list[str] = []
    real_read_table = pf.read_table

    def _recording_read_table(source: object, *args: object, **kwargs: object) -> pa.Table:
        read_names.append(Path(str(source)).name)
        return real_read_table(source, *args, **kwargs)

    monkeypatch.setattr(pf, "read_table", _recording_read_table)
    return read_names


@pytest.mark.parametrize(
    ("name", "skipped"),
    [
        (_PREFIX + "202605.feather", True),
        (_PREFIX + "202605_M.feather", True),
        (_PREFIX + "e2_202605_M.feather", True),
        (_PREFIX + "202501-202605_R.feather", True),
        (_PREFIX + "202501-202606_R.feather", False),
        (_PREFIX + "202606_M.feather", False),
        (_PREFIX + "202607.feather", False),
        # An unread name is read: skipping it could drop rows.
        (_PREFIX + "latest.feather", False),
        # Wrong prefix or out-of-range month must never be skipped.
        ("202605_M.feather", False),
        ("us_equity_MSFT_1d_202605_M.feather", False),
        (_PREFIX + "202600_M.feather", False),
        (_PREFIX + "202513_M.feather", False),
        (_PREFIX + "202501-202513_R.feather", False),
    ],
)
def test_only_a_shard_wholly_before_the_month_is_skipped(name: str, skipped: bool) -> None:
    assert shard_ends_before(name, _PREFIX, date(2026, 6, 30)) is skipped


def test_get_bars_since_skips_older_shards_and_get_bars_reads_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_local(monkeypatch, epoch=0)

    older_r_rows = [
        (datetime(2026, 3, 10, tzinfo=timezone.utc), 101.5),
        (datetime(2026, 3, 20, tzinfo=timezone.utc), 102.5),
    ]
    older_m_rows = [
        (datetime(2026, 4, 15, tzinfo=timezone.utc), 110.25),
    ]
    spanning_r_rows = [
        (datetime(2026, 5, 25, tzinfo=timezone.utc), 120.75),
        (datetime(2026, 6, 5, tzinfo=timezone.utc), 125.5),
    ]
    after_m_rows = [
        (datetime(2026, 7, 2, tzinfo=timezone.utc), 130.0),
        (datetime(2026, 7, 15, tzinfo=timezone.utc), 132.25),
    ]
    unread_rows = [
        (datetime(2026, 8, 1, tzinfo=timezone.utc), 140.5),
    ]

    older_r = _write_shard(tmp_path, "202501-202603_R.feather", older_r_rows)
    older_m = _write_shard(tmp_path, "202604_M.feather", older_m_rows)
    spanning_r = _write_shard(tmp_path, "202605-202606_R.feather", spanning_r_rows)
    after_m = _write_shard(tmp_path, "202607_M.feather", after_m_rows)
    unread = _write_shard(tmp_path, "latest.feather", unread_rows)

    read_names = _spy_read_table(monkeypatch)
    provider = HistoricalBarProvider(bar_root=tmp_path, fetch_missing=False)

    since_bars = provider.get_bars_since(_INSTRUMENT, date(2026, 6, 15), _FREQUENCY)

    assert older_r.name not in read_names
    assert older_m.name not in read_names
    assert set(read_names) == {spanning_r.name, after_m.name, unread.name}

    expected_since = spanning_r_rows + after_m_rows + unread_rows
    assert [bar.timestamp for bar in since_bars] == [ts for ts, _ in expected_since]
    assert_allclose(
        [float(bar.close) for bar in since_bars],
        [close for _, close in expected_since],
        rtol=0,
        atol=0,
    )
    assert_allclose(
        [float(bar.open) for bar in since_bars],
        [close - 1.0 for _, close in expected_since],
        rtol=0,
        atol=0,
    )

    read_names.clear()
    all_bars = provider.get_bars(_INSTRUMENT, lookback=0, frequency=_FREQUENCY)

    assert set(read_names) == {
        older_r.name,
        older_m.name,
        spanning_r.name,
        after_m.name,
        unread.name,
    }
    expected_all = older_r_rows + older_m_rows + expected_since
    assert [bar.timestamp for bar in all_bars] == [ts for ts, _ in expected_all]
    assert_allclose(
        [float(bar.close) for bar in all_bars],
        [close for _, close in expected_all],
        rtol=0,
        atol=0,
    )


def test_get_bars_since_returns_empty_without_raising_or_backfill_when_all_shards_precede_since(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_local(monkeypatch, epoch=0)

    _write_shard(
        tmp_path,
        "202501-202603_R.feather",
        [(datetime(2026, 3, 10, tzinfo=timezone.utc), 101.5)],
    )
    _write_shard(
        tmp_path,
        "202604_M.feather",
        [(datetime(2026, 4, 15, tzinfo=timezone.utc), 110.25)],
    )

    read_names = _spy_read_table(monkeypatch)
    backfill_calls: list[tuple[str, str, Path]] = []

    def _record_backfill(instrument_id: str, frequency: str, bar_root: Path) -> None:
        backfill_calls.append((instrument_id, frequency, bar_root))

    monkeypatch.setattr(bar_provider, "_try_backfill", _record_backfill)

    monkeypatch.setenv("RIVUS_BAR_NO_BACKFILL", "1")
    assert (
        HistoricalBarProvider(bar_root=tmp_path).get_bars_since(
            _INSTRUMENT, date(2026, 6, 15), _FREQUENCY
        )
        == []
    )
    assert read_names == []
    assert backfill_calls == []

    monkeypatch.delenv("RIVUS_BAR_NO_BACKFILL", raising=False)
    assert (
        HistoricalBarProvider(bar_root=tmp_path).get_bars_since(
            _INSTRUMENT, date(2026, 6, 15), _FREQUENCY
        )
        == []
    )
    assert read_names == []
    assert backfill_calls == []

    empty_root = tmp_path / "no_shards_staged"
    empty_root.mkdir()
    monkeypatch.setenv("RIVUS_BAR_NO_BACKFILL", "1")
    with pytest.raises(RuntimeError, match="RIVUS_BAR_NO_BACKFILL"):
        HistoricalBarProvider(bar_root=empty_root).get_bars_since(
            _INSTRUMENT, date(2026, 6, 15), _FREQUENCY
        )
