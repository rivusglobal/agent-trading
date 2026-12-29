"""A ranged coverage read decodes a score file's footer once, not once per row group."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.core.infra.storage.base import RangeReadBackend, RangeReadStat
from rivus.core.research.analysis import signal_store

pd: Any = pytest.importorskip("pandas")


class _RangedBackend(LocalStorageBackend, RangeReadBackend):
    def range_reader(self) -> RangeReadBackend:
        return self

    def stat(self, key: str) -> RangeReadStat:
        return RangeReadStat(size=len(self.read_bytes(key)), version="v1")

    def read_range(self, key: str, offset: int, length: int, version: str) -> bytes:
        return self.read_bytes(key)[offset : offset + length]


def test_the_footer_is_decoded_once_however_many_row_groups_it_describes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    columns = [f"okx_perp:T{i:02d}-USDT-SWAP" for i in range(20)]
    index = pd.date_range("2025-01-01", periods=600, freq="1h", tz="UTC", name="timestamp")
    frame = pd.DataFrame(1.0, index=index, columns=columns)
    (tmp_path / "signals").mkdir()
    pq.write_table(
        pa.Table.from_pandas(frame), tmp_path / "signals" / "a.parquet", row_group_size=1
    )
    decodes: list[str] = []
    real = pq.ParquetFile

    def _counting(source: object, *args: object, **kwargs: object) -> object:
        if kwargs.get("metadata") is None:
            decodes.append("decode")
        return real(source, *args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", _counting)

    view = signal_store.load_signal_score_coverage_view(
        "a",
        backend=_RangedBackend(tmp_path),
        instruments=columns,
        window=(index[0], index[-1]),
    )

    assert len(decodes) == 1
    assert view is not None
    assert view.index.equals(index)
    assert view.scored_in_window == frozenset(columns)
