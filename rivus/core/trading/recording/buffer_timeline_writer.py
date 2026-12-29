"""Timeline file accumulated in memory and handed to a storage backend on commit."""

from typing import TYPE_CHECKING, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from rivus.core.backtesting.bar_snapshot import BarSnapshot
from rivus.core.trading.recording.timeline_writer import SnapshotTableBuilder

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


class BufferTimelineWriter:
    """Peak memory is O(chunk) rows + O(total compressed bytes): the backend takes one payload."""

    def __init__(
        self,
        schema: pa.Schema,
        build: SnapshotTableBuilder,
        backend: "StorageBackend",
        key: str,
    ) -> None:
        self._build = build
        self._backend = backend
        self._key = key
        self._closed = False
        self._written = False
        self._sink = pa.BufferOutputStream()
        self._writer = pq.ParquetWriter(self._sink, schema)

    def write_chunk(self, chunk: Sequence[BarSnapshot]) -> None:
        table = self._build(chunk)
        if table.num_rows:
            self._writer.write_table(table)
        del table

    def close(self) -> None:
        self._closed = True
        self._writer.close()

    def commit(self) -> None:
        self._backend.write_bytes(self._key, self._sink.getvalue().to_pybytes())
        self._written = True

    def abort(self) -> None:
        try:
            if not self._closed:
                self._closed = True
                self._writer.close()
        finally:
            if self._written:
                self._backend.delete(self._key)
