"""Write-through Parquet sink for ``RecordingMode.SPILL``."""

import os
from pathlib import Path
from typing import List, TypeVar

import pyarrow.parquet as pq

from rivus.core.trading.recording.codec import RecordingCodec
from rivus.core.trading.recording.parquet_stream_source import (
    IN_FLIGHT_SUFFIX,
    ParquetStreamSource,
    part_name,
)
from rivus.core.trading.recording.recorded_stream import RecordedStream
from rivus.core.trading.recording.sink import RecordingSink
from rivus.core.trading.recording.types import RecordedStreamKind, RecordingStats

T = TypeVar("T")


class ParquetRecordingSink(RecordingSink[T]):
    """Buffers ``flush_rows`` rows, then writes one Parquet part per flush.

    One file per flush because a Parquet file has no footer until closed: a single writer lost
    the whole run on SIGKILL. Parts are written as ``.partial`` and atomically renamed.

    Flushes only on buffer-full and :meth:`close`, never by time (row-group boundaries must be a
    pure function of row count for reproducibility). An empty flush writes nothing and does not
    increment ``flush_count``.
    """

    def __init__(
        self,
        kind: RecordedStreamKind,
        codec: RecordingCodec[T],
        directory: Path,
        flush_rows: int,
    ) -> None:
        if flush_rows <= 0:
            raise ValueError(f"ParquetRecordingSink flush_rows must be positive, got {flush_rows}")
        self._kind = kind
        self._codec = codec
        self._directory = directory
        self._flush_rows = flush_rows
        self._buffer: List[T] = []
        self._flushed_rows = 0
        self._flush_count = 0
        self._part_index = 0
        self._closed = False
        # Opened with the schema so a stream that records nothing still leaves
        # a valid zero-row part, and ``open_stream`` never has to special-case
        # an empty directory.
        self._open_part()

    def _open_part(self) -> None:
        self._part_path = self._directory / part_name(self._codec.filename, self._part_index)
        self._in_flight_path = self._part_path.with_name(self._part_path.name + IN_FLIGHT_SUFFIX)
        self._writer = pq.ParquetWriter(self._in_flight_path, self._codec.schema)

    def _publish_part(self) -> None:
        """Close the in-flight part and publish it under its readable name."""
        self._writer.close()
        os.replace(self._in_flight_path, self._part_path)
        self._part_index += 1

    def append(self, row: T) -> None:
        if self._closed:
            raise RuntimeError(f"ParquetRecordingSink({self._kind}) is closed and cannot append")
        self._buffer.append(row)
        if len(self._buffer) >= self._flush_rows:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        if self._closed:
            raise RuntimeError(f"ParquetRecordingSink({self._kind}) is closed and cannot flush")
        table = self._codec.encode(self._buffer)
        self._writer.write_table(table)
        self._flushed_rows += len(self._buffer)
        self._flush_count += 1
        # Drop the buffer and the encoded table before returning: holding
        # either alongside the next batch would double the transient this
        # bound exists to cap.
        self._buffer = []
        del table
        self._publish_part()
        self._open_part()

    def close(self) -> None:
        if self._closed:
            return
        self.flush()
        self._closed = True
        # Publishes the part opened by the last flush (or by __init__ for a
        # stream that recorded nothing): a zero-row part, so the readable set
        # is never empty and row counts are unchanged.
        self._publish_part()

    def stats(self) -> RecordingStats:
        return RecordingStats(
            kind=self._kind,
            buffered_rows=len(self._buffer),
            flushed_rows=self._flushed_rows,
            flush_count=self._flush_count,
        )

    def open_stream(self) -> RecordedStream[T]:
        if not self._closed:
            raise RuntimeError(
                f"ParquetRecordingSink({self._kind}) must be closed before reading: its "
                "in-flight part has no readable footer until its writer is closed"
            )
        return RecordedStream(self._kind, ParquetStreamSource(self._directory, self._codec))
