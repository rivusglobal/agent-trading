"""List-backed sink for ``RecordingMode.IN_MEMORY``."""

from typing import List, TypeVar

from rivus.core.trading.recording.list_stream_source import ListStreamSource
from rivus.core.trading.recording.recorded_stream import RecordedStream
from rivus.core.trading.recording.sink import RecordingSink
from rivus.core.trading.recording.types import RecordedStreamKind, RecordingStats

T = TypeVar("T")


class MemoryRecordingSink(RecordingSink[T]):
    """Holds every row for the run's lifetime -- the pre-spill residency.

    Kept because checkpointed (chained) runs cannot spill: the spill root is
    per-job scratch that the parent removes, and each chain segment is a
    separate job. Such runs stay O(bars elapsed); that limitation is the
    accepted consequence of the checkpoint decision, not an oversight.

    :meth:`flush` is a genuine no-op and ``flush_count`` is therefore always 0
    -- nothing is ever written out, so counting a "flush" here would report a
    drain that did not happen.
    """

    def __init__(self, kind: RecordedStreamKind) -> None:
        self._kind = kind
        self._rows: List[T] = []
        self._closed = False

    def append(self, row: T) -> None:
        if self._closed:
            raise RuntimeError(f"MemoryRecordingSink({self._kind}) is closed and cannot append")
        self._rows.append(row)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        self._closed = True

    def stats(self) -> RecordingStats:
        return RecordingStats(
            kind=self._kind,
            buffered_rows=len(self._rows),
            flushed_rows=0,
            flush_count=0,
        )

    def open_stream(self) -> RecordedStream[T]:
        return RecordedStream(self._kind, ListStreamSource(self._rows))
