"""List-backed stream source for ``RecordingMode.IN_MEMORY``."""

from typing import Iterator, List, Sequence, TypeVar

from rivus.core.trading.recording.recorded_stream_source import RecordedStreamSource

T = TypeVar("T")


class ListStreamSource(RecordedStreamSource[T]):
    """Serves rows from a Python list held for the run's lifetime.

    Used by checkpointed runs (no later chain segment can reach a spill directory) and by hand-built
    streams.
    """

    def __init__(self, rows: Sequence[T]) -> None:
        self._rows: List[T] = list(rows)

    def row_count(self) -> int:
        return len(self._rows)

    def iter_rows(self) -> Iterator[T]:
        return iter(self._rows)
