"""Write-through sink contract for one recorded stream."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from rivus.core.trading.recording.recorded_stream import RecordedStream
from rivus.core.trading.recording.types import RecordingStats

T = TypeVar("T")


class RecordingSink(ABC, Generic[T]):
    """Accepts rows during a run and yields a read handle at the end.

    Flush policy is fixed by contract and shared by every implementation:
    flush when the buffer is full, and once more at :meth:`close`. There is no
    time-based flush -- row-group boundaries must be a pure function of row
    count or the timeline's byte-equivalence guarantee goes nondeterministic. A
    flush with an empty buffer writes nothing and does not count.
    """

    @abstractmethod
    def append(self, row: T) -> None:
        """Record one row. Raises once the sink is closed."""

    @abstractmethod
    def flush(self) -> None:
        """Write the buffered rows out. A no-op when the buffer is empty."""

    @abstractmethod
    def close(self) -> None:
        """Flush what remains and release the sink's write resources."""

    @abstractmethod
    def stats(self) -> RecordingStats:
        """Current residency and drain counters."""

    @abstractmethod
    def open_stream(self) -> RecordedStream[T]:
        """Return a read handle over everything recorded so far."""

    def discard(self) -> None:
        """Release rows this sink is holding in memory.

        No-op by default: a Parquet sink holds at most one flush buffer, and a memory
        sink's rows are the checkpoint blob's source and must not be dropped.
        """
        return None
