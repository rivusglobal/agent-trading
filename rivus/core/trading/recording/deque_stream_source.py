"""Deque-backed stream source for ``RecordingMode.BOUNDED_MEMORY``."""

from typing import Deque, Iterator, TypeVar

from rivus.core.trading.recording.recorded_stream_source import RecordedStreamSource

T = TypeVar("T")


class DequeStreamSource(RecordedStreamSource[T]):
    """Serves the rows currently inside a bounded sink's retention window.

    Holds the deque itself rather than a snapshot copy, so a stream opened
    mid-run reflects the window as it stands when it is iterated. A realtime
    engine never stops appending, so copying at open time would only pick an
    arbitrary earlier moment, not a more stable one.

    :meth:`iter_rows` materializes a shallow list per iteration because a
    ``deque`` mutated during iteration raises ``RuntimeError``, and here the
    producer is the engine's own bar loop -- iteration and appends genuinely do
    overlap. The list is bounded by ``max_rows``, never by bars elapsed.
    """

    def __init__(self, rows: "Deque[T]") -> None:
        self._rows = rows

    def row_count(self) -> int:
        return len(self._rows)

    def iter_rows(self) -> Iterator[T]:
        return iter(list(self._rows))
