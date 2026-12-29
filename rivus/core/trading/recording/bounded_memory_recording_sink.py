"""Retention-windowed sink for ``RecordingMode.BOUNDED_MEMORY``."""

from collections import deque
from typing import Deque, TypeVar

from rivus.core.trading.recording.deque_stream_source import DequeStreamSource
from rivus.core.trading.recording.list_stream_source import ListStreamSource
from rivus.core.trading.recording.recorded_stream import RecordedStream
from rivus.core.trading.recording.sink import RecordingSink
from rivus.core.trading.recording.types import RecordedStreamKind, RecordingStats

T = TypeVar("T")


class BoundedMemoryRecordingSink(RecordingSink[T]):
    """Keeps only the most recent ``max_rows`` rows, counting what it evicts.

    Exists for paper/live. They share ``TradingEngine`` with backtest but run
    indefinitely and never call ``_finalize`` (see ``trading_engine.py``'s own
    note that ``_finalize`` is a no-op there), so an ``IN_MEMORY`` sink is
    never drained and grows for the life of the process -- at a 1s primary
    frequency that is ~86,400 score rows per day, forever. Spilling is not
    available either: a realtime process has no per-job scratch directory.

    The eviction is genuine data loss, which is why :meth:`stats` reports
    ``dropped_rows``. A ring buffer that quietly discarded rows would be
    indistinguishable from one that never filled -- exactly the ambiguity
    ``flush_count`` exists to remove for the spilling sink.

    :meth:`flush` is a no-op and ``flush_count`` is always 0: nothing is
    written out, so reporting a flush would claim a drain that never happened.
    """

    def __init__(self, kind: RecordedStreamKind, max_rows: int) -> None:
        if max_rows <= 0:
            raise ValueError(
                f"BoundedMemoryRecordingSink({kind}) requires positive max_rows, got {max_rows}"
            )
        self._kind = kind
        self._max_rows = max_rows
        self._rows: Deque[T] = deque(maxlen=max_rows)
        self._dropped_rows = 0
        self._closed = False

    def append(self, row: T) -> None:
        if self._closed:
            raise RuntimeError(
                f"BoundedMemoryRecordingSink({self._kind}) is closed and cannot append"
            )
        # ``deque(maxlen=...)`` evicts silently, so the count is taken from the
        # pre-append length rather than inferred afterwards.
        if len(self._rows) == self._max_rows:
            self._dropped_rows += 1
        self._rows.append(row)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        self._closed = True

    def discard(self) -> None:
        """Release the retention window. Does not mark the sink closed.

        Reached from ``TradingEngine.stop()`` via ``RunRecorder.discard()``, so
        a long-lived paper/live process hands its rows back at shutdown instead
        of holding them until the engine object is collected. It is
        ``RunRecorder``, not this method, that makes the release permanent and
        refuses further reads -- this method only empties the deque.
        Deliberately does not set ``self._closed``: doing so would make
        :meth:`append` raise, and a bar already in flight when ``stop()`` runs
        can still reach ``append`` after this method returns.

        Overrides the contract's no-op default. It is NOT what bounds this
        sink: ``deque(maxlen=...)`` evicts on every :meth:`append` whether or
        not this is ever called, so the residency guarantee does not depend on
        shutdown running.

        The drop counter is deliberately not reset -- it is history, not
        residency.
        """
        self._rows.clear()

    def stats(self) -> RecordingStats:
        return RecordingStats(
            kind=self._kind,
            buffered_rows=len(self._rows),
            flushed_rows=0,
            flush_count=0,
            dropped_rows=self._dropped_rows,
        )

    def open_stream(self) -> RecordedStream[T]:
        """Return a read handle over the retention window.

        Before ``close`` the handle aliases the live deque, so a mid-run reader sees the window as
        it stands when it iterates. After :meth:`close` it snapshots instead: ``_finalize`` vends
        these handles onto ``EngineResult`` and :meth:`discard` clears the deque IN PLACE, which
        would otherwise silently empty a result the caller already holds. The snapshot is bounded by
        ``max_rows``; ``ListStreamSource`` copies, so the deque is passed straight through.
        ``RunRecorder`` refuses a read once ``discard()`` has run without a prior ``close()``.
        """
        if self._closed:
            return RecordedStream(self._kind, ListStreamSource(self._rows))
        return RecordedStream(self._kind, DequeStreamSource(self._rows))
