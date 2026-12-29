"""Lazy, re-iterable read handle over a recorded stream."""

from typing import Generic, Iterator, Sequence, TypeVar

from rivus.core.trading.recording.list_stream_source import ListStreamSource
from rivus.core.trading.recording.recorded_stream_source import RecordedStreamSource
from rivus.core.trading.recording.types import RecordedStreamKind

T = TypeVar("T")


class RecordedStream(Generic[T]):
    """What an ``EngineResult`` carries instead of a per-bar list.

    Deliberately has NO ``__getitem__``. Random access is exactly the access
    pattern that forces a full materialization, which is what this type exists
    to remove.
    Re-iterable and lazy: each ``iter()`` is a fresh pass; on the spilled backing peak memory is one
    Parquet row group, never O(rows).
    """

    def __init__(self, kind: RecordedStreamKind, source: RecordedStreamSource[T]) -> None:
        self._kind = kind
        self._source = source

    @classmethod
    def from_rows(cls, kind: RecordedStreamKind, rows: Sequence[T]) -> "RecordedStream[T]":
        """Build an in-memory stream from rows that did not come from a sink."""
        return cls(kind, ListStreamSource(rows))

    @property
    def kind(self) -> RecordedStreamKind:
        return self._kind

    def __len__(self) -> int:
        return self._source.row_count()

    def __iter__(self) -> Iterator[T]:
        return self._source.iter_rows()

    def __bool__(self) -> bool:
        """Always raises: a recorded stream has no truth value.

        Truthiness would conflate an EMPTY stream with an ABSENT one (``None``);
        callers say which they mean via ``is None`` or :meth:`is_empty`.
        """
        raise TypeError(
            f"RecordedStream({self._kind}) has no truth value: use `is_empty()` to test "
            "for an empty stream, or `is not None` to test for an absent one"
        )

    def is_empty(self) -> bool:
        """True when the stream exists but recorded zero rows."""
        return self._source.row_count() == 0

    def first(self) -> T:
        """Return the first row. Raises when the stream is empty."""
        for row in self._source.iter_rows():
            return row
        raise ValueError(f"RecordedStream({self._kind}) is empty and has no first row")
