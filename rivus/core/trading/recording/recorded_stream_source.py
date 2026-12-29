"""Backing store contract behind a :class:`RecordedStream`."""

from abc import ABC, abstractmethod
from typing import Generic, Iterator, TypeVar

T = TypeVar("T")


class RecordedStreamSource(ABC, Generic[T]):
    """Supplies rows to a :class:`RecordedStream`."""

    @abstractmethod
    def row_count(self) -> int:
        """Total rows available, without materializing them."""

    @abstractmethod
    def iter_rows(self) -> Iterator[T]:
        """Return a FRESH iterator over every row, in recorded order.

        Called once per pass. ``AlphaEvaluator.evaluate`` alone makes three or
        more passes over the score stream, so returning a previously-exhausted
        iterator would silently produce empty results on the second pass.
        """
