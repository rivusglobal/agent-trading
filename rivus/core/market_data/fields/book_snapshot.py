"""Read-only order-book view consumed by the engine."""

from datetime import datetime
from typing import Protocol, Sequence


class BookSnapshot(Protocol):
    @property
    def timestamp(self) -> datetime: ...

    @property
    def bids(self) -> Sequence[tuple[float, float]]: ...

    @property
    def asks(self) -> Sequence[tuple[float, float]]: ...

    @property
    def is_valid(self) -> bool: ...
