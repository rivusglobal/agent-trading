"""Protocol for one published timeline file with a two-phase commit."""

from typing import Callable, Protocol, Sequence

import pyarrow as pa

from rivus.core.backtesting.bar_snapshot import BarSnapshot

SnapshotTableBuilder = Callable[[Sequence[BarSnapshot]], pa.Table]


class TimelineWriter(Protocol):
    """Lifecycle: ``write_chunk``* -> ``close`` -> ``commit``; ``abort`` on any failure.

    ``abort`` is idempotent and removes even an already committed destination.
    """

    def write_chunk(self, chunk: Sequence[BarSnapshot]) -> None: ...

    def close(self) -> None: ...

    def commit(self) -> None: ...

    def abort(self) -> None: ...
