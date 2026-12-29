"""Arrow codec contract for one recorded stream."""

from abc import ABC, abstractmethod
from typing import Generic, List, Sequence, TypeVar

import pyarrow as pa

T = TypeVar("T")


class RecordingCodec(ABC, Generic[T]):
    """Encodes a flush buffer to one Arrow table, and reads one back.

    Each stream spills to exactly ONE Parquet file, whose schema is LOSSLESS
    with respect to its row type. That is not the same schema as the published
    timeline artifact, which is deliberately lossy (it drops the bar, pending
    orders, flat positions, and most ``Signal`` / ``Trade`` fields). Keeping
    the spill lossless and private is what lets a spilled run reproduce a row
    exactly, while the published artifact stays byte-identical to what
    ``BacktestTimeline.to_parquet`` has always emitted.
    """

    @property
    @abstractmethod
    def filename(self) -> str:
        """Name of the single Parquet file this stream spills to."""

    @property
    @abstractmethod
    def schema(self) -> pa.Schema:
        """Lossless Arrow schema for this stream's row type."""

    @abstractmethod
    def encode(self, rows: Sequence[T]) -> pa.Table:
        """Encode one flush buffer into a single Arrow table."""

    @abstractmethod
    def decode(self, table: pa.Table) -> List[T]:
        """Decode one row group back into rows, in recorded order."""
