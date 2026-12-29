"""Every typed failure of the shared bar path, importable from one module."""

from __future__ import annotations

from rivus.core.market_data.bar_stream.bar.errors import BarStreamDecodeError
from rivus.core.market_data.bar_stream.broker.errors import NatsConnectError
from rivus.core.market_data.bar_stream.errors import (
    FutureHeartbeatError,
    InvalidSegmentError,
    ProducerTakeoverError,
    SeqGapError,
    StaleHeartbeatError,
    VersionMismatchError,
    WriterFencedAfterEvictionError,
    WriterFencedError,
)
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError
from rivus.core.market_data.bar_stream.stream.errors import (
    StreamExcludedError,
    StreamNotProducedError,
    StreamTooOldError,
)

__all__ = [
    "BarStreamDecodeError",
    "FutureHeartbeatError",
    "InvalidSegmentError",
    "NatsConnectError",
    "ProducerTakeoverError",
    "SeqGapError",
    "SharedBarError",
    "StaleHeartbeatError",
    "StreamExcludedError",
    "StreamNotProducedError",
    "StreamTooOldError",
    "VersionMismatchError",
    "WriterFencedAfterEvictionError",
    "WriterFencedError",
]
