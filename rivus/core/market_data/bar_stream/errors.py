"""Errors of ``rivus.core.market_data.bar_stream``."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from rivus.core.market_data.bar_stream.bar.errors import BarSeedError
from rivus.core.market_data.bar_stream.shared.errors import SharedBarError


class SeedOrderViolatedError(BarSeedError):
    """The subject's last entry is not a seed marker: a producer already claimed it, so a seed
    would append older bars after live ones, or an earlier seed was interrupted. Nothing was
    published."""


class FutureHeartbeatError(SharedBarError):
    """A future-dated heartbeat would look fresh forever; it is rejected, not trusted."""


class InvalidSegmentError(SharedBarError):
    """Wrong stream, non-finite or impossible OHLCV, misaligned start, or a foreign epoch."""


class ProducerTakeoverError(SharedBarError):
    """A successor took the stream; the interval between producers is unobserved."""

    def __init__(
        self,
        message: str,
        gap_start: Optional[datetime] = None,
        gap_end: Optional[datetime] = None,
    ) -> None:
        super().__init__(message)
        self.gap_start = gap_start
        self.gap_end = gap_end


class SeqGapError(SharedBarError):
    """A segment is missing, or the reader's cursor is ahead of the watermark."""


class StaleHeartbeatError(SharedBarError):
    """The producer is dead or partitioned; a consumer must stop deciding."""


class VersionMismatchError(SharedBarError):
    """``fold_version`` or ``schema_version`` differs; mixing folds is never allowed."""


class WriterFencedError(SharedBarError):
    """Another writer appended to the subject first; this writer must stop, not retry."""


class WriterFencedAfterEvictionError(WriterFencedError):
    """The broker reports last sequence 0 for a token above 0: retention evicted the writer's
    last message (or the token was never written). The publish is refused either way, because a
    zombie holding the old token looks exactly like the live sole writer here. The recovery is a
    restart: ``TickBarProducer.start()`` reads the empty subject and re-claims from token 0."""
