"""Small value types and enums of ``rivus.core.market_data.bar_stream.stream``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from rivus.core.market_data.bar_stream.stream.key import StreamKey


@dataclass(frozen=True)
class StreamClaim:
    stream: StreamKey
    claimed_at: datetime
    producer_epoch: int
    gap_start: Optional[datetime] = None
    seeded_from: Optional[datetime] = None
    seeded_through: Optional[datetime] = None

    def __post_init__(self) -> None:
        if self.claimed_at.tzinfo is None:
            raise ValueError("StreamClaim claimed_at must be timezone-aware")
        if self.producer_epoch < 1:
            raise ValueError(f"producer_epoch must be positive, got {self.producer_epoch}")
        if self.gap_start is not None:
            if self.gap_start.tzinfo is None:
                raise ValueError("StreamClaim gap_start must be timezone-aware")
            if self.gap_start > self.claimed_at:
                raise ValueError(
                    f"gap starts after the claim: {self.gap_start} > {self.claimed_at}"
                )
        if (self.seeded_from is None) != (self.seeded_through is None):
            raise ValueError("a seed marker carries seeded_from and seeded_through, or neither")
        if self.seeded_from is not None and self.seeded_through is not None:
            if self.seeded_from.tzinfo is None or self.seeded_through.tzinfo is None:
                raise ValueError("StreamClaim seed marker times must be timezone-aware")
            if self.seeded_through <= self.seeded_from:
                raise ValueError(
                    f"seed window ends before it starts: {self.seeded_from} >= "
                    f"{self.seeded_through}"
                )
            if self.seeded_through > self.claimed_at:
                raise ValueError(
                    f"seed window ends after the claim: {self.seeded_through} > {self.claimed_at}"
                )
