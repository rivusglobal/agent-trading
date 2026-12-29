"""Small value types and enums of ``rivus.core.market_data.bar_stream.seed``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from rivus.core.market_data.bar_stream.stream.key import StreamKey


@dataclass(frozen=True)
class SeedResult:
    """``published`` bars were appended; ``already_seeded`` means the subject ended in a seed marker
    and nothing was written. ``seeded_from`` / ``seeded_through`` are the marker's window."""

    stream: StreamKey
    published: int
    already_seeded: bool
    seeded_from: datetime
    seeded_through: datetime
