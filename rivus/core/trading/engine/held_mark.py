"""One held position's mark source and the time of the price behind it."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from rivus.core.trading.engine.market.mark_types import MarkSource


@dataclass(frozen=True)
class HeldMark:
    """``as_of`` is the bar timestamp or the book snapshot time; ``None`` exactly when UNPRICED."""

    instrument_id: str
    source: MarkSource
    as_of: Optional[datetime]

    def __post_init__(self) -> None:
        if (self.source is MarkSource.UNPRICED) != (self.as_of is None):
            raise ValueError("HeldMark.as_of must be None exactly when the source is UNPRICED")
