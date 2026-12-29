"""An EMPTY outcome for bars that every vendor tried genuinely lacks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from rivus.core.market_data.bars.ensure.outcome import Outcome
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text


@dataclass(frozen=True, kw_only=True)
class VendorLacksBarsOutcome(Outcome):
    """``vendors_tried`` are the candidate instrument ids the live backfill asked, in order.
    ``earliest_covered_start`` is the oldest bar already recorded for the series in the bar
    cache's coverage manifest; ``None`` when nothing is recorded (no stored bars at all)."""

    vendors_tried: tuple[str, ...]
    earliest_covered_start: datetime | None

    def describe(self) -> str:
        earliest = (
            "none recorded"
            if self.earliest_covered_start is None
            else self.earliest_covered_start.isoformat()
        )
        return (
            f"{self.request.describe()} status={self.status.value}: no vendor returned bars; "
            f"vendors tried: {clean_vendor_text(', '.join(self.vendors_tried))}; earliest "
            f"covered start: {earliest}: "
            f"{clean_vendor_text(self.detail)}"
        )
