"""Handle the vendor-boundary hook uses to report what a vendor call returned."""

from __future__ import annotations

from collections.abc import Sequence

from rivus.core.market_data.ingestion_ledger.closed_bar import ClosedBar


class CallProbe:
    """Holds the returned bars UNREAD: nothing here touches them, so an unrecorded fetch
    (no active run) is byte-for-byte behaviour-neutral. Bars are inspected only by
    ``IngestionRun`` while building a row."""

    def __init__(self) -> None:
        self.reported = False
        self.bars: Sequence[ClosedBar] | None = None

    def returned(self, bars: Sequence[ClosedBar] | None) -> None:
        self.reported = True
        self.bars = bars
