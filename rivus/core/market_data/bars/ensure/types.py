"""Small value types and enums of ``rivus.core.market_data.bars.ensure``."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

from rivus.core.market_data.bars.ensure.bar_ensure_failed_error import BarEnsureFailedError
from rivus.core.market_data.bars.ensure.outcome import Outcome, OutcomeStatus
from rivus.core.market_data.bars.ensure.vendor_lacks_bars_error import VendorLacksBarsError
from rivus.core.market_data.bars.ensure.vendor_lacks_bars_outcome import VendorLacksBarsOutcome


@dataclass(frozen=True)
class NbaGameBarsRequest:
    """``instrument_ids`` (NBA game ids) at ``frequency`` over ``[window_start,
    window_end)``."""

    instrument_ids: Sequence[str]
    frequency: str
    window_start: datetime
    window_end: datetime


@dataclass(frozen=True)
class Outcomes:
    results: tuple[Outcome, ...]

    def count(self, status: OutcomeStatus) -> int:
        return sum(1 for result in self.results if result.status is status)

    def failed(self) -> tuple[Outcome, ...]:
        return tuple(
            r
            for r in self.results
            if r.status
            in (
                OutcomeStatus.PARTIAL,
                OutcomeStatus.EMPTY,
                OutcomeStatus.NOT_YET,
                OutcomeStatus.DEFERRED,
                OutcomeStatus.FAILED,
            )
        )

    def versions_digest(self) -> tuple[int, str]:
        """``(count, sha256)`` of the stored versions this report read: one sorted line of client,
        instrument, frequency, version id and stamp time per PRESENT / FETCHED / PARTIAL result. The
        run stamp carries this pair, so a rerun shows whether the data it read changed."""
        lines = sorted(
            "\t".join(
                (
                    r.request.client,
                    r.request.instrument_id,
                    r.request.frequency,
                    str(r.version_id),
                    "" if r.fetched_at is None else r.fetched_at.isoformat(),
                )
            )
            for r in self.results
            if r.status in (OutcomeStatus.PRESENT, OutcomeStatus.FETCHED, OutcomeStatus.PARTIAL)
        )
        return len(lines), hashlib.sha256("\n".join(lines).encode()).hexdigest()

    def require_all(self) -> None:
        """Raise ``BarEnsureFailedError`` naming every PARTIAL / EMPTY / NOT_YET / DEFERRED / FAILED
        result.

        ``VendorLacksBarsError`` when every failure is a vendor that genuinely lacks the bars."""
        failed = self.failed()
        if not failed:
            return
        lacking = tuple(r for r in failed if isinstance(r, VendorLacksBarsOutcome))
        if len(lacking) == len(failed):
            raise VendorLacksBarsError(lacking)
        raise BarEnsureFailedError(failed)
