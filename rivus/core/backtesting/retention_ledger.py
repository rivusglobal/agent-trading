"""Attribution for a short bar read under streaming replay.

1. History does not reach back that far (early window, late listing): legitimate.
2. The ``max_historical_bars`` cap. Reads are truncated to
   ``max(declared_warmup, max_historical_bars)``; asking for more is under-provisioning and
   ``MarketContext._assert_shortfall_is_not_undercapped`` raises ``ReadCapExceededError``
   (or ``UnprovisionedFrequencyError`` for a frequency with no cap entry).
3. Streaming retention evicted the bars: ``retention_span_for_strategy`` assumes one bar per
   interval, so a gappy series can lose needed bars. Only this is silent substitution.

Telling (3) from (1) needs the eviction record; from (2) it needs the RAW retained depth
before the lazy cap (relevant for a ``MarketContext`` built without a read-cap map). This
ledger carries both.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Mapping, Optional, Tuple


@dataclass(frozen=True)
class RetentionLedger:
    """Engine-owned record of what streaming retention has evicted, and from where.

    Built fresh per ``MarketContext`` snapshot rather than held for the life of
    the engine. ``_bar_timestamps`` is REASSIGNED (not mutated) by
    ``UnifiedBacktestEngine.__init__`` and ``set_historical_bars``, so a
    reference captured once would silently go on reading an orphaned dict and
    report a raw depth of zero for every series. The durable half is
    ``evicted_before``, which the engine owns and passes in.
    ``retained_timestamps`` is the raw retained pool, before the ``max_historical_bars`` cap.
    """

    retained_timestamps: Mapping[str, Mapping[str, List[datetime]]]
    evicted_before: Dict[Tuple[str, str], datetime] = field(default_factory=dict)

    def evicted_cutoff(self, instrument_id: str, frequency: str) -> Optional[datetime]:
        """The cutoff last applied to this series, or ``None`` if never evicted."""
        return self.evicted_before.get((instrument_id, frequency))

    def raw_depth_at(self, instrument_id: str, frequency: str, timestamp: datetime) -> int:
        """Count RAW retained bars at or before ``timestamp``, ignoring any read cap.

        Raises:
            KeyError: The series has no timestamp index. Callers reach this only
                for a key that already has an eviction record, and
                ``_slide_non_primary_window`` cannot evict from a series whose
                index is absent — so a miss here is a broken invariant, not a
                data gap, and must not be papered over with a default depth.
        """
        timestamps = self.retained_timestamps[instrument_id][frequency]
        return bisect.bisect_right(timestamps, timestamp)
