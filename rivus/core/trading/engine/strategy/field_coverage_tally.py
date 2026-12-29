"""Run-level tally of the field-coverage skips a pipeline strategy hit (log-only).

``DataContext`` is rebuilt every evaluation and nothing reads its coverage skips on the
trading path, so a strategy reading an instrument id absent from the store returned no
intents on every tick with no signal. This folds each tick's exact per-key tally into
one run-level count and states it in a single warning at run end. It never changes what
a strategy sees. A run that raises before ``finalize``/``stop`` emits nothing.
"""

from __future__ import annotations

import logging
from typing import Mapping

from rivus.core.trading.engine.constant import (
    STRATEGY_FIELD_COVERAGE_LOG_MAX_ENTRIES,
    STRATEGY_FIELD_COVERAGE_MAX_TRACKED_KEYS,
)

logger = logging.getLogger(__name__)

# (instrument_id, field_name, reason), the key ``DataContext.field_coverage_tally`` uses.
SkipKey = tuple[str, str, str]


class StrategyFieldCoverageTally:
    """Counts evaluations and, per skip key, the evaluations that hit it at least once."""

    def __init__(self) -> None:
        self._evaluations = 0
        self._ticks_missed: dict[SkipKey, int] = {}
        self._untracked_sightings = 0

    def record_evaluation(self, tick_tally: Mapping[SkipKey, int]) -> None:
        """Fold one evaluation in; keys past the tracking cap only bump an overflow counter."""
        self._evaluations += 1
        for key in tick_tally:
            if (
                key not in self._ticks_missed
                and len(self._ticks_missed) >= STRATEGY_FIELD_COVERAGE_MAX_TRACKED_KEYS
            ):
                self._untracked_sightings += 1
                continue
            self._ticks_missed[key] = self._ticks_missed.get(key, 0) + 1

    def emit_warning_and_reset(self) -> None:
        """Log one ``strategy_field_coverage_skips`` warning, or nothing when no skips."""
        evaluations = self._evaluations
        rows = sorted(
            self._ticks_missed.items(),
            key=lambda item: (item[1] != evaluations, -item[1], item[0]),
        )
        untracked_sightings = self._untracked_sightings
        self._ticks_missed = {}
        self._untracked_sightings = 0
        self._evaluations = 0
        if not rows:
            return
        entries = [
            {
                "instrument_id": instrument_id,
                "field_name": field_name,
                "reason": reason,
                "ticks_missed": ticks_missed,
                "evaluations": evaluations,
                "every_evaluation": ticks_missed == evaluations,
            }
            for (instrument_id, field_name, reason), ticks_missed in rows[
                :STRATEGY_FIELD_COVERAGE_LOG_MAX_ENTRIES
            ]
        ]
        logger.warning(
            "strategy_field_coverage_skips",
            extra={
                "evaluations": evaluations,
                "distinct_skips": len(rows),
                "total_ticks_missed": sum(ticks for _, ticks in rows),
                "every_evaluation_skips": sum(1 for _, ticks in rows if ticks == evaluations),
                "entries": entries,
                "omitted_count": len(rows) - len(entries) + untracked_sightings,
            },
        )
