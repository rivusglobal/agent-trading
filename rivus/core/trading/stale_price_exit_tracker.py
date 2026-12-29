"""Bounded staleness clock for a held position whose own price feed goes dark.

"Stale" means only an EMPTY raw bar window (``get_raw_bar_field_or_empty`` returns ``[]``),
not ``_current_yes_price() is None``, which also covers a real 0.00 print.

It forces no immediate fill: no order fills without a sealed bar. Past the caller's threshold
the caller restates a FLAT exit on EVERY evaluation, so the position exits at the first price
that reappears.

Accepted residuals: ``_first_missing_at`` is never pruned; a latch could survive hold ->
flat -> re-hold only via engine settlement at expiry, after which the instrument is not
selected again.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict

from rivus.core.infra.wire_adapter import JsonMapping, JsonObject, is_datetime, is_mapping, is_str


class StalePriceExitTracker:
    """Per-instrument clock measuring continuous price-feed unavailability.

    Constructed fresh per strategy instance; holds only instance-level state,
    never class- or module-level, and persists nothing -- which is what keeps
    the calling strategies' ``supports_independent_windowing()`` claim true.
    """

    def __init__(self) -> None:
        self._first_missing_at: Dict[str, datetime] = {}

    def observe_missing(self, instrument_id: str, timestamp: datetime) -> float:
        """Record a missing observation and return elapsed continuous staleness.

        Latches ``timestamp`` as the first-continuously-missing instant on the
        first call for ``instrument_id`` (returning ``0.0``), and thereafter
        returns the seconds elapsed since that latch. It never clears itself --
        in particular, a caller that emits a forced exit off the returned value
        does NOT reset the clock, which is what makes the exit intent get
        restated on every subsequent evaluation while the feed stays dark.

        A ``timestamp`` strictly earlier than the latch raises ``ValueError``:
        the engine drives strategy evaluation from a monotonically
        non-decreasing clock, so a backwards timestamp is a caller bug, and
        clamping it to ``0.0`` would be a silent fallback that quietly defeats
        the threshold. Equal timestamps are legal and yield ``0.0``.
        """
        latched = self._first_missing_at.get(instrument_id)
        if latched is None:
            self._first_missing_at[instrument_id] = timestamp
            return 0.0
        elapsed = (timestamp - latched).total_seconds()
        if elapsed < 0.0:
            raise ValueError(
                f"observe_missing timestamp went backwards for {instrument_id!r}: "
                f"{timestamp.isoformat()} precedes the latched {latched.isoformat()}"
            )
        return elapsed

    def observe_present(self, instrument_id: str) -> None:
        """Clear the staleness latch for ``instrument_id``. Idempotent."""
        self._first_missing_at.pop(instrument_id, None)

    def export_runtime_state(self) -> JsonObject:
        """Return per-instrument staleness latches for restart persistence."""
        return {"first_missing_at": dict(self._first_missing_at)}

    def restore_runtime_state(self, state: JsonMapping) -> None:
        """Restore per-instrument staleness latches after a restart."""
        if "first_missing_at" not in state:
            raise KeyError("StalePriceExitTracker state missing required 'first_missing_at'")
        raw = state["first_missing_at"]
        if not is_mapping(raw):
            raise TypeError("StalePriceExitTracker first_missing_at must be a mapping")
        restored: Dict[str, datetime] = {}
        for instrument_id, timestamp in raw.items():
            if not is_str(instrument_id) or not is_datetime(timestamp):
                raise TypeError(
                    "StalePriceExitTracker first_missing_at entries must be (str, datetime)"
                )
            restored[instrument_id] = timestamp
        self._first_missing_at = restored
