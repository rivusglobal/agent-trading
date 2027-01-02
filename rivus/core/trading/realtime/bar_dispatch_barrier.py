"""Cross-instrument bar-dispatch barrier for paper/live.

Batches same-step primary bars so ``UnifiedRealtimeEngine`` evaluates the
strategy exactly once per logical timestamp step, instead of once per
arriving primary bar. Per-instrument bar *sealing* (``BarBuilder`` /
``BarDataProducer``) is unrelated to and
unaffected by this module — the barrier only decides when to release
already-sealed bars to the strategy-evaluation layer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Dict, FrozenSet, List, Optional, Set, Tuple

from rivus.core.market_data.bars.bar_builder import Bar

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BarrierRelease:
    """One completed (or force-advanced) dispatch step."""

    step_timestamp: datetime
    bars: Tuple[Bar, ...]
    force_advanced: bool
    missing_instrument_ids: FrozenSet[str]


class BarDispatchBarrier:
    """Accumulates sealed primary bars and releases one batch per step.

    Not thread-safe on its own: ``feed()`` is only ever called from inside
    ``UnifiedRealtimeEngine._dispatch_sealed_bars``, itself only ever called
    while the engine already holds ``self._get_state_lock()`` (both
    ``on_event`` and ``on_clock``). No locking is
    added here.
    """

    def __init__(
        self,
        *,
        primary_instrument_ids_provider: Callable[[], Set[str]],
        primary_frequency: str,
        timeout: timedelta,
    ) -> None:
        self._primary_instrument_ids_provider = primary_instrument_ids_provider
        self._primary_frequency = primary_frequency
        self._timeout = timeout
        self._pending: Dict[str, Bar] = {}
        self._pending_step_timestamp: Optional[datetime] = None
        self._released_through: Optional[datetime] = None
        self._late_bars_total = 0

    @property
    def late_bars_total(self) -> int:
        return self._late_bars_total

    @property
    def released_through(self) -> Optional[datetime]:
        return self._released_through

    def feed(
        self,
        bars: List[Bar],
        *,
        now: datetime,
        clock_closed_through: Optional[datetime] = None,
    ) -> Tuple[List[BarrierRelease], List[Bar]]:
        """Accumulate ``bars`` (already filtered to primary instrument+frequency
        bars) and return ``(releases, late_rejected_bars)`` produced by this
        call, in the order they were produced.

        When the caller has just run the producer's clock seal across all
        instruments, passing ``clock_closed_through`` (the latest bucket end
        guaranteed closed by that sweep) releases any partial step whose
        buckets are already closed instead of waiting the full ``timeout``.
        Event-driven calls leave it ``None`` so an early single-instrument
        close keeps waiting for siblings.
        """
        releases: List[BarrierRelease] = []
        late: List[Bar] = []
        # The expected set can shrink between calls (evict_retired_instrument).
        self._prune_shrunk_expected_set()

        # Step bookkeeping uses the bar's end/actionable instant (``end_ts``):
        # bars are start-aligned (``timestamp`` = interval start), so grouping
        # on the start would lag the wall-clock/event ``now`` by one bucket and
        # the stale-step timeout would force-advance partial steps.
        for bar in sorted(bars, key=lambda b: (b.end_ts, b.instrument_id)):
            if self._released_through is not None and bar.end_ts <= self._released_through:
                late.append(bar)
                continue

            if self._pending_step_timestamp is not None:
                if bar.end_ts < self._pending_step_timestamp:
                    # A bar OLDER than the step already accumulating. Reachable
                    # only across feed() calls (within one call bars are sorted
                    # by end_ts), when one instrument's feed seals a step or
                    # more behind another's. It is late in exactly the same
                    # sense as the released_through case above — its step was
                    # superseded before it arrived, and releasing it now would
                    # step the engine backwards in time. Accumulating it here
                    # instead is what produced the crash this guard fixes: it
                    # left ``_pending`` holding two different end_ts values, and
                    # the resulting mixed release violated ``process_step``'s
                    # one-shared-timestamp contract, killing a
                    # paper engine with ValueError. The caller still stores
                    # every late bar (``barrier_late_bar_rejected`` ->
                    # ``engine._store_bar``), so nothing is lost.
                    late.append(bar)
                    continue
                if bar.end_ts > self._pending_step_timestamp:
                    releases.extend(self._force_advance())

            if self._pending_step_timestamp is None:
                self._pending_step_timestamp = bar.end_ts

            self._pending[bar.instrument_id] = bar
            self._prune_shrunk_expected_set()

            expected = self._primary_instrument_ids_provider()
            if self._pending and set(self._pending) == expected:
                releases.append(self._release(force_advanced=False))

        # A step already holding every expected instrument (the set shrank)
        # completes without a new bar arriving.
        if self._pending_step_timestamp is not None:
            expected = self._primary_instrument_ids_provider()
            clock_closed = (
                clock_closed_through is not None
                and self._pending_step_timestamp <= clock_closed_through
            )
            if self._pending and set(self._pending) == expected:
                releases.append(self._release(force_advanced=False))
            elif (
                not expected or clock_closed or now - self._pending_step_timestamp >= self._timeout
            ):
                releases.extend(self._force_advance())

        self._late_bars_total += len(late)
        return releases, late

    def _prune_shrunk_expected_set(self) -> None:
        expected = self._primary_instrument_ids_provider()
        stale_instrument_ids = [
            instrument_id for instrument_id in self._pending if instrument_id not in expected
        ]
        for instrument_id in stale_instrument_ids:
            del self._pending[instrument_id]

    def _force_advance(self) -> List[BarrierRelease]:
        """Give up on the pending step: one release, or none when it holds no bar."""
        expected = self._primary_instrument_ids_provider()
        missing = frozenset(expected - set(self._pending))
        release = self._release(force_advanced=True, missing_instrument_ids=missing)
        present = sorted(bar.instrument_id for bar in release.bars)
        extra = {
            "step_timestamp": release.step_timestamp.isoformat(),
            "primary_frequency": self._primary_frequency,
            "present_instrument_ids": present,
            "missing_count": len(missing),
            "total_subscribed": len(expected),
        }
        if present:
            # A subscribed universe can be wider than what any single step trades
            # (e.g. every listed expiry of a rolling contract), so partial coverage
            # is structural, not a feed problem: INFO, and no id list (~100/second).
            logger.info("barrier_step_force_advanced", extra=extra)
            return [release]
        if missing:
            # No bar at all is a real outage whatever the subscription width.
            logger.warning(
                "barrier_step_force_advanced",
                extra={**extra, "missing_instrument_ids": sorted(missing)},
            )
        return []

    def _release(
        self,
        *,
        force_advanced: bool,
        missing_instrument_ids: FrozenSet[str] = frozenset(),
    ) -> BarrierRelease:
        step_timestamp = self._pending_step_timestamp
        if step_timestamp is None:
            raise RuntimeError("BarDispatchBarrier._release called with no pending step")
        release = BarrierRelease(
            step_timestamp=step_timestamp,
            bars=tuple(self._pending[instrument_id] for instrument_id in sorted(self._pending)),
            force_advanced=force_advanced,
            missing_instrument_ids=missing_instrument_ids,
        )
        self._released_through = step_timestamp
        self._pending = {}
        self._pending_step_timestamp = None
        return release
