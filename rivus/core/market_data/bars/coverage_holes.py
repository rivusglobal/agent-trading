"""The holes of a bar window: what the coverage ledger does not yet prove, and what each hole is.

The remedy planner of bar prewarm. A window's holes are the window minus the ledger's usable
intervals (``PRESENT``, or an unexpired ``PROVEN_EMPTY``), taken through
:func:`required_coverage_end`, the freshness floor. Nothing here lists the cold store: a series
with no ledger rows has the whole window as one hole and is fetched again.

:class:`HoleKind` names the remedy a hole needs and tags every prewarm failure with it (the
``branch`` the compute worker stores).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from enum import StrEnum

from rivus.core.market_data.bars.freshness import required_coverage_end
from rivus.core.market_data.catalog.universe_asof import clamp_window_to_listing
from rivus.core.market_data.coverage_ledger import CoverageInterval, CoverageKind, uncovered
from rivus.core.market_data.coverage_ledger_hook import require_coverage_ledger
from rivus.core.market_data.series.identity import SeriesId
from rivus.core.market_data.trading_calendar import (
    is_calendar_bound_instrument,
    next_expected_session,
)


class HoleKind(StrEnum):
    """Which remedy a hole needs, and which one a prewarm failure came from."""

    TAIL_TOPUP = "tail_topup"
    GAP_TOPUP = "gap_topup"
    HEAD_TOPUP = "head_topup"
    COLD_MISS = "cold_miss"


@dataclass(frozen=True)
class Hole:
    """One uncovered span of a window and the remedy it needs.

    The vendor is asked for ``[start, end]``; the hole is closed when the ledger covers
    ``[start, required_end)``, the freshness floor, which may be earlier than ``end``. ``start``
    is None only for the windowless cold-miss fetch, which has no window to prove.
    """

    start: datetime | None
    end: datetime
    kind: HoleKind
    required_end: datetime


@dataclass(frozen=True)
class WindowCoverage:
    """The ledger's answer for one window: its holes, and when its stored part was last fetched.

    ``stored_fetched_at`` is the newest fetch time among the ``PRESENT`` intervals overlapping
    the window, None when none does.
    """

    holes: tuple[Hole, ...]
    stored_fetched_at: datetime | None


def expected_head(
    instrument_id: str, window_start: datetime, listing_date: date | None = None
) -> datetime:
    """The first instant a bar can exist in a window: at or after ``listing_date`` (when given)
    and, for a calendar-bound market, the next session when start falls on a weekend or holiday."""
    effective_start = window_start
    if listing_date is not None:
        effective_start = max(
            effective_start, datetime.combine(listing_date, time.min, tzinfo=timezone.utc)
        )
    if is_calendar_bound_instrument(instrument_id):
        return max(effective_start, next_expected_session(instrument_id, effective_start))
    return effective_start


def _kind(
    start: datetime,
    end: datetime,
    present: list[CoverageInterval],
) -> HoleKind:
    if not present:
        return HoleKind.COLD_MISS
    if end <= min(i.start for i in present):
        return HoleKind.HEAD_TOPUP
    if start >= max(i.end for i in present):
        return HoleKind.TAIL_TOPUP
    return HoleKind.GAP_TOPUP


def window_coverage(
    instrument_id: str,
    frequency: str,
    window: tuple[datetime, datetime],
    now: datetime,
    *,
    listing_date: date | None = None,
) -> WindowCoverage:
    """The holes of ``window`` in the series' current epoch at ``now``.

    A hole reaching the required end is extended to the window end, so the fetch asks the vendor
    for the whole requested tail; what the ledger then records is clipped to the completeness lag.
    """
    clamped = clamp_window_to_listing(window, listing_date)
    if clamped is None:
        return WindowCoverage((), None)
    intervals = require_coverage_ledger().current_coverage(
        SeriesId(instrument_id, frequency).coverage_key
    )
    start = expected_head(instrument_id, clamped[0])
    required_end = required_coverage_end(instrument_id, clamped, frequency, now)
    present = [i for i in intervals if i.kind is CoverageKind.PRESENT]
    holes = tuple(
        Hole(
            hole_start,
            clamped[1] if hole_end == required_end else hole_end,
            _kind(hole_start, hole_end, present),
            hole_end,
        )
        for hole_start, hole_end in uncovered(start, required_end, intervals, now)
    )
    overlapping = [i.fetched_at for i in present if i.start < required_end and i.end > start]
    return WindowCoverage(holes, max(overlapping, default=None))


def head_proven_empty(
    instrument_id: str,
    frequency: str,
    window_start: datetime,
    stored_head: datetime,
    now: datetime,
) -> CoverageInterval | None:
    """The live ``PROVEN_EMPTY`` interval when the ledger covers ``[window_start, stored_head)``
    and part of it is a vendor proof of no bars, else None."""
    intervals = require_coverage_ledger().current_coverage(
        SeriesId(instrument_id, frequency).coverage_key
    )
    if uncovered(window_start, stored_head, intervals, now):
        return None
    return next(
        (
            i
            for i in intervals
            if i.kind is CoverageKind.PROVEN_EMPTY
            and i.expires_at is not None
            and i.expires_at > now
            and i.start < stored_head
            and i.end > window_start
        ),
        None,
    )
