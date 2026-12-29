"""Small value types, constants and errors of perp funding."""

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import ClassVar, Final, Protocol, Sequence

from rivus.core.market_data.errors.code import CodedError

# The longest funding interval of a funded venue. A held perp with no settlement inside this span
# means the funding series is missing data, which raises.
MAX_FUNDING_SETTLEMENT_GAP_HOURS: Final[int] = 8
# Publication grace after a UTC settlement boundary (00:00Z / 08:00Z / 16:00Z, or shorter
# 1h/2h/4h intervals): OKX takes ~15-20s to finalize and publish ``realizedRate``. Live
# ingestion applies this grace relative to ``now`` so runs during settlement minutes do not
# falsely raise ``FundingDataMissingError``, while historical windows stay strictly complete.
FUNDING_SETTLEMENT_PUBLICATION_GRACE: Final[timedelta] = timedelta(minutes=5)
_INTERVALS: Final = tuple(timedelta(hours=hours) for hours in (1, 2, 4, 8))
_STAMP_JITTER: Final = timedelta(minutes=5)
_EPOCH: Final = datetime(1970, 1, 1, tzinfo=timezone.utc)


def funding_publication_grace_for_window(
    end: datetime,
    now: datetime,
    *,
    grace: timedelta = FUNDING_SETTLEMENT_PUBLICATION_GRACE,
) -> timedelta:
    """Remaining publication grace for a funding window ending at ``end`` as of ``now``.

    A settlement due at ``due <= end`` is required only once ``now >= due + grace``. Historical
    windows with ``end <= now - grace`` receive zero grace (strict completeness); live runs
    within ``grace`` of ``now`` receive ``grace - max(now - end, 0)``.
    """
    if grace < timedelta(0):
        raise ValueError(f"grace must be non-negative, got {grace}")
    if (
        end.tzinfo is None
        or end.utcoffset() is None
        or now.tzinfo is None
        or now.utcoffset() is None
    ):
        raise ValueError("end and now must be timezone-aware")
    elapsed = now.astimezone(timezone.utc) - end.astimezone(timezone.utc)
    if elapsed <= timedelta(0):
        return grace
    remaining = grace - elapsed
    return remaining if remaining > timedelta(0) else timedelta(0)


def _classify_interval(spacing: timedelta) -> timedelta:
    return next((i for i in _INTERVALS if spacing <= i + _STAMP_JITTER), _INTERVALS[-1])


def _side_interval(times: Sequence[datetime], ends: tuple[int, int]) -> timedelta | None:
    """The funding interval shown by the narrower of the spacings ending at ``ends``."""
    spacings = [times[j] - times[j - 1] for j in ends if 0 < j < len(times)]
    if not spacings:
        return None
    return _classify_interval(min(spacings))


def _boundary_transition_interval(
    times: Sequence[datetime], k: int, step_dir: int
) -> timedelta | None:
    """Wider UTC-grid interval when a confirmed narrowing sits two steps inside the window edge."""
    adj, far1, far2 = k + step_dir, k + 2 * step_dir, k + 3 * step_dir
    if not (0 < far2 < len(times)):
        return None
    interval = _classify_interval(times[k] - times[k - 1])
    if _classify_interval(times[adj] - times[adj - 1]) != interval:
        return None
    far_interval = _classify_interval(times[far1] - times[far1 - 1])
    if (
        far_interval >= interval
        or _classify_interval(times[far2] - times[far2 - 1]) != far_interval
    ):
        return None
    first = k - 1 if step_dir > 0 else k - 2
    stamps = (times[first], times[first + 1], times[first + 2])
    if any((t - _EPOCH) % interval > _STAMP_JITTER for t in stamps):
        return None
    slots = [(t - _EPOCH) // interval for t in stamps]
    return interval if slots[1] - slots[0] == 1 and slots[2] - slots[1] == 1 else None


@dataclass(frozen=True)
class LiveFundingSchedule:
    """Live venue settlement schedule: latest settled instant and next scheduled instant."""

    prev_settlement: datetime
    next_settlement: datetime


def _validate_live_schedule(
    live_schedule: LiveFundingSchedule,
) -> tuple[datetime, datetime, timedelta] | None:
    prev, nxt = live_schedule.prev_settlement, live_schedule.next_settlement
    if (
        prev.tzinfo is None
        or prev.utcoffset() is None
        or nxt.tzinfo is None
        or nxt.utcoffset() is None
    ):
        raise ValueError("live_schedule timestamps must be timezone-aware")
    prev_utc = prev.astimezone(timezone.utc)
    next_utc = nxt.astimezone(timezone.utc)
    if next_utc <= prev_utc:
        return None
    interval = _classify_interval(next_utc - prev_utc)
    if (
        (prev_utc - _EPOCH) % interval > _STAMP_JITTER
        or (next_utc - _EPOCH) % interval > _STAMP_JITTER
        or (next_utc - _EPOCH) // interval - (prev_utc - _EPOCH) // interval != 1
    ):
        return None
    prev_grid = _EPOCH + ((prev_utc - _EPOCH) // interval) * interval
    return prev_grid, prev_grid + interval, interval


def _live_trailing_interval(
    times: Sequence[datetime],
    k: int,
    live_schedule: LiveFundingSchedule,
) -> timedelta | None:
    validated = _validate_live_schedule(live_schedule)
    if validated is None:
        return None
    prev_grid, _, interval = validated
    prev_utc = times[k - 1].astimezone(timezone.utc)
    curr_utc = times[k].astimezone(timezone.utc)
    anchored = (
        timedelta(0) <= curr_utc - prev_grid <= _STAMP_JITTER
        or timedelta(0) <= curr_utc - (prev_grid - interval) <= _STAMP_JITTER
    )
    if not anchored:
        return None
    if (
        _classify_interval(curr_utc - prev_utc) != interval
        or (prev_utc - _EPOCH) % interval > _STAMP_JITTER
        or (curr_utc - _EPOCH) % interval > _STAMP_JITTER
        or (curr_utc - _EPOCH) // interval - (prev_utc - _EPOCH) // interval != 1
    ):
        return None
    return interval


def is_missing_settlement_gap(
    times: Sequence[datetime],
    k: int,
    *,
    live_schedule: LiveFundingSchedule | None = None,
) -> bool:
    """Whether a settlement is missing between ``times[k - 1]`` and ``times[k]``.

    Each side's interval comes from the narrower of its two nearest spacings, so one outage
    next to the gap cannot widen it. At a window edge where one side has no spacing, a
    confirmed transition to a narrower interval two steps away does not narrow a consecutive
    UTC-grid pair at the edge, and an anchored ``live_schedule`` may witness a single trailing
    step on the live interval's UTC grid. Stamps are snapped down to the wider side's UTC grid
    (OKX executes some settlements late) and must be on consecutive grid points. Where the two
    sides differ the interval is changing, and the gap may not exceed the wider one."""
    before, after = _side_interval(times, (k - 2, k - 1)), _side_interval(times, (k + 1, k + 2))
    if before is None and after is not None:
        after = _boundary_transition_interval(times, k, 1) or after
    elif after is None:
        if before is not None:
            before = _boundary_transition_interval(times, k, -1) or before
        if live_schedule is not None:
            after = _live_trailing_interval(times, k, live_schedule)
    sides = [side for side in (before, after) if side is not None] or [_INTERVALS[-1]]
    interval = max(sides)
    if (times[k] - _EPOCH) // interval - (times[k - 1] - _EPOCH) // interval > 1:
        return True
    return min(sides) != interval and times[k] - times[k - 1] > interval + _STAMP_JITTER


def covers_settlements_through(
    times: Sequence[datetime],
    end: datetime,
    *,
    publication_grace: timedelta = timedelta(0),
    live_schedule: LiveFundingSchedule | None = None,
) -> bool:
    """Whether ascending ``times`` leave no settlement missing up to ``end``.

    Either ``end`` is before the next point of the interval's UTC grid after the last
    settlement at or before it (extended by ``publication_grace`` for an unsettled live
    boundary, or anchored to ``live_schedule`` when the venue just changed interval), or the
    next recorded settlement shows that none was missed."""
    if publication_grace < timedelta(0):
        raise ValueError(f"publication_grace must be non-negative, got {publication_grace}")
    k = bisect_right(times, end)
    if k == 0:
        return False
    shown = _side_interval(times[:k], (k - 2, k - 1))
    interval = _INTERVALS[-1] if shown is None else shown
    due = _EPOCH + ((times[k - 1] - _EPOCH) // interval + 1) * interval
    if live_schedule is not None:
        validated = _validate_live_schedule(live_schedule)
        if validated is not None:
            prev_grid, next_grid, live_interval = validated
            last_utc = times[k - 1].astimezone(timezone.utc)
            end_utc = end.astimezone(timezone.utc)
            if timedelta(0) <= last_utc - prev_grid <= _STAMP_JITTER:
                due = next_grid
            elif (
                publication_grace > timedelta(0)
                and prev_grid <= end_utc < prev_grid + publication_grace
                and timedelta(0) <= last_utc - (prev_grid - live_interval) <= _STAMP_JITTER
            ):
                due = prev_grid
            elif last_utc < prev_grid and prev_grid <= end_utc:
                due = min(due, prev_grid)
    return end < due + publication_grace or (
        k < len(times) and not is_missing_settlement_gap(times, k, live_schedule=live_schedule)
    )


def settlements_covering(
    times: Sequence[datetime],
    end: datetime,
    *,
    publication_grace: timedelta = timedelta(0),
    live_schedule: LiveFundingSchedule | None = None,
) -> int:
    """How many leading ``times`` a window ending at ``end`` needs, 0 when they do not cover it:
    those at or before ``end``, plus the next one when only it shows none was missed."""
    if not covers_settlements_through(
        times, end, publication_grace=publication_grace, live_schedule=live_schedule
    ):
        return 0
    k = bisect_right(times, end)
    return (
        k
        if covers_settlements_through(
            times[:k], end, publication_grace=publication_grace, live_schedule=live_schedule
        )
        else k + 1
    )


class FundingDataMissingError(CodedError, RuntimeError):
    """A held perp's funding cannot be charged from the loaded settlements."""

    code: ClassVar[str] = "FundingDataMissing"


@dataclass(frozen=True)
class FundingBar:
    """Immutable funding rate bar with instrument identity attached.

    1h after forward-fill, UTC. ``funding_rate`` is a fraction (0.0001 = 1 bp).
    """

    timestamp: datetime
    instrument_id: str
    funding_rate: float


@dataclass(frozen=True)
class FundingRate:
    """Immutable funding rate observation."""

    timestamp: datetime  # Settlement time (UTC)
    rate: float  # Funding rate (e.g. 0.0001 = 0.01% = 1 bps)


class FundingSettlementsSource(Protocol):
    """The validated settlements of one perp with ``start <= timestamp <= end``, ascending. A perp
    whose settlements cannot be had over the window raises; a missing settlement is never read as
    zero."""

    def __call__(
        self, instrument_id: str, start: datetime, end: datetime
    ) -> Sequence[FundingRate]: ...


class FundingSettlementFeed(Protocol):
    """The forward funding feed a paper run charges from: the settled rates of one perp in
    ``(after, through]``, ascending. It reads the shared charged-funding store and never writes it
    (the scheduled ingest is its only writer); what the store lacks is fetched for the call. A perp
    whose settlements cannot be had through ``through`` raises; a missing settlement is never read
    as zero."""

    def settlements_after(
        self, instrument_id: str, after: datetime, through: datetime
    ) -> Sequence[FundingRate]: ...
