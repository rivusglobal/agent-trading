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
class UpcomingFundingSchedule:
    """Venue-declared live settlement boundaries following the latest settled timestamp.

    Read-only cadence evidence for live windows after a venue widens its funding interval
    (e.g. 1h -> 8h) before two settlements at the wider interval have occurred. Never
    persisted as settled rows and never supplied on historical or backtest windows.
    """

    previous_settlement: datetime
    current_settlement: datetime
    next_settlement: datetime

    def __post_init__(self) -> None:
        for stamp in (self.previous_settlement, self.current_settlement, self.next_settlement):
            if stamp.tzinfo is None or stamp.utcoffset() is None:
                raise ValueError("upcoming funding schedule timestamps must be timezone-aware")


def _matching_upcoming_schedule(
    last_settled: datetime,
    schedule: UpcomingFundingSchedule | None,
) -> tuple[datetime, timedelta] | None:
    """Return ``(current_settlement_utc, step)`` when ``schedule`` continues ``last_settled``."""
    if schedule is None:
        return None
    if last_settled.tzinfo is None or last_settled.utcoffset() is None:
        raise ValueError("last_settled must be timezone-aware")
    last_utc = last_settled.astimezone(timezone.utc)
    prev_utc = schedule.previous_settlement.astimezone(timezone.utc)
    cur_utc = schedule.current_settlement.astimezone(timezone.utc)
    nxt_utc = schedule.next_settlement.astimezone(timezone.utc)
    if not (prev_utc < cur_utc < nxt_utc):
        return None
    step = cur_utc - prev_utc
    next_step = nxt_utc - cur_utc
    if step not in _INTERVALS or next_step not in _INTERVALS:
        return None
    if any(
        (stamp - _EPOCH) % interval != timedelta(0)
        for stamp, interval in (
            (prev_utc, step),
            (cur_utc, step),
            (cur_utc, next_step),
            (nxt_utc, next_step),
        )
    ):
        return None
    lag = last_utc - prev_utc
    if lag < timedelta(0) or lag > _STAMP_JITTER:
        return None
    return cur_utc, step


def _upcoming_tail_interval(
    times: Sequence[datetime],
    k: int,
    schedule: UpcomingFundingSchedule | None,
) -> timedelta | None:
    """Wider UTC-grid interval confirmed by ``schedule`` for the final settled pair."""
    matched = _matching_upcoming_schedule(times[k], schedule)
    if matched is None:
        return None
    _, step = matched
    if times[k - 1].tzinfo is None or times[k - 1].utcoffset() is None:
        raise ValueError("settlement timestamps must be timezone-aware")
    prev_utc = times[k - 1].astimezone(timezone.utc)
    curr_utc = times[k].astimezone(timezone.utc)
    if (
        (prev_utc - _EPOCH) % step > _STAMP_JITTER
        or (curr_utc - _EPOCH) % step > _STAMP_JITTER
        or (curr_utc - _EPOCH) // step - (prev_utc - _EPOCH) // step != 1
        or curr_utc - prev_utc > step + _STAMP_JITTER
    ):
        return None
    return step


def is_missing_settlement_gap(
    times: Sequence[datetime],
    k: int,
    *,
    upcoming_schedule: UpcomingFundingSchedule | None = None,
) -> bool:
    """Whether a settlement is missing between ``times[k - 1]`` and ``times[k]``.

    Each side's interval comes from the narrower of its two nearest spacings, so one outage
    next to the gap cannot widen it. At a window edge where one side has no spacing, a
    confirmed transition to a narrower interval two steps away does not narrow a consecutive
    UTC-grid pair at the edge. At the live tail (``k == len(times) - 1``), an optional
    venue-declared ``upcoming_schedule`` matching ``times[k]`` may confirm a single widened
    consecutive UTC-grid pair before the second widened settlement occurs. Stamps are snapped
    down to the wider side's UTC grid (OKX executes some settlements late) and must be on
    consecutive grid points. Where the two sides differ the interval is changing, and the gap
    may not exceed the wider one."""
    before, after = _side_interval(times, (k - 2, k - 1)), _side_interval(times, (k + 1, k + 2))
    if before is None and after is not None:
        after = _boundary_transition_interval(times, k, 1) or after
    elif after is None and before is not None:
        before = _boundary_transition_interval(times, k, -1) or before
        if k == len(times) - 1:
            after = _upcoming_tail_interval(times, k, upcoming_schedule)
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
    upcoming_schedule: UpcomingFundingSchedule | None = None,
) -> bool:
    """Whether ascending ``times`` leave no settlement missing up to ``end``.

    Either ``end`` is before the next point of the interval's UTC grid after the last
    settlement at or before it (extended by ``publication_grace`` for an unsettled live
    boundary), or the next recorded settlement shows that none was missed, or at the live
    tail an optional venue-declared ``upcoming_schedule`` matching the last settled timestamp
    places the next settlement past ``end - publication_grace``."""
    if publication_grace < timedelta(0):
        raise ValueError(f"publication_grace must be non-negative, got {publication_grace}")
    k = bisect_right(times, end)
    if k == 0:
        return False
    shown = _side_interval(times[:k], (k - 2, k - 1))
    interval = _INTERVALS[-1] if shown is None else shown
    due = _EPOCH + ((times[k - 1] - _EPOCH) // interval + 1) * interval
    if end < due + publication_grace:
        return True
    if k < len(times):
        return not is_missing_settlement_gap(times, k)
    matched = _matching_upcoming_schedule(times[k - 1], upcoming_schedule)
    if matched is None:
        return False
    if end.tzinfo is None or end.utcoffset() is None:
        raise ValueError("end must be timezone-aware")
    next_due, _ = matched
    return end.astimezone(timezone.utc) < next_due + publication_grace


def settlements_covering(
    times: Sequence[datetime],
    end: datetime,
    *,
    publication_grace: timedelta = timedelta(0),
    upcoming_schedule: UpcomingFundingSchedule | None = None,
) -> int:
    """How many leading ``times`` a window ending at ``end`` needs, 0 when they do not cover it:
    those at or before ``end``, plus the next one when only it shows none was missed."""
    k = bisect_right(times, end)
    effective_schedule = upcoming_schedule if k == len(times) else None
    if not covers_settlements_through(
        times,
        end,
        publication_grace=publication_grace,
        upcoming_schedule=effective_schedule,
    ):
        return 0
    return (
        k
        if k == len(times)
        or covers_settlements_through(times[:k], end, publication_grace=publication_grace)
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
