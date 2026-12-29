"""Correct stored A-share daily volumes written in lots (手) before bars were stored in shares.

Per series: a recent window is refetched with the fixed adapter and compared with the stored
volume on the shared days. Stored/fresh near 0.01 means the series holds lots: its ledger epoch is
bumped (old shards then read as absent) and the full history is refetched. A run is resumable: the
journal records the oldest stored bar BEFORE the bump (the bump hides the old shards, so it can no
longer be read) and the refetch reaches back to it; a crash anywhere is finished on the next run and
no series is bumped twice. ``repair`` finds rebased series whose current epoch regressed against
the previous epoch's shards (earlier/later bounds, per-year bar count loss, or empty epoch) and
refetches the full history.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from enum import StrEnum
from typing import Callable, Protocol

from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.bars.compact_shard import (
    CompactReconcileReport,
    CompactReconcileStatus,
)
from rivus.core.market_data.bars.freshness import recordable_coverage_end
from rivus.core.market_data.clients.constant import ASHARE_VENUE
from rivus.core.market_data.clients.models.bar import Bar
from rivus.core.market_data.fetch.errors import VenueQuotaExhaustedError, VenueRateLimitError

logger = logging.getLogger(__name__)

ASHARE_INSTRUMENT_PREFIX = f"{ASHARE_VENUE}:"
LOTS_RATIO = 0.01
SHARES_RATIO = 1.0
RATIO_TOLERANCE = 0.2
MIN_SHARED_DAYS = 3
PROBE_WINDOW_DAYS = 45
HISTORY_SLACK = timedelta(days=31)
MIN_YEAR_BARS_RETAINED = 0.95
STAR_STOCK_CODE_PREFIX = "68"


class StoredUnit(StrEnum):
    LOTS = "lots"
    SHARES = "shares"
    NO_STORED_BARS = "no_stored_bars"
    UNCLASSIFIED = "unclassified"


class RunState(StrEnum):
    BUMPING = "bumping"
    REPAIRING = "repairing"
    REFETCHED = "refetched"
    DONE = "done"


class Outcome(StrEnum):
    CORRECT = "correct"
    STAR_SKIPPED = "star_skipped"
    NO_STORED_BARS = "no_stored_bars"
    UNCLASSIFIED = "unclassified"
    WOULD_CORRECT = "would_correct"
    CORRECTED = "corrected"
    LOCKED = "locked"
    HISTORY_SHORT = "history_short"
    HISTORY_REGRESSED = "history_regressed"
    VERIFIED = "verified"
    ALREADY_DONE = "already_done"
    NOT_REBASED = "not_rebased"
    NO_REPAIR_NEEDED = "no_repair_needed"
    WOULD_REPAIR = "would_repair"
    REPAIRED = "repaired"
    COMPACT_CURRENT = "compact_current"
    WOULD_REBUILD_COMPACT = "would_rebuild_compact"
    WOULD_REMOVE_COMPACT = "would_remove_compact"
    COMPACT_REBUILT = "compact_rebuilt"
    COMPACT_REMOVED = "compact_removed"
    COMPACT_REFUSED = "compact_refused"


_NO_REQUEST_OUTCOMES = frozenset(
    {
        Outcome.STAR_SKIPPED,
        Outcome.ALREADY_DONE,
        Outcome.NO_STORED_BARS,
        Outcome.NOT_REBASED,
        Outcome.NO_REPAIR_NEEDED,
        Outcome.WOULD_REPAIR,
        Outcome.VERIFIED,
        Outcome.COMPACT_CURRENT,
        Outcome.WOULD_REBUILD_COMPACT,
        Outcome.WOULD_REMOVE_COMPACT,
        Outcome.COMPACT_REBUILT,
        Outcome.COMPACT_REMOVED,
        Outcome.COMPACT_REFUSED,
    }
)


FAILED_OUTCOMES = frozenset(
    {Outcome.HISTORY_SHORT, Outcome.HISTORY_REGRESSED, Outcome.COMPACT_REFUSED}
)

_COMPACT_STATUS_OUTCOME: dict[CompactReconcileStatus, Outcome] = {
    CompactReconcileStatus.NOT_COMPACTABLE: Outcome.COMPACT_CURRENT,
    CompactReconcileStatus.NO_COLD_STORE: Outcome.COMPACT_CURRENT,
    CompactReconcileStatus.CURRENT: Outcome.COMPACT_CURRENT,
    CompactReconcileStatus.WOULD_REBUILD: Outcome.WOULD_REBUILD_COMPACT,
    CompactReconcileStatus.WOULD_REMOVE: Outcome.WOULD_REMOVE_COMPACT,
    CompactReconcileStatus.REBUILT: Outcome.COMPACT_REBUILT,
    CompactReconcileStatus.REMOVED: Outcome.COMPACT_REMOVED,
    CompactReconcileStatus.MISSING_CURRENT_SHARDS: Outcome.COMPACT_REFUSED,
}


class RequestBudgetExhaustedError(Exception):
    """The per-run vendor request budget is spent; the journal resumes the run."""


@dataclass(frozen=True)
class SeriesVerdict:
    unit: StoredUnit
    median_ratio: float | None
    shared_days: int


@dataclass(frozen=True)
class SeriesReport:
    instrument_id: str
    outcome: Outcome
    verdict: SeriesVerdict | None
    problems: tuple[str, ...] = ()
    compact: CompactReconcileReport | None = None


@dataclass(frozen=True)
class RebaseOptions:
    apply: bool
    pause_seconds: float
    sleep: Callable[[float], None]
    now: datetime | None = None
    repair: bool = False
    verify: bool = False
    rebuild_compact: bool = False


@dataclass(frozen=True)
class YearBars:
    count: int
    first: datetime
    last: datetime


@dataclass(frozen=True)
class RebaseRun:
    reports: list[SeriesReport]
    rate_limited_at: str | None


@dataclass(frozen=True)
class _Run:
    ports: "RebasePorts"
    journal: "RebaseJournal"
    now: datetime
    apply: bool
    repair: bool


@dataclass(frozen=True)
class JournalEntry:
    state: RunState
    epoch_before: int
    oldest: datetime | None


class RebasePorts(Protocol):
    def fresh_bars(self, instrument_id: str, start: datetime, end: datetime) -> list[Bar]: ...

    def stored_volume(self, instrument_id: str, bars: list[Bar]) -> dict[date, float]: ...

    def epoch(self, instrument_id: str) -> int: ...

    def stored_oldest(self, instrument_id: str, epoch: int | None) -> datetime | None:
        """Oldest bar of ``epoch`` (``None``: the current one); ``None`` when it holds none."""
        ...

    def stored_newest(self, instrument_id: str) -> datetime | None: ...

    def history_by_year(self, instrument_id: str, epoch: int) -> dict[int, YearBars]:
        """Bars the cold-store shards of ``epoch`` hold, per calendar year; ``{}`` when none."""
        ...

    def bump_epoch(self, instrument_id: str) -> None: ...

    def refetch_history(self, instrument_id: str, reach_back: datetime | None) -> bool:
        """Rewrite the history from ``reach_back`` (or the default lookback, when newer);
        ``False`` when another process holds its backfill claim or the resync skipped it."""
        ...

    def record_coverage(self, instrument_id: str, start: datetime, end: datetime) -> None: ...

    def reconcile_compact(self, instrument_id: str, *, apply: bool) -> CompactReconcileReport: ...


class RebaseJournal(Protocol):
    """Durable per-series progress; the last record of an instrument wins."""

    def state(self, instrument_id: str) -> JournalEntry | None: ...

    def record(self, instrument_id: str, entry: JournalEntry) -> None: ...


def classify_stored_volume(stored: dict[date, float], fresh: list[Bar]) -> SeriesVerdict:
    """Unit of the stored volumes against bars fetched with the shares-converting adapter."""
    ratios = [
        stored[day] / bar.volume
        for bar in fresh
        if bar.volume > 0 and (day := bar.timestamp.date()) in stored and stored[day] > 0
    ]
    if not stored:
        return SeriesVerdict(StoredUnit.NO_STORED_BARS, None, 0)
    if len(ratios) < MIN_SHARED_DAYS:
        return SeriesVerdict(StoredUnit.UNCLASSIFIED, None, len(ratios))
    median = statistics.median(ratios)
    if abs(median - LOTS_RATIO) <= LOTS_RATIO * RATIO_TOLERANCE:
        return SeriesVerdict(StoredUnit.LOTS, median, len(ratios))
    if abs(median - SHARES_RATIO) <= SHARES_RATIO * RATIO_TOLERANCE:
        return SeriesVerdict(StoredUnit.SHARES, median, len(ratios))
    return SeriesVerdict(StoredUnit.UNCLASSIFIED, median, len(ratios))


def require_ashare_instrument_id(instrument_id: str) -> None:
    if not instrument_id.startswith(ASHARE_INSTRUMENT_PREFIX):
        raise ValueError(
            f"ashare volume rebase only accepts {ASHARE_INSTRUMENT_PREFIX} instruments, "
            f"got {instrument_id!r}"
        )


def is_star_stock(instrument_id: str) -> bool:
    require_ashare_instrument_id(instrument_id)
    return instrument_id.removeprefix(ASHARE_INSTRUMENT_PREFIX).startswith(STAR_STOCK_CODE_PREFIX)


def rebase_ashare_volumes(
    instruments: list[str],
    ports: RebasePorts,
    journal: RebaseJournal,
    options: RebaseOptions,
) -> RebaseRun:
    """Detect (and with ``apply`` correct or repair) each instrument in turn, one request at a time.

    A vendor rate limit or a spent request budget stops the run at that instrument
    (``rate_limited_at``): the journal holds everything finished, so the same command resumes
    from there.
    """
    for instrument_id in instruments:
        require_ashare_instrument_id(instrument_id)
    now = options.now or datetime.now(timezone.utc)
    reports: list[SeriesReport] = []
    run = _Run(ports, journal, now, options.apply, options.repair)
    for instrument_id in instruments:
        try:
            if options.rebuild_compact:
                report = _rebuild_compact_one(instrument_id, run)
            elif is_star_stock(instrument_id):
                report = SeriesReport(instrument_id, Outcome.STAR_SKIPPED, None)
            elif options.verify:
                report = _verify_one(instrument_id, run.ports)
            elif options.repair:
                report = _repair_one(instrument_id, run)
            else:
                report = _rebase_one(instrument_id, run)
        except (VenueRateLimitError, VenueQuotaExhaustedError, RequestBudgetExhaustedError):
            return RebaseRun(reports, instrument_id)
        logger.info(
            "ashare_volume_rebase_series",
            extra={"instrument_id": instrument_id, "outcome": report.outcome.value},
        )
        reports.append(report)
        if (
            not options.verify
            and not options.rebuild_compact
            and report.outcome not in _NO_REQUEST_OUTCOMES
        ):
            options.sleep(options.pause_seconds)
    return RebaseRun(reports, None)


def _rebase_one(instrument_id: str, run: _Run) -> SeriesReport:
    ports = run.ports
    progress = run.journal.state(instrument_id)
    if progress is not None and progress.state is RunState.DONE:
        return SeriesReport(instrument_id, Outcome.ALREADY_DONE, None)
    if progress is not None and not run.apply:
        return SeriesReport(instrument_id, Outcome.WOULD_CORRECT, None)
    if progress is not None:
        return _finish(instrument_id, run, progress, None)
    newest = ports.stored_newest(instrument_id)
    if newest is None:
        return SeriesReport(instrument_id, Outcome.NO_STORED_BARS, None)
    # Probe the latest stored days: a series that stopped updating (an ETF ending 2023) is judged
    # on its own last window, never on a recent window it has no bars in.
    probe_end = newest + timedelta(days=1)
    probe_start = probe_end - timedelta(days=PROBE_WINDOW_DAYS)
    fresh = ports.fresh_bars(instrument_id, probe_start, probe_end)
    verdict = classify_stored_volume(ports.stored_volume(instrument_id, fresh), fresh)
    if verdict.unit is StoredUnit.SHARES:
        return SeriesReport(instrument_id, Outcome.CORRECT, verdict)
    if verdict.unit is not StoredUnit.LOTS:
        return SeriesReport(instrument_id, Outcome(verdict.unit.value), verdict)
    if not run.apply:
        return SeriesReport(instrument_id, Outcome.WOULD_CORRECT, verdict)
    oldest = ports.stored_oldest(instrument_id, None)
    entry = JournalEntry(RunState.BUMPING, ports.epoch(instrument_id), oldest)
    run.journal.record(instrument_id, entry)
    return _finish(instrument_id, run, entry, verdict)


def _repair_one(instrument_id: str, run: _Run) -> SeriesReport:
    """Refetch history for a rebased series whose current epoch regressed against epoch N-1."""
    ports = run.ports
    progress = run.journal.state(instrument_id)
    if progress is not None and progress.state in (RunState.REPAIRING, RunState.REFETCHED):
        if not run.apply:
            return SeriesReport(instrument_id, Outcome.WOULD_REPAIR, None)
        return _finish(instrument_id, run, progress, None)
    epoch = ports.epoch(instrument_id)
    if epoch == 0:
        return SeriesReport(instrument_id, Outcome.NOT_REBASED, None)
    before = ports.history_by_year(instrument_id, epoch - 1)
    after = ports.history_by_year(instrument_id, epoch)
    problems = _compare_epochs(before, after, epoch)
    if not problems:
        return SeriesReport(instrument_id, Outcome.NO_REPAIR_NEEDED, None)
    if not run.apply:
        return SeriesReport(instrument_id, Outcome.WOULD_REPAIR, None, problems)
    entry = JournalEntry(RunState.REPAIRING, epoch, _span(before)[0])
    run.journal.record(instrument_id, entry)
    return _finish(instrument_id, run, entry, None)


def _compare_epochs(
    before: dict[int, YearBars], after: dict[int, YearBars], epoch: int
) -> tuple[str, ...]:
    if not before:
        return ()
    if not after:
        return (f"epoch {epoch} holds no bars; epoch {epoch - 1} held {_total(before)}",)
    problems: list[str] = []
    first_before, last_before = _span(before)
    first_after, last_after = _span(after)
    if first_after - first_before > HISTORY_SLACK:
        problems.append(f"first bar {first_after:%Y-%m-%d} is later than {first_before:%Y-%m-%d}")
    if last_before - last_after > HISTORY_SLACK:
        problems.append(f"last bar {last_after:%Y-%m-%d} is earlier than {last_before:%Y-%m-%d}")
    for year, held in sorted(before.items()):
        kept = after[year].count if year in after else 0
        if kept < held.count * MIN_YEAR_BARS_RETAINED:
            problems.append(f"{year}: {kept} bars, epoch {epoch - 1} held {held.count}")
    return tuple(problems)


def history_regressions(ports: RebasePorts, instrument_id: str) -> tuple[str, ...]:
    """How the current epoch's stored history is poorer than the previous epoch's shards.

    Compares first bar, last bar and the bar count of every year the previous epoch held; the
    previous epoch's shards stay on the cold store after a bump, so they are the reference.
    Empty when the series is on epoch 0 or loses nothing.
    """
    epoch = ports.epoch(instrument_id)
    if epoch == 0:
        return ()
    before = ports.history_by_year(instrument_id, epoch - 1)
    after = ports.history_by_year(instrument_id, epoch)
    return _compare_epochs(before, after, epoch)


def _total(by_year: dict[int, YearBars]) -> int:
    return sum(y.count for y in by_year.values())


def _span(by_year: dict[int, YearBars]) -> tuple[datetime, datetime]:
    return min(y.first for y in by_year.values()), max(y.last for y in by_year.values())


def _verify_one(instrument_id: str, ports: RebasePorts) -> SeriesReport:
    if ports.epoch(instrument_id) == 0:
        return SeriesReport(instrument_id, Outcome.NOT_REBASED, None)
    problems = history_regressions(ports, instrument_id)
    outcome = Outcome.HISTORY_REGRESSED if problems else Outcome.VERIFIED
    return SeriesReport(instrument_id, outcome, None, problems)


def _rebuild_compact_one(instrument_id: str, run: _Run) -> SeriesReport:
    epoch = run.ports.epoch(instrument_id)
    if epoch < 1:
        return SeriesReport(instrument_id, Outcome.NOT_REBASED, None)
    problems = history_regressions(run.ports, instrument_id)
    if problems:
        return SeriesReport(instrument_id, Outcome.COMPACT_REFUSED, None, problems)
    result = run.ports.reconcile_compact(instrument_id, apply=run.apply)
    if result.status is CompactReconcileStatus.MISSING_CURRENT_SHARDS:
        detail = (
            f"epoch {epoch} holds no monthly shards; refusing to remove stale compact files: "
            f"{', '.join(result.stale_keys)}"
        )
        return SeriesReport(instrument_id, Outcome.COMPACT_REFUSED, None, (detail,), compact=result)
    outcome = _COMPACT_STATUS_OUTCOME[result.status]
    compact = None if outcome is Outcome.COMPACT_CURRENT else result
    return SeriesReport(instrument_id, outcome, None, compact=compact)


def _finish(
    instrument_id: str, run: _Run, entry: JournalEntry, verdict: SeriesVerdict | None
) -> SeriesReport:
    ports = run.ports
    if entry.state is RunState.BUMPING and ports.epoch(instrument_id) == entry.epoch_before:
        ports.bump_epoch(instrument_id)
    if entry.state is not RunState.REFETCHED:
        if not ports.refetch_history(instrument_id, entry.oldest):
            return SeriesReport(instrument_id, Outcome.LOCKED, verdict)
        oldest = ports.stored_oldest(instrument_id, None)
        if entry.oldest is not None and (oldest is None or oldest - entry.oldest > HISTORY_SLACK):
            return SeriesReport(instrument_id, Outcome.HISTORY_SHORT, verdict)
        problems = history_regressions(ports, instrument_id)
        if problems:
            logger.error(
                "ashare_volume_rebase_history_regressed",
                extra={"instrument_id": instrument_id, "problems": list(problems)},
            )
            return SeriesReport(instrument_id, Outcome.HISTORY_REGRESSED, verdict, problems)
        entry = JournalEntry(RunState.REFETCHED, entry.epoch_before, entry.oldest)
        run.journal.record(instrument_id, entry)
    oldest = ports.stored_oldest(instrument_id, None)
    newest = ports.stored_newest(instrument_id)
    if oldest is not None and newest is not None:
        end = min(
            newest + timedelta(days=1),
            recordable_coverage_end(instrument_id, run.now, Frequency.D_1),
        )
        if oldest < end:
            ports.record_coverage(instrument_id, oldest, end)
    compact = ports.reconcile_compact(instrument_id, apply=True)
    if compact.status is CompactReconcileStatus.MISSING_CURRENT_SHARDS:
        detail = (
            f"epoch {compact.epoch} holds no monthly shards; refusing to remove stale compact "
            f"files: {', '.join(compact.stale_keys)}"
        )
        return SeriesReport(instrument_id, Outcome.COMPACT_REFUSED, verdict, (detail,), compact)
    done = JournalEntry(RunState.DONE, entry.epoch_before, entry.oldest)
    run.journal.record(instrument_id, done)
    reported_compact = (
        compact
        if compact.status in (CompactReconcileStatus.REBUILT, CompactReconcileStatus.REMOVED)
        else None
    )
    return SeriesReport(
        instrument_id,
        Outcome.REPAIRED if run.repair else Outcome.CORRECTED,
        verdict,
        compact=reported_compact,
    )
