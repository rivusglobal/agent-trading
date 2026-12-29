"""Throttled, resumable historical bar backfill and multiplicative epoch-rebase for A-shares.

Supports four explicit modes over one paced vendor session:
1. Default additive backfill: fills uncovered historical spans one series at a time through
   ``ensure_cold_store``, preserving existing ledger epochs via grow-only CAS writes.
2. ``rebase_epoch=True``: crash-safe, journaled epoch-bump migration from retired additive
   ``qfq`` shards (``epoch=0``/``epoch=1``) to multiplicative total-return shards in a new epoch
   with zero silent splicing, followed by compact-feather reconciliation.
3. ``rebuild_compact=True``: zero-vendor-call dry-run/apply reconciliation of stale-epoch
   ``bar/compact/*_R.feather`` files to the current epoch.
4. ``verify=True``: read-only coverage, current-epoch shard, compact-epoch, and strictly-positive
   price verification (zero vendor calls).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from enum import StrEnum
from typing import Callable, Protocol

from rivus.core.market_data.bars.ashare_volume_rebase import (
    RequestBudgetExhaustedError,
    require_ashare_instrument_id,
)
from rivus.core.market_data.bars.compact_shard import (
    CompactReconcileReport,
    CompactReconcileStatus,
)
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.market_data.bars.freshness import recordable_coverage_end
from rivus.core.market_data.clients.constant import ASHARE_MAX_REQUEST_SPAN_DAYS
from rivus.core.market_data.fetch.errors import (
    TransientVenueError,
    VenueQuotaExhaustedError,
    VenueRateLimitError,
)

logger = logging.getLogger(__name__)

FREQUENCY = "1d"


class BackfillJournalState(StrEnum):
    BUMPING = "bumping"
    DONE = "done"


class BackfillOutcome(StrEnum):
    ALREADY_COVERED = "already_covered"
    ALREADY_DONE = "already_done"
    LISTED_AFTER_WINDOW = "listed_after_window"
    WOULD_BACKFILL = "would_backfill"
    BACKFILLED = "backfilled"
    WOULD_REBASE = "would_rebase"
    REBASED = "rebased"
    NO_VENDOR_BARS = "no_vendor_bars"
    VERIFIED = "verified"
    UNCOVERED = "uncovered"
    NON_POSITIVE_PRICES = "non_positive_prices"
    COMPACT_CURRENT = "compact_current"
    WOULD_REBUILD_COMPACT = "would_rebuild_compact"
    WOULD_REMOVE_COMPACT = "would_remove_compact"
    COMPACT_REBUILT = "compact_rebuilt"
    COMPACT_REMOVED = "compact_removed"
    COMPACT_REFUSED = "compact_refused"
    FAILED = "failed"


FAILED_BACKFILL_OUTCOMES = frozenset(
    {
        BackfillOutcome.UNCOVERED,
        BackfillOutcome.NON_POSITIVE_PRICES,
        BackfillOutcome.COMPACT_REFUSED,
        BackfillOutcome.FAILED,
    }
)

_COMPACT_STATUS_OUTCOME: dict[CompactReconcileStatus, BackfillOutcome] = {
    CompactReconcileStatus.NOT_COMPACTABLE: BackfillOutcome.COMPACT_CURRENT,
    CompactReconcileStatus.NO_COLD_STORE: BackfillOutcome.COMPACT_CURRENT,
    CompactReconcileStatus.CURRENT: BackfillOutcome.COMPACT_CURRENT,
    CompactReconcileStatus.WOULD_REBUILD: BackfillOutcome.WOULD_REBUILD_COMPACT,
    CompactReconcileStatus.WOULD_REMOVE: BackfillOutcome.WOULD_REMOVE_COMPACT,
    CompactReconcileStatus.REBUILT: BackfillOutcome.COMPACT_REBUILT,
    CompactReconcileStatus.REMOVED: BackfillOutcome.COMPACT_REMOVED,
    CompactReconcileStatus.MISSING_CURRENT_SHARDS: BackfillOutcome.COMPACT_REFUSED,
}


@dataclass(frozen=True)
class BackfillHole:
    start: datetime
    end: datetime
    kind: str

    def format_span(self) -> str:
        return f"{self.kind}:{self.start:%Y-%m-%d}..{self.end:%Y-%m-%d}"


@dataclass(frozen=True)
class BackfillJournalEntry:
    start: str
    end: str
    outcome: BackfillOutcome
    epoch_before: int
    epoch_after: int
    state: BackfillJournalState = BackfillJournalState.DONE
    rebase_start: str | None = None


@dataclass(frozen=True)
class SeriesBackfillReport:
    instrument_id: str
    outcome: BackfillOutcome
    epoch_before: int
    epoch_after: int
    effective_start: str | None
    holes: tuple[str, ...] = ()
    estimated_requests: int = 0
    detail: str | None = None
    compact: CompactReconcileReport | None = None


@dataclass(frozen=True)
class BackfillOptions:
    start: datetime
    end: datetime
    apply: bool
    pause_seconds: float
    sleep: Callable[[float], None]
    now: datetime | None = None
    verify: bool = False
    rebase_epoch: bool = False
    rebuild_compact: bool = False
    max_instruments: int | None = None


@dataclass(frozen=True)
class BackfillRun:
    reports: tuple[SeriesBackfillReport, ...]
    rate_limited_at: str | None
    budget_stopped_at: str | None


@dataclass(frozen=True)
class _Context:
    ports: "BackfillPorts"
    journal: "BackfillJournal"
    options: BackfillOptions
    now: datetime
    start_iso: str
    end_iso: str


class BackfillPorts(Protocol):
    def epoch(self, instrument_id: str) -> int: ...

    def listing_date(self, instrument_id: str) -> date | None: ...

    def delisting_date(self, instrument_id: str) -> date | None: ...

    def uncovered_holes(
        self, instrument_id: str, start: datetime, end: datetime, now: datetime
    ) -> tuple[BackfillHole, ...]: ...

    def stored_oldest(self, instrument_id: str, epoch: int) -> datetime | None: ...

    def stored_newest(self, instrument_id: str) -> datetime | None: ...

    def stored_min_price(self, instrument_id: str, epoch: int) -> float | None: ...

    def has_present_coverage(self, instrument_id: str, start: datetime, end: datetime) -> bool: ...

    def bump_epoch(self, instrument_id: str) -> None: ...

    def ensure_window(
        self, instrument_id: str, start: datetime, end: datetime, *, delisted: bool
    ) -> OutcomeStatus: ...

    def record_coverage(self, instrument_id: str, start: datetime, end: datetime) -> None: ...

    def reconcile_compact(self, instrument_id: str, *, apply: bool) -> CompactReconcileReport: ...


class BackfillJournal(Protocol):
    """Durable per-series progress for a given ``[start, end)`` backfill or rebase window."""

    def is_done(self, instrument_id: str, start: str, end: str) -> bool: ...

    def pending_rebase(
        self, instrument_id: str, start: str, end: str
    ) -> BackfillJournalEntry | None: ...

    def record(self, instrument_id: str, entry: BackfillJournalEntry) -> None: ...


def estimate_tencent_requests(
    holes: tuple[BackfillHole, ...], stored_newest: datetime | None
) -> int:
    """Upper-bound vendor HTTP requests needed to fill ``holes`` (chunks + factor + basis probe)."""
    if not holes:
        return 0
    chunk_and_factor_requests = sum(
        max(1, math.ceil(max(1, (hole.end - hole.start).days) / ASHARE_MAX_REQUEST_SPAN_DAYS)) + 1
        for hole in holes
    )
    max_hole_end = max(hole.end for hole in holes)
    needs_basis_probe = stored_newest is not None and max_hole_end <= stored_newest
    return chunk_and_factor_requests + (2 if needs_basis_probe else 0)


def _validate_inputs(instruments: list[str], options: BackfillOptions) -> None:
    active_modes = sum((options.verify, options.rebase_epoch, options.rebuild_compact))
    if active_modes > 1:
        raise ValueError("verify, rebase_epoch, and rebuild_compact are mutually exclusive")
    if not options.rebuild_compact:
        if options.start.tzinfo is None or options.end.tzinfo is None:
            raise ValueError("backfill window start and end must be timezone-aware UTC datetimes")
        if options.start >= options.end:
            raise ValueError(
                f"backfill window start ({options.start.isoformat()}) must precede end "
                f"({options.end.isoformat()})"
            )
    if options.max_instruments is not None and options.max_instruments < 1:
        raise ValueError(f"max_instruments must be >= 1, got {options.max_instruments}")
    for instrument_id in instruments:
        require_ashare_instrument_id(instrument_id)


def _effective_window(
    instrument_id: str, ports: BackfillPorts, start: datetime, end: datetime
) -> tuple[datetime, datetime, bool] | None:
    """Clamp ``[start, end)`` to the instrument's exchange listing/delisting dates when known."""
    effective_start = start
    listed = ports.listing_date(instrument_id)
    if listed is not None:
        listed_utc = datetime.combine(listed, time.min, tzinfo=timezone.utc)
        effective_start = max(effective_start, listed_utc)
    effective_end = end
    delisted = False
    delisted_on = ports.delisting_date(instrument_id)
    if delisted_on is not None:
        delist_end = datetime.combine(
            delisted_on + timedelta(days=1), time.min, tzinfo=timezone.utc
        )
        if delist_end < effective_end:
            effective_end = delist_end
            delisted = True
    if effective_start >= effective_end:
        return None
    return effective_start, effective_end, delisted


def _verify_one(
    instrument_id: str,
    window: tuple[datetime, datetime, bool],
    ctx: _Context,
) -> SeriesBackfillReport:
    effective_start, effective_end, _delisted = window
    start_label = effective_start.date().isoformat()
    epoch = ctx.ports.epoch(instrument_id)
    holes = ctx.ports.uncovered_holes(instrument_id, effective_start, effective_end, ctx.now)
    if holes:
        return SeriesBackfillReport(
            instrument_id=instrument_id,
            outcome=BackfillOutcome.UNCOVERED,
            epoch_before=epoch,
            epoch_after=epoch,
            effective_start=start_label,
            holes=tuple(h.format_span() for h in holes),
            detail=f"{len(holes)} uncovered hole(s) in epoch {epoch}",
        )
    if ctx.ports.has_present_coverage(instrument_id, effective_start, effective_end):
        oldest = ctx.ports.stored_oldest(instrument_id, epoch)
        if oldest is None or oldest >= effective_end:
            return SeriesBackfillReport(
                instrument_id=instrument_id,
                outcome=BackfillOutcome.UNCOVERED,
                epoch_before=epoch,
                epoch_after=epoch,
                effective_start=start_label,
                detail=(
                    f"ledger claims PRESENT in epoch {epoch} but cold store holds no shard "
                    f"before {effective_end:%Y-%m-%d} (oldest={oldest})"
                ),
            )
    min_price = ctx.ports.stored_min_price(instrument_id, epoch)
    if min_price is not None and min_price <= 0.0:
        return SeriesBackfillReport(
            instrument_id=instrument_id,
            outcome=BackfillOutcome.NON_POSITIVE_PRICES,
            epoch_before=epoch,
            epoch_after=epoch,
            effective_start=start_label,
            detail=f"epoch {epoch} holds non-positive OHLC price (min={min_price:.6f})",
        )
    compact = ctx.ports.reconcile_compact(instrument_id, apply=False)
    if compact.stale_keys:
        return SeriesBackfillReport(
            instrument_id=instrument_id,
            outcome=BackfillOutcome.UNCOVERED,
            epoch_before=epoch,
            epoch_after=epoch,
            effective_start=start_label,
            detail=f"stale compact feather(s) in bar/compact/: {', '.join(compact.stale_keys)}",
            compact=compact,
        )
    return SeriesBackfillReport(
        instrument_id=instrument_id,
        outcome=BackfillOutcome.VERIFIED,
        epoch_before=epoch,
        epoch_after=epoch,
        effective_start=start_label,
    )


def _rebuild_compact_one(instrument_id: str, ctx: _Context) -> SeriesBackfillReport:
    epoch = ctx.ports.epoch(instrument_id)
    result = ctx.ports.reconcile_compact(instrument_id, apply=ctx.options.apply)
    outcome = _COMPACT_STATUS_OUTCOME[result.status]
    detail = None
    if result.status is CompactReconcileStatus.MISSING_CURRENT_SHARDS:
        detail = (
            f"epoch {epoch} holds no monthly shards; refusing to remove stale compact files: "
            f"{', '.join(result.stale_keys)}"
        )
    compact = None if outcome is BackfillOutcome.COMPACT_CURRENT else result
    return SeriesBackfillReport(
        instrument_id=instrument_id,
        outcome=outcome,
        epoch_before=epoch,
        epoch_after=epoch,
        effective_start=None,
        detail=detail,
        compact=compact,
    )


def _apply_one(
    instrument_id: str,
    window: tuple[datetime, datetime, bool],
    holes: tuple[BackfillHole, ...],
    epoch_before: int,
    ctx: _Context,
) -> SeriesBackfillReport:
    effective_start, effective_end, delisted = window
    start_label = effective_start.date().isoformat()
    try:
        status = ctx.ports.ensure_window(
            instrument_id, effective_start, effective_end, delisted=delisted
        )
    except (
        RequestBudgetExhaustedError,
        VenueRateLimitError,
        VenueQuotaExhaustedError,
        TransientVenueError,
    ):
        raise
    except (RuntimeError, ValueError) as exc:
        logger.warning(
            "ashare_bar_backfill_instrument_failed",
            extra={"instrument_id": instrument_id, "error": str(exc)},
        )
        return SeriesBackfillReport(
            instrument_id=instrument_id,
            outcome=BackfillOutcome.FAILED,
            epoch_before=epoch_before,
            epoch_after=ctx.ports.epoch(instrument_id),
            effective_start=start_label,
            holes=tuple(h.format_span() for h in holes),
            detail=f"{type(exc).__name__}: {exc}",
        )
    epoch_after = ctx.ports.epoch(instrument_id)
    if epoch_after > epoch_before:
        _record_rebased_span(instrument_id, epoch_after, ctx)
    remaining = ctx.ports.uncovered_holes(instrument_id, effective_start, effective_end, ctx.now)
    if remaining:
        return SeriesBackfillReport(
            instrument_id=instrument_id,
            outcome=BackfillOutcome.FAILED,
            epoch_before=epoch_before,
            epoch_after=epoch_after,
            effective_start=start_label,
            holes=tuple(h.format_span() for h in remaining),
            detail="uncovered holes remain in coverage ledger after ensure",
        )
    has_bars = status is OutcomeStatus.FETCHED or ctx.ports.has_present_coverage(
        instrument_id, effective_start, effective_end
    )
    outcome = BackfillOutcome.BACKFILLED if has_bars else BackfillOutcome.NO_VENDOR_BARS
    ctx.journal.record(
        instrument_id,
        BackfillJournalEntry(ctx.start_iso, ctx.end_iso, outcome, epoch_before, epoch_after),
    )
    return SeriesBackfillReport(
        instrument_id=instrument_id,
        outcome=outcome,
        epoch_before=epoch_before,
        epoch_after=epoch_after,
        effective_start=start_label,
        holes=tuple(h.format_span() for h in holes),
        detail="basis_rebased" if epoch_after > epoch_before else None,
    )


def _rebase_start_for_series(
    instrument_id: str,
    effective_start: datetime,
    epoch_before: int,
    pending: BackfillJournalEntry | None,
    ports: BackfillPorts,
) -> datetime:
    if pending is not None and pending.rebase_start is not None:
        return datetime.fromisoformat(pending.rebase_start)
    stored_oldest = ports.stored_oldest(instrument_id, epoch_before)
    if stored_oldest is not None and stored_oldest < effective_start:
        return stored_oldest
    return effective_start


def _plan_or_apply_rebase(
    instrument_id: str,
    window: tuple[datetime, datetime, bool],
    ctx: _Context,
) -> tuple[SeriesBackfillReport, bool]:
    """Plan or execute a crash-safe epoch-bump rebase for one series.

    Returns ``(report, counted_actionable)``. Never bumps an instrument twice: the fsynced
    journal records ``BUMPING`` with ``epoch_before`` and ``rebase_start`` before ``bump_epoch``.
    """
    effective_start, effective_end, delisted = window
    epoch_now = ctx.ports.epoch(instrument_id)
    if ctx.journal.is_done(instrument_id, ctx.start_iso, ctx.end_iso):
        return (
            SeriesBackfillReport(
                instrument_id,
                BackfillOutcome.ALREADY_DONE,
                epoch_now,
                epoch_now,
                effective_start.date().isoformat(),
            ),
            False,
        )
    pending = ctx.journal.pending_rebase(instrument_id, ctx.start_iso, ctx.end_iso)
    epoch_before = epoch_now if pending is None else pending.epoch_before
    rebase_start = _rebase_start_for_series(
        instrument_id, effective_start, epoch_before, pending, ctx.ports
    )
    hole = BackfillHole(rebase_start, effective_end, "epoch_rebase")
    if not ctx.options.apply:
        return (
            SeriesBackfillReport(
                instrument_id=instrument_id,
                outcome=BackfillOutcome.WOULD_REBASE,
                epoch_before=epoch_before,
                epoch_after=epoch_before + 1,
                effective_start=rebase_start.date().isoformat(),
                holes=(hole.format_span(),),
                estimated_requests=estimate_tencent_requests((hole,), None),
            ),
            True,
        )
    if pending is None:
        ctx.journal.record(
            instrument_id,
            BackfillJournalEntry(
                start=ctx.start_iso,
                end=ctx.end_iso,
                outcome=BackfillOutcome.WOULD_REBASE,
                epoch_before=epoch_before,
                epoch_after=epoch_before + 1,
                state=BackfillJournalState.BUMPING,
                rebase_start=rebase_start.isoformat(),
            ),
        )
    if ctx.ports.epoch(instrument_id) == epoch_before:
        ctx.ports.bump_epoch(instrument_id)
    return _finish_rebase(
        _RebaseSpan(instrument_id, rebase_start, effective_end, delisted, epoch_before), ctx
    )


@dataclass(frozen=True)
class _RebaseSpan:
    instrument_id: str
    start: datetime
    end: datetime
    delisted: bool
    epoch_before: int


def _finish_rebase(span: _RebaseSpan, ctx: _Context) -> tuple[SeriesBackfillReport, bool]:
    instrument_id = span.instrument_id
    rebase_start, effective_end = span.start, span.end
    delisted, epoch_before = span.delisted, span.epoch_before
    start_label = rebase_start.date().isoformat()
    hole = BackfillHole(rebase_start, effective_end, "epoch_rebase")
    try:
        status = ctx.ports.ensure_window(
            instrument_id, rebase_start, effective_end, delisted=delisted
        )
    except (
        RequestBudgetExhaustedError,
        VenueRateLimitError,
        VenueQuotaExhaustedError,
        TransientVenueError,
    ):
        raise
    except (RuntimeError, ValueError) as exc:
        logger.warning(
            "ashare_bar_backfill_rebase_failed",
            extra={"instrument_id": instrument_id, "error": str(exc)},
        )
        return (
            SeriesBackfillReport(
                instrument_id=instrument_id,
                outcome=BackfillOutcome.FAILED,
                epoch_before=epoch_before,
                epoch_after=ctx.ports.epoch(instrument_id),
                effective_start=start_label,
                holes=(hole.format_span(),),
                detail=f"{type(exc).__name__}: {exc}",
            ),
            True,
        )
    epoch_after = ctx.ports.epoch(instrument_id)
    remaining = ctx.ports.uncovered_holes(instrument_id, rebase_start, effective_end, ctx.now)
    if remaining:
        return (
            SeriesBackfillReport(
                instrument_id=instrument_id,
                outcome=BackfillOutcome.FAILED,
                epoch_before=epoch_before,
                epoch_after=epoch_after,
                effective_start=start_label,
                holes=tuple(h.format_span() for h in remaining),
                detail="uncovered holes remain in coverage ledger after rebase ensure",
            ),
            True,
        )
    compact = ctx.ports.reconcile_compact(instrument_id, apply=True)
    if compact.status is CompactReconcileStatus.MISSING_CURRENT_SHARDS:
        return (
            SeriesBackfillReport(
                instrument_id=instrument_id,
                outcome=BackfillOutcome.COMPACT_REFUSED,
                epoch_before=epoch_before,
                epoch_after=epoch_after,
                effective_start=start_label,
                detail=(
                    f"epoch {epoch_after} holds no monthly shards; refusing to remove stale "
                    f"compact files: {', '.join(compact.stale_keys)}"
                ),
                compact=compact,
            ),
            True,
        )
    has_bars = status is OutcomeStatus.FETCHED or ctx.ports.has_present_coverage(
        instrument_id, rebase_start, effective_end
    )
    outcome = BackfillOutcome.REBASED if has_bars else BackfillOutcome.NO_VENDOR_BARS
    ctx.journal.record(
        instrument_id,
        BackfillJournalEntry(
            start=ctx.start_iso,
            end=ctx.end_iso,
            outcome=outcome,
            epoch_before=epoch_before,
            epoch_after=epoch_after,
            state=BackfillJournalState.DONE,
            rebase_start=rebase_start.isoformat(),
        ),
    )
    reported_compact = (
        compact
        if compact.status in (CompactReconcileStatus.REBUILT, CompactReconcileStatus.REMOVED)
        else None
    )
    return (
        SeriesBackfillReport(
            instrument_id=instrument_id,
            outcome=outcome,
            epoch_before=epoch_before,
            epoch_after=epoch_after,
            effective_start=start_label,
            holes=(hole.format_span(),),
            detail="epoch_rebased",
            compact=reported_compact,
        ),
        True,
    )


def _record_rebased_span(instrument_id: str, epoch_after: int, ctx: _Context) -> None:
    """When a head backfill triggered a qfq basis resync into a new epoch, record the full
    refetched span so post-window shards in the new epoch stay covered in the ledger."""
    oldest = ctx.ports.stored_oldest(instrument_id, epoch_after)
    newest = ctx.ports.stored_newest(instrument_id)
    if oldest is None or newest is None:
        return
    record_end = min(
        newest + timedelta(days=1), recordable_coverage_end(instrument_id, ctx.now, FREQUENCY)
    )
    if oldest < record_end:
        ctx.ports.record_coverage(instrument_id, oldest, record_end)


def _plan_or_skip(
    instrument_id: str,
    window: tuple[datetime, datetime, bool],
    ctx: _Context,
) -> tuple[SeriesBackfillReport | None, tuple[BackfillHole, ...], int]:
    effective_start, effective_end, _delisted = window
    start_label = effective_start.date().isoformat()
    epoch = ctx.ports.epoch(instrument_id)
    if ctx.journal.is_done(instrument_id, ctx.start_iso, ctx.end_iso):
        return (
            SeriesBackfillReport(
                instrument_id, BackfillOutcome.ALREADY_DONE, epoch, epoch, start_label
            ),
            (),
            epoch,
        )
    holes = ctx.ports.uncovered_holes(instrument_id, effective_start, effective_end, ctx.now)
    if not holes:
        return (
            SeriesBackfillReport(
                instrument_id, BackfillOutcome.ALREADY_COVERED, epoch, epoch, start_label
            ),
            (),
            epoch,
        )
    return None, holes, epoch


def _process_standard_series(
    instrument_id: str,
    window: tuple[datetime, datetime, bool],
    actionable: int,
    ctx: _Context,
) -> tuple[SeriesBackfillReport | None, bool]:
    skipped, holes, epoch_before = _plan_or_skip(instrument_id, window, ctx)
    if skipped is not None:
        return skipped, False
    if ctx.options.max_instruments is not None and actionable >= ctx.options.max_instruments:
        return None, False
    if not ctx.options.apply:
        estimated = estimate_tencent_requests(holes, ctx.ports.stored_newest(instrument_id))
        return (
            SeriesBackfillReport(
                instrument_id=instrument_id,
                outcome=BackfillOutcome.WOULD_BACKFILL,
                epoch_before=epoch_before,
                epoch_after=epoch_before,
                effective_start=window[0].date().isoformat(),
                holes=tuple(h.format_span() for h in holes),
                estimated_requests=estimated,
            ),
            True,
        )
    report = _apply_one(instrument_id, window, holes, epoch_before, ctx)
    return report, True


def _run_one_actionable(
    instrument_id: str,
    window: tuple[datetime, datetime, bool],
    actionable: int,
    ctx: _Context,
) -> tuple[SeriesBackfillReport | None, bool]:
    if ctx.options.rebase_epoch:
        if (
            ctx.options.max_instruments is not None
            and actionable >= ctx.options.max_instruments
            and not ctx.journal.is_done(instrument_id, ctx.start_iso, ctx.end_iso)
        ):
            return None, False
        return _plan_or_apply_rebase(instrument_id, window, ctx)
    return _process_standard_series(instrument_id, window, actionable, ctx)


def backfill_ashare_bars(
    instruments: list[str],
    ports: BackfillPorts,
    journal: BackfillJournal,
    options: BackfillOptions,
) -> BackfillRun:
    """Plan, apply, rebase, compact-reconcile, or verify A-share daily series one at a time.

    Series run strictly one at a time. A Tencent WAF 501 / transient rate-limit stops the run
    immediately (``rate_limited_at``); a spent request or instrument budget stops cleanly
    (``budget_stopped_at``). Completed series are durable in ``journal`` so rerunning resumes.
    """
    _validate_inputs(instruments, options)
    now = options.now or datetime.now(timezone.utc)
    ctx = _Context(
        ports=ports,
        journal=journal,
        options=options,
        now=now,
        start_iso=options.start.date().isoformat(),
        end_iso=options.end.date().isoformat(),
    )
    reports: list[SeriesBackfillReport] = []
    actionable = 0
    for instrument_id in instruments:
        if options.rebuild_compact:
            reports.append(_rebuild_compact_one(instrument_id, ctx))
            continue
        window = _effective_window(instrument_id, ports, options.start, options.end)
        if window is None:
            epoch = ports.epoch(instrument_id)
            reports.append(
                SeriesBackfillReport(
                    instrument_id, BackfillOutcome.LISTED_AFTER_WINDOW, epoch, epoch, None
                )
            )
            continue
        if options.verify:
            reports.append(_verify_one(instrument_id, window, ctx))
            continue
        try:
            report, did_work = _run_one_actionable(instrument_id, window, actionable, ctx)
        except RequestBudgetExhaustedError:
            return BackfillRun(
                tuple(reports), rate_limited_at=None, budget_stopped_at=instrument_id
            )
        except (VenueRateLimitError, VenueQuotaExhaustedError, TransientVenueError):
            return BackfillRun(
                tuple(reports), rate_limited_at=instrument_id, budget_stopped_at=None
            )
        if report is None:
            return BackfillRun(
                tuple(reports), rate_limited_at=None, budget_stopped_at=instrument_id
            )
        reports.append(report)
        if did_work:
            actionable += 1
            if options.apply:
                logger.info(
                    "ashare_bar_backfill_series",
                    extra={
                        "instrument_id": instrument_id,
                        "outcome": report.outcome.value,
                        "epoch_before": report.epoch_before,
                        "epoch_after": report.epoch_after,
                    },
                )
                options.sleep(options.pause_seconds)
    return BackfillRun(tuple(reports), rate_limited_at=None, budget_stopped_at=None)
