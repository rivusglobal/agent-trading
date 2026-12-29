"""Orchestration: per instrument fetch once, then per month edit-and-write atomically.

Idempotent and resumable: each edit is computed from what the shard holds now.
"""

from __future__ import annotations

import json
import logging
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from enum import IntEnum, StrEnum
from functools import partial
from typing import Any

from rivus.adapters.okx.bar_range_backfill import constant as c
from rivus.adapters.okx.bar_range_backfill.candle import (
    Candle,
    FetchResult,
    InstrumentUnavailableError,
)
from rivus.adapters.okx.bar_range_backfill.request import Mode, RangeBackfillRequest
from rivus.adapters.okx.bar_range_backfill.shards import (
    ShardAbortError,
    ShardEdit,
    fill_missing,
    join_columns,
    month_keys,
)
from rivus.adapters.okx.bar_range_backfill.types import BarCoverageRecord, RunPorts, ShardSpan
from rivus.core.infra.failures.capture import capture_failure, persisted_failure_line
from rivus.core.infra.failures.types import FailureRecord
from rivus.core.infra.storage.base import ABSENT_VERSION, ConditionalWriteBackend, StorageBackend
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.bars.freshness import recordable_coverage_end
from rivus.core.market_data.bars.provider import (
    _BAR_CONSOLIDATED_PREFIX,
    _consolidated_shard_filename,
    _invalidate_cold_store_list_cache,
    _on_cold_shards_written,
    _safe_id,
    batch_consolidated_summary_updates,
)
from rivus.core.market_data.series.identity import SeriesId

logger = logging.getLogger(__name__)


class ExitCode(IntEnum):
    OK = 0
    FAILED = 1
    ASSERTION_ABORT = 2


class MonthStatus(StrEnum):
    WRITTEN = "written"
    NOOP = "noop"
    DRY_RUN = "dry_run"  # would write; nothing was written
    ABORTED = "aborted"  # a safety assertion failed; nothing written for this month
    FAILED = "failed"  # venue/IO/claim error; nothing written for this month
    NO_SHARD = "no_shard"  # join_columns: there is no stored month to join into


@dataclass
class MonthReport:
    instrument_id: str
    month: str
    key: str
    status: MonthStatus
    rows_before: int = 0
    rows_after: int = 0
    rows_added: int = 0
    columns_set: dict[str, int] = field(default_factory=dict)
    untouched_digest_before: str = ""
    untouched_digest_after: str = ""
    holes_after: int = 0
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class InstrumentReport:
    instrument_id: str
    fetched_bars: int = 0
    first_bar: str | None = None
    history_limited: bool = False
    error: str | None = None
    unavailable_code: str | None = None


@dataclass
class RunManifest:
    run_id: str
    started_at: str
    finished_at: str = ""
    request: dict[str, Any] = field(default_factory=dict)
    requests_used: int = 0
    instruments: list[InstrumentReport] = field(default_factory=list)
    months: list[MonthReport] = field(default_factory=list)
    exit_code: int = ExitCode.OK

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True, default=str)


def _okx_id(instrument_id: str) -> str:
    return instrument_id.split(":", 1)[1]


def shard_key(instrument_id: str, frequency: str, month: str) -> str:
    sid = _safe_id(instrument_id)
    return f"{_BAR_CONSOLIDATED_PREFIX}{_consolidated_shard_filename(sid, frequency, month)}"


def _month_candles(candles: tuple[Candle, ...], month: str) -> list[Candle]:
    return [cd for cd in candles if cd.ts.strftime("%Y%m") == month]


def _failed_month(
    frequency: str, instrument_id: str, month: str, record: FailureRecord[str]
) -> MonthReport:
    return MonthReport(
        instrument_id,
        month,
        shard_key(instrument_id, frequency, month),
        MonthStatus.FAILED,
        detail={"error": record.detail},
    )


def _project_unavailable_code(exc: BaseException) -> str | None:
    return exc.code if isinstance(exc, InstrumentUnavailableError) else None


def _fetch_failed(
    inst: InstrumentReport, instrument_id: str, record: FailureRecord[str | None]
) -> FetchResult | None:
    inst.error = f"{record.error_type}: {record.summary}"
    inst.unavailable_code = record.detail
    if inst.unavailable_code is not None:
        logger.info(
            "bar_range_backfill_instrument_unavailable",
            extra={
                "instrument_id": instrument_id,
                "code": inst.unavailable_code,
                "error": inst.error,
            },
        )
    else:
        logger.error(
            "bar_range_backfill_fetch_failed",
            extra={"instrument_id": instrument_id, "error": inst.error},
        )
    return None


@dataclass(frozen=True)
class _MonthTarget:
    instrument_id: str
    month: str


def _process_month_of_fetch(
    request: RangeBackfillRequest,
    backend: StorageBackend,
    cas: ConditionalWriteBackend,
    target: _MonthTarget,
    candles: tuple[Candle, ...],
) -> MonthReport:
    return _process_month(request, backend, cas, target, _month_candles(candles, target.month))


def _process_month(
    request: RangeBackfillRequest,
    backend: StorageBackend,
    cas: ConditionalWriteBackend,
    target: _MonthTarget,
    candles: list[Candle],
) -> MonthReport:
    instrument_id, month = target.instrument_id, target.month
    key = shard_key(instrument_id, request.frequency, month)
    report = MonthReport(instrument_id, month, key, MonthStatus.NOOP)
    yearly_key = shard_key(instrument_id, request.frequency, f"{month[:4]}_Y")
    if backend.exists(yearly_key):
        # A yearly shard also serves this month; editing only the monthly key would duplicate bars.
        report.status = MonthStatus.ABORTED
        report.detail = {"reason": "a yearly shard exists for this year", "yearly_key": yearly_key}
        return report
    try:
        existing, version = cas.read_bytes_with_version(key)
    except FileNotFoundError:
        existing, version = None, ABSENT_VERSION
    span = ShardSpan(month, instrument_id, request.start, request.end, request.frequency)
    from_inception = instrument_id in request.base_unit_from_inception_instruments
    try:
        if request.mode is Mode.FILL_MISSING:
            edit: ShardEdit = fill_missing(
                existing, candles, span, base_unit_from_inception=from_inception
            )
        elif existing is None:
            report.status = MonthStatus.NO_SHARD
            return report
        else:
            edit = join_columns(existing, candles, span, base_unit_from_inception=from_inception)
    except ShardAbortError as abort:
        report.status = MonthStatus.ABORTED
        report.detail = {"reason": abort.reason, **abort.report}
        if abort.reason in (c.UNIT_MISMATCH_REASON, c.UNIT_UNVERIFIABLE_REASON):
            logger.exception(
                f"bar_{abort.reason}",
                extra={"instrument_id": instrument_id, "month": month, **abort.report},
                exc_info=False,
            )
        return report
    report.rows_before, report.rows_after = edit.rows_before, edit.rows_after
    report.rows_added, report.columns_set = edit.rows_added, edit.columns_set
    report.untouched_digest_before = edit.digest_before
    report.untouched_digest_after = edit.digest_after
    report.holes_after = edit.holes_after
    if edit.new_bytes is None:
        return report
    if request.dry_run:
        report.status = MonthStatus.DRY_RUN
        return report
    cas.write_bytes_if_match(key, edit.new_bytes, version)
    report.status = MonthStatus.WRITTEN
    return report


def _notify_cold_shards_written(backend: object, series: SeriesId) -> None:
    if isinstance(backend, StorageBackend):
        _on_cold_shards_written(backend, series)
    else:
        _invalidate_cold_store_list_cache(series)


def _exit_code(months: list[MonthReport], instruments: list[InstrumentReport]) -> ExitCode:
    if any(m.status is MonthStatus.ABORTED for m in months):
        return ExitCode.ASSERTION_ABORT
    if any(m.status is MonthStatus.FAILED for m in months) or any(i.error for i in instruments):
        return ExitCode.FAILED
    return ExitCode.OK


def run(request: RangeBackfillRequest, *, run_id: str, ports: RunPorts) -> RunManifest:
    request.validate(now=ports.clock())
    cas = ports.backend
    if not isinstance(cas, ConditionalWriteBackend):
        raise TypeError(
            f"{type(ports.backend).__name__} lacks compare-and-swap writes; refusing to run"
        )
    manifest = RunManifest(
        run_id=run_id,
        started_at=ports.clock().isoformat(),
        request={
            **asdict(request),
            "start": request.start.isoformat(),
            "end": request.end.isoformat(),
        },
    )
    months = month_keys(request.start, request.end)
    batch_ctx = (
        batch_consolidated_summary_updates(ports.backend)
        if isinstance(ports.backend, StorageBackend)
        else nullcontext()
    )
    with batch_ctx:
        for instrument_id in request.instruments:
            inst = InstrumentReport(instrument_id)
            manifest.instruments.append(inst)
            with ports.claim(instrument_id, request.frequency) as acquired:
                if not acquired:
                    inst.error = "claim_not_acquired: another writer holds this instrument"
                    continue
                fetched = capture_failure(
                    "bar_range_backfill.fetch",
                    partial(
                        ports.source.fetch,
                        _okx_id(instrument_id),
                        request.start,
                        request.end,
                        request.frequency,
                    ),
                    project=_project_unavailable_code,
                    otherwise=partial(_fetch_failed, inst, instrument_id),
                )
                if fetched is None:
                    continue
                inst.fetched_bars = len(fetched.candles)
                inst.first_bar = (
                    None if fetched.first_bar is None else fetched.first_bar.isoformat()
                )
                inst.history_limited = fetched.history_limited
                instrument_months: list[MonthReport] = []
                for month in months:
                    # One bad month must not lose the manifest: StorageWriteConflictError, OSError,
                    # ValueError (incl. marker refusal), Azure SDK errors.
                    month_report = capture_failure(
                        "bar_range_backfill.process_month",
                        partial(
                            _process_month_of_fetch,
                            request,
                            ports.backend,
                            cas,
                            _MonthTarget(instrument_id, month),
                            fetched.candles,
                        ),
                        project=persisted_failure_line,
                        otherwise=partial(_failed_month, request.frequency, instrument_id, month),
                    )
                    instrument_months.append(month_report)
                    manifest.months.append(month_report)
                    logger.info("bar_range_backfill_month", extra=asdict(month_report))
                    # Steady-state observability: a filled gap and an unfilled gap each have
                    # their own event so a log alert can key on them.
                    if month_report.rows_added and month_report.status is not MonthStatus.ABORTED:
                        logger.warning(
                            "bar_gap_filled",
                            extra={
                                "instrument_id": instrument_id,
                                "month": month,
                                "bars_inserted": month_report.rows_added,
                                "dry_run": request.dry_run,
                            },
                        )
                    if month_report.holes_after:
                        logger.warning(
                            "bar_gap_unfilled",
                            extra={
                                "instrument_id": instrument_id,
                                "month": month,
                                "holes_after": month_report.holes_after,
                            },
                        )
                if any(m.status is MonthStatus.WRITTEN for m in instrument_months):
                    _notify_cold_shards_written(
                        ports.backend, SeriesId(instrument_id, request.frequency)
                    )
                if (
                    ports.record_coverage is not None
                    and not request.dry_run
                    and request.mode is Mode.FILL_MISSING
                    and fetched.candles
                    and all(
                        m.status in (MonthStatus.WRITTEN, MonthStatus.NOOP) and m.holes_after == 0
                        for m in instrument_months
                    )
                ):
                    now = ports.clock()
                    delta = FREQUENCY_DELTAS[Frequency(request.frequency)]
                    present_start = fetched.candles[0].ts
                    present_end = min(
                        request.end,
                        fetched.candles[-1].ts + delta,
                        recordable_coverage_end(instrument_id, now, request.frequency),
                    )
                    if present_start < present_end:
                        head_empty = (
                            (request.start, fetched.first_bar)
                            if fetched.history_limited
                            and fetched.first_bar is not None
                            and fetched.first_bar > request.start
                            else None
                        )
                        ports.record_coverage(
                            BarCoverageRecord(
                                instrument_id=instrument_id,
                                frequency=request.frequency,
                                start=present_start,
                                end=present_end,
                                vendor=request.venue,
                                now=now,
                                head_empty=head_empty,
                            )
                        )
    manifest.requests_used = ports.source.requests_used
    manifest.finished_at = ports.clock().isoformat()
    manifest.exit_code = _exit_code(manifest.months, manifest.instruments)
    if not request.dry_run:
        ports.backend.write_bytes(f"{c.MANIFEST_PREFIX}{run_id}.json", manifest.to_json().encode())
        _invalidate_cold_store_list_cache()
    return manifest
