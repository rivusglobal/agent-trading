"""FieldStore ingestion job of the ``macro_release`` source.

Two sources share this job: ``macro_release`` and ``macro_release_bls``, whose runs are capped in
bls.gov requests. Request vocabulary (``RequestKey.SOURCE_OWNED``): an empty ``instruments`` means
the source's whole ``owned_scope``; anything outside it raises
:class:`SourceCannotServeInstrumentError`. Every run rereads the publisher releases with their
trend history and writes those whose release instant falls in ``[start, end]`` and
is not after now. A write only inserts the instants a series lacks, so a repeat run is a no-op and
a history run still fills in behind the daily rows. A dry run fetches and derives, and
writes nothing.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timezone

from rivus.adapters.macro.constant import (
    BLS_DAILY_MAX_REQUESTS,
    BLS_HISTORY_MAX_REQUESTS,
    MACRO_ACTUAL,
    MACRO_DAILY_MAX_WINDOW_DAYS,
    MACRO_FOMC_FIELD_NAMES,
    MACRO_FOMC_INSTRUMENT,
    MACRO_HISTORY_FIRST_YEAR,
    MACRO_IS_UNSCHEDULED,
    MACRO_REF_PERIOD,
    MACRO_SERIES_FIELD_NAMES,
    MACRO_SURPRISE_Z,
)
from rivus.adapters.macro.fomc_calendar import fomc_meetings
from rivus.adapters.macro.http import publisher_get
from rivus.adapters.macro.releases import MACRO_SERIES, surprise_z
from rivus.adapters.macro.source import BLS_SOURCE, SOURCE
from rivus.adapters.macro.types import FirstPrint, HttpGet, HttpPage
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    FieldSeriesWriteMode,
    read_full_series,
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    ClientKey,
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    IngestionSource,
    build_ingestion_outcome,
    windowed_job_scope,
)

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class MacroReleasePorts:
    get: HttpGet = publisher_get
    now: Callable[[], datetime] = _utc_now


@dataclass(frozen=True)
class MacroReleaseRunResult:
    instruments_written: tuple[str, ...]
    events_by_instrument: dict[str, int]
    observations_written: int
    dry_run: bool


def _capped_get(get: HttpGet, cap: int) -> HttpGet:
    """``get``, refusing every request after the ``cap``-th."""
    calls = itertools.count()

    def capped(url: str) -> HttpPage | None:
        if next(calls) >= cap:
            raise ValueError(f"BLS run reached its cap of {cap} requests before {url}")
        return get(url)

    return capped


def _bls_ports(scope: FieldJobScope, ctx: IngestionContext) -> MacroReleasePorts:
    """One cap for all of a run's entries: the daily figure unless the window is history."""
    history = (scope.end - scope.start).days > MACRO_DAILY_MAX_WINDOW_DAYS
    cap = BLS_HISTORY_MAX_REQUESTS if history else BLS_DAILY_MAX_REQUESTS
    return MacroReleasePorts(
        get=ctx.clients.get(ClientKey.BLS_GET, lambda: _capped_get(publisher_get, cap))
    )


def _series_values(release: FirstPrint, z: float | None) -> dict[str, float]:
    return {
        MACRO_ACTUAL: release.actual,
        MACRO_REF_PERIOD: float(release.ref_period.year * 100 + release.ref_period.month),
        MACRO_SURPRISE_Z: math.nan if z is None else z,
    }


def _select_instruments(source: IngestionSource, instruments: Sequence[str]) -> tuple[str, ...]:
    for raw_id in instruments:
        if raw_id not in source.owned_scope:
            raise SourceCannotServeInstrumentError(
                source.client,
                raw_id,
                f"{source.client} serves only {', '.join(source.owned_scope)}",
            )
    return tuple(sorted(set(instruments or source.owned_scope)))


def _rows_by_instrument(
    selected: Sequence[str], scope: FieldJobScope, now: datetime, get: HttpGet
) -> dict[str, list[tuple[datetime, dict[str, float]]]]:
    """Oldest-first ``(release instant, field values)`` per selected instrument in the window."""

    def in_window(ts: datetime) -> bool:
        return scope.start <= ts.date() <= scope.end and ts <= now

    rows: dict[str, list[tuple[datetime, dict[str, float]]]] = {}
    # Nothing released after the window is written, so no publisher is asked for it.
    cutoff = min(now, datetime.combine(scope.end, time.max, tzinfo=timezone.utc))
    for spec in MACRO_SERIES:
        if spec.instrument_id not in selected:
            continue
        since = scope.start
        if spec.history_years is not None:
            since = date(max(MACRO_HISTORY_FIRST_YEAR, since.year - spec.history_years), 1, 1)
        releases = spec.fetch(since, cutoff, get)
        rows[spec.instrument_id] = [
            (release.release_ts, _series_values(release, z))
            for release, z in zip(releases, surprise_z(releases), strict=True)
            if in_window(release.release_ts)
        ]
    if MACRO_FOMC_INSTRUMENT in selected:
        rows[MACRO_FOMC_INSTRUMENT] = [
            (m.statement_ts, {MACRO_IS_UNSCHEDULED: 1.0 if m.unscheduled else 0.0})
            for m in fomc_meetings()
            if in_window(m.statement_ts)
        ]
    return rows


def _write_availability(scope: FieldJobScope, client: str, instrument_id: str) -> None:
    names = (
        MACRO_FOMC_FIELD_NAMES
        if instrument_id == MACRO_FOMC_INSTRUMENT
        else MACRO_SERIES_FIELD_NAMES
    )
    for name in names:
        series = read_full_series(scope.store, instrument_id, name)
        if not series:
            continue
        write_availability(
            scope.catalog,
            AvailabilityWrite(
                field_name=name,
                instrument_id=instrument_id,
                client=client,
                earliest_obs=series[0].timestamp.date(),
                latest_obs=series[-1].timestamp.date(),
                status=AvailabilityStatus.CACHED,
                fetch_field_id=f"{client}:{name}",
            ),
        )


def run_macro_release_job(
    *,
    scope: FieldJobScope,
    source: IngestionSource = SOURCE,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: MacroReleasePorts | None = None,
) -> MacroReleaseRunResult:
    """Read ``source``'s publisher releases and write each in-window one over ``scope``."""
    resolved = ports or MacroReleasePorts()
    if scope.end < scope.start:
        raise ValueError(f"{source.client} window end {scope.end} precedes start {scope.start}")
    selected = _select_instruments(source, scope.instruments)
    rows = _rows_by_instrument(selected, scope, resolved.now(), resolved.get)
    counts = {instrument: len(r) for instrument, r in rows.items()}
    written: list[str] = []
    total = 0
    if not dry_run:
        register_definitions(scope.catalog, list(source.field_definitions))
        for instrument_id, instrument_rows in rows.items():
            if not instrument_rows:
                continue
            for name in sorted({n for _, values in instrument_rows for n in values}):
                write_field_series(
                    scope.store,
                    instrument_id,
                    name,
                    [FieldObservation(ts, values[name]) for ts, values in instrument_rows],
                    mode=scope.write_mode,
                )
                total += len(instrument_rows)
            _write_availability(scope, source.client, instrument_id)
            written.append(instrument_id)
    done: dict[str, object] = {
        "event": "macro_release_job_done",
        "client": source.client,
        "dry_run": dry_run,
        "events_by_instrument": counts,
        "observations_offered": total,
    }
    logger.info("macro_release_job_done", extra=done)
    if events is not None:
        events.append(done)
    return MacroReleaseRunResult(tuple(written), counts, total, dry_run)


def _run(
    source: IngestionSource, request: IngestionRequest, ctx: IngestionContext
) -> IngestionOutcome:
    scope = windowed_job_scope(
        source.client, request, ctx, write_mode=FieldSeriesWriteMode.INSERT_MISSING
    )
    result = run_macro_release_job(
        scope=scope,
        source=source,
        dry_run=ctx.dry_run,
        events=ctx.events,
        ports=_bls_ports(scope, ctx) if source.client == BLS_SOURCE.client else None,
    )
    field_names = tuple(d.name for d in source.field_definitions)
    if result.dry_run:
        return IngestionOutcome(
            client=source.client,
            field_names=field_names,
            instruments_ingested=(),
            observations_written=0,
        )
    return build_ingestion_outcome(
        ctx.catalog,
        client=source.client,
        field_names=field_names,
        instruments=result.instruments_written,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``macro_release``."""
    return _run(SOURCE, request, ctx)


def run_bls_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``macro_release_bls``."""
    return _run(BLS_SOURCE, request, ctx)
