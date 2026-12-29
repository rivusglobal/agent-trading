"""Replace ``xbrl_*`` series stored under an older methodology with their rebuilt history.

The stored series stays until its replacement is complete: it is swapped in one rename, and
left alone when the rebuild fails, yields nothing, drops a stored date (which includes ending
earlier) or any of the name's CIKs has no facts. Naming the instruments with ``allow_shorter``
accepts dropped dates and missing CIKs; when every CIK's facts were fetched cleanly and the
current methodology yields zero observations, ``allow_shorter`` retires the obsolete series file,
orphans its observation days and marks availability ``UNAVAILABLE`` under the current methodology
so future filings can ingest cleanly. A rebuilt or retired series' availability row names the
current methodology, so a re-run does only what is left.
"""

from __future__ import annotations

import logging
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum

from rivus.adapters.sec.constant import XBRL_FETCH_FIELD_ID, XBRL_FUNDAMENTAL_FIELD_NAMES
from rivus.adapters.sec.xbrl_client import SecXbrlClient
from rivus.adapters.sec.xbrl_job import (
    XBRL_HISTORY_START,
    field_observations,
    instrument_records_with_pit_refusals,
    pit_exclusion_for_field,
    resolve_filers,
)
from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.catalog.field_client_availability import (
    FieldClientAvailability,
    FieldPitExclusion,
)
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.coverage_ledger import field_series_key
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    orphan_field_days,
    record_checked_through,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_SEC_XBRL,
    SOURCE_ISOLATED_ERRORS,
)
from rivus.core.market_data.fields.ingestion.field.writer import read_full_series

logger = logging.getLogger(__name__)


class XbrlRebuildStatus(StrEnum):
    REBUILT = "rebuilt"
    WOULD_REBUILD = "would_rebuild"
    RETIRED_EMPTY = "retired_empty"
    WOULD_RETIRE_EMPTY = "would_retire_empty"
    KEPT_NOTHING_BUILT = "kept_nothing_built"
    KEPT_SHORTER = "kept_shorter"
    FAILED = "failed"


XBRL_NOT_REBUILT = frozenset(
    {
        XbrlRebuildStatus.KEPT_NOTHING_BUILT,
        XbrlRebuildStatus.KEPT_SHORTER,
        XbrlRebuildStatus.FAILED,
    }
)


@dataclass(frozen=True)
class XbrlRebuild:
    field_name: str
    instrument_id: str
    status: XbrlRebuildStatus


@dataclass(frozen=True)
class XbrlRebuildOptions:
    """``instruments`` empty means every stale name; writes only with ``execute``."""

    execute: bool
    instruments: Collection[str] = ()
    allow_shorter: bool = False

    def __post_init__(self) -> None:
        if self.allow_shorter and not self.instruments:
            raise ValueError("allow_shorter needs the instruments whose dropped rows were reviewed")


def _stale_rows(
    store: FieldStore, catalog: FieldCatalogStore, instruments: Collection[str]
) -> dict[str, list[FieldClientAvailability]]:
    wanted = {canonical_field_instrument_id(i) for i in instruments}
    stale: dict[str, list[FieldClientAvailability]] = {}
    for field_name in XBRL_FUNDAMENTAL_FIELD_NAMES:
        for row in catalog.list_availabilities_for_field(field_name):
            instrument_id = canonical_field_instrument_id(row.instrument_id)
            if (
                row.client == CLIENT_SEC_XBRL
                and row.fetch_field_id != XBRL_FETCH_FIELD_ID[field_name]
                and (not wanted or instrument_id in wanted)
                and store.series_exists(field_name, instrument_id)
            ):
                stale.setdefault(instrument_id, []).append(row)
    return stale


def _span(observations: list[FieldObservation]) -> str:
    if not observations:
        return "-"
    return f"{observations[0].timestamp.date()}..{observations[-1].timestamp.date()}"


def _swap(
    store: FieldStore,
    catalog: FieldCatalogStore,
    row: FieldClientAvailability,
    observations: list[FieldObservation],
    pit_exclusion: FieldPitExclusion | None = None,
) -> None:
    store.replace_series(row.instrument_id, row.field_name, observations)
    orphan_field_days(
        field_series_key(row.field_name, canonical_field_instrument_id(row.instrument_id))
    )
    # Last: until this row names the current methodology a re-run rebuilds the series again.
    write_availability(
        catalog,
        AvailabilityWrite(
            field_name=row.field_name,
            instrument_id=row.instrument_id,
            client=CLIENT_SEC_XBRL,
            earliest_obs=observations[0].timestamp.date(),
            latest_obs=observations[-1].timestamp.date(),
            status=AvailabilityStatus.CACHED,
            fetch_field_id=XBRL_FETCH_FIELD_ID[row.field_name],
            pit_exclusion=pit_exclusion,
        ),
    )
    record_checked_through(
        catalog,
        field_names=(row.field_name,),
        client=CLIENT_SEC_XBRL,
        instrument_id=row.instrument_id,
        through=datetime.now(timezone.utc).date(),
    )


def _retire_empty(
    store: FieldStore,
    catalog: FieldCatalogStore,
    row: FieldClientAvailability,
) -> None:
    """Remove an obsolete old-methodology file that yields zero rows under current rules."""
    store.remove_series(row.instrument_id, row.field_name)
    orphan_field_days(
        field_series_key(row.field_name, canonical_field_instrument_id(row.instrument_id))
    )
    # Last: until this row names the current methodology a re-run retries retirement.
    write_availability(
        catalog,
        AvailabilityWrite(
            field_name=row.field_name,
            instrument_id=row.instrument_id,
            client=CLIENT_SEC_XBRL,
            earliest_obs=None,
            latest_obs=None,
            status=AvailabilityStatus.UNAVAILABLE,
            fetch_field_id=XBRL_FETCH_FIELD_ID[row.field_name],
        ),
    )


def _rebuild_instrument(
    client: SecXbrlClient,
    store: FieldStore,
    catalog: FieldCatalogStore,
    rows: list[FieldClientAvailability],
    options: XbrlRebuildOptions,
) -> list[XbrlRebuild]:
    instrument_id = canonical_field_instrument_id(rows[0].instrument_id)
    now_utc = datetime.now(timezone.utc)
    today = now_utc.date()
    records, missing_ciks, pit_refusals = instrument_records_with_pit_refusals(
        client,
        resolve_filers(client, instrument_id),
        instrument_id,
        XBRL_HISTORY_START,
        today,
    )
    results = []
    for row in rows:
        stored = read_full_series(store, instrument_id, row.field_name)
        rebuilt = field_observations(records or [], row.field_name)
        lost = sorted({o.timestamp.date() for o in stored} - {o.timestamp.date() for o in rebuilt})
        if not rebuilt:
            # Only retire an empty rebuild when every CIK's companyfacts document was served
            # cleanly and the caller explicitly named the instrument with allow_shorter.
            if options.allow_shorter and records is not None and not missing_ciks:
                if options.execute:
                    _retire_empty(store, catalog, row)
                    status = XbrlRebuildStatus.RETIRED_EMPTY
                else:
                    status = XbrlRebuildStatus.WOULD_RETIRE_EMPTY
            else:
                status = XbrlRebuildStatus.KEPT_NOTHING_BUILT
        elif (lost or missing_ciks) and not options.allow_shorter:
            status = XbrlRebuildStatus.KEPT_SHORTER
        elif options.execute:
            pit_exclusion = pit_exclusion_for_field(
                pit_refusals, row.field_name, rebuilt[-1].timestamp, now_utc
            )
            _swap(store, catalog, row, rebuilt, pit_exclusion=pit_exclusion)
            status = XbrlRebuildStatus.REBUILT
        else:
            status = XbrlRebuildStatus.WOULD_REBUILD
        logger.info(
            "sec_xbrl_series_rebuild",
            extra={
                "field_name": row.field_name,
                "instrument_id": instrument_id,
                "status": status.value,
                "stored_rows": len(stored),
                "stored_span": _span(stored),
                "rebuilt_rows": len(rebuilt),
                "rebuilt_span": _span(rebuilt),
                "lost_rows": len(lost),
                "lost_dates": [d.isoformat() for d in lost],
                "ciks_without_facts": missing_ciks,
            },
        )
        results.append(XbrlRebuild(row.field_name, instrument_id, status))
    return results


def _log_failed(instrument_id: str, exc: Exception) -> None:
    """Class only: the message or traceback of a vendor error can carry its request."""
    logger.error(
        "sec_xbrl_series_rebuild_failed",
        extra={"instrument_id": instrument_id, "error_type": stored_class_name(exc)},
    )


def rebuild_stale_series(
    client: SecXbrlClient,
    store: FieldStore,
    catalog: FieldCatalogStore,
    options: XbrlRebuildOptions,
) -> list[XbrlRebuild]:
    """One result per stale series of the requested names."""
    literal_store = store.with_literal_storage_names()
    results: list[XbrlRebuild] = []
    stale = _stale_rows(literal_store, catalog, options.instruments)
    for instrument_id, rows in sorted(stale.items()):
        # One name's fault must not stop the rest; it is reported and its old series stays.
        try:
            results += _rebuild_instrument(client, literal_store, catalog, rows, options)
        except SOURCE_ISOLATED_ERRORS as exc:
            _log_failed(instrument_id, exc)
            results += [
                XbrlRebuild(row.field_name, instrument_id, XbrlRebuildStatus.FAILED) for row in rows
            ]
    return results
