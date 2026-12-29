"""Prematerialize venue resolutions into the net-isolated child's scratch store.

This module is the trusted-parent half of that contract: for every registered
direction spec whose expiry is at or before the backtest window end, and every
generic Polymarket event spec (``contract_subtype == "generic_event"``) that
started before it, ensure a resolution record exists under
``scratch/artifacts/resolution/...`` (and, when the parent
has durable S3, under the durable store too). A direction contract the venue
has genuinely not resolved is excluded from the run's tradeable universe with a
counted, reported disposition rather than failing the whole
run — the caller (``materialize_closure``) is the one that actually removes it
from ``config``. An unresolved *event* stays in the universe: it is still
tradeable, and the engine closes it at the mark and says so. A venue
*outage* is different: that still fails loud, because an unreachable venue is
not evidence of anything about coverage.
The engine settles expired direction contracts only from ``VenueResolutionStore``; without these
records the net-isolated child reads every contract as unresolved and fails flat-at-boundary.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

from rivus.adapters.aws.storage.read_errors import AWS_STORAGE_READ_ERRORS
from rivus.adapters.azure.storage.read_errors import AZURE_STORAGE_READ_ERRORS
from rivus.adapters.polymarket.descriptor import POLYMARKET_BUCKET
from rivus.adapters.polymarket.market_data import client as polymarket_data_client
from rivus.adapters.polymarket.market_data.constant import (
    POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE,
)
from rivus.adapters.polymarket.market_data.venue_resolution_ingest import (
    ingest_polymarket_resolutions,
)
from rivus.core.backtesting.funding_requirements import resolve_backtest_window
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.infra.storage.backend_hook import require_storage_backend_factory
from rivus.core.infra.storage.base import StorageBackend, StorageWriteConflictError
from rivus.core.market_data import paths as market_data_paths
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text
from rivus.core.market_data.errors.code import CodedError, stored_class_name
from rivus.core.market_data.fetch.governor import JobRequestGovernor
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.venue_resolution_lookup import (
    VenueResolutionLookup,
    VenueResolutionLookupStatus,
)
from rivus.core.prediction_markets.data.venue_resolution_store import (
    VenueResolutionStore,
    VenueResolutionUnreadableError,
    resolution_record_key,
)
from rivus.core.prediction_markets.discovery.prediction_contract_serialization import row_to_spec
from rivus.core.prediction_markets.discovery.venue_fee_schedule_store import VenueFeeScheduleStore
from rivus.core.trading.engine.direction_settlement import (
    is_direction_contract,
    is_venue_settled_event_contract,
)

if TYPE_CHECKING:
    from datetime import datetime

    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.market_data.fetch.governor import JobRequestGovernor
    from rivus.core.prediction_markets.contracts.venue_resolution import VenueResolution
    from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule

logger = logging.getLogger(__name__)

_RESOLUTION_DOWNLOAD_WORKERS = 8
_HTTP_STATUS_FORBIDDEN = 403
_READONLY_STORAGE_ERROR_CODES = frozenset(
    {
        "AuthorizationPermissionMismatch",
        "AuthorizationFailure",
        "AccessDenied",
        "AllAccessDisabled",
    }
)
DURABLE_CACHE_WRITE_ERRORS: tuple[type[BaseException], ...] = (
    PermissionError,
    RuntimeError,
    OSError,
    *AZURE_STORAGE_READ_ERRORS,
    *AWS_STORAGE_READ_ERRORS,
)


@runtime_checkable
class _HasStatusCode(Protocol):
    @property
    def status_code(self) -> object: ...


@runtime_checkable
class _HasErrorCode(Protocol):
    @property
    def error_code(self) -> object: ...


@runtime_checkable
class _HasResponse(Protocol):
    @property
    def response(self) -> object: ...


def _response_is_forbidden(resp: object) -> bool:
    if isinstance(resp, _HasStatusCode) and resp.status_code == _HTTP_STATUS_FORBIDDEN:
        return True
    if not isinstance(resp, Mapping):
        return False
    err = resp.get("Error")
    if isinstance(err, Mapping) and str(err.get("Code", "")) in _READONLY_STORAGE_ERROR_CODES:
        return True
    meta = resp.get("ResponseMetadata")
    return isinstance(meta, Mapping) and meta.get("HTTPStatusCode") == _HTTP_STATUS_FORBIDDEN


def is_readonly_storage_denial(exc: BaseException) -> bool:
    """True when a durable storage write was refused as read-only (HTTP 403 / permission)."""
    if isinstance(exc, PermissionError):
        return True
    if any(cls.__name__ == "JobBlobRouteError" for cls in type(exc).__mro__):
        return True
    if isinstance(exc, _HasStatusCode) and exc.status_code == _HTTP_STATUS_FORBIDDEN:
        return True
    if isinstance(exc, _HasErrorCode) and str(exc.error_code) in _READONLY_STORAGE_ERROR_CODES:
        return True
    if isinstance(exc, _HasResponse) and _response_is_forbidden(exc.response):
        return True
    return "AuthorizationPermissionMismatch" in str(exc)


def warm_durable_resolutions(
    durable_store: VenueResolutionStore | None,
    resolutions: Sequence["VenueResolution"],
) -> bool:
    """Best-effort warm-write of resolved records into the durable store during backtest staging.

    Returns ``True`` when the durable store remains writable, or ``False`` after logging one
    structured warning on read-only storage denial (HTTP 403 / ``JobBlobRouteError`` /
    ``AuthorizationPermissionMismatch`` / ``PermissionError``) or ``StorageWriteConflictError``.
    Any other storage error propagates loudly.
    """
    if durable_store is None:
        return False
    for resolution in resolutions:
        try:
            durable_store.write(resolution)
        except StorageWriteConflictError as exc:
            logger.warning(
                "venue_resolutions_durable_cache_write_skipped",
                extra={
                    "reason": "cas_conflict",
                    "condition_id": resolution.condition_id,
                    "error": stored_class_name(exc),
                },
            )
            return False
        except DURABLE_CACHE_WRITE_ERRORS as exc:
            if not is_readonly_storage_denial(exc):
                raise
            logger.warning(
                "venue_resolutions_durable_cache_write_skipped",
                extra={
                    "reason": "readonly_storage",
                    "condition_id": resolution.condition_id,
                    "error": stored_class_name(exc),
                },
            )
            return False
    return True


def warm_durable_fee_schedules(
    storage: StorageBackend,
    schedules: Sequence["VenueFeeSchedule"],
) -> int:
    """Best-effort warm-write of captured fee schedules into durable storage.

    Returns the number of newly appended rows, or ``0`` after logging one structured warning on
    read-only storage denial (HTTP 403 / ``JobBlobRouteError`` /
    ``AuthorizationPermissionMismatch`` / ``PermissionError``) or ``StorageWriteConflictError``.
    Any other storage error propagates loudly.
    """
    incoming = list(schedules)
    if not incoming:
        return 0
    try:
        return VenueFeeScheduleStore(storage).append(incoming)
    except StorageWriteConflictError as exc:
        logger.warning(
            "fee_schedules_durable_cache_write_skipped",
            extra={
                "reason": "cas_conflict",
                "n_schedules": len(incoming),
                "error": stored_class_name(exc),
            },
        )
        return 0
    except DURABLE_CACHE_WRITE_ERRORS as exc:
        if not is_readonly_storage_denial(exc):
            raise
        logger.warning(
            "fee_schedules_durable_cache_write_skipped",
            extra={
                "reason": "readonly_storage",
                "n_schedules": len(incoming),
                "error": stored_class_name(exc),
            },
        )
        return 0


class VenueResolutionMaterializeIncompleteError(CodedError, RuntimeError):
    """One or more settlement-eligible contracts have no ingested venue resolution."""

    code: ClassVar[str] = "VenueResolutionMaterializeIncomplete"


def materialize_venue_resolutions(
    config: "RivusConfig",
    scratch_dir: Path,
    *,
    governor: "JobRequestGovernor | None" = None,
    client: "polymarket_data_client.PolymarketDataClient | None" = None,
) -> list[str]:
    """Ensure scratch ``artifacts/resolution/...`` covers settlement-eligible specs.

    Returns the instrument ids the venue has genuinely not resolved (ABSENT) —
    the caller excludes these from the run's tradeable universe.
    No-op (returns ``[]``) when the run registered no prediction contracts. Still
    fails loud when the venue is unreachable for any contract: an outage is not
    evidence about coverage, so it must never be silently excluded.
    """
    rows = list(config.resolved_contract_specs or [])
    if not rows:
        return []

    _start, window_end = resolve_backtest_window(config)
    eligible = _settlement_eligible_specs(rows, window_end)
    if not eligible:
        return []

    if governor is None:
        governor = JobRequestGovernor()

    scratch_store = VenueResolutionStore(
        backend=require_storage_backend_factory().local_backend(scratch_dir / "artifacts")
    )
    durable_store = _durable_store_or_none()

    return asyncio.run(
        _materialize_async(
            eligible,
            scratch_store=scratch_store,
            durable_store=durable_store,
            governor=governor,
            client=client,
        )
    )


def _settlement_eligible_specs(
    rows: Sequence[dict],
    window_end: "datetime",
) -> list[PredictionContractSpec]:
    """Contracts the engine may settle at their venue payout.

    Events take no expiry filter: the engine settles at any stored resolution, even one posted after
    the window.
    """
    eligible: list[PredictionContractSpec] = []
    for row in rows:
        spec = row_to_spec(row)
        if is_direction_contract(spec):
            if spec.expiry <= window_end:
                eligible.append(spec)
            continue
        if is_venue_settled_event_contract(spec) and spec.market_start < window_end:
            eligible.append(spec)
    return eligible


def _durable_store_or_none() -> VenueResolutionStore | None:
    """Parent-side durable store when S3 is configured; None in scratch-only tests."""
    if not market_data_paths.s3_bucket_configured():
        return None
    return VenueResolutionStore(backend=market_data_paths.get_storage_backend())


def stage_durable_resolutions(
    pairs: Sequence[tuple[VenueId, str]],
    scratch_store: VenueResolutionStore,
    durable_store: VenueResolutionStore | None,
) -> dict[tuple[VenueId, str], "VenueResolution"]:
    """Copy stored durable resolutions for ``pairs`` into scratch.

    Cost follows ``pairs``, never the size of the store: a venue prefix holds every resolution ever
    ingested and cannot be listed within the job-token route's timeout. Read URLs are minted in
    batches (``POST /blobs/urls``), then each record is downloaded; an absent one is not staged.
    """
    staged: dict[tuple[VenueId, str], "VenueResolution"] = {}
    missing: list[tuple[VenueId, str]] = []
    for venue, condition_id in dict.fromkeys(pairs):
        scratch_hit = scratch_store.read(venue, condition_id)
        if scratch_hit is not None:
            staged[(venue, condition_id)] = scratch_hit
        else:
            missing.append((venue, condition_id))
    if durable_store is None or not missing:
        return staged
    durable_store.backend.prefetch_read_keys(resolution_record_key(*pair) for pair in missing)
    with ThreadPoolExecutor(max_workers=_RESOLUTION_DOWNLOAD_WORKERS) as pool:
        fetched = list(pool.map(lambda pair: durable_store.read_if_present(*pair), missing))
    for pair, resolution in zip(missing, fetched, strict=True):
        if resolution is not None:
            scratch_store.write(resolution)
            staged[pair] = resolution
    return staged


def _split_pending(
    eligible: Sequence[PredictionContractSpec],
    scratch_store: VenueResolutionStore,
    durable_store: VenueResolutionStore | None,
) -> tuple[list[PredictionContractSpec], int]:
    """Pass 1: copy stored resolutions into scratch; return the specs still to fetch + the count."""
    validated: list[tuple[PredictionContractSpec, VenueId]] = []
    for spec in eligible:
        try:
            venue = require_venue_descriptors().intent_venue(spec.venue)
        except ValueError as exc:
            raise VenueResolutionMaterializeIncompleteError(
                f"settlement-eligible contract {spec.instrument_id!r} has "
                f"unparseable venue label {spec.venue!r}: {clean_vendor_text(str(exc))}"
            ) from exc
        if not require_venue_descriptors().resolutions_ingested(venue):
            raise VenueResolutionMaterializeIncompleteError(
                f"settlement-eligible contract {spec.instrument_id!r} has "
                f"venue={spec.venue!r}; only polymarket resolutions are "
                "materialized into scratch today"
            )
        validated.append((spec, venue))

    staged = stage_durable_resolutions(
        [(venue, spec.condition_id) for spec, venue in validated],
        scratch_store,
        durable_store,
    )
    pending: list[PredictionContractSpec] = []
    copied = 0
    for spec, venue in validated:
        if (venue, spec.condition_id) in staged:
            copied += 1
        else:
            pending.append(spec)
    return pending, copied


async def _lookup_pending(
    pending: Sequence[PredictionContractSpec],
    governor: "JobRequestGovernor",
    client: "polymarket_data_client.PolymarketDataClient",
    scratch_store: VenueResolutionStore,
    durable_store: VenueResolutionStore | None,
) -> dict[str, VenueResolutionLookup]:
    """Pass 2: one Gamma request per chunk of unique condition ids (stored contracts were never
    queued). Distinct specs may share a condition id, so results are looked up by id, not by
    position."""

    unique_ids = list(dict.fromkeys(spec.condition_id.lower() for spec in pending))
    lookups: dict[str, VenueResolutionLookup] = {}
    durable_writable = durable_store is not None
    for start in range(0, len(unique_ids), POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE):
        chunk = unique_ids[start : start + POLYMARKET_GAMMA_CONDITION_IDS_BATCH_SIZE]
        governor.charge(POLYMARKET_BUCKET)
        chunk_lookups = await ingest_polymarket_resolutions(client, scratch_store, chunk)
        lookups.update(chunk_lookups)
        if durable_writable:
            durable_writable = warm_durable_resolutions(
                durable_store,
                [item.resolution for item in chunk_lookups.values() if item.resolution is not None],
            )
    return lookups


def _record_lookups(
    pending: Sequence[PredictionContractSpec],
    lookups: Mapping[str, VenueResolutionLookup],
) -> tuple[list[str], list[str], int, int]:
    """Pass 3: classify each fetched lookup; returns (uncovered, unreachable, unresolved_events,
    ingested)."""
    uncovered: list[str] = []
    unreachable: list[str] = []
    unresolved_events = 0
    ingested = 0
    for spec in pending:
        lookup = lookups[spec.condition_id.lower()]
        if lookup.status is VenueResolutionLookupStatus.UNREACHABLE:
            # An outage is not missing coverage. Reporting it as "uncovered"
            # is what sent an operator to run a backfill that then reported
            # full coverage, because the contracts were fetchable all along.
            unreachable.append(spec.instrument_id)
            logger.warning(
                "venue_resolution_materialize_unreachable",
                extra={
                    "instrument_id": spec.instrument_id,
                    "condition_id": spec.condition_id,
                    "expiry": spec.expiry.isoformat(),
                    "detail": None if lookup.detail is None else clean_vendor_text(lookup.detail),
                },
            )
            continue
        resolution = lookup.resolution
        if resolution is None and not is_direction_contract(spec):
            # An unresolved event is still tradeable: the engine closes it at
            # the mark and says so. Only direction contracts, which
            # must resolve, are excluded for absence.
            unresolved_events += 1
            logger.info(
                "venue_resolution_materialize_event_unresolved",
                extra={
                    "instrument_id": spec.instrument_id,
                    "condition_id": spec.condition_id,
                    "expiry": spec.expiry.isoformat(),
                },
            )
            continue
        if resolution is None:
            uncovered.append(spec.instrument_id)
            logger.warning(
                "venue_resolution_materialize_unresolved",
                extra={
                    "instrument_id": spec.instrument_id,
                    "condition_id": spec.condition_id,
                    "expiry": spec.expiry.isoformat(),
                },
            )
            continue
        ingested += 1
        logger.info(
            "venue_resolution_materialize_ingested",
            extra={
                "instrument_id": spec.instrument_id,
                "condition_id": spec.condition_id,
                "outcome": resolution.outcome.value,
            },
        )
    return uncovered, unreachable, unresolved_events, ingested


async def _materialize_async(
    eligible: Sequence[PredictionContractSpec],
    *,
    scratch_store: VenueResolutionStore,
    durable_store: VenueResolutionStore | None,
    governor: "JobRequestGovernor",
    client: "polymarket_data_client.PolymarketDataClient | None",
) -> list[str]:
    owns_client = client is None
    if client is None:
        # Do not attach the governor to the client: get_venue_resolution does not
        # charge today, and we pace explicitly once per ingest below.
        client = polymarket_data_client.PolymarketDataClient()
        await client.connect()

    try:
        pending, copied = _split_pending(eligible, scratch_store, durable_store)
        lookups = await _lookup_pending(pending, governor, client, scratch_store, durable_store)
        uncovered, unreachable, unresolved_events, ingested = _record_lookups(pending, lookups)
    finally:
        if owns_client:
            await client.disconnect()

    logger.info(
        "venue_resolution_materialize_complete",
        extra={
            "eligible": len(eligible),
            "already_present": copied,
            "ingested": ingested,
            "excluded": len(uncovered),
            "unresolved_events": unresolved_events,
            "unreachable": len(unreachable),
        },
    )
    # Unreachable is named first and separately, and still hard-fails: it is an
    # infrastructure fault with a different remedy (retry / check the venue)
    # than missing coverage, and merging the two is a misdiagnosis this split
    # closes. Excluding an UNREACHABLE contract would be worse than the original
    # bug — it would silently drop a contract the venue can very likely still
    # answer for, rather than surfacing the outage.
    if unreachable:
        raise VenueResolutionMaterializeIncompleteError(
            f"could not reach the venue for {len(unreachable)} settlement-eligible "
            f"contracts: {unreachable[:20]}"
            + ("..." if len(unreachable) > 20 else "")
            + f" (plus {len(uncovered)} with no venue resolution, which would"
            " otherwise be excluded rather than failing the run)."
            " This is a Gamma transport failure that survived the retry budget —"
            " an outage or rate limit, NOT missing coverage. Do not run"
            " scripts/backfill_venue_resolutions.py to fix it: those contracts"
            " are very likely fetchable already. See the"
            " venue_resolution_materialize_unreachable log lines for the"
            " transport error, then relaunch."
        )
    if uncovered:
        logger.warning(
            "venue_resolution_materialize_excluded_summary",
            extra={
                "excluded_count": len(uncovered),
                "excluded_instrument_ids": sorted(uncovered),
            },
        )
    return uncovered


def _read_into_scratch(
    venue: VenueId,
    condition_id: str,
    scratch_store: VenueResolutionStore,
    durable_store: VenueResolutionStore | None,
) -> "VenueResolution | None":
    """Return a resolution already available to the child, copying durable→scratch."""
    scratch_hit = scratch_store.read(venue, condition_id)
    if scratch_hit is not None:
        return scratch_hit
    if durable_store is None:
        return None
    try:
        durable_hit = durable_store.read(venue, condition_id)
    except VenueResolutionUnreadableError:
        raise
    if durable_hit is None:
        return None
    scratch_store.write(durable_hit)
    return durable_hit
