"""Idempotent write path shared by every ingestion job.

A job produces, per instrument, a list of oldest-first
:class:`~rivus.core.market_data.fields.field.types.FieldObservation`s for one
field. :func:`write_field_series` appends only the observations strictly newer
than what the store already holds — so re-running a job over the same fixture
twice adds no duplicate rows and raises no out-of-order error (the FieldStore's
append contract rejects equal/older timestamps; this helper filters them out
first). It returns the earliest/latest availability dates actually present in
the store afterwards, which the job writes onto the
:class:`~rivus.core.market_data.catalog.field_client_availability.FieldClientAvailability` row.

The store's ``append_newer_many`` is the single write primitive. It re-reads the series
tail inside its series claim, so a peer that appended the same observations
first makes this call skip them (not fail), and a peer's rows are never overwritten.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import StrEnum

from rivus.core.contracts.constant import FeedId
from rivus.core.contracts.feed_delays import check_feed_delay_seconds
from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.field.types import FieldObservation

logger = logging.getLogger(__name__)


class FieldSeriesWriteMode(StrEnum):
    """How a job's observations meet the stored series.

    ``APPEND_NEWER`` (every scheduled run): only rows after the stored tail are written.
    ``INSERT_MISSING`` (an explicit backfill): rows at timestamps the series lacks are added
    anywhere in it, so history older than the stored head can be prepended; stored rows are
    never overwritten or removed.
    ``PREPEND_OLDER`` (prewarm, for a window starting before the series): only rows before the
    first stored one are written.
    """

    APPEND_NEWER = "append_newer"
    INSERT_MISSING = "insert_missing"
    PREPEND_OLDER = "prepend_older"


@dataclass(frozen=True)
class FieldSeriesWriteResult:
    """Exact result of one :func:`write_field_series` call without an extra series read."""

    earliest_ts: datetime | None
    latest_ts: datetime | None
    rows_written: int
    total_rows: int


_ACTIVE_WRITE_CAPTURE: ContextVar[list[FieldSeriesWriteResult] | None] = ContextVar(
    "field_series_write_capture", default=None
)


@contextmanager
def capture_field_series_writes() -> Iterator[list[FieldSeriesWriteResult]]:
    """Capture :class:`FieldSeriesWriteResult` for every :func:`write_field_series` in scope."""
    captured: list[FieldSeriesWriteResult] = []
    token = _ACTIVE_WRITE_CAPTURE.set(captured)
    try:
        yield captured
    finally:
        _ACTIVE_WRITE_CAPTURE.reset(token)


def _series_exists(store: FieldStore, field_name: str, instrument_id: str) -> bool:
    """True when a parquet series already exists for this field/instrument.

    Delegates to :meth:`FieldStore.series_exists` so the existence check uses the
    exact same canonicalized path resolution as reads and writes (including
    ``us_equity:<TICKER>`` -> bare symbol).
    """
    return store.series_exists(field_name, instrument_id)


def latest_observation_timestamp(
    store: FieldStore, instrument_id: str, field_name: str
) -> datetime | None:
    """Return the timestamp of the most recent stored observation for
    ``(instrument_id, field_name)``, or ``None`` if no series exists yet.

    A pre-filter helper for jobs whose per-row derivation is expensive (e.g.
    VADER-scoring a filing's full text): calling this BEFORE deriving lets a
    job skip rows it has already scored and stored, instead of doing the
    expensive work on every row and only discarding the redundant result
    inside :func:`write_field_series`'s own strictly-newer filter.
    """
    if not _series_exists(store, field_name, instrument_id):
        return None
    existing = store.read_stored(instrument_id, field_name)
    return existing[-1].timestamp if existing else None


def read_full_series(
    store: FieldStore, instrument_id: str, field_name: str
) -> list[FieldObservation]:
    """Every stored observation of ``(instrument_id, field_name)``, oldest-first; ``[]`` if none."""
    if not _series_exists(store, field_name, instrument_id):
        return []
    return store.read_stored(instrument_id, field_name)


def oldest_of_latest_observation_timestamps(
    store: FieldStore, instrument_id: str, field_names: tuple[str, ...]
) -> datetime | None:
    """Oldest of `latest_observation_timestamp` across several co-written
    fields, treating any missing field (``None``) as the oldest possible
    timestamp.

    A pre-filter keyed on a single field's timestamp can permanently desync
    two fields that are supposed to be written together: if field A writes
    successfully on a run but field B's write raises before it happens (e.g.
    a network/catalog write failure), a pre-filter keyed on field A alone
    reads A's now-newer timestamp on the next run and drops the row entirely
    -- so B is silently, permanently missing with no self-healing. Taking the
    OLDEST of the two fields' latest timestamps (and treating "field B has no
    series yet" as "nothing is stored") means a partially-written row is
    still attempted again on the next run, for every co-written field, until
    all of them have caught up.
    """
    stamps = [latest_observation_timestamp(store, instrument_id, name) for name in field_names]
    if any(stamp is None for stamp in stamps):
        return None
    return min(stamp for stamp in stamps if stamp is not None)


def delay_shifted_observations(
    observations: Sequence[FieldObservation], delay_seconds: int
) -> list[FieldObservation]:
    """Return ``observations`` with each timestamp shifted forward by ``delay_seconds``."""
    check_feed_delay_seconds(FeedId("field_observations"), delay_seconds)
    if delay_seconds == 0:
        return list(observations)
    delta = timedelta(seconds=delay_seconds)
    return [replace(obs, timestamp=obs.timestamp + delta) for obs in observations]


def write_field_series(
    store: FieldStore,
    instrument_id: str,
    field_name: str,
    observations: list[FieldObservation],
    mode: FieldSeriesWriteMode = FieldSeriesWriteMode.APPEND_NEWER,
) -> tuple[datetime | None, datetime | None]:
    """Append new observations idempotently; return (earliest_ts, latest_ts).

    With ``mode=INSERT_MISSING`` the rows absent from the store are inserted wherever they fall
    (see :class:`FieldSeriesWriteMode`); the rest of this contract is unchanged.

    ``observations`` must be oldest-first with strictly increasing timestamps.
    Only observations strictly newer than the store's current last timestamp for
    this series are appended, so a repeated run is a no-op on the data.

    Returns the earliest and latest observation timestamps present in the store
    after the write (``(None, None)`` only if the series is empty and nothing was
    written), for use as availability bounds.

    ``instrument_id`` is canonicalized at this boundary via
    :func:`canonical_field_instrument_id`, so both legacy source-embedded ids
    (``<venue>_perp:BTC-USDT-SWAP``) and generic bar ids (``us_equity:ABBV``)
    store under the same bare canonical symbol (``BTC``, ``ABBV``) every other
    source uses — the ids ``compute_field_coverage`` intersects on.
    """
    instrument_id = canonical_field_instrument_id(instrument_id)
    assert_strictly_increasing(instrument_id, field_name, observations)

    if mode is FieldSeriesWriteMode.APPEND_NEWER:
        appended = store.append_newer_many(instrument_id, field_name, observations)
    else:
        appended = store.insert_missing_many(
            instrument_id,
            field_name,
            observations,
            older_only=mode is FieldSeriesWriteMode.PREPEND_OLDER,
        )

    logger.info(
        "field_ingestion_series_written",
        extra={
            "field_name": field_name,
            "instrument_id": instrument_id,
            "appended": appended,
            "skipped_existing": len(observations) - appended,
        },
    )

    if not _series_exists(store, field_name, instrument_id):
        earliest_ts, latest_ts, total_rows = None, None, 0
    else:
        all_obs = store.read_stored(instrument_id, field_name)
        if not all_obs:
            earliest_ts, latest_ts, total_rows = None, None, 0
        else:
            earliest_ts, latest_ts, total_rows = (
                all_obs[0].timestamp,
                all_obs[-1].timestamp,
                len(all_obs),
            )

    capture = _ACTIVE_WRITE_CAPTURE.get()
    if capture is not None:
        capture.append(
            FieldSeriesWriteResult(
                earliest_ts=earliest_ts,
                latest_ts=latest_ts,
                rows_written=appended,
                total_rows=total_rows,
            )
        )
    return earliest_ts, latest_ts


def assert_strictly_increasing(
    instrument_id: str, field_name: str, observations: list[FieldObservation]
) -> None:
    """Raise ``ValueError`` if ``observations`` are not strictly increasing by timestamp."""
    previous: datetime | None = None
    for observation in observations:
        if previous is not None and observation.timestamp <= previous:
            raise ValueError(
                f"Observations for field {field_name!r} on {instrument_id!r} must be "
                f"strictly increasing by timestamp; {observation.timestamp.isoformat()} "
                f"does not follow {previous.isoformat()}."
            )
        previous = observation.timestamp
