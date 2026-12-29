"""Store layer for the canonical instrument catalog.

Build only via :func:`make_catalog_store`: a divergent partition or sort-key prefix
between writer and reader silently serves an empty catalog. Malformed rows raise.
:class:`CatalogStore` is the only writer, so its writes invalidate cached
availability; there is no external invalidate hook.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Mapping

from rivus.core.infra.process.state import GenerationCounter
from rivus.core.infra.storage.row_adapter import stored_object
from rivus.core.infra.storage.store import (
    StorageBackend,
    forbid_event_loop_thread,
    is_valid_store_key,
    validate_store_key,
)
from rivus.core.infra.storage.types import PrefixRow
from rivus.core.market_data.catalog.canonical import (
    MIGRATION_MARKER_SCHEMA_VERSION,
    RETIRED_DATA_CLIENTS,
    CanonicalInstrument,
    CatalogMigrationMarker,
    DataClient,
    DataClientAvailability,
    canonical_symbol,
)
from rivus.core.market_data.catalog.constant import ALLOWED_INGEST_FREQUENCIES
from rivus.core.market_data.catalog.errors import CatalogRowInvalidError, IngestMarkRefusedError
from rivus.core.market_data.catalog.ingest_mark import IngestMark
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.catalog.types import IngestMarkRefusal
from rivus.core.market_data.errors.code import stored_class_name

logger = logging.getLogger(__name__)

# Single source of truth for the catalog key space. Every backend that reads or
# writes the canonical catalog MUST use these — see make_catalog_store.
CATALOG_PARTITION_KEY = "instruments"
CATALOG_SK_PREFIX = "catalog/"

# Key prefixes for each catalog layer (no inline magic strings elsewhere).
# Canonical instruments live under ``canonical/{symbol}``; per-client
# availability under ``availability/{symbol}.{client}.{frequency}``.
#
# The availability separator MUST be a character allowed by the shared store key
# validator (rivus.core.infra.storage.store._KEY_RE = [A-Za-z0-9_%./-]). ``.`` is used because none
# of symbol / client / frequency contains it; ``#`` is NOT in the allowlist and
# would be rejected by the Postgres backend's key validation.
_INSTRUMENT_KEY_PREFIX = "canonical/"
_AVAILABILITY_KEY_PREFIX = "availability/"
_AVAILABILITY_KEY_SEP = "."
# Operator ingest marks: ``ingest/{instrument_id}``, a key family of its own.
_INGEST_KEY_PREFIX = "ingest/"

# Field name under which the owning instrument id is stored beside a
# DataClientAvailability record (DataClientAvailability itself does not carry
# the instrument id — it is a per-instrument detail).
_OWNER_FIELD = "instrument_id"

# Key of the single seed-migration marker row. Deliberately outside both layer
# prefixes so it is never returned by an instrument or availability query. The
# schema version is part of the key, so bumping it hides every older marker and
# the next migration run re-migrates in full instead of reading a stale shape.
MIGRATION_MARKER_KEY = f"migration/canonical-seed-v{MIGRATION_MARKER_SCHEMA_VERSION}"

#
# INVALIDATION CONTRACT
# That is the contract, and it is enforced structurally rather than by
# convention: the cache lives on :class:`CatalogStore`, which is the only way to
# write the catalog (:meth:`CatalogStore.put_instrument` /
# :meth:`CatalogStore.put_availability`), so there is no write path that could
# forget to invalidate. There is deliberately NO public "invalidate" hook for an
# external writer to call — an invalidation hook that external writers never call
# is exactly the failure mode this placement exists to make impossible.
#
# Invalidation is a PROCESS-GLOBAL generation counter, not a per-instance flush:
# a write through any ``CatalogStore`` in this process invalidates the cached
# reads of every other instance sharing the same durable backend.
#
# The TTL is a BACKSTOP, not the contract. It bounds the single staleness window
# the generation counter cannot see — a write made by a DIFFERENT process (the
# seed migration in ``rivus/entry/market_data/catalog/migrate_to_canonical.py``, a Batch job).
_AVAILABILITY_CACHE_TTL_SECONDS = 300.0
# Point-lookup memo size: covers large equity universes (e.g. CSI-500 ~1,415 symbols + US-500)
# without LRU thrashing across warm requests.
_INSTRUMENT_AVAILABILITIES_CACHE_MAX = 8192
# After this many cold point-read round trips a store reads the (cached) whole catalog once:
# a process that walks a universe id by id is cheaper with one scan than with N round trips,
# while a short-lived process that needs a handful of instruments never loads 36k rows. A
# batched read of many ids is ONE round trip and counts once; the count restarts after the scan.
_COLD_POINT_FETCHES_BEFORE_WHOLE_CATALOG = 16
# A lookup of more ids than this reads the (cached) whole catalog once instead of batched prefixes.
# 400 = 2 chunks of QUERY_PREFIXES_MAX_PATTERNS_PER_STATEMENT (200) and fits inside the 512-entry
# point-lookup LRU, keeping CSI-209 / CSI-300 universes on targeted index scans (<= 2 SQL
# statements) instead of pulling the ~36k-row whole-catalog scan per cold worker.
_BULK_AVAILABILITY_WHOLE_CATALOG_IDS = 400
# The canonical instrument list changes only when a migration or a bulk import
# writes it, and both bump the generation counter in-process. This TTL is the
# same cross-process backstop the availability cache uses, for the same reason.
_INSTRUMENT_LIST_CACHE_TTL_SECONDS = 300.0
# A lookup of at most this many instrument ids reads just those rows (one ``batch_read``); a
# larger one reads the (cached) whole instrument catalog once. Same bound as the availability
# reads' ``_BULK_AVAILABILITY_WHOLE_CATALOG_IDS`` (a backtest universe is far below it).
_BULK_INSTRUMENT_IDS = 200
_INSTRUMENT_PAYLOAD_MEMO_MAX = 4096

_CATALOG_GENERATION = GenerationCounter()
_catalog_generation = _CATALOG_GENERATION.current
_bump_catalog_generation = _CATALOG_GENERATION.bump


@dataclass(frozen=True)
class _CachedAllAvailabilities:
    """Every instrument's RAW availability rows, grouped by ROW KEY from one query, cached
    raw so a malformed row fails only its own instrument.
    """

    generation: int
    expires_at: float
    by_instrument: dict[str, tuple[PrefixRow, ...]]


@dataclass(frozen=True)
class _CachedInstrumentAvailabilities:
    """One instrument's RAW availability rows plus the stamps that make them valid.

    Same generation + TTL contract as :class:`_CachedAllAvailabilities`. A point lookup
    reads only its own instrument's prefix: a short-lived process (a Batch task) that
    needs a handful of instruments must not load the whole ~36k-row catalog first.
    """

    generation: int
    expires_at: float
    rows: tuple[PrefixRow, ...]


@dataclass(frozen=True)
class _CachedInstruments:
    """The whole canonical instrument list plus the stamps that make it valid.

    Same generation + TTL contract as :class:`_CachedAllAvailabilities` — see the
    INVALIDATION CONTRACT above; ``put_instrument`` bumps the generation, so a
    write is visible to the very next read with no TTL wait.
    """

    generation: int
    expires_at: float
    instruments: tuple[CanonicalInstrument, ...]


@dataclass(frozen=True)
class _CachedInstrumentRows:
    """Every instrument's RAW row grouped by ROW KEY, cached raw so a malformed row fails only
    its own instrument.
    """

    generation: int
    expires_at: float
    by_instrument: dict[str, PrefixRow]


@dataclass(frozen=True)
class _CachedInstrumentPayload:
    """One instrument's stored payload plus the stamps that make it valid."""

    generation: int
    expires_at: float
    payload: dict[str, Any]


class RetiredDataClientError(RuntimeError):
    """Raised when a stored availability row references a retired DataClient."""


def _instrument_key(instrument_id: str) -> str:
    return f"{_INSTRUMENT_KEY_PREFIX}{instrument_id}"


def _ingest_key(instrument_id: str) -> str:
    return f"{_INGEST_KEY_PREFIX}{instrument_id}"


def _availability_prefix(instrument_id: str) -> str:
    return f"{_AVAILABILITY_KEY_PREFIX}{instrument_id}{_AVAILABILITY_KEY_SEP}"


def _availability_key(instrument_id: str, client: DataClient, frequency: str) -> str:
    # The separator must not appear inside any component or the key would be
    # ambiguous / unparseable. Fail loud rather than write a corrupt key.
    for label, value in (
        ("instrument_id", instrument_id),
        ("client", client),
        ("frequency", frequency),
    ):
        if _AVAILABILITY_KEY_SEP in value:
            raise ValueError(
                f"availability key {label}={value!r} must not contain the "
                f"separator {_AVAILABILITY_KEY_SEP!r}"
            )
    sep = _AVAILABILITY_KEY_SEP
    return f"{_AVAILABILITY_KEY_PREFIX}{instrument_id}{sep}{client}{sep}{frequency}"


# pydantic.ValidationError is a ValueError.
_UNREADABLE_AVAILABILITY_ROW_ERRORS = (RetiredDataClientError, ValueError, TypeError, KeyError)


@dataclass(frozen=True)
class SkippedAvailabilityRow:
    """One availability row that could not be read (standing order 13): its owner, store key and
    the fixed error class. The row text itself is never carried."""

    instrument_id: str
    key: str
    error_type: str


@dataclass(frozen=True)
class AvailabilityListing:
    """:meth:`CatalogStore.list_availabilities_skipping_unreadable` result: the readable rows per
    instrument plus the rows skipped (retired data client, malformed payload)."""

    by_instrument: dict[str, list[DataClientAvailability]]
    skipped: tuple[SkippedAvailabilityRow, ...]


def _existing_keys(backend: StorageBackend, keys: list[str]) -> set[str]:
    """Return the subset of ``keys`` that exist on ``backend``."""
    if not keys:
        return set()
    try:
        batch_exists = backend.batch_exists
    except AttributeError:
        return {key for key in keys if backend.exists(key)}
    return batch_exists(keys)


def _row_content(row: Mapping[str, object]) -> dict[str, Any]:
    """Return the stored payload for a ``query_prefix`` row."""
    content = row["content"]
    if isinstance(content, str):
        parsed = json.loads(content)
    else:
        parsed = content
    if not isinstance(parsed, dict):
        raise CatalogRowInvalidError(f"Catalog row content is not an object: {row['key']!r}")
    return parsed


# Called with the ids a read found absent (no instrument row, or no availability rows); returns
# True when it wrote or attempted rows for any of them, so the read is retried once.
MissingInstrumentsHook = Callable[["CatalogStore", list[str]], bool]


class _HookGuard(threading.local):
    """Set while the hook runs on this thread: the hook's own reads must not re-enter it."""

    active = False


class CatalogStore:
    """CRUD + queries for canonical instruments and per-client availability."""

    def __init__(
        self, backend: StorageBackend, *, on_missing: MissingInstrumentsHook | None = None
    ) -> None:
        self._backend = backend
        self._on_missing = on_missing
        self._hook_guard = _HookGuard()
        # One slot, not an LRU: there is exactly one catalog's worth of
        # availability rows, same as the instrument list below.
        self._availabilities_cache: _CachedAllAvailabilities | None = None
        # Point lookups (list_availabilities_for_instrument) that find no fresh
        # whole-catalog cache read just their own instrument's rows, memoized here.
        # Bounded LRU; emptied when the catalog generation moves or the whole-catalog cache
        # is rebuilt (see _instrument_availability_rows / _all_availabilities).
        self._instrument_availabilities_cache: OrderedDict[str, _CachedInstrumentAvailabilities] = (
            OrderedDict()
        )
        self._freq_availabilities_cache: OrderedDict[
            tuple[str, str], _CachedInstrumentAvailabilities
        ] = OrderedDict()
        self._cold_point_fetches = 0
        # Guards the memo, its LRU order and the cold-fetch counter (sync handlers share one store).
        self._memo_lock = threading.Lock()
        # Single-flight for cold point reads; taken before _memo_lock, never inside it.
        self._point_fetch_lock = threading.Lock()
        # One slot, not an LRU: there is exactly one canonical instrument list.
        self._instruments_cache: _CachedInstruments | None = None
        # One slot, not an LRU: there is exactly one catalog's worth of raw
        # instrument rows (used by get_instruments — see below).
        self._instrument_rows_cache: _CachedInstrumentRows | None = None
        # Bounded LRU of the payloads a small get_instruments lookup read by key; guarded by
        # _memo_lock.
        self._instrument_payload_memo: OrderedDict[str, _CachedInstrumentPayload] = OrderedDict()
        # Single-flight: concurrent cold/expired readers on this store share ONE
        # whole-catalog scan (~5,900 rows) instead of each running their own.
        self._refresh_lock = threading.Lock()

    def _missing_registered(self, missing: list[str]) -> bool:
        """Hand ``missing`` to the ``on_missing`` hook; True when the caller should read again."""
        if not missing or self._on_missing is None or self._hook_guard.active:
            return False
        self._hook_guard.active = True
        try:
            return self._on_missing(self, missing)
        finally:
            self._hook_guard.active = False

    def get_instrument(self, instrument_id: str) -> CanonicalInstrument | None:
        instrument = self._read_instrument(instrument_id)
        if instrument is None and self._missing_registered([instrument_id]):
            return self._read_instrument(instrument_id)
        return instrument

    def _read_instrument(self, instrument_id: str) -> CanonicalInstrument | None:
        key = _instrument_key(instrument_id)
        # An id that cannot form a valid store key is definitionally absent —
        # return a miss rather than letting the backend's read-path key
        # validation raise. Writes still fail loud (see put_instrument).
        if not is_valid_store_key(key):
            return None
        data = stored_object(self._backend.read(key), key)
        if data is None:
            return None
        return CanonicalInstrument(**data)

    def get_instruments(self, instrument_ids: list[str]) -> dict[str, CanonicalInstrument]:
        """Return the requested instruments, keyed by id.

        Up to ``_BULK_INSTRUMENT_IDS`` unmemoized ids are one ``batch_read``; larger lookups
        use the cached whole scan. Rows are at most
        ``_INSTRUMENT_LIST_CACHE_TTL_SECONDS`` old and this process's writes are visible at
        once. Absent ids are absent from the result; a malformed row raises only when its own
        id is requested.
        """
        found = self._read_instruments(instrument_ids)
        if self._missing_registered([i for i in instrument_ids if i not in found]):
            return self._read_instruments(instrument_ids)
        return found

    def _read_instruments(self, instrument_ids: list[str]) -> dict[str, CanonicalInstrument]:
        cached = self._instrument_rows_cache
        if len(instrument_ids) > _BULK_INSTRUMENT_IDS or (
            cached is not None and self._is_fresh(cached.generation, cached.expires_at)
        ):
            raw_by_id = self._all_instrument_rows()
            payloads = {
                instrument_id: _row_content(raw_by_id[instrument_id])
                for instrument_id in instrument_ids
                if instrument_id in raw_by_id
            }
        else:
            payloads = self._instrument_payloads(instrument_ids)
        return {
            instrument_id: CanonicalInstrument(**payloads[instrument_id])
            for instrument_id in instrument_ids
            if instrument_id in payloads
        }

    def _instrument_payloads(self, instrument_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Stored payloads of the ids that exist: memoized ones plus one ``batch_read`` of the rest.

        The memo is a bounded LRU with the generation + TTL contract of the other catalog
        caches. An absent id is not memoized (ids are caller-supplied; a new instrument is
        visible at once).
        """
        out: dict[str, dict[str, Any]] = {}
        missing: dict[str, str] = {}
        with self._memo_lock:
            for instrument_id in instrument_ids:
                key = _instrument_key(instrument_id)
                if not is_valid_store_key(key):
                    continue
                memo = self._instrument_payload_memo.get(instrument_id)
                if memo is not None and self._is_fresh(memo.generation, memo.expires_at):
                    self._instrument_payload_memo.move_to_end(instrument_id)
                    out[instrument_id] = memo.payload
                else:
                    missing[key] = instrument_id
        if not missing:
            return out
        # Generation BEFORE the read, as in _all_instrument_rows.
        now = time.monotonic()
        generation = _catalog_generation()
        fetched = self._backend.batch_read(list(missing))
        # ``batch_read`` reports an absent row and an undecodable / non-JSON one alike as
        # ``None``; the scan path raises for the latter, so must this. ONE existence query for
        # all the ``None`` ids, outside the memo lock.
        unreadable = [key for key, payload in fetched.items() if payload is None]
        corrupt = _existing_keys(self._backend, unreadable)
        if corrupt:
            # A key absent at ``batch_read`` and created before ``batch_exists`` now reads cleanly;
            # only keys that still read as ``None`` are corrupt.
            retried = self._backend.batch_read(sorted(corrupt))
            still_corrupt = [key for key in sorted(corrupt) if retried.get(key) is None]
            if still_corrupt:
                raise CatalogRowInvalidError(f"Catalog row is not a JSON object: {still_corrupt!r}")
            fetched = {**fetched, **retried}
        with self._memo_lock:
            memo_map = self._instrument_payload_memo
            if any(entry.generation != generation for entry in list(memo_map.values())):
                memo_map.clear()
            for key, payload in fetched.items():
                if payload is None:
                    continue
                if not isinstance(payload, dict):
                    raise CatalogRowInvalidError(f"Catalog row content is not an object: {key!r}")
                instrument_id = missing[key]
                out[instrument_id] = payload
                memo_map[instrument_id] = _CachedInstrumentPayload(
                    generation=generation,
                    expires_at=now + _INSTRUMENT_LIST_CACHE_TTL_SECONDS,
                    payload=payload,
                )
                memo_map.move_to_end(instrument_id)
            while len(memo_map) > _INSTRUMENT_PAYLOAD_MEMO_MAX:
                memo_map.popitem(last=False)
        return out

    def _all_instrument_rows(self) -> dict[str, PrefixRow]:
        """Every instrument's RAW row keyed by id, from one cached ``query_prefix``; parsing is
        deferred to per-id access.
        """
        cached = self._instrument_rows_cache
        if cached is not None and self._is_fresh(cached.generation, cached.expires_at):
            return cached.by_instrument
        with self._refresh_lock:
            # Read the generation BEFORE the query so a write landing mid-query
            # cannot be masked — same ordering as _all_instruments.
            now = time.monotonic()
            generation = _catalog_generation()
            cached = self._instrument_rows_cache
            if cached is not None and cached.generation == generation and now < cached.expires_at:
                return cached.by_instrument
            rows = self._backend.query_prefix(_INSTRUMENT_KEY_PREFIX)
            by_instrument = {row["key"][len(_INSTRUMENT_KEY_PREFIX) :]: row for row in rows}
            self._instrument_rows_cache = _CachedInstrumentRows(
                generation=generation,
                expires_at=now + _INSTRUMENT_LIST_CACHE_TTL_SECONDS,
                by_instrument=by_instrument,
            )
            return by_instrument

    @staticmethod
    def _is_fresh(generation: int, expires_at: float) -> bool:
        return generation == _catalog_generation() and time.monotonic() < expires_at

    def put_instrument(self, instrument: CanonicalInstrument) -> None:
        # mode="json" serializes listing_date/delisting_date to ISO strings so
        # every backend (including ones that json.dumps without a date encoder)
        # can persist the row; CanonicalInstrument(**data) coerces them back.
        self._backend.write(
            _instrument_key(instrument.instrument_id),
            instrument.model_dump(mode="json"),
        )
        _bump_catalog_generation()

    def create_instrument_if_absent(self, instrument: CanonicalInstrument) -> bool:
        """Write ``instrument`` only when no row holds its id; True when this call created it."""
        created = self._backend.write_if_absent_with_attrs(
            _instrument_key(instrument.instrument_id), instrument.model_dump(mode="json"), {}
        )
        # Bumped even when another writer won: this process's caches may predate that row.
        _bump_catalog_generation()
        return created

    def list_instruments(self, asset_class: AssetClass | None = None) -> list[CanonicalInstrument]:
        """Canonical instruments, optionally narrowed by asset class (filtered in Python from
        the cached whole list; the sort key has no asset class).
        """
        instruments = self._all_instruments()
        if asset_class is None:
            return list(instruments)
        return [i for i in instruments if i.asset_class == asset_class]

    def _all_instruments(self) -> tuple[CanonicalInstrument, ...]:
        """Return every canonical instrument, from cache when valid."""
        forbid_event_loop_thread("CatalogStore.list_instruments")
        cached = self._instruments_cache
        if cached is not None and self._is_fresh(cached.generation, cached.expires_at):
            return cached.instruments
        with self._refresh_lock:
            # Read the generation BEFORE the query so a write landing mid-query
            # cannot be masked.
            now = time.monotonic()
            generation = _catalog_generation()
            cached = self._instruments_cache
            if cached is not None and cached.generation == generation and now < cached.expires_at:
                return cached.instruments
            rows = self._backend.query_prefix(_INSTRUMENT_KEY_PREFIX)
            instruments = tuple(CanonicalInstrument(**_row_content(row)) for row in rows)
            self._instruments_cache = _CachedInstruments(
                generation=generation,
                expires_at=now + _INSTRUMENT_LIST_CACHE_TTL_SECONDS,
                instruments=instruments,
            )
            return instruments

    def get_availability(
        self, instrument_id: str, client: DataClient, frequency: str
    ) -> DataClientAvailability | None:
        key = _availability_key(instrument_id, client, frequency)
        # A read for an un-storable id is a miss, not an error (parity with
        # get_instrument). put_availability keeps the loud validate on writes.
        if not is_valid_store_key(key):
            return None
        data = stored_object(self._backend.read(key), key)
        if data is None:
            return None
        return self._availability_from_payload(data, key=key)

    def put_availability(self, instrument_id: str, availability: DataClientAvailability) -> None:
        payload = availability.model_dump(mode="json")
        payload[_OWNER_FIELD] = instrument_id
        self._backend.write(
            _availability_key(instrument_id, availability.client, availability.frequency),
            payload,
        )
        _bump_catalog_generation()

    def create_availability_if_absent(
        self, instrument_id: str, availability: DataClientAvailability
    ) -> bool:
        """Write ``availability`` only when its (instrument, client, frequency) row is absent."""
        payload = availability.model_dump(mode="json")
        payload[_OWNER_FIELD] = instrument_id
        created = self._backend.write_if_absent_with_attrs(
            _availability_key(instrument_id, availability.client, availability.frequency),
            payload,
            {},
        )
        _bump_catalog_generation()
        return created

    def list_availabilities_for_instrument(
        self, instrument_id: str
    ) -> list[DataClientAvailability]:
        # Content parsing and validation (below) are deliberately deferred to
        # THIS instrument's rows only, not done while building the whole-catalog
        # cache: a malformed or retired-client row for a DIFFERENT instrument
        # must not fail every other instrument's resolution just because it
        # shares one cached query.
        raw_rows = self._availability_rows_for([instrument_id])[instrument_id]
        return [
            self._availability_from_payload(_row_content(row), key=row["key"]) for row in raw_rows
        ]

    def list_availabilities_for_instruments(
        self, instrument_ids: Sequence[str]
    ) -> dict[str, list[DataClientAvailability]]:
        """:meth:`list_availabilities_for_instrument` for several ids at once: one query
        (one prefix per id, or the cached whole catalog for a large listing)."""
        rows_by_id = self._availability_rows_for(instrument_ids)
        return {
            instrument_id: [
                self._availability_from_payload(_row_content(row), key=row["key"])
                for row in rows_by_id[instrument_id]
            ]
            for instrument_id in instrument_ids
        }

    def list_availabilities_for_instruments_at_frequency(
        self, instrument_ids: Sequence[str], frequency: str
    ) -> dict[str, list[DataClientAvailability]]:
        """Availability rows of ``instrument_ids`` scoped to one ``frequency``.

        Queries only ``availability/<id>.`` with ``key_suffix=".<frequency>"`` for unmemoized ids
        instead of escalating to a whole-catalog ``availability/`` dump across every frequency and
        asset class. Honors the same generation + TTL invalidation contract as
        :meth:`list_availabilities_for_instruments`.
        """
        rows_by_id = self._availability_rows_for_frequency(instrument_ids, frequency)
        return {
            instrument_id: [
                self._availability_from_payload(_row_content(row), key=row["key"])
                for row in rows_by_id[instrument_id]
            ]
            for instrument_id in instrument_ids
        }

    def list_availabilities_for_instrument_at_frequency(
        self, instrument_id: str, frequency: str
    ) -> list[DataClientAvailability]:
        """Single-instrument twin of :meth:`list_availabilities_for_instruments_at_frequency`."""
        return self.list_availabilities_for_instruments_at_frequency([instrument_id], frequency)[
            instrument_id
        ]

    def list_availabilities_skipping_unreadable(
        self, instrument_ids: Sequence[str]
    ) -> AvailabilityListing:
        """:meth:`list_availabilities_for_instruments`, but an unreadable row (retired client,
        malformed) is dropped, logged once and returned on ``.skipped``. The strict method
        remains.
        """
        rows_by_id = self._availability_rows_for(instrument_ids)
        by_instrument: dict[str, list[DataClientAvailability]] = {}
        skipped: list[SkippedAvailabilityRow] = []
        for instrument_id in instrument_ids:
            parsed: list[DataClientAvailability] = []
            for row in rows_by_id[instrument_id]:
                try:
                    parsed.append(
                        self._availability_from_payload(_row_content(row), key=row["key"])
                    )
                except _UNREADABLE_AVAILABILITY_ROW_ERRORS as exc:
                    skipped.append(
                        SkippedAvailabilityRow(
                            instrument_id, str(row.get("key")), stored_class_name(exc)
                        )
                    )
            by_instrument[instrument_id] = parsed
        if skipped:
            logger.warning(
                "catalog_availability_rows_skipped",
                extra={
                    "skipped_count": len(skipped),
                    "skipped": [
                        {"instrument_id": r.instrument_id, "key": r.key, "error_type": r.error_type}
                        for r in skipped[:50]
                    ],
                },
            )
        return AvailabilityListing(by_instrument, tuple(skipped))

    def prefetch_availabilities(self, instrument_ids: Sequence[str]) -> None:
        """Load the raw availability rows of ``instrument_ids`` into the caches in one query,
        so a per-instrument loop over them afterwards costs no further statement. Rows are
        not parsed here: a bad row still fails only its own instrument's lookup."""
        self._availability_rows_for(instrument_ids)

    def list_availabilities_for_catalog_listing(
        self, instrument_ids: Sequence[str]
    ) -> dict[str, list[DataClientAvailability]]:
        """Availabilities for a catalog-wide listing (thousands of ids), from ONE cached
        whole-catalog read regardless of the number of ids."""
        by_instrument = self._all_availabilities()
        return {
            instrument_id: [
                self._availability_from_payload(_row_content(row), key=row["key"])
                for row in by_instrument.get(instrument_id, ())
            ]
            for instrument_id in instrument_ids
        }

    def _availability_rows_for_frequency(
        self, instrument_ids: Sequence[str], frequency: str
    ) -> dict[str, tuple[PrefixRow, ...]]:
        """RAW rows per instrument for ``frequency`` only, never triggering a whole-catalog scan."""
        if not frequency or _AVAILABILITY_KEY_SEP in frequency:
            return {instrument_id: () for instrument_id in instrument_ids}
        rows = self._read_availability_rows_for_frequency(instrument_ids, frequency)
        if self._missing_registered([i for i, found in rows.items() if not found]):
            return self._read_availability_rows_for_frequency(instrument_ids, frequency)
        return rows

    def _read_availability_rows_for_frequency(
        self, instrument_ids: Sequence[str], frequency: str
    ) -> dict[str, tuple[PrefixRow, ...]]:
        wanted = list(dict.fromkeys(instrument_ids))
        suffix = f"{_AVAILABILITY_KEY_SEP}{frequency}"
        whole = self._availabilities_cache
        if whole is not None and self._is_fresh(whole.generation, whole.expires_at):
            return {
                i: tuple(r for r in whole.by_instrument.get(i, ()) if r["key"].endswith(suffix))
                for i in wanted
            }
        out, missing = self._split_memoized_for_frequency(wanted, frequency, suffix)
        if not missing:
            return out
        with self._point_fetch_lock:
            out, missing = self._split_memoized_for_frequency(wanted, frequency, suffix)
            if not missing:
                return out
            self._fetch_and_memoize_for_frequency(missing, frequency, suffix, out)
            return out

    def _split_memoized_for_frequency(
        self, wanted: Sequence[str], frequency: str, suffix: str
    ) -> tuple[dict[str, tuple[PrefixRow, ...]], list[str]]:
        out: dict[str, tuple[PrefixRow, ...]] = {}
        missing: list[str] = []
        freq_cache = self._freq_availabilities_cache
        inst_cache = self._instrument_availabilities_cache
        with self._memo_lock:
            for instrument_id in wanted:
                if not is_valid_store_key(_availability_prefix(instrument_id)):
                    out[instrument_id] = ()
                    continue
                fkey = (instrument_id, frequency)
                fmemo = freq_cache.get(fkey)
                if fmemo is not None and self._is_fresh(fmemo.generation, fmemo.expires_at):
                    freq_cache.move_to_end(fkey)
                    out[instrument_id] = fmemo.rows
                    continue
                imemo = inst_cache.get(instrument_id)
                if imemo is not None and self._is_fresh(imemo.generation, imemo.expires_at):
                    inst_cache.move_to_end(instrument_id)
                    out[instrument_id] = tuple(r for r in imemo.rows if r["key"].endswith(suffix))
                else:
                    missing.append(instrument_id)
        return out, missing

    def _fetch_and_memoize_for_frequency(
        self,
        missing: list[str],
        frequency: str,
        suffix: str,
        out: dict[str, tuple[PrefixRow, ...]],
    ) -> None:
        now = time.monotonic()
        generation = _catalog_generation()
        prefixes = [_availability_prefix(i) for i in missing]
        fetched = (
            self._backend.query_prefix(prefixes[0], key_suffix=suffix)
            if len(prefixes) == 1
            else self._backend.query_prefixes(prefixes, key_suffix=suffix)
        )
        grouped: dict[str, list[PrefixRow]] = {i: [] for i in missing}
        for row in fetched:
            key = row["key"]
            if not key.endswith(suffix) or key.rsplit(_AVAILABILITY_KEY_SEP, 1)[-1] != frequency:
                continue
            segment = key[len(_AVAILABILITY_KEY_PREFIX) :].split(_AVAILABILITY_KEY_SEP, 1)[0]
            if segment in grouped:
                grouped[segment].append(row)
        freq_cache = self._freq_availabilities_cache
        with self._memo_lock:
            if any(entry.generation != generation for entry in list(freq_cache.values())):
                freq_cache.clear()
            for instrument_id, rows in grouped.items():
                out[instrument_id] = tuple(rows)
                if rows:
                    fkey = (instrument_id, frequency)
                    freq_cache[fkey] = _CachedInstrumentAvailabilities(
                        generation=generation,
                        expires_at=now + _AVAILABILITY_CACHE_TTL_SECONDS,
                        rows=tuple(rows),
                    )
                    freq_cache.move_to_end(fkey)
            while len(freq_cache) > _INSTRUMENT_AVAILABILITIES_CACHE_MAX:
                freq_cache.popitem(last=False)

    def _availability_rows_for(
        self, instrument_ids: Sequence[str]
    ) -> dict[str, tuple[PrefixRow, ...]]:
        """RAW rows per instrument: from the whole-catalog cache when that is fresh or the
        listing is large, else from ONE query over the ids not memoized under the same
        generation + TTL contract. An id that cannot form a store key has no rows."""
        rows = self._read_availability_rows(instrument_ids)
        if self._missing_registered([i for i, found in rows.items() if not found]):
            return self._read_availability_rows(instrument_ids)
        return rows

    def _read_availability_rows(
        self, instrument_ids: Sequence[str]
    ) -> dict[str, tuple[PrefixRow, ...]]:
        wanted = list(dict.fromkeys(instrument_ids))
        whole = self._availabilities_cache
        if whole is not None and self._is_fresh(whole.generation, whole.expires_at):
            return {i: whole.by_instrument.get(i, ()) for i in wanted}
        if len(wanted) > _BULK_AVAILABILITY_WHOLE_CATALOG_IDS:
            by_instrument = self._all_availabilities()
            return {i: by_instrument.get(i, ()) for i in wanted}
        out, missing = self._split_memoized(wanted)
        if not missing:
            return out
        # Single-flight: concurrent cold readers of the same ids share one query. The first
        # one fills the memo; the others find it filled once they get the lock.
        with self._point_fetch_lock:
            out, missing = self._split_memoized(wanted)
            if not missing:
                return out
            with self._memo_lock:
                self._cold_point_fetches += 1
                escalate = self._cold_point_fetches > _COLD_POINT_FETCHES_BEFORE_WHOLE_CATALOG
                if escalate:
                    self._cold_point_fetches = 0
            if not escalate:
                self._fetch_and_memoize(missing, out)
                return out
        by_instrument = self._all_availabilities()
        return {i: by_instrument.get(i, ()) for i in wanted}

    def _split_memoized(
        self, wanted: Sequence[str]
    ) -> tuple[dict[str, tuple[PrefixRow, ...]], list[str]]:
        """``(rows of the ids answerable without a query, ids that need one)``."""
        out: dict[str, tuple[PrefixRow, ...]] = {}
        missing: list[str] = []
        cache = self._instrument_availabilities_cache
        with self._memo_lock:
            for instrument_id in wanted:
                if not is_valid_store_key(_availability_prefix(instrument_id)):
                    out[instrument_id] = ()
                    continue
                memo = cache.get(instrument_id)
                if memo is not None and self._is_fresh(memo.generation, memo.expires_at):
                    cache.move_to_end(instrument_id)
                    out[instrument_id] = memo.rows
                else:
                    missing.append(instrument_id)
        return out, missing

    def _fetch_and_memoize(self, missing: list[str], out: dict[str, tuple[PrefixRow, ...]]) -> None:
        # Generation BEFORE the query, as in _all_availabilities.
        now = time.monotonic()
        generation = _catalog_generation()
        prefixes = [_availability_prefix(i) for i in missing]
        fetched = (
            self._backend.query_prefix(prefixes[0])
            if len(prefixes) == 1
            else self._backend.query_prefixes(prefixes)
        )
        # A prefix also matches the rows of an instrument whose key starts with this id
        # followed by the separator (id "A.B" vs instrument "A", client "B"); group by the
        # instrument segment exactly as _all_availabilities does, so such an id gets nothing.
        grouped: dict[str, list[PrefixRow]] = {i: [] for i in missing}
        for row in fetched:
            segment = row["key"][len(_AVAILABILITY_KEY_PREFIX) :].split(_AVAILABILITY_KEY_SEP, 1)[0]
            if segment in grouped:
                grouped[segment].append(row)
        cache = self._instrument_availabilities_cache
        with self._memo_lock:
            if any(entry.generation != generation for entry in list(cache.values())):
                cache.clear()
            for instrument_id, rows in grouped.items():
                out[instrument_id] = tuple(rows)
                if rows:  # an unknown id is not memoized: ids are caller-supplied
                    cache[instrument_id] = _CachedInstrumentAvailabilities(
                        generation=generation,
                        expires_at=now + _AVAILABILITY_CACHE_TTL_SECONDS,
                        rows=tuple(rows),
                    )
                    cache.move_to_end(instrument_id)
            while len(cache) > _INSTRUMENT_AVAILABILITIES_CACHE_MAX:
                cache.popitem(last=False)

    def _all_availabilities(self) -> dict[str, tuple[PrefixRow, ...]]:
        """Every instrument's RAW availability rows, from cache.

        Grouped by ROW KEY (``availability/{instrument_id}.{client}.{frequency}``; ids never
        contain separators), so content is parsed per instrument and a bad row fails only its
        own.
        """
        cached = self._availabilities_cache
        if cached is not None and self._is_fresh(cached.generation, cached.expires_at):
            return cached.by_instrument
        with self._refresh_lock:
            # Read the generation BEFORE the query so a write landing mid-query
            # cannot be masked — same ordering as _all_instruments.
            now = time.monotonic()
            generation = _catalog_generation()
            cached = self._availabilities_cache
            if cached is not None and cached.generation == generation and now < cached.expires_at:
                return cached.by_instrument
            rows = self._backend.query_prefix(_AVAILABILITY_KEY_PREFIX)
            by_instrument: dict[str, list[PrefixRow]] = {}
            for row in rows:
                instrument_id = row["key"][len(_AVAILABILITY_KEY_PREFIX) :].split(
                    _AVAILABILITY_KEY_SEP, 1
                )[0]
                by_instrument.setdefault(instrument_id, []).append(row)
            grouped = {
                instrument_id: tuple(raw_rows) for instrument_id, raw_rows in by_instrument.items()
            }
            self._availabilities_cache = _CachedAllAvailabilities(
                generation=generation,
                expires_at=now + _AVAILABILITY_CACHE_TTL_SECONDS,
                by_instrument=grouped,
            )
            with self._memo_lock:
                self._instrument_availabilities_cache.clear()
                self._freq_availabilities_cache.clear()
            return grouped

    def get_ingest_mark(self, instrument_id: str) -> IngestMark | None:
        key = _ingest_key(instrument_id)
        if not is_valid_store_key(key):
            return None
        data = stored_object(self._backend.read(key), key)
        if data is None:
            return None
        return IngestMark(**data)

    def check_ingest_mark(self, mark: IngestMark) -> CanonicalInstrument:
        """Raise :class:`IngestMarkRefusedError` unless the id, catalog row and frequencies allow
        ``mark``; return the catalog row. Table-based gates live in
        ``rivus.application.market_data.catalog.api``."""
        instrument_id = mark.instrument_id
        if (
            any(ch in "/." or ch.isspace() for ch in instrument_id)
            or canonical_symbol(instrument_id) != instrument_id
        ):
            raise IngestMarkRefusedError(
                IngestMarkRefusal.NOT_BARE_CANONICAL_ID,
                instrument_id,
                "must be a bare canonical id without '/', '.', ':' or whitespace",
            )
        instrument = self.get_instrument(instrument_id)
        if instrument is None:
            raise IngestMarkRefusedError(
                IngestMarkRefusal.NO_CATALOG_ROW, instrument_id, "instrument is not in the catalog"
            )
        allowed = ALLOWED_INGEST_FREQUENCIES.get(instrument.asset_class, frozenset())
        disallowed = sorted(mark.frequencies - allowed)
        if disallowed:
            raise IngestMarkRefusedError(
                IngestMarkRefusal.FREQUENCY_NOT_ALLOWED,
                instrument_id,
                f"{disallowed} not allowed for {instrument.asset_class.value} "
                f"(allowed: {sorted(allowed)})",
            )
        return instrument

    def put_ingest_mark(self, mark: IngestMark) -> None:
        self.check_ingest_mark(mark)
        key = _ingest_key(mark.instrument_id)
        validate_store_key(key)
        payload = mark.model_dump(mode="json")
        payload["frequencies"] = sorted(payload["frequencies"])
        self._backend.write(key, payload)
        _bump_catalog_generation()

    def require_ingest_mark(self, instrument_id: str) -> None:
        """Raise :class:`IngestMarkRefusedError` unless a mark row exists for ``instrument_id``."""
        key = _ingest_key(instrument_id)
        if not is_valid_store_key(key) or self._backend.read(key) is None:
            raise IngestMarkRefusedError(
                IngestMarkRefusal.NO_INGEST_MARK, instrument_id, "no ingest mark exists"
            )

    def delete_ingest_mark(self, instrument_id: str) -> None:
        """Remove the mark for ``instrument_id``; raise :class:`IngestMarkRefusedError` if none
        exists."""
        self.require_ingest_mark(instrument_id)
        self._backend.delete_or_raise(_ingest_key(instrument_id))
        _bump_catalog_generation()

    def list_ingest_marks(self) -> list[IngestMark]:
        marks: list[IngestMark] = []
        for row in self._backend.query_prefix(_INGEST_KEY_PREFIX):
            mark = IngestMark(**_row_content(row))
            if row["key"] != _ingest_key(mark.instrument_id):
                raise ValueError(
                    f"Ingest mark row {row['key']!r} carries instrument_id {mark.instrument_id!r}"
                )
            marks.append(mark)
        return marks

    def get_migration_marker(self) -> CatalogMigrationMarker | None:
        """Return the marker of the last fully applied seed migration, if any."""
        data = stored_object(self._backend.read(MIGRATION_MARKER_KEY), MIGRATION_MARKER_KEY)
        if data is None:
            return None
        return CatalogMigrationMarker(**data)

    def put_migration_marker(self, marker: CatalogMigrationMarker) -> None:
        self._backend.write(MIGRATION_MARKER_KEY, marker.model_dump(mode="json"))

    def precheck_writes(
        self,
        instruments: list[CanonicalInstrument],
        availabilities: list[tuple[str, DataClientAvailability]],
    ) -> None:
        """Validate every key that a bulk write would produce, before writing.

        Builds each instrument and availability key and runs the shared store
        key validator so a bad key fails the whole batch up front — the catalog
        is never left half-written on a key error. No backend I/O is performed.
        """
        for instrument in instruments:
            validate_store_key(_instrument_key(instrument.instrument_id))
        for instrument_id, availability in availabilities:
            validate_store_key(
                _availability_key(instrument_id, availability.client, availability.frequency)
            )

    @staticmethod
    def _availability_from_payload(payload: dict[str, Any], *, key: str) -> DataClientAvailability:
        record = {k: v for k, v in payload.items() if k != _OWNER_FIELD}
        client = record.get("client")
        if client in RETIRED_DATA_CLIENTS:
            raise RetiredDataClientError(
                f"Availability row {key!r} references retired data client "
                f"{client!r}, which is no longer a DataClient. This row predates "
                "the client's removal and was never deleted (migration has no "
                "delete path). Delete this stale availability row from the "
                "catalog store; it cannot be served."
            )
        return DataClientAvailability(**record)
