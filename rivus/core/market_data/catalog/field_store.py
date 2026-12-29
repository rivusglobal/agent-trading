"""Catalog store layer for field definitions and per-client availability.

Build via :func:`ensure_field_catalog_store` so every reader and writer shares
the exact same key space. There is one predictable read/write path; malformed
rows raise rather than being silently dropped.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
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
from rivus.core.market_data.catalog.errors import CatalogRowInvalidError
from rivus.core.market_data.catalog.field_client_availability import FieldClientAvailability
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import (
    BUILTIN_BAR_CARRY,
    BUILTIN_BAR_FIELD_NAMES,
    FIELD_BASE_VOLUME,
    FIELD_CLOSE,
    FIELD_HIGH,
    FIELD_LOW,
    FIELD_OPEN,
    FIELD_QUOTE_VOLUME,
    FIELD_TRADE_COUNT,
    FIELD_VOLUME,
    FIELD_VWAP,
)
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.types import AlignmentPolicy

logger = logging.getLogger(__name__)

# Single source of truth for the field-catalog key space. Distinct from the
# canonical instrument catalog partition so the two never collide.
FIELD_CATALOG_PARTITION_KEY = "fields"
FIELD_CATALOG_SK_PREFIX = "field_catalog/"

_DEFINITION_KEY_PREFIX = "definition/"
_AVAILABILITY_KEY_PREFIX = "availability/"
_FETCH_FAILURE_KEY_PREFIX = "series_fetch_failure/"
_FETCH_LANE_KEY = "series_fetch_lane/current"
# ``.`` is used as the availability key separator because it is in the shared
# store-key allowlist and the sanitized components never contain it (mirrors
# rivus.core.market_data.catalog.store).
_AVAILABILITY_KEY_SEP = "."

# The store-key allowlist (rivus.core.infra.storage.store._KEY_RE) permits only ``A-Za-z0-9_%./-``;
# crypto instrument ids such as ``<venue>_perp:BTC-USDT-SWAP`` contain ``:`` which is
# rejected. The availability KEY component is slugged the same way the on-disk
# field parquet layout slugs instrument ids
# (:func:`rivus.core.market_data.fields.field.store._safe_instrument`) so both layers
# agree; the raw instrument id is preserved on the stored record value, so
# ``get_availability`` still round-trips the original id.
_UNSAFE_KEY_CHARS = re.compile(r"[^A-Za-z0-9_\-]")


def _safe_key_component(value: str) -> str:
    return _UNSAFE_KEY_CHARS.sub("_", value)


#
# Mirrors rivus.core.market_data.catalog.store's _all_availabilities/_CachedAllAvailabilities
# pair: one whole-``availability/`` ``query_prefix`` instead of one per field
# name, memoized under a process-global write generation. Any
# ``put_availability`` bumps the generation so a write is visible on the very
# next read with no TTL wait; the TTL is a backstop for writes made by a
# DIFFERENT process. Grouping uses the ROW KEY (the slugged field name is the
# first ``.``-separated component), never the row's own content — row parsing
# stays deferred to per-field access in ``list_availabilities_for_field`` so
# one malformed row only ever fails the field it belongs to, never every field
# sharing this cached query.
_FIELD_AVAILABILITY_CACHE_TTL_SECONDS = 300.0

_FIELD_CATALOG_GENERATION = GenerationCounter()
_field_catalog_generation = _FIELD_CATALOG_GENERATION.current
_bump_field_catalog_generation = _FIELD_CATALOG_GENERATION.bump


@dataclass(frozen=True)
class _CachedAllFieldAvailabilities:
    """Every field's RAW (unparsed) ``query_prefix`` rows, keyed by the slugged
    field name (row key's first component) — see the module note above."""

    generation: int
    expires_at: float
    by_field: dict[str, tuple[PrefixRow, ...]]


# Built-in BAR field definitions — owned by the bar ingestion source. These are
# served from bar shards by the FieldStore, not from field parquets, but they
# are registered here so the registry is the single answer to "what fields
# exist". OHLC are state-like prices (FFILL); volume, trade_count, quote_volume and
# vwap are per-bar flows, but on the bar grid every bar carries its own value so FFILL is a no-op
# — FFILL is used for all of them to keep the built-ins uniform on their native
# BAR cadence.
_BUILTIN_BAR_FIELD_DEFINITIONS: tuple[FieldDefinition, ...] = tuple(
    FieldDefinition(
        name=name,
        cadence=FieldCadence.BAR,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=BUILTIN_BAR_CARRY,
        description=description,
    )
    for name, description in (
        (FIELD_CLOSE, "Bar close price."),
        (FIELD_HIGH, "Bar high price."),
        (FIELD_LOW, "Bar low price."),
        (FIELD_OPEN, "Bar open price."),
        (FIELD_VOLUME, "Bar volume."),
        (
            FIELD_TRADE_COUNT,
            "Number of trades in the bar. Not available on any venue yet, so reading it fails.",
        ),
        (
            FIELD_QUOTE_VOLUME,
            "Turnover in the bar in the quote currency (USDT for OKX swaps). Empty where the "
            "source did not provide it.",
        ),
        (
            FIELD_BASE_VOLUME,
            "Volume in the bar in the base currency, whatever unit volume uses. Empty where the "
            "source did not provide it.",
        ),
        (
            FIELD_VWAP,
            "Volume-weighted average price of the bar: quote volume divided by base volume. "
            "Empty when either is missing or base volume is zero.",
        ),
    )
)


def _definition_key(field_name: str) -> str:
    return f"{_DEFINITION_KEY_PREFIX}{field_name}"


def _availability_key(field_name: str, instrument_id: str, client: str) -> str:
    sep = _AVAILABILITY_KEY_SEP
    safe_field = _safe_key_component(field_name)
    safe_instrument = _safe_key_component(instrument_id)
    safe_client = _safe_key_component(client)
    for label, value in (
        ("field_name", safe_field),
        ("instrument_id", safe_instrument),
        ("client", safe_client),
    ):
        if sep in value:
            raise ValueError(
                f"field availability key {label}={value!r} must not contain the separator {sep!r}"
            )
    return f"{_AVAILABILITY_KEY_PREFIX}{safe_field}{sep}{safe_instrument}{sep}{safe_client}"


def _fetch_failure_key(field_name: str, instrument_id: str) -> str:
    return (
        f"{_FETCH_FAILURE_KEY_PREFIX}{_safe_key_component(field_name)}{_AVAILABILITY_KEY_SEP}"
        f"{_safe_key_component(instrument_id)}"
    )


def _row_content(row: Mapping[str, object]) -> dict[str, Any]:
    content = row["content"]
    parsed = json.loads(content) if isinstance(content, str) else content
    if not isinstance(parsed, dict):
        raise CatalogRowInvalidError(f"Field catalog row content is not an object: {row['key']!r}")
    return parsed


@dataclass(frozen=True)
class StoredSeriesHead:
    """What one stored ``series_head/`` row says about its series file."""

    field_name: str
    instrument_id: str
    rows: int
    last_timestamp: datetime
    content_sha256: str | None
    seeded_from: date | None
    # The temp file the head's last write named; it still exists only if that write never
    # renamed it into place.
    staged: str


class FieldCatalogStore:
    """CRUD + queries for field definitions and per-client field availability."""

    # False on a view of a throwaway run: its series files are discarded, so the coverage
    # ledger must not record their days.
    records_series_days = True

    def __init__(self, backend: StorageBackend) -> None:
        self._backend = backend
        # One slot, not an LRU: there is exactly one field catalog's worth of
        # availability rows (mirrors CatalogStore._availabilities_cache).
        self._availabilities_cache: _CachedAllFieldAvailabilities | None = None
        self._refresh_lock = threading.Lock()

    @property
    def backend(self) -> StorageBackend:
        return self._backend

    def get_definition(self, field_name: str) -> FieldDefinition | None:
        key = _definition_key(field_name)
        if not is_valid_store_key(key):
            return None
        data = stored_object(self._backend.read(key), key)
        if data is None:
            return None
        return FieldDefinition(**data)

    def put_definition(self, definition: FieldDefinition) -> None:
        self._backend.write(
            _definition_key(definition.name),
            definition.model_dump(mode="json"),
        )

    def get_definitions(self, field_names: Sequence[str]) -> dict[str, FieldDefinition | None]:
        """One ``batch_read`` for many definitions; ``None`` = confirmed absent."""
        keys = {name: _definition_key(name) for name in field_names}
        found = self._backend.batch_read([k for k in keys.values() if is_valid_store_key(k)])
        out: dict[str, FieldDefinition | None] = {}
        for name, key in keys.items():
            data = found.get(key)
            out[name] = None if data is None else FieldDefinition(**data)
        return out

    def get_availabilities(
        self, triples: Iterable[tuple[str, str, str]]
    ) -> dict[tuple[str, str, str], FieldClientAvailability | None]:
        """One ``batch_read`` for many ``(field_name, instrument_id, client)`` rows."""
        keys = {t: _availability_key(*t) for t in triples}
        found = self._backend.batch_read([k for k in keys.values() if is_valid_store_key(k)])
        out: dict[tuple[str, str, str], FieldClientAvailability | None] = {}
        for triple, key in keys.items():
            data = found.get(key)
            out[triple] = None if data is None else FieldClientAvailability(**data)
        return out

    def put_many(
        self,
        definitions: Sequence[FieldDefinition],
        availabilities: Sequence[FieldClientAvailability],
    ) -> None:
        """Upsert every row in ONE ``batch_write`` (one transaction on Postgres).

        All keys are validated before anything is written; a later duplicate key wins.
        """
        self.precheck_writes(list(definitions), list(availabilities))
        items: dict[str, Any] = {
            _definition_key(d.name): d.model_dump(mode="json") for d in definitions
        }
        for a in availabilities:
            items[_availability_key(a.field_name, a.instrument_id, a.client)] = a.model_dump(
                mode="json"
            )
        self._backend.batch_write(items)
        if availabilities:
            _bump_field_catalog_generation()

    def list_definitions(self) -> list[FieldDefinition]:
        forbid_event_loop_thread("FieldCatalogStore.list_definitions")
        rows = self._backend.query_prefix(_DEFINITION_KEY_PREFIX)
        return [FieldDefinition(**_row_content(row)) for row in rows]

    def get_availability(
        self, field_name: str, instrument_id: str, client: str
    ) -> FieldClientAvailability | None:
        key = _availability_key(field_name, instrument_id, client)
        if not is_valid_store_key(key):
            return None
        data = stored_object(self._backend.read(key), key)
        if data is None:
            return None
        return FieldClientAvailability(**data)

    def put_availability(self, availability: FieldClientAvailability) -> None:
        self._backend.write(
            _availability_key(
                availability.field_name, availability.instrument_id, availability.client
            ),
            availability.model_dump(mode="json"),
        )
        _bump_field_catalog_generation()

    def delete_availability(self, availability: FieldClientAvailability) -> None:
        """Remove one availability row, so the planner sees the pair as never ingested."""
        self._backend.delete_or_raise(
            _availability_key(
                availability.field_name, availability.instrument_id, availability.client
            )
        )
        _bump_field_catalog_generation()

    def record_fetch_attempt(self, field_name: str, instrument_id: str, at: datetime) -> None:
        """Remember that a background fetch tried this series, whatever came of it."""
        self._backend.write(_fetch_failure_key(field_name, instrument_id), {"at": at.isoformat()})

    def fetch_attempted_at(self, field_name: str, instrument_id: str) -> datetime | None:
        key = _fetch_failure_key(field_name, instrument_id)
        data = stored_object(self._backend.read(key), key)
        return None if data is None else datetime.fromisoformat(data["at"])

    def fetch_attempted_at_many(
        self, pairs: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], datetime | None]:
        """Batch twin of :meth:`fetch_attempted_at`: one ``batch_read`` for all ``pairs``."""
        unique_pairs = list(dict.fromkeys(pairs))
        if not unique_pairs:
            return {}
        key_for_pair = {pair: _fetch_failure_key(pair[0], pair[1]) for pair in unique_pairs}
        raw_by_key = self._backend.batch_read(list(dict.fromkeys(key_for_pair.values())))
        out: dict[tuple[str, str], datetime | None] = {}
        for pair, key in key_for_pair.items():
            data = stored_object(raw_by_key.get(key), key)
            out[pair] = None if data is None else datetime.fromisoformat(data["at"])
        return out

    def claim_fetch_lane(self, fetch_id: str, at: datetime) -> bool:
        """Take the one background-fetch lane if nobody holds it (atomic create)."""
        return self._backend.write_if_absent_with_attrs(
            _FETCH_LANE_KEY, {"fetch_id": fetch_id, "at": at.isoformat()}, {}
        )

    def fetch_lane_holder(self) -> tuple[str, datetime] | None:
        key = _FETCH_LANE_KEY
        data = stored_object(self._backend.read(key), key)
        return None if data is None else (data["fetch_id"], datetime.fromisoformat(data["at"]))

    def take_over_fetch_lane(self, from_fetch_id: str, fetch_id: str, at: datetime) -> bool:
        """Replace the lane's holder only while it is still ``from_fetch_id`` (atomic CAS)."""
        return self._backend.conditional_replace_json(
            _FETCH_LANE_KEY,
            {"fetch_id": fetch_id, "at": at.isoformat()},
            {},
            {"fetch_id": from_fetch_id},
        )

    def list_availabilities_for_field(self, field_name: str) -> list[FieldClientAvailability]:
        safe_field = _safe_key_component(field_name)
        prefix = f"{_AVAILABILITY_KEY_PREFIX}{safe_field}{_AVAILABILITY_KEY_SEP}"
        if not is_valid_store_key(prefix):
            return []
        # Content parsing is deliberately deferred to THIS field's rows only,
        # not done while building the whole-catalog cache — see
        # _all_field_availabilities.
        raw_rows = self._all_field_availabilities().get(safe_field, ())
        return [FieldClientAvailability(**_row_content(row)) for row in raw_rows]

    def list_availabilities_for_instruments(
        self, field_name: str, instrument_ids: Collection[str]
    ) -> list[FieldClientAvailability]:
        """``field_name``'s rows for ``instrument_ids`` only (a backend may read just those)."""
        wanted = set(instrument_ids)
        return [
            a for a in self.list_availabilities_for_field(field_name) if a.instrument_id in wanted
        ]

    def list_availabilities_for_fields(
        self, field_names: Collection[str], instrument_ids: Collection[str]
    ) -> dict[str, list[FieldClientAvailability]]:
        """Each of ``field_names`` mapped to its rows for ``instrument_ids`` (a backend may
        read all of them at once)."""
        return {
            name: self.list_availabilities_for_instruments(name, instrument_ids)
            for name in dict.fromkeys(field_names)
        }

    def _all_field_availabilities(self) -> dict[str, tuple[PrefixRow, ...]]:
        """Every field's RAW availability rows keyed by slugged name, from one cached
        ``query_prefix`` (generation/TTL contract above).
        """
        forbid_event_loop_thread("FieldCatalogStore._all_field_availabilities")
        cached = self._availabilities_cache
        if (
            cached is not None
            and cached.generation == _field_catalog_generation()
            and time.monotonic() < cached.expires_at
        ):
            return cached.by_field
        # Single-flight: concurrent cold readers share one scan.
        with self._refresh_lock:
            now = time.monotonic()
            # Read the generation BEFORE the query so a write landing mid-query
            # cannot be masked.
            generation = _field_catalog_generation()
            cached = self._availabilities_cache
            if cached is not None and cached.generation == generation and now < cached.expires_at:
                return cached.by_field
            rows = self._backend.query_prefix(_AVAILABILITY_KEY_PREFIX)
            by_field: dict[str, list[PrefixRow]] = {}
            for row in rows:
                field_slug = row["key"][len(_AVAILABILITY_KEY_PREFIX) :].split(
                    _AVAILABILITY_KEY_SEP, 1
                )[0]
                by_field.setdefault(field_slug, []).append(row)
            grouped = {field_slug: tuple(raw_rows) for field_slug, raw_rows in by_field.items()}
            self._availabilities_cache = _CachedAllFieldAvailabilities(
                generation=generation,
                expires_at=now + _FIELD_AVAILABILITY_CACHE_TTL_SECONDS,
                by_field=grouped,
            )
            return grouped

    def precheck_writes(
        self,
        definitions: list[FieldDefinition],
        availabilities: list[FieldClientAvailability],
    ) -> None:
        """Validate every key a bulk write would produce, before writing."""
        for definition in definitions:
            validate_store_key(_definition_key(definition.name))
        for availability in availabilities:
            validate_store_key(
                _availability_key(
                    availability.field_name, availability.instrument_id, availability.client
                )
            )


def builtin_bar_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the built-in BAR field definitions."""
    return _BUILTIN_BAR_FIELD_DEFINITIONS


def seed_builtin_field_definitions(store: FieldCatalogStore) -> None:
    """Write the built-in BAR field definitions into ``store``.

    Idempotent.
    """
    for definition in _BUILTIN_BAR_FIELD_DEFINITIONS:
        store.put_definition(definition)
    logger.info(
        "field_catalog_seeded_builtins",
        extra={"field_names": list(BUILTIN_BAR_FIELD_NAMES)},
    )
