"""DB-agnostic contract for the live Postgres data-coverage read model.

Defines the immutable key/record shapes, validation invariants matching the Postgres
``CHECK`` constraints on ``public.rivus_data_coverage``, batch deduplication helpers
for deadlock-free monotonic upserts, and the :class:`DataCoverageStore` protocol.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from types import MappingProxyType
from typing import Final, Protocol

BAR_COVERAGE_FIELD: Final[str] = ""
PENDING_INITIAL_BACKFILL_REASON: Final[str] = "pending_initial_backfill"

_MISSING_MONTH_RE: Final[re.Pattern[str]] = re.compile(r"\A[0-9]{4}-(0[1-9]|1[0-2])\Z")


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _require_non_blank(value: object, name: str) -> str:
    text = _require_str(value, name)
    if not text.strip():
        raise ValueError(f"{name} must be non-blank")
    return text


def _require_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _require_unit_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        raise ValueError(f"{name} must be finite and within [0.0, 1.0], got {value!r}")
    return numeric


def _require_plain_date(value: object, name: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise TypeError(f"{name} must be a date (not datetime), got {type(value).__name__}")
    return value


def _to_json_plain(value: object, seen: set[int]) -> object:
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("quarantine_detail contains a circular reference")
        seen.add(obj_id)
        try:
            plain: dict[str, object] = {}
            for k, v in value.items():
                if not isinstance(k, str):
                    raise TypeError(f"quarantine_detail keys must be str, got {type(k).__name__}")
                plain[k] = _to_json_plain(v, seen)
            return plain
        finally:
            seen.remove(obj_id)
    if isinstance(value, (list, tuple)):
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("quarantine_detail contains a circular reference")
        seen.add(obj_id)
        try:
            return [_to_json_plain(item, seen) for item in value]
        finally:
            seen.remove(obj_id)
    return value


def _deep_freeze_json_value(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType({k: _deep_freeze_json_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_deep_freeze_json_value(item) for item in value)
    return value


def serialize_quarantine_detail(detail: Mapping[str, object] | None) -> str | None:
    """Serialize ``quarantine_detail`` as strict JSON object text, or ``None``."""
    if detail is None:
        return None
    if not isinstance(detail, Mapping):
        raise TypeError(f"quarantine_detail must be a Mapping or None, got {type(detail).__name__}")
    plain = _to_json_plain(detail, set())
    try:
        return json.dumps(plain, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"quarantine_detail must be a finite JSON-serializable object: {exc}"
        ) from exc


def _freeze_quarantine_detail(
    detail: Mapping[str, object] | None,
) -> Mapping[str, object] | None:
    if detail is None:
        return None
    serialized = serialize_quarantine_detail(detail)
    if serialized is None:
        return None
    parsed: object = json.loads(serialized)
    if not isinstance(parsed, dict):
        raise TypeError("quarantine_detail must serialize to a JSON object")
    frozen = _deep_freeze_json_value(parsed)
    if not isinstance(frozen, MappingProxyType):
        raise TypeError("quarantine_detail must freeze to a MappingProxyType")
    return frozen


def _validate_missing_months(months: object) -> tuple[str, ...]:
    if not isinstance(months, tuple):
        raise TypeError(f"missing_months must be a tuple[str, ...], got {type(months).__name__}")
    for month in months:
        if not isinstance(month, str) or _MISSING_MONTH_RE.fullmatch(month) is None:
            raise ValueError(f"missing_months entries must match YYYY-MM, got {month!r}")
    return months


@dataclass(frozen=True)
class DataCoverageKey:
    """Primary key of one row in ``public.rivus_data_coverage``."""

    venue: str
    instrument_id: str
    freq: str
    field: str = BAR_COVERAGE_FIELD

    def __post_init__(self) -> None:
        _require_non_blank(self.venue, "venue")
        _require_non_blank(self.instrument_id, "instrument_id")
        _require_str(self.freq, "freq")
        _require_str(self.field, "field")
        if self.field == "":
            if not self.freq.strip():
                raise ValueError("freq must be non-blank when field is empty")
        else:
            if not self.field.strip():
                raise ValueError("field must be empty or non-blank")
            if self.freq != "" and not self.freq.strip():
                raise ValueError("freq must be empty or non-blank")

    def sort_key(self) -> tuple[str, str, str, str]:
        """Deterministic ascending PK order used to keep batched writes deadlock-free."""
        return (self.venue, self.instrument_id, self.freq, self.field)


@dataclass(frozen=True)
class DataCoverageRecord:
    """One normalized bar or field coverage row."""

    venue: str
    instrument_id: str
    freq: str
    field: str = BAR_COVERAGE_FIELD
    first_date: date | None = None
    last_date: date | None = None
    pct_covered: float = 0.0
    nan_share: float = 1.0
    missing_months: tuple[str, ...] = ()
    epoch: int = 0
    quarantine_reason: str | None = None
    quarantine_detail: Mapping[str, object] | None = None
    live_capable: bool = False
    pit_safe: bool = False
    updated_at: datetime | None = None

    def __post_init__(self) -> None:
        DataCoverageKey(self.venue, self.instrument_id, self.freq, self.field)
        self._validate_dates()
        object.__setattr__(
            self, "pct_covered", _require_unit_float(self.pct_covered, "pct_covered")
        )
        object.__setattr__(self, "nan_share", _require_unit_float(self.nan_share, "nan_share"))
        _validate_missing_months(self.missing_months)
        _require_non_negative_int(self.epoch, "epoch")
        if self.quarantine_reason is not None:
            _require_non_blank(self.quarantine_reason, "quarantine_reason")
        object.__setattr__(
            self,
            "quarantine_detail",
            _freeze_quarantine_detail(self.quarantine_detail),
        )
        if not isinstance(self.live_capable, bool):
            raise TypeError(f"live_capable must be a bool, got {type(self.live_capable).__name__}")
        if not isinstance(self.pit_safe, bool):
            raise TypeError(f"pit_safe must be a bool, got {type(self.pit_safe).__name__}")
        if self.updated_at is not None:
            if not isinstance(self.updated_at, datetime):
                raise TypeError(
                    f"updated_at must be a datetime or None, got {type(self.updated_at).__name__}"
                )
            if self.updated_at.tzinfo is None or self.updated_at.utcoffset() is None:
                raise ValueError("updated_at must be timezone-aware")

    def _validate_dates(self) -> None:
        if (self.first_date is None) != (self.last_date is None):
            raise ValueError("first_date and last_date must both be None or both be set")
        if self.first_date is not None and self.last_date is not None:
            first = _require_plain_date(self.first_date, "first_date")
            last = _require_plain_date(self.last_date, "last_date")
            if first > last:
                raise ValueError(
                    f"first_date ({first.isoformat()}) must be <= last_date ({last.isoformat()})"
                )

    @property
    def key(self) -> DataCoverageKey:
        """Primary key of this record."""
        return DataCoverageKey(self.venue, self.instrument_id, self.freq, self.field)

    @property
    def is_quarantined(self) -> bool:
        """Whether this row carries an active quarantine reason."""
        return self.quarantine_reason is not None


@dataclass(frozen=True)
class DataCoverageQuarantine:
    """One batched quarantine mutation against a coverage key at ``epoch``."""

    key: DataCoverageKey
    epoch: int
    reason: str
    detail: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, DataCoverageKey):
            raise TypeError(f"key must be a DataCoverageKey, got {type(self.key).__name__}")
        _require_non_negative_int(self.epoch, "epoch")
        _require_non_blank(self.reason, "reason")
        object.__setattr__(self, "detail", _freeze_quarantine_detail(self.detail))


def dedupe_coverage_records(
    records: Sequence[DataCoverageRecord],
) -> tuple[DataCoverageRecord, ...]:
    """Deduplicate records by key keeping the highest epoch (later entry on ties), PK-sorted."""
    winners: dict[DataCoverageKey, DataCoverageRecord] = {}
    for record in records:
        key = record.key
        existing = winners.get(key)
        if existing is None or record.epoch >= existing.epoch:
            winners[key] = record
    return tuple(winners[k] for k in sorted(winners, key=DataCoverageKey.sort_key))


def dedupe_quarantine_updates(
    updates: Sequence[DataCoverageQuarantine],
) -> tuple[DataCoverageQuarantine, ...]:
    """Deduplicate quarantine updates by key keeping highest epoch (later on ties), PK-sorted."""
    winners: dict[DataCoverageKey, DataCoverageQuarantine] = {}
    for update in updates:
        existing = winners.get(update.key)
        if existing is None or update.epoch >= existing.epoch:
            winners[update.key] = update
    return tuple(winners[k] for k in sorted(winners, key=DataCoverageKey.sort_key))


class DataCoverageStore(Protocol):
    """Batched read/write contract for live bar and field coverage rows."""

    def get_many(
        self, keys: Sequence[DataCoverageKey]
    ) -> dict[DataCoverageKey, DataCoverageRecord]:
        """Return stored records for ``keys``; absent keys are omitted."""
        ...

    def list_by_venue_freq_prefix(
        self,
        venue: str,
        freq: str,
        instrument_prefix: str = "",
        *,
        field: str = BAR_COVERAGE_FIELD,
    ) -> tuple[DataCoverageRecord, ...]:
        """Return records matching ``(venue, freq, field)`` with ``instrument_prefix``, sorted."""
        ...

    def upsert_many(self, records: Sequence[DataCoverageRecord]) -> int:
        """Atomically upsert ``records`` with monotonic ``epoch`` guard; return rows written."""
        ...

    def mark_quarantined_many(self, updates: Sequence[DataCoverageQuarantine]) -> int:
        """Atomically quarantine ``updates`` with monotonic ``epoch`` guard; return rows written."""
        ...

    def seed_pending_if_absent(
        self,
        keys: Sequence[DataCoverageKey],
        *,
        reason: str = PENDING_INITIAL_BACKFILL_REASON,
        detail: Mapping[str, object] | None = None,
    ) -> int:
        """Insert quarantined rows for absent ``keys`` without altering existing rows."""
        ...
