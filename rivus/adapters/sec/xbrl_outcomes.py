"""Durable, read-only per-instrument and per-field outcome records for SEC XBRL ingestion.

Each processed instrument writes one compact JSON file atomically under
``<outcome_root>/<YYYY-MM-DD>/<safe_instrument>.json`` with read-only permissions (``0o444``).
In production ``outcome_root`` is ``<store_root.parent>/diagnostics/sec_xbrl`` — on the shared
``/data`` NFS mount beside ``fields/`` — so records survive Azure Batch container teardown and
Spot preemption without slowing down the daily job or growing unboundedly.
"""

from __future__ import annotations

import calendar
import json
import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from rivus.adapters.sec.constant import (
    SEC_XBRL_OUTCOME_FILE_MODE,
    SEC_XBRL_OUTCOME_MAX_REASON_CHARS,
    SEC_XBRL_OUTCOME_RETENTION_DAYS,
    SEC_XBRL_OUTCOME_SCHEMA_VERSION,
    SEC_XBRL_OUTCOMES_DIRNAME,
    SEC_XBRL_OUTCOMES_SUBDIR,
)
from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.paths import instrument_file_name

STALE_METHODOLOGY_REASON = "stored series methodology is stale (requires rebuild-xbrl)"
NO_VALID_OBSERVATIONS_REASON = "no valid XBRL observations for field in companyfacts"
PIT_REFUSED_NO_PRIOR_SERIES_REASON = (
    "no valid XBRL observations for field (latest filing PIT-refused: restated_year_refused)"
)


def bound_reason(reason: str) -> str:
    """Normalize and cap a cannot-serve reason to a single bounded line."""
    normalized = " ".join(reason.split())
    if not normalized:
        raise ValueError("cannot_serve_reason must be non-empty")
    if len(normalized) <= SEC_XBRL_OUTCOME_MAX_REASON_CHARS:
        return normalized
    return normalized[: SEC_XBRL_OUTCOME_MAX_REASON_CHARS - 3] + "..."


@dataclass(frozen=True)
class SecXbrlFieldOutcome:
    """Durable per-field outcome for one instrument in a SEC XBRL ingestion run."""

    instrument: str
    field: str
    planned: bool
    served: bool
    cannot_serve_reason: str | None
    rows_written: int
    series_start: date | None
    series_end: date | None
    pit_exclusion_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.instrument:
            raise ValueError("instrument must be non-empty")
        if not self.field:
            raise ValueError("field must be non-empty")
        if self.rows_written < 0:
            raise ValueError(f"rows_written must be >= 0, got {self.rows_written}")
        if self.served and self.cannot_serve_reason is not None:
            raise ValueError("a served field cannot carry a cannot_serve_reason")
        if not self.served and not self.cannot_serve_reason:
            raise ValueError("an unserved field must carry a non-empty cannot_serve_reason")
        if (self.series_start is None) != (self.series_end is None):
            raise ValueError("series_start and series_end must both be set or both be None")
        if (
            self.series_start is not None
            and self.series_end is not None
            and self.series_start > self.series_end
        ):
            raise ValueError(
                f"series_start ({self.series_start}) must be <= series_end ({self.series_end})"
            )


@dataclass(frozen=True)
class SecXbrlInstrumentOutcome:
    """Durable per-instrument outcome file written by the SEC XBRL job."""

    schema_version: int
    client: str
    run_date: date
    recorded_at: datetime
    instrument: str
    window_start: date
    window_end: date
    planned: bool
    served: bool
    cannot_serve_reason: str | None
    fields: tuple[SecXbrlFieldOutcome, ...]

    def __post_init__(self) -> None:
        if self.schema_version != SEC_XBRL_OUTCOME_SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {self.schema_version}")
        if not self.client:
            raise ValueError("client must be non-empty")
        if not self.instrument:
            raise ValueError("instrument must be non-empty")
        if self.recorded_at.tzinfo is None:
            raise ValueError("recorded_at must be timezone-aware")
        if self.window_start > self.window_end:
            raise ValueError(
                f"window_start ({self.window_start}) must be <= window_end ({self.window_end})"
            )
        if not self.fields:
            raise ValueError("fields must be non-empty")
        if self.served and self.cannot_serve_reason is not None:
            raise ValueError("a served instrument cannot carry a cannot_serve_reason")
        if not self.served and not self.cannot_serve_reason:
            raise ValueError("an unserved instrument must carry a non-empty cannot_serve_reason")


@dataclass(frozen=True)
class SecXbrlRunOutcomeSummary:
    """Read-only aggregate summary across a run date's persisted instrument outcomes."""

    run_date: date
    instruments_planned: int
    instruments_served: int
    instruments_cannot_serve: int
    fields_planned: int
    fields_served: int
    fields_cannot_serve: int
    rows_written: int
    cannot_serve_by_reason: tuple[tuple[str, int], ...]


def sec_xbrl_outcomes_dir(store_root: Path) -> Path:
    """Canonical durable outcomes directory beside ``store_root`` (``fields/``)."""
    return store_root.parent / SEC_XBRL_OUTCOMES_DIRNAME / SEC_XBRL_OUTCOMES_SUBDIR


def sec_xbrl_outcome_path(outcome_root: Path, run_date: date, instrument_id: str) -> Path:
    """File path for one instrument's outcome record on ``run_date``."""
    canonical_id = canonical_field_instrument_id(instrument_id)
    return outcome_root / run_date.isoformat() / f"{instrument_file_name(canonical_id)}.json"


def _serialize_field_outcome(outcome: SecXbrlFieldOutcome) -> dict[str, object]:
    return {
        "instrument": outcome.instrument,
        "field": outcome.field,
        "planned": outcome.planned,
        "served": outcome.served,
        "cannot_serve_reason": outcome.cannot_serve_reason,
        "rows_written": outcome.rows_written,
        "series_start": outcome.series_start.isoformat() if outcome.series_start else None,
        "series_end": outcome.series_end.isoformat() if outcome.series_end else None,
        "pit_exclusion_reason": outcome.pit_exclusion_reason,
    }


def _serialize_instrument_outcome(outcome: SecXbrlInstrumentOutcome) -> bytes:
    payload: dict[str, object] = {
        "schema_version": outcome.schema_version,
        "client": outcome.client,
        "run_date": outcome.run_date.isoformat(),
        "recorded_at": outcome.recorded_at.isoformat(),
        "instrument": outcome.instrument,
        "window_start": outcome.window_start.isoformat(),
        "window_end": outcome.window_end.isoformat(),
        "planned": outcome.planned,
        "served": outcome.served,
        "cannot_serve_reason": outcome.cannot_serve_reason,
        "fields": [_serialize_field_outcome(field_outcome) for field_outcome in outcome.fields],
    }
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _require_str(mapping: dict[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str):
        raise TypeError(f"outcome field {key!r} must be str, got {type(value).__name__}")
    return value


def _optional_str(mapping: dict[str, object], key: str) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"outcome field {key!r} must be str or None, got {type(value).__name__}")
    return value


def _require_bool(mapping: dict[str, object], key: str) -> bool:
    value = mapping.get(key)
    if not isinstance(value, bool):
        raise TypeError(f"outcome field {key!r} must be bool, got {type(value).__name__}")
    return value


def _require_int(mapping: dict[str, object], key: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"outcome field {key!r} must be int, got {type(value).__name__}")
    return value


def _optional_date(mapping: dict[str, object], key: str) -> date | None:
    raw = _optional_str(mapping, key)
    return date.fromisoformat(raw) if raw is not None else None


def _parse_field_outcome(raw: object) -> SecXbrlFieldOutcome:
    if not isinstance(raw, dict):
        raise TypeError(f"field outcome must be object, got {type(raw).__name__}")
    return SecXbrlFieldOutcome(
        instrument=_require_str(raw, "instrument"),
        field=_require_str(raw, "field"),
        planned=_require_bool(raw, "planned"),
        served=_require_bool(raw, "served"),
        cannot_serve_reason=_optional_str(raw, "cannot_serve_reason"),
        rows_written=_require_int(raw, "rows_written"),
        series_start=_optional_date(raw, "series_start"),
        series_end=_optional_date(raw, "series_end"),
        pit_exclusion_reason=_optional_str(raw, "pit_exclusion_reason"),
    )


def _parse_iso_date_dirname(name: str) -> date | None:
    if len(name) != 10 or name[4] != "-" or name[7] != "-":
        return None
    year_s, month_s, day_s = name[0:4], name[5:7], name[8:10]
    if not (year_s.isdigit() and month_s.isdigit() and day_s.isdigit()):
        return None
    year, month, day = int(year_s), int(month_s), int(day_s)
    if not (1 <= year <= 9999 and 1 <= month <= 12):
        return None
    _, max_day = calendar.monthrange(year, month)
    if not (1 <= day <= max_day):
        return None
    return date(year, month, day)


def _prune_expired_run_dirs(outcome_root: Path, run_date: date, retention_days: int) -> None:
    cutoff = run_date - timedelta(days=retention_days)
    file_io = require_local_file_io()
    for candidate in file_io.glob(outcome_root, "*"):
        if not candidate.is_dir():
            continue
        dir_date = _parse_iso_date_dirname(candidate.name)
        if dir_date is not None and dir_date < cutoff:
            file_io.remove_tree(candidate)


def write_sec_xbrl_outcome(
    outcome_root: Path,
    outcome: SecXbrlInstrumentOutcome,
    *,
    retention_days: int = SEC_XBRL_OUTCOME_RETENTION_DAYS,
) -> Path:
    """Atomically persist one instrument's read-only outcome file and enforce date retention."""
    if retention_days < 1:
        raise ValueError(f"retention_days must be >= 1, got {retention_days}")
    path = sec_xbrl_outcome_path(outcome_root, outcome.run_date, outcome.instrument)
    is_new_day = not path.parent.exists()
    payload = _serialize_instrument_outcome(outcome)
    require_local_file_io().atomic_write_bytes(path, payload)
    os.chmod(path, SEC_XBRL_OUTCOME_FILE_MODE)
    if is_new_day:
        _prune_expired_run_dirs(outcome_root, outcome.run_date, retention_days)
    return path


def read_sec_xbrl_outcome(path: Path) -> SecXbrlInstrumentOutcome:
    """Read and validate one durable SEC XBRL instrument outcome file (strictly read-only)."""
    raw = json.loads(require_local_file_io().read_bytes(path).decode("utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"outcome file {path} must hold a JSON object")
    raw_fields = raw.get("fields")
    if not isinstance(raw_fields, list):
        raise TypeError(f"outcome file {path} is missing list key 'fields'")
    return SecXbrlInstrumentOutcome(
        schema_version=_require_int(raw, "schema_version"),
        client=_require_str(raw, "client"),
        run_date=date.fromisoformat(_require_str(raw, "run_date")),
        recorded_at=datetime.fromisoformat(_require_str(raw, "recorded_at")),
        instrument=_require_str(raw, "instrument"),
        window_start=date.fromisoformat(_require_str(raw, "window_start")),
        window_end=date.fromisoformat(_require_str(raw, "window_end")),
        planned=_require_bool(raw, "planned"),
        served=_require_bool(raw, "served"),
        cannot_serve_reason=_optional_str(raw, "cannot_serve_reason"),
        fields=tuple(_parse_field_outcome(item) for item in raw_fields),
    )


def read_sec_xbrl_run_outcomes(
    outcome_root: Path, run_date: date
) -> tuple[SecXbrlInstrumentOutcome, ...]:
    """Read every durable outcome file written for ``run_date`` (strictly read-only)."""
    day_dir = outcome_root / run_date.isoformat()
    if not day_dir.is_dir():
        return ()
    paths = require_local_file_io().glob(day_dir, "*.json")
    return tuple(read_sec_xbrl_outcome(path) for path in paths)


def summarize_sec_xbrl_run(
    run_date: date, outcomes: Sequence[SecXbrlInstrumentOutcome]
) -> SecXbrlRunOutcomeSummary:
    """Aggregate per-instrument and per-field totals from persisted outcome records."""
    instruments_planned = 0
    instruments_served = 0
    instruments_cannot_serve = 0
    fields_planned = 0
    fields_served = 0
    fields_cannot_serve = 0
    rows_written = 0
    reasons: Counter[str] = Counter()
    for instrument_outcome in outcomes:
        if instrument_outcome.planned:
            instruments_planned += 1
        if instrument_outcome.served:
            instruments_served += 1
        else:
            instruments_cannot_serve += 1
        for field_outcome in instrument_outcome.fields:
            if field_outcome.planned:
                fields_planned += 1
            if field_outcome.served:
                fields_served += 1
            else:
                fields_cannot_serve += 1
                if field_outcome.cannot_serve_reason is not None:
                    reasons[field_outcome.cannot_serve_reason] += 1
            rows_written += field_outcome.rows_written
    return SecXbrlRunOutcomeSummary(
        run_date=run_date,
        instruments_planned=instruments_planned,
        instruments_served=instruments_served,
        instruments_cannot_serve=instruments_cannot_serve,
        fields_planned=fields_planned,
        fields_served=fields_served,
        fields_cannot_serve=fields_cannot_serve,
        rows_written=rows_written,
        cannot_serve_by_reason=tuple(sorted(reasons.items())),
    )
