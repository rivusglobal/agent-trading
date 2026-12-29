"""Bar-cache coverage manifest — shared writer/reader contract.

The network-isolated sandbox child cannot fetch bars live (``RIVUS_BAR_NO_BACKFILL``):
the trusted parent pre-materializes every shard into a scratch bar cache first. The
child's :class:`~rivus.application.market_data.historical_data_fetcher.HistoricalDataFetcher`
then serves from that cache and applies a tail-freshness gate. That gate's fixed
one-calendar-day tolerance assumes every-calendar-day trading, so for markets that do
NOT trade every day (A-shares, US equities) a backtest window ending on a
weekend/holiday leaves the last real bar >1 day before ``end`` — the gate rejects an
otherwise-complete cache and the child hard-raises.

This manifest lets the parent record, per ``(instrument_id, frequency)``, the
AUTHORITATIVE newest available bar timestamp (derived from the cold-store shard
listing, not merely from the shards a copy happened to materialize). The reader then
accepts a tiered hit whose last bar reaches that recorded envelope even when it is
short of ``end`` — while still failing loud when the cache falls short of the recorded
envelope (a genuinely truncated prewarm). No trading-calendar dependency is required.

One module owns the filename, the composite key, and the (de)serialization so the
WRITER (:func:`rivus.core.market_data.bars.provider.prewarm_bar_cache`) and the
READER (``HistoricalDataFetcher.fetch_bars``) never drift.

Schema v2 adds ``oldest_ts`` — the other end of the same
envelope — so a consumer can ask "does this cache CONTAIN the declared window"
and not only "is its tail fresh enough". It is ``Optional`` on purpose: a v1
manifest written by already-deployed code has no ``oldest_ts`` key, and a writer
that genuinely cannot substantiate an oldest bound must say so rather than invent
one. ``None`` means UNKNOWN START — every consumer degrades to the v1 tail-only
behavior for such an entry and must never read it as "zero coverage", or every v1
manifest would fail its launches.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.series.identity import SeriesId

# Sidecar written at the root of the (scratch) bar cache — the same directory the
# fetcher's backend is rooted at when the sandbox child sets RIVUS_BAR_CACHE_ROOT.
COVERAGE_MANIFEST_FILENAME = "coverage_manifest.json"

_MANIFEST_VERSION = 2


class BarCoverageManifestError(Exception):
    """Raised when a coverage manifest is present but cannot be parsed.

    A MISSING manifest is a legitimate state — no coverage was recorded, so the
    reader falls back to its default freshness gate. A PRESENT-but-corrupt manifest
    is a real bug and must fail loud rather than silently degrade.
    """


@dataclass(frozen=True)
class BarCoverageEntry:
    """The authoritative available-bar envelope for one instrument/frequency.

    ``oldest_ts`` is ``None`` for a v1 manifest entry and for any writer that
    cannot substantiate an oldest bound — UNKNOWN START, never "no coverage".
    ``gaps`` are ``(start, end)`` spans inside it that no vendor has bars for.
    """

    instrument_id: str
    frequency: str
    newest_ts: datetime
    oldest_ts: Optional[datetime]
    gaps: tuple[tuple[datetime, datetime], ...] = ()


def coverage_entry_key(instrument_id: str, frequency: str) -> str:
    """Composite manifest key: filesystem-safe slug + frequency.

    Uses the same :func:`bar_cache_slug` normalization the fetcher and shard writer
    already share, so writer and reader compute identical keys.
    """
    return SeriesId(instrument_id, frequency).coverage_key


def serialize_manifest(entries: Dict[str, BarCoverageEntry]) -> bytes:
    """Serialize the manifest to deterministic JSON bytes (boundary adapter)."""
    payload = {
        "version": _MANIFEST_VERSION,
        "entries": {
            key: {
                "instrument_id": entry.instrument_id,
                "frequency": entry.frequency,
                "newest_ts": entry.newest_ts.astimezone(timezone.utc).isoformat(),
                # Written as an explicit JSON null when the writer could not
                # substantiate an oldest bound, so "unknown start" is a recorded
                # fact rather than an absent key a reader has to guess about.
                "oldest_ts": (
                    entry.oldest_ts.astimezone(timezone.utc).isoformat()
                    if entry.oldest_ts is not None
                    else None
                ),
                "gaps": [[start.isoformat(), end.isoformat()] for start, end in entry.gaps],
            }
            for key, entry in entries.items()
        },
    }
    return json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")


def parse_manifest(raw: bytes) -> Dict[str, BarCoverageEntry]:
    """Parse manifest bytes into typed entries; raise on any corruption.

    Boundary adapter around on-disk JSON: a malformed manifest raises
    :class:`BarCoverageManifestError` (fail loud) instead of degrading silently.

    ``oldest_ts`` is the ONE key read with ``.get`` rather than ``[...]``: a v1
    manifest written by already-deployed code has no such key, and forward-reading
    it as a hard requirement would turn every in-flight prewarm cache into a
    :class:`BarCoverageManifestError` at deploy time. Absent or ``null`` both mean
    UNKNOWN START. Every other key stays required.
    """
    try:
        payload = json.loads(raw.decode("utf-8"))
        raw_entries = payload["entries"]
        result: Dict[str, BarCoverageEntry] = {}
        for key, value in raw_entries.items():
            raw_oldest = value.get("oldest_ts")
            raw_gaps = value.get("gaps")
            result[key] = BarCoverageEntry(
                instrument_id=value["instrument_id"],
                frequency=value["frequency"],
                newest_ts=_parse_utc(value["newest_ts"]),
                oldest_ts=_parse_utc(raw_oldest) if raw_oldest is not None else None,
                gaps=()
                if raw_gaps is None
                else tuple((_parse_utc(a), _parse_utc(b)) for a, b in raw_gaps),
            )
        return result
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise BarCoverageManifestError(f"corrupt bar coverage manifest: {exc}") from exc


def newest_for(
    entries: Dict[str, BarCoverageEntry], instrument_id: str, frequency: str
) -> Optional[datetime]:
    """Return the recorded newest-available timestamp, or ``None`` if unrecorded."""
    entry = entries.get(coverage_entry_key(instrument_id, frequency))
    return entry.newest_ts if entry is not None else None


def entry_for(
    entries: Dict[str, BarCoverageEntry], instrument_id: str, frequency: str
) -> Optional[BarCoverageEntry]:
    """Return the whole recorded entry, or ``None`` if unrecorded.

    Companion to :func:`newest_for` for consumers that need both ends of the
    envelope (the full-containment check) rather than the tail alone.
    """
    return entries.get(coverage_entry_key(instrument_id, frequency))


def record_coverage(
    bar_root: Path,
    instrument_id: str,
    frequency: str,
    newest_ts: datetime,
    *,
    oldest_ts: Optional[datetime],
) -> None:
    """Merge one ``(instrument, frequency)`` coverage envelope into the manifest.

    Reads any existing manifest at ``bar_root``, adds/overwrites this instrument's
    entry, and writes atomically (temp + ``os.replace``) so a concurrent reader never
    observes a half-written manifest. Accumulates across instruments — prewarming a
    multi-instrument universe does not clobber prior entries.

    ``oldest_ts`` is keyword-only and REQUIRED (its value may be ``None``): a caller
    must state what it knows about the head of the envelope rather than silently
    inheriting a default, so a future write path cannot quietly downgrade an entry
    to UNKNOWN START.
    """
    path = bar_root / COVERAGE_MANIFEST_FILENAME
    file_port = require_local_file_io()
    entries: Dict[str, BarCoverageEntry] = {}
    if path.exists():
        entries = parse_manifest(file_port.read_bytes(path))
    previous = entry_for(entries, instrument_id, frequency)
    entries[coverage_entry_key(instrument_id, frequency)] = BarCoverageEntry(
        gaps=() if previous is None else previous.gaps,
        instrument_id=instrument_id,
        frequency=frequency,
        newest_ts=newest_ts.astimezone(timezone.utc),
        oldest_ts=oldest_ts.astimezone(timezone.utc) if oldest_ts is not None else None,
    )
    file_port.atomic_write_bytes(path, serialize_manifest(entries))


def record_gaps(
    bar_root: Path,
    instrument_id: str,
    frequency: str,
    gaps: tuple[tuple[datetime, datetime], ...],
) -> None:
    """Add the unfillable gaps of a series :func:`record_coverage` already recorded."""
    path = bar_root / COVERAGE_MANIFEST_FILENAME
    file_port = require_local_file_io()
    entries = parse_manifest(file_port.read_bytes(path))
    key = coverage_entry_key(instrument_id, frequency)
    entries[key] = replace(entries[key], gaps=gaps)
    file_port.atomic_write_bytes(path, serialize_manifest(entries))


def _parse_utc(value: str) -> datetime:
    """Parse an ISO-8601 string to a UTC-aware datetime."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
