"""Materialized-window record crossing the trusted-parent seam for Polymarket trade-bar prewarm.

``densify_trade_day_slice`` forward-fills a dense day even from an empty read, so produced
bars cannot tell "quiet but covered" from "never fetched". The coverage fact
(``DurableCoverage``) lives only in the trusted parent, unreachable from the net-isolated
child, so it is written as a manifest into the shared scratch ``bar_cache``.

This module owns the filename, composite key and (de)serialization for the writer
(``_materialize_polymarket_bars`` / ``_materialize_polymarket_clob_baseline_bars``) and the
reader (``materialized_prewarm_window``). A missing entry for a declared Polymarket key is
never legitimate (unlike ``coverage_manifest``'s tail-freshness envelope).

The manifest records the window the parent MATERIALIZED even with zero bars
(``write_prewarmed_bars`` is a no-op on empty input, so no parquet exists then).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Optional

from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.series.identity import SeriesId

# Sidecar written at the root of the (scratch) bar cache — the same directory
# HistoricalDataFetcher's backend is rooted at on both sides of the
# trust seam (``cache_dir=`` on the trusted parent, ``RIVUS_BAR_CACHE_ROOT`` on
# the net-isolated child). Sibling to (never merged with) ``coverage_manifest.json``.
PREWARM_MANIFEST_FILENAME = "polymarket_prewarm_manifest.json"

_MANIFEST_VERSION = 1


class PrewarmManifestError(Exception):
    """A prewarm manifest is PRESENT but unparseable.

    A missing manifest or entry is the caller's call; unlike the bar coverage manifest,
    ``assert_prewarmed`` always fails on a missing entry for a declared Polymarket key.
    """


@dataclass(frozen=True)
class MaterializedWindow:
    """The exact bounded window the trusted parent materialized for one Polymarket
    ``(instrument_id, frequency)``, recorded even when no bars landed (the only durable
    record it was attempted).
    """

    instrument_id: str
    frequency: str
    materialized_start: datetime
    materialized_end: datetime

    def covers(self, requested_start: datetime, requested_end: datetime) -> bool:
        """True iff this materialized window fully contains ``[requested_start,
        requested_end)`` — exact interval containment, matching
        :meth:`~rivus.adapters.polymarket.market_data.durable_bar_cache.DurableCoverage.covers`.
        """
        return self.materialized_start <= requested_start and self.materialized_end >= requested_end


def prewarm_manifest_key(instrument_id: str, frequency: str) -> str:
    """Composite manifest key: filesystem-safe slug + frequency."""
    return SeriesId(instrument_id, frequency).coverage_key


def serialize_manifest(entries: Dict[str, MaterializedWindow]) -> bytes:
    """Serialize the manifest to deterministic JSON bytes (boundary adapter)."""
    payload = {
        "version": _MANIFEST_VERSION,
        "entries": {
            key: {
                "instrument_id": entry.instrument_id,
                "frequency": entry.frequency,
                "materialized_start": entry.materialized_start.astimezone(timezone.utc).isoformat(),
                "materialized_end": entry.materialized_end.astimezone(timezone.utc).isoformat(),
            }
            for key, entry in entries.items()
        },
    }
    return json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")


def parse_manifest(raw: bytes) -> Dict[str, MaterializedWindow]:
    """Parse manifest bytes into typed entries; raise on any corruption.

    Boundary adapter around on-disk JSON: a malformed manifest raises
    :class:`PrewarmManifestError` (fail loud) instead of degrading silently.
    """
    try:
        payload = json.loads(raw.decode("utf-8"))
        raw_entries = payload["entries"]
        result: Dict[str, MaterializedWindow] = {}
        for key, value in raw_entries.items():
            result[key] = MaterializedWindow(
                instrument_id=value["instrument_id"],
                frequency=value["frequency"],
                materialized_start=_parse_utc(value["materialized_start"]),
                materialized_end=_parse_utc(value["materialized_end"]),
            )
        return result
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise PrewarmManifestError(f"corrupt prediction prewarm manifest: {exc}") from exc


def write_manifest(backend: StorageBackend, entries: Dict[str, MaterializedWindow]) -> None:
    """One atomic write of the whole ``entries`` dict for this job.

    No read-merge-write: one materializer runs per job against a fresh scratch dir, and
    rewriting per entry would be O(n^2). Empty ``entries`` still writes a file, so
    "ran and recorded nothing" differs from "never ran".
    """
    backend.write_bytes(PREWARM_MANIFEST_FILENAME, serialize_manifest(entries))


def materialized_window_for(
    entries: Dict[str, MaterializedWindow], instrument_id: str, frequency: str
) -> Optional[MaterializedWindow]:
    """Return the recorded materialized window, or ``None`` if unrecorded.

    ``None`` is a genuine coverage gap the caller must treat as fail-loud —
    never a default this function silently supplies.
    """
    return entries.get(prewarm_manifest_key(instrument_id, frequency))


def _parse_utc(value: str) -> datetime:
    """Parse an ISO-8601 string to a UTC-aware datetime."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
