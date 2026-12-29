"""``IntradayBackfillDisposition`` — the sidecar that disambiguates a confirmed-
empty per-date intraday-backfill cache entry from an unconfirmed one.

Read rule (enforced by ``PolymarketIntradayBackfillSource.is_period_satisfied``):
a NONEMPTY payload is always trusted directly and this sidecar is never
consulted for it — it is written ONLY when the payload is empty. An EMPTY
payload is trusted (returned as a validated empty day) only when this sidecar
is present with ``outcome == CONFIRMED_EMPTY``. A missing sidecar, an
unparseable one, or one recording ``UNCONFIRMED_EMPTY`` are all the same thing
on read: cache miss, refetch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone

from rivus.adapters.polymarket.discovery.intraday_backfill_outcome import IntradayBackfillOutcome
from rivus.adapters.polymarket.discovery.types import GammaSeriesWalkTermination

_DISPOSITION_VERSION = 1


class IntradayBackfillDispositionError(Exception):
    """Raised when a PRESENT disposition sidecar cannot be parsed. A MISSING
    sidecar is never this module's concern — that's the caller's cache-miss
    decision (see the read rule above).
    """


@dataclass(frozen=True)
class IntradayBackfillDisposition:
    """Sidecar recorded alongside one per-date intraday-backfill cache entry.

    Extends the existing cache-entry contract (payload + ``.mtime``); not a
    parallel provenance mechanism.
    """

    outcome: IntradayBackfillOutcome
    series_walk_termination: GammaSeriesWalkTermination
    fallback_walk_ran: bool
    attempt_count: int
    """1-based; how many CONSECUTIVE UNCONFIRMED_EMPTY attempts this date has
    had since the last time its disposition was anything else. The producer
    (``PolymarketSpecDiscovery._backfill_intraday_specs_windowed``) only
    carries this count forward from a PRIOR disposition whose own ``outcome``
    was ``UNCONFIRMED_EMPTY`` — a ``NONEMPTY`` result additionally deletes the
    sidecar entirely (see ``_delete_intraday_backfill_disposition``), and a
    ``CONFIRMED_EMPTY`` disposition is simply never read as a prior count to
    carry forward, even though its sidecar is left on disk. Both breaks are
    required for "consecutive" to be true by construction: deleting the
    sidecar alone is not sufficient, because a CONFIRMED_EMPTY sidecar is
    never deleted and, without the read-side outcome check, would otherwise
    let its count silently carry into a later, unrelated run of unconfirmed
    attempts."""
    recorded_at: datetime
    """UTC, informational/audit only — NOT used for trust or TTL (freshness is
    the existing ``.mtime`` sidecar's job)."""


def serialize_disposition(disposition: IntradayBackfillDisposition) -> bytes:
    """Serialize the disposition to deterministic JSON bytes (boundary adapter)."""
    payload = {
        "version": _DISPOSITION_VERSION,
        "outcome": disposition.outcome.value,
        "series_walk_termination": disposition.series_walk_termination.value,
        "fallback_walk_ran": disposition.fallback_walk_ran,
        "attempt_count": disposition.attempt_count,
        "recorded_at": disposition.recorded_at.astimezone(timezone.utc).isoformat(),
    }
    return json.dumps(payload, sort_keys=True).encode("utf-8")


def parse_disposition(raw: bytes) -> IntradayBackfillDisposition:
    """Parse disposition bytes into a typed value; raise on any corruption.

    Boundary adapter around on-disk JSON: a malformed sidecar raises
    :class:`IntradayBackfillDispositionError` (fail loud) instead of degrading
    silently.
    """
    try:
        payload = json.loads(raw.decode("utf-8"))
        recorded_at = datetime.fromisoformat(payload["recorded_at"])
        if recorded_at.tzinfo is None:
            recorded_at = recorded_at.replace(tzinfo=timezone.utc)
        return IntradayBackfillDisposition(
            outcome=IntradayBackfillOutcome(payload["outcome"]),
            series_walk_termination=GammaSeriesWalkTermination(payload["series_walk_termination"]),
            fallback_walk_ran=bool(payload["fallback_walk_ran"]),
            attempt_count=int(payload["attempt_count"]),
            recorded_at=recorded_at.astimezone(timezone.utc),
        )
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise IntradayBackfillDispositionError(
            f"corrupt intraday backfill disposition: {exc}"
        ) from exc
