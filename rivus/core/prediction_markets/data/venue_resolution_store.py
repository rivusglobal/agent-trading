"""``VenueResolutionStore``: the ONE reader of venue-reported settlement outcomes, shared by
backtest and live (two settlement sources with implicit precedence is the bug it prevents).

Keyed ``resolution/{venue}/{condition_id}.json`` only (never by run window), wholesale
replace, over a caller-supplied ``StorageBackend`` (never ``get_storage_backend()``). Live may
write through first (``venue_resolution_ingest``); backtest never writes or touches the
network, so :meth:`read` is deterministic across resume.

:meth:`read` returns ``None`` when nothing is stored and never manufactures a record; an
unknown schema version RAISES (absent and unparseable are different facts). Schema v2 stores
an ``outcome`` and two ``{token_id, payout}`` legs, no positional payout vector.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Any, ClassVar

from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.market_data.errors.code import CodedError
from rivus.core.prediction_markets.contracts.types import ResolutionLeg, ResolutionOutcome
from rivus.core.prediction_markets.contracts.venue_resolution import VenueResolution
from rivus.core.prediction_markets.data.errors import LowerCaseConditionIdRefusedError

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend

VENUE_RESOLUTION_SCHEMA_VERSION = "venue-resolution-v2"

_RESOLUTION_PREFIX = "resolution"


class VenueResolutionUnreadableError(CodedError, ValueError):
    """A stored record exists but cannot be decoded into a ``VenueResolution``.

    Distinct from absence, and distinct from an I/O failure. Absence means the
    venue has not resolved this contract; an I/O failure means the store could
    not be reached and says nothing about any record. This means one specific
    stored record is corrupt — a per-record fact a sweep can log and step over.

    The decode step is wrapped broadly and deliberately: the payload is arbitrary
    persisted JSON and the exceptions it can produce are not enumerable. It must be
    raised from ``read`` rather than caught at the call site, because ``read``
    performs I/O before it decodes: a broad catch around the whole call would report
    an S3 ``ClientError`` (throttling, AccessDenied, expired token) as a corrupt record.
    """

    code: ClassVar[str] = "VenueResolutionUnreadable"


@dataclass(frozen=True)
class VenueResolutionStore:
    """Durable read/write of :class:`VenueResolution` against one backend."""

    backend: "StorageBackend"

    def read_present(self, venue: VenueId, condition_id: str) -> VenueResolution:
        """:meth:`read` without the ``exists()`` round trip, so a prefetched read URL is reused.

        Raises:
            FileNotFoundError: No record is stored.
            VenueResolutionUnreadableError: The record exists but cannot be decoded.
        """
        key = _record_key(venue, condition_id)
        raw = self.backend.read_bytes(key)
        try:
            payload = json.loads(raw.decode("utf-8"))
            return _decode(payload, key)
        except Exception as exc:
            raise VenueResolutionUnreadableError(f"cannot decode {key}: {exc}") from exc

    def read_if_present(self, venue: VenueId, condition_id: str) -> VenueResolution | None:
        """:meth:`read_present`, with an absent record answered as ``None``."""
        try:
            resolution = self.read_present(venue, condition_id)
        except FileNotFoundError:
            resolution = None
        return resolution

    def read(self, venue: VenueId, condition_id: str) -> VenueResolution | None:
        """Return the stored resolution, or ``None`` when none has been ingested.

        Raises:
            VenueResolutionUnreadableError: The record exists but cannot be decoded.
                An I/O failure from the backend propagates unchanged — it is not
                a fact about this record and must not be reported as one.
        """
        key = _record_key(venue, condition_id)
        if not self.backend.exists(key):
            return None
        return self.read_present(venue, condition_id)

    def write(self, resolution: VenueResolution) -> None:
        """Wholesale-replace the stored resolution for this record's key.

        Raises:
            ValueError: ``condition_id`` is not lower-case (see
                :func:`require_lower_case_condition_id`).
        """
        require_lower_case_condition_id(resolution.condition_id)
        self.backend.write_bytes(
            _record_key(resolution.venue, resolution.condition_id),
            json.dumps(_encode(resolution), sort_keys=True).encode("utf-8"),
        )


def require_lower_case_condition_id(condition_id: str) -> None:
    """Refuse a condition id that is not lower-case.

    Readers look the key up by the lower-cased id, so a mixed-case key would never
    be found again and every re-ingest would re-fetch and re-write it.
    """
    if condition_id != condition_id.lower():
        raise LowerCaseConditionIdRefusedError(
            f"venue resolution condition_id {condition_id!r} is not lower-case; "
            "refusing to store it under a key reads cannot find"
        )


def resolution_record_key(venue: VenueId, condition_id: str) -> str:
    """Storage key for ``(venue, condition_id)``."""
    return _record_key(venue, condition_id)


def _record_key(venue: VenueId, condition_id: str) -> str:
    if not condition_id:
        raise ValueError("condition_id must be non-empty")
    return f"{_RESOLUTION_PREFIX}/{venue}/{condition_id}.json"


def _encode_leg(leg: ResolutionLeg) -> dict[str, str]:
    return {"token_id": leg.token_id, "payout": str(leg.payout)}


def _decode_leg(payload: dict[str, Any]) -> ResolutionLeg:
    return ResolutionLeg(token_id=payload["token_id"], payout=Decimal(payload["payout"]))


def _encode(resolution: VenueResolution) -> dict[str, Any]:
    return {
        "schema_version": VENUE_RESOLUTION_SCHEMA_VERSION,
        "venue": resolution.venue,
        "condition_id": resolution.condition_id,
        "resolved_at": resolution.resolved_at.astimezone(timezone.utc).isoformat(),
        "outcome": resolution.outcome.value,
        "winner": _encode_leg(resolution.winner),
        "loser": _encode_leg(resolution.loser),
    }


def _decode(payload: dict[str, Any], key: str) -> VenueResolution:
    version = payload["schema_version"]
    if version != VENUE_RESOLUTION_SCHEMA_VERSION:
        raise ValueError(
            f"Stored venue resolution at {key!r} has schema version {version!r}, "
            f"expected {VENUE_RESOLUTION_SCHEMA_VERSION!r} — refusing to read it as "
            "either a resolution or an absence."
        )
    resolved_at = datetime.fromisoformat(payload["resolved_at"])
    if resolved_at.tzinfo is None:
        raise ValueError(f"Stored resolved_at at {key!r} is not timezone-aware")
    return VenueResolution(
        venue=require_venue_descriptors().intent_venue(payload["venue"]),
        condition_id=payload["condition_id"],
        resolved_at=resolved_at.astimezone(timezone.utc),
        outcome=ResolutionOutcome(payload["outcome"]),
        winner=_decode_leg(payload["winner"]),
        loser=_decode_leg(payload["loser"]),
    )
