"""Short-lived cooldown memoizing a venue-throttled bar top-up, shared by the branches of
:func:`~rivus.core.market_data.bars.provider.prewarm_bar_cache` that need one, so one
discovered throttle is not re-discovered at full cost by every other job.

Only STORAGE is unified (record with a ``branch: HoleKind``, one ``pk`` template). The skip
decision (``bar_provider._active_cooldown``) and the per-branch exception classes stay
separate so a traceback names its branch.

The ``pk``/log label is NOT ``branch.value``: the live table's keys and log events use
``head-depth`` / ``cold-miss``, so :data:`_RATE_LIMIT_COOLDOWN_LABELS` translates. Deriving
it from the enum would make every stored head cooldown invisible.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import Final, Mapping, TypeAlias

from rivus.core.infra.numeric_coerce import to_int
from rivus.core.infra.storage.block_field import enum_value
from rivus.core.market_data.bars.coverage_holes import HoleKind
from rivus.core.market_data.fetch.errors import TransientVenueError


class RefetchBranch(StrEnum):
    """The cooldown-bearing fetch that is not a hole: the full-history refetch of a re-based
    series."""

    BASIS_REFETCH = "basis_refetch"


CooldownBranch: TypeAlias = HoleKind | RefetchBranch

# Postgres pk suffix (already hyphenated) and log-event label (underscore
# form) for each cooldown-bearing branch, keyed by the branch's OWN string
# value -- see this module's docstring for why that value cannot be used
# directly. Only the branches that actually have a cooldown
# appear here; `TAIL_TOPUP`/`GAP_TOPUP` have none (the earlier cooldown designs both scoped
# them out).
_RATE_LIMIT_COOLDOWN_LABELS: Final[Mapping[str, str]] = {
    "head_topup": "head_depth",
    "cold_miss": "cold_miss",
    "basis_refetch": "basis_refetch",
}

# Structured-log events emitted when a top-up is skipped because a
# non-expired rate-limit cooldown proves the venue was just throttled. Kept
# as two per-branch constants (not derived from `_RATE_LIMIT_COOLDOWN_LABELS`)
# because `_raise_head_depth_rate_limit_cooldown`/
# `_raise_cold_miss_rate_limit_cooldown` stay two separate functions (this
# module's docstring, "Scope boundary") and each references its own constant
# directly, mirroring the pre-consolidation modules' literal names/values
# exactly.
BAR_PREWARM_HEAD_DEPTH_RATE_LIMIT_COOLDOWN_EVENT: Final[str] = (
    "bar_prewarm_head_depth_rate_limit_cooldown"
)
BAR_PREWARM_COLD_MISS_RATE_LIMIT_COOLDOWN_EVENT: Final[str] = (
    "bar_prewarm_cold_miss_rate_limit_cooldown"
)

# TTL bounding how long a throttled top-up is memoized, for every branch.
# Derived at both ends, not tuned, reused unchanged by the cold-store-miss branch
# and by this consolidation -- see the original derivation:
#
# - LOWER BOUND: it must exceed the cascade it replaces, or a peer starting
#   immediately after re-enters the same cascade and the cooldown dampens
#   nothing. `request_governor`'s per-venue rate-limit backoff schedule sums to
#   220s of sleeps across the 5 attempts, plus attempt time. 300s clears that.
# - EXACT VALUE: `rivus/application/research/campaigns/quota.py`'s
# `_DEFAULT_VENDOR_RESUME_BACKOFF_SEC`
#   is this system's already-decided answer to "how long do we wait out a
#   vendor rate limit", used to resume a vendor-suspended campaign. Matching
#   it exactly makes the two mechanisms phase-aligned: the cooldown expires
#   precisely when the suspended campaign resumes, so a resumed campaign
#   always gets a real probe and never burns its suspension on a stale
#   fast-fail. Any other number puts the two into a beat frequency against
#   each other.
# - NOT hours: a 429 is evidence about a vendor's rate window, not about the
#   data.
HEAD_DEPTH_RATE_LIMIT_COOLDOWN_TTL_SECONDS: Final[int] = 300


class HeadDepthRateLimitErrorClass(StrEnum):
    """What failed. Only a full-history refetch records ``REFUSED`` (a failure retrying will not
    cure), and only its reader branches on it.
    """

    RATE_LIMIT = "rate_limit"
    TRANSIENT = "transient"
    REFUSED = "refused"


class HeadDepthRateLimitCooldownError(Exception):
    """A HEAD-TOPUP cooldown item is present but unparseable. Missing or expired items are
    legitimate; a corrupt one is a bug and fails loud.
    """


class ColdMissRateLimitCooldownError(Exception):
    """A COLD-MISS cooldown item is present but unparseable (see
    :class:`HeadDepthRateLimitCooldownError`).
    """


class BasisRefetchCooldownError(Exception):
    """A full-history refetch cooldown item is present but unparseable (see
    :class:`HeadDepthRateLimitCooldownError`).
    """


class BasisRefetchCooldownActiveError(TransientVenueError):
    """Raised when a full-history refetch is suppressed by a throttle a peer just met."""


class HeadDepthRateLimitCooldownActiveError(TransientVenueError):
    """A HEAD-TOPUP is suppressed by an active cooldown.

    A ``TransientVenueError`` because it stands in for the throttle already paid for: the
    cooldown removes its cost, not the failure, so it is never tolerated like an empty
    head.
    """


class ColdMissRateLimitCooldownActiveError(TransientVenueError):
    """Raised when a COLD-MISS fetch is suppressed by an active cooldown."""


@dataclass(frozen=True)
class RateLimitCooldown:
    """A recorded venue throttle for one ``(branch, instrument_id, frequency)`` top-up.
    ``branch`` is encoded by the ``pk``, not the item body.
    """

    branch: CooldownBranch
    instrument_id: str
    frequency: str
    error_class: HeadDepthRateLimitErrorClass
    recorded_at: datetime
    expires_at: datetime


def rate_limit_cooldown_label(branch: CooldownBranch) -> str:
    """The historical per-branch vocabulary (``head_depth``, ``cold_miss``)
    this cooldown lineage's ``pk`` strings and log event names use -- see
    this module's docstring for why it diverges from ``branch.value`` for the
    head branch specifically.
    """
    return _RATE_LIMIT_COOLDOWN_LABELS[branch]


def rate_limit_cooldown_pk(branch: CooldownBranch) -> str:
    """Postgres partition key of ``branch``'s cooldown items, in the table of
    ``_bar_backfill_lock``. The values are compatibility-pinned so stored items stay
    readable.
    """
    return f"bar-{rate_limit_cooldown_label(branch).replace('_', '-')}-rate-limit-cooldown"


def rate_limit_cooldown_sk(instrument_id: str, frequency: str) -> str:
    """Postgres sort key of ``(instrument_id, frequency)``'s cooldown item (the ``pk``
    separates branches).
    """
    return f"{instrument_id}/{frequency}"


def serialize_rate_limit_cooldown(cooldown: RateLimitCooldown) -> dict[str, str | int]:
    """Serialize a cooldown to a coordination item; timestamps are int epoch seconds, matching
    ``_bar_backfill_lock``'s ``expires_at``.
    """
    return {
        "instrument_id": cooldown.instrument_id,
        "frequency": cooldown.frequency,
        "error_class": cooldown.error_class.value,
        "recorded_at": int(cooldown.recorded_at.timestamp()),
        "expires_at": int(cooldown.expires_at.timestamp()),
    }


_RATE_LIMIT_COOLDOWN_ERROR_TYPES: Final[Mapping[str, type[Exception]]] = {
    "head_topup": HeadDepthRateLimitCooldownError,
    "cold_miss": ColdMissRateLimitCooldownError,
    "basis_refetch": BasisRefetchCooldownError,
}


def parse_rate_limit_cooldown(
    item: Mapping[str, object], *, branch: CooldownBranch
) -> RateLimitCooldown:
    """Parse a coordination item; corruption raises the
    caller's branch-specific error, never "no cooldown".
    """
    try:
        return RateLimitCooldown(
            branch=branch,
            instrument_id=str(item["instrument_id"]),
            frequency=str(item["frequency"]),
            error_class=enum_value(HeadDepthRateLimitErrorClass)(item["error_class"]),
            recorded_at=_utc_from_epoch(item["recorded_at"]),
            expires_at=_utc_from_epoch(item["expires_at"]),
        )
    except (KeyError, ValueError, TypeError) as exc:
        error_type = _RATE_LIMIT_COOLDOWN_ERROR_TYPES[branch]
        label = rate_limit_cooldown_label(branch).replace("_", "-")
        raise error_type(f"corrupt {label} rate-limit cooldown item: {exc}") from exc


def is_rate_limit_cooldown_active(cooldown: RateLimitCooldown, *, now: datetime) -> bool:
    """True while ``cooldown`` still suppresses top-ups for its branch/instrument.

    Half-open ``[recorded_at, expires_at)``: at ``expires_at`` it is inactive.
    """
    return now < cooldown.expires_at


def _utc_from_epoch(value: object) -> datetime:
    return datetime.fromtimestamp(to_int(value), tz=timezone.utc)
