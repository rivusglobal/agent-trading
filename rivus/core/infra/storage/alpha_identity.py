"""Canonical alpha identity helpers.

ML feature column names stay name-only (no owner): they are column labels
inside one owner's training matrix, not shared object-storage keys.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from rivus.core.infra.storage.user_partition import decode_user_id_from_pk, encode_user_id_for_pk

_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9_.-]+")

#: Owner segment after ``encode_user_id_for_pk``.
_OWNER_SEGMENT_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.%-]{0,191}$")

#: Reserved names that must never be an owner, worldview, or alpha path segment.
_RESERVED_SEGMENTS: Final[frozenset[str]] = frozenset(
    {
        ".",
        "..",
        "index.json",
        "system",
        "backtest_results",
    }
)


class OwnerSegmentError(ValueError):
    """Missing or invalid owner segment for an owned storage key."""


def safe_alpha_component(value: object) -> str:
    """Return a filesystem/column-safe identity component."""
    text = str(value or "").strip()
    text = _SAFE_COMPONENT_RE.sub("_", text)
    return text.strip("._-") or "unknown"


def _reject_reserved_component(label: str, component: str) -> str:
    if component in _RESERVED_SEGMENTS or component.endswith((".json", ".parquet")):
        raise OwnerSegmentError(
            f"{label} segment {component!r} is reserved or would collide with a "
            "storage artifact suffix"
        )
    if component.endswith("."):
        raise OwnerSegmentError(f"{label} segment must not end with '.': {component!r}")
    return component


@dataclass(frozen=True, slots=True)
class OwnerSegment:
    """Validated, encoded owner path segment for storage keys.

    Construction is closed: use :meth:`from_user_id` only. The encoded value is
    what appears in object keys (``@`` → ``%40``); it is not a raw user id.
    """

    _encoded: str

    def __post_init__(self) -> None:
        encoded = self._encoded
        if not isinstance(encoded, str) or not encoded:
            raise OwnerSegmentError("owner segment must be a non-empty str")
        if not _OWNER_SEGMENT_RE.fullmatch(encoded):
            raise OwnerSegmentError(
                f"owner segment {encoded!r} must fullmatch " r"[A-Za-z0-9][A-Za-z0-9_.%-]{0,191}"
            )
        if encoded in _RESERVED_SEGMENTS or encoded.endswith((".json", ".parquet")):
            raise OwnerSegmentError(f"owner segment {encoded!r} is reserved")
        if encoded.endswith("."):
            raise OwnerSegmentError(f"owner segment must not end with '.': {encoded!r}")
        # Round-trip: decode then re-encode must be identical (Decision 3).
        try:
            round_trip = encode_user_id_for_pk(decode_user_id_from_pk(encoded))
        except ValueError as exc:
            raise OwnerSegmentError(f"owner segment {encoded!r} is not a valid encoding") from exc
        if round_trip != encoded:
            raise OwnerSegmentError(
                f"owner segment {encoded!r} does not round-trip through "
                f"encode_user_id_for_pk (got {round_trip!r})"
            )

    @classmethod
    def from_user_id(cls, user_id: str) -> OwnerSegment:
        """Build an owner segment from a trusted user id (the only public factory)."""
        if not isinstance(user_id, str) or not user_id:
            raise OwnerSegmentError("user_id must be a non-empty str")
        try:
            encoded = encode_user_id_for_pk(user_id)
        except ValueError as exc:
            raise OwnerSegmentError(str(exc)) from exc
        return cls(_encoded=encoded)

    @property
    def encoded(self) -> str:
        """The path segment as it appears in object-storage keys."""
        return self._encoded

    def __str__(self) -> str:
        return self._encoded


def owned_alpha_storage_id(
    *,
    owner: OwnerSegment,
    worldview_id: str,
    alpha_id: str,
) -> str:
    """Return ``<owner>/<worldview_id>/<alpha_id>`` — the ONLY owned stem constructor.

    Keyword-only. ``owner`` is re-validated so a hand-built instance cannot
    bypass :meth:`OwnerSegment.from_user_id` checks.
    """
    if not isinstance(owner, OwnerSegment):
        raise OwnerSegmentError(
            f"owner must be an OwnerSegment from OwnerSegment.from_user_id; got {type(owner)!r}"
        )
    # Re-run validation (Decision 2): hand-built or mutated instances still fail.
    OwnerSegment(_encoded=owner.encoded)
    wv = _reject_reserved_component("worldview", safe_alpha_component(worldview_id))
    alpha = _reject_reserved_component("alpha", safe_alpha_component(alpha_id))
    return f"{owner.encoded}/{wv}/{alpha}"


def alpha_feature_name(worldview_id: object, alpha_id: object, prefix: str = "alpha_") -> str:
    """Return canonical ML feature column name for an alpha signal.

    Column names are local to one owner's training matrix and deliberately do
    **not** carry an owner segment.
    """
    return f"{prefix}{safe_alpha_component(worldview_id)}__{safe_alpha_component(alpha_id)}"
