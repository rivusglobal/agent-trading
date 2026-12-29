"""External time anchors for a decision log: RFC 3161 signed timestamps over a chain head.

A hash chain makes edits, deletions, and reordering inside a decision log detectable, but a chain
alone cannot prove when the lines were written: an author can rebuild the whole chain afterwards.
Sending a chain ``entry_hash`` (a bare 32-byte SHA-256, nothing else) to a public time-stamping
authority returns a signed statement "this hash existed at time T". That commits every record up
to that entry to a time the author does not control.

Only the signed token is ever stored or read. The response that carries it also holds an unsigned
status message that anyone can rewrite, so it is discarded as soon as the token is taken out.

This module holds only pure logic: the request encoding, the sidecar file format, and the rule
that decides which decisions were provably committed before the bars that score them. Sending a
request and checking the authority's signature live in ``rivus.adapters.local.rfc3161``.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from rivus.core.contracts.decision_log import DecisionLog, split_jsonl_lines

_HEX64: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
MAX_TOKEN_BYTES: Final[int] = 65_536
# DER TimeStampReq: version 1, SHA-256 message imprint, certReq TRUE, no nonce. Byte for byte what
# `openssl ts -query -digest <hex> -sha256 -cert -no_nonce` writes.
_QUERY_PREFIX: Final[bytes] = bytes.fromhex("30390201013031300d060960864801650304020105000420")
_QUERY_SUFFIX: Final[bytes] = bytes.fromhex("0101ff")


class AnchorError(ValueError):
    """Raised when an anchor file is malformed."""


class AnchorVerificationError(AnchorError):
    """Raised when an anchor does not match the log or its signature does not check out."""


class AnchorStatus(StrEnum):
    """Summary of external time-anchor verification for scored decisions."""

    UNANCHORED = "unanchored"
    UNSCORED = "unscored"
    VERIFIED = "verified"
    PARTIAL = "partial"
    AFTERWARDS = "afterwards"


TimestampVerifier = Callable[[str, bytes], datetime]
"""``(digest_hex, signed_token) -> time the authority signed``, raising on any invalid proof."""


@dataclass(frozen=True)
class AnchorEnvelope:
    """One signed timestamp token over the ``entry_hash`` of log record ``seq``."""

    digest: str
    token: bytes
    seq: int

    def __post_init__(self) -> None:
        normalized = self.digest.lower()
        if not _HEX64.fullmatch(normalized):
            raise AnchorError(f"anchor digest must be 64 hex chars, got {self.digest!r}")
        object.__setattr__(self, "digest", normalized)
        if type(self.seq) is not int or self.seq < 0:
            raise AnchorError(f"anchor seq must be a non-negative int, got {self.seq!r}")
        if not self.token or len(self.token) > MAX_TOKEN_BYTES:
            raise AnchorError(f"anchor token must be 1 to {MAX_TOKEN_BYTES} bytes")


@dataclass(frozen=True)
class VerifiedAnchor:
    """One anchor whose signature checked out and whose digest is in the log."""

    digest: str
    covers_through_index: int
    attested_at: datetime


@dataclass(frozen=True)
class AnchorVerification:
    """Aggregate result of verifying external time anchors against a decision log."""

    status: AnchorStatus
    anchors_total: int
    anchors_verified: int
    earliest_attested_at: datetime | None
    scored_decisions: int
    decisions_proven_before_bar: int
    decisions_anchored_after_bar: int
    decisions_unanchored: int
    verified_anchors: tuple[VerifiedAnchor, ...] = ()


class _AnchorRecordWire(BaseModel):
    """Strict wire model for one line in a ``.anchors.jsonl`` sidecar file."""

    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1]
    kind: Literal["rfc3161-token"]
    digest: str
    seq: int
    token_b64: str


def build_timestamp_query(digest_hex: str) -> bytes:
    """The DER RFC 3161 request for a SHA-256 digest; the digest is the only content."""
    if not _HEX64.fullmatch(digest_hex):
        raise AnchorError(f"digest must be 64 lowercase hex chars, got {digest_hex!r}")
    return _QUERY_PREFIX + bytes.fromhex(digest_hex) + _QUERY_SUFFIX


def serialize_anchor_envelope(envelope: AnchorEnvelope) -> str:
    """Serialize one :class:`AnchorEnvelope` to a canonical ``.anchors.jsonl`` line."""
    wire = _AnchorRecordWire(
        schema_version=1,
        kind="rfc3161-token",
        digest=envelope.digest,
        seq=envelope.seq,
        token_b64=base64.b64encode(envelope.token).decode("ascii"),
    )
    return wire.model_dump_json()


def parse_anchor_file_bytes(raw: bytes) -> tuple[AnchorEnvelope, ...]:
    """Parse a ``.anchors.jsonl`` sidecar file."""
    if not raw:
        raise AnchorError("anchor file is empty")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise AnchorError(f"anchor file is not UTF-8 JSONL: {exc}") from exc
    envelopes: list[AnchorEnvelope] = []
    for line_no, line in enumerate(split_jsonl_lines(text), start=1):
        if not line.strip():
            continue
        try:
            wire = _AnchorRecordWire.model_validate_json(line)
            token = base64.b64decode(wire.token_b64.encode("ascii"), validate=True)
            envelopes.append(AnchorEnvelope(digest=wire.digest, token=token, seq=wire.seq))
        except (ValidationError, ValueError) as exc:
            raise AnchorError(f"anchor line {line_no}: invalid anchor record: {exc}") from exc
    if not envelopes:
        raise AnchorError("anchor file contains no anchors")
    return tuple(envelopes)


def _verify_envelopes(
    whole_log: DecisionLog,
    envelopes: Sequence[AnchorEnvelope],
    verify_timestamp: TimestampVerifier | None,
) -> tuple[VerifiedAnchor, ...]:
    if not envelopes:
        return ()
    if verify_timestamp is None:
        raise ValueError("a timestamp verifier is required to verify anchors")
    hash_to_index = {
        entry.entry_hash: idx
        for idx, entry in enumerate(whole_log.entries)
        if entry.entry_hash is not None
    }
    verified: list[VerifiedAnchor] = []
    for envelope in envelopes:
        matched = hash_to_index.get(envelope.digest)
        if matched is None:
            raise AnchorVerificationError(
                f"anchor commits to entry_hash {envelope.digest[:12]}..., which is not in this "
                "log: lines may have been truncated, edited, or the chain rebuilt"
            )
        if envelope.seq != matched:
            raise AnchorVerificationError(
                f"anchor seq {envelope.seq} does not match log position {matched} "
                f"for entry_hash {envelope.digest[:12]}..."
            )
        try:
            attested_at = verify_timestamp(envelope.digest, envelope.token)
        except AnchorError as exc:
            raise AnchorVerificationError(
                f"timestamp for {envelope.digest[:12]}... is not valid: {exc}"
            ) from exc
        verified.append(
            VerifiedAnchor(
                digest=envelope.digest,
                covers_through_index=matched,
                attested_at=attested_at,
            )
        )
    return tuple(verified)


def _score_decision_timing(
    verified: Sequence[VerifiedAnchor],
    indices: Sequence[int],
    opens: Sequence[datetime | None],
) -> tuple[int, int, int]:
    proven_before = 0
    anchored_after = 0
    unanchored = 0
    for file_idx, fill_open in zip(indices, opens, strict=True):
        if fill_open is None:
            continue
        proven_at = min(
            (a.attested_at for a in verified if a.covers_through_index >= file_idx),
            default=None,
        )
        if proven_at is None:
            unanchored += 1
        elif proven_at < fill_open:
            proven_before += 1
        else:
            anchored_after += 1
    return proven_before, anchored_after, unanchored


def _classify_anchor_status(
    *,
    has_verified: bool,
    scored_total: int,
    proven_before: int,
    anchored_after: int,
) -> AnchorStatus:
    if not has_verified:
        return AnchorStatus.UNANCHORED
    if scored_total == 0:
        return AnchorStatus.UNSCORED
    if proven_before == scored_total:
        return AnchorStatus.VERIFIED
    if proven_before > 0:
        return AnchorStatus.PARTIAL
    if anchored_after > 0:
        return AnchorStatus.AFTERWARDS
    return AnchorStatus.UNANCHORED


def verify_log_anchors(
    whole_log: DecisionLog,
    envelopes: Sequence[AnchorEnvelope],
    verify_timestamp: TimestampVerifier | None,
    *,
    selected_indices: Sequence[int] | None = None,
    fill_opens: Sequence[datetime | None] | None = None,
) -> AnchorVerification:
    """Verify every anchor in ``envelopes`` against ``whole_log``.

    When ``selected_indices`` and ``fill_opens`` are supplied, reports how many scored decisions
    were provably committed strictly before the open of the bar they are scored on. The signed
    time is whole seconds, so a stamp made 0.9 s after a boundary reads as the boundary itself and
    does not count as before it.
    """
    indices = (
        tuple(range(len(whole_log.entries)))
        if selected_indices is None
        else tuple(selected_indices)
    )
    opens = (None,) * len(indices) if fill_opens is None else tuple(fill_opens)
    if len(indices) != len(opens):
        raise ValueError("selected_indices and fill_opens must have identical lengths")
    scored_total = sum(1 for at in opens if at is not None)
    verified = _verify_envelopes(whole_log, envelopes, verify_timestamp)
    proven_before, anchored_after, unanchored = _score_decision_timing(verified, indices, opens)
    status = _classify_anchor_status(
        has_verified=bool(verified),
        scored_total=scored_total,
        proven_before=proven_before,
        anchored_after=anchored_after,
    )
    return AnchorVerification(
        status=status,
        anchors_total=len(envelopes),
        anchors_verified=len(verified),
        earliest_attested_at=min((a.attested_at for a in verified), default=None),
        scored_decisions=scored_total,
        decisions_proven_before_bar=proven_before,
        decisions_anchored_after_bar=anchored_after,
        decisions_unanchored=unanchored,
        verified_anchors=verified,
    )
