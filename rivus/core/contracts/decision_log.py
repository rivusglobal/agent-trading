"""Typed append-only agent decision-log contract and pure JSONL codec.

Decisions carry their exact ``decision_instant`` (UTC), ``instrument_id``, either a discrete
:class:`DecisionAction` or a signed ``Decimal`` ``target_weight`` in ``[-1, 1]``, plus provenance
metadata (``model_id``, ``prompt_hash``, ``run_id``, ``provenance``, and ``recorded_at``).

Forward-recording (:func:`stamp_forward_decision`) stamps ``DecisionProvenance.FORWARD_RECORDED``
and ``recorded_at`` at decision time. Retrospective entries (:func:`stamp_retrospective_decision`)
carry ``DecisionProvenance.UNVERIFIED`` because the engine cannot detect parametric look-ahead.
Local-filesystem JSONL persistence lives in ``rivus.adapters.local.storage.decision_log_store``.

A forward-recorded decision is visible from ``recorded_at``, never from its earlier
``decision_instant``.

Chained records (``schema_version == 2``, written by :class:`AppendOnlyDecisionLog`) include a
monotonic ``seq``, the previous record's ``prev_hash`` (``GENESIS_HASH`` for ``seq == 0``), and
``entry_hash`` (SHA-256 over the canonical record without ``entry_hash``). That makes edits,
deletions, insertions, and reordering detectable. Legacy unchained logs (``schema_version == 1``)
still load and are labelled as unchained/unproven.

A hash chain alone does not prove when lines were written (an author can rebuild the whole chain
afterwards). Proving pre-commitment time requires anchoring a chain ``entry_hash`` externally (see
``rivus.core.contracts.decision_log_anchor``).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from rivus.core.contracts.errors import CandidateContractTypeError
from rivus.core.contracts.informational_value import refuse_informational
from rivus.core.contracts.target_weight_domain import (
    STRUCTURAL_TARGET_WEIGHT_DOMAIN,
    is_target_weight_admitted,
)

DECISION_LOG_SCHEMA_VERSION: Final[int] = 1
CHAINED_DECISION_LOG_SCHEMA_VERSION: Final[int] = 2
GENESIS_HASH: Final[str] = "0" * 64
_HEX64: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_MAX_FORWARD_RECORDING_LAG: Final[timedelta] = timedelta(minutes=5)
# Hard ceiling: no caller setting can pass off older history as forward-recorded.
FORWARD_RECORDING_LAG_CEILING: Final[timedelta] = timedelta(days=1)


class DecisionAction(StrEnum):
    """Discrete trading decision when an agent emits an action instead of a target weight."""

    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"
    EXIT = "exit"


class DecisionProvenance(StrEnum):
    """Whether decisions were captured live at decision time or imported retrospectively."""

    FORWARD_RECORDED = "forward_recorded"
    UNVERIFIED = "unverified"


class HoldPolicy(StrEnum):
    """How a sparse decision log behaves between consecutive decision instants."""

    HOLD_UNTIL_NEXT_DECISION = "hold_until_next_decision"
    EXPIRE_AFTER_DURATION = "expire_after_duration"


class ChainStatus(StrEnum):
    """Tamper-evidence state of a decision log's hash chain."""

    INTACT = "intact"
    UNCHAINED = "unchained"
    TAMPERED = "tampered"


class DecisionLogError(ValueError):
    """Raised when a decision-log record, file, or recording request violates the contract."""


class TornDecisionLogError(DecisionLogError):
    """The file's last line has no newline: a write was cut off, or is still running."""


class TamperedDecisionLogError(DecisionLogError):
    """A chained decision log failed hash-chain verification."""

    def __init__(self, line_no: int, reason: str) -> None:
        self.line_no = line_no
        self.reason = reason
        super().__init__(f"line {line_no}: {reason}")


@dataclass(frozen=True)
class ChainReport:
    """Result of verifying a decision log's hash chain."""

    status: ChainStatus
    entries_checked: int
    head_hash: str | None
    error_line: int | None = None
    reason: str | None = None


class _DecisionRecordWireV1(BaseModel):
    """Strict Pydantic boundary model for one legacy unchained (v1) JSONL line."""

    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1]
    decision_instant: str
    instrument_id: str
    action: str | None
    target_weight: str | None
    model_id: str
    prompt_hash: str
    run_id: str
    provenance: str
    recorded_at: str | None


class _DecisionRecordWireV2(BaseModel):
    """Strict Pydantic boundary model for one hash-chained (v2) JSONL line."""

    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[2]
    decision_instant: str
    instrument_id: str
    action: str | None
    target_weight: str | None
    model_id: str
    prompt_hash: str
    run_id: str
    provenance: str
    recorded_at: str | None
    seq: int
    prev_hash: str
    entry_hash: str


_DECISION_RECORD_WIRE: Final[TypeAdapter[_DecisionRecordWireV1 | _DecisionRecordWireV2]] = (
    TypeAdapter(
        Annotated[
            _DecisionRecordWireV1 | _DecisionRecordWireV2,
            Field(discriminator="schema_version"),
        ]
    )
)


def hash_prompt(prompt: str) -> str:
    """Return the canonical SHA-256 hex digest of a UTF-8 prompt string."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def require_utc_datetime(value: datetime, field_name: str) -> datetime:
    """Validate that ``value`` is a timezone-aware datetime and normalize it to UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise DecisionLogError(f"{field_name} must be timezone-aware, got naive {value!r}")
    return value.astimezone(timezone.utc)


def _require_non_empty_str(value: str, field_name: str) -> str:
    if not value.strip():
        raise DecisionLogError(f"{field_name} must be non-empty")
    return value


def require_recording_lag(value: timedelta, field_name: str) -> timedelta:
    """Validate a ``max_recording_lag`` setting."""
    if not timedelta(0) <= value <= FORWARD_RECORDING_LAG_CEILING:
        raise DecisionLogError(
            f"{field_name} must be a non-negative timedelta of at most "
            f"{FORWARD_RECORDING_LAG_CEILING}, got {value!r}"
        )
    return value


def _validate_identity_fields(
    owner: str, instrument_id: str, model_id: str, prompt_hash: str, run_id: str
) -> None:
    _require_non_empty_str(instrument_id, f"{owner}.instrument_id")
    _require_non_empty_str(model_id, f"{owner}.model_id")
    _require_non_empty_str(prompt_hash, f"{owner}.prompt_hash")
    _require_non_empty_str(run_id, f"{owner}.run_id")


def _validate_action_or_weight(
    owner: str, action: DecisionAction | None, target_weight: Decimal | None
) -> None:
    if (action is None) == (target_weight is None):
        raise DecisionLogError(f"{owner} must set exactly one of action or target_weight")
    if target_weight is not None:
        refuse_informational(owner, target_weight=target_weight)
        if type(target_weight) is not Decimal:
            raise CandidateContractTypeError(
                f"{owner}.target_weight must be Decimal, got {type(target_weight).__name__}"
            )
        if target_weight.is_nan() or not target_weight.is_finite():
            raise DecisionLogError(f"{owner}.target_weight must be finite, got {target_weight!r}")
        if not is_target_weight_admitted(STRUCTURAL_TARGET_WEIGHT_DOMAIN, target_weight):
            raise DecisionLogError(
                f"{owner}.target_weight must lie in [-1, 1], got {target_weight!r}"
            )


@dataclass(frozen=True)
class AgentDecision:
    """Adapter-facing payload for one agent decision before timestamp/provenance stamping."""

    instrument_id: str
    model_id: str
    prompt_hash: str
    run_id: str
    action: DecisionAction | None = None
    target_weight: Decimal | None = None

    def __post_init__(self) -> None:
        _validate_identity_fields(
            "AgentDecision",
            self.instrument_id,
            self.model_id,
            self.prompt_hash,
            self.run_id,
        )
        _validate_action_or_weight("AgentDecision", self.action, self.target_weight)


def _validate_chain_fields(
    owner: str,
    seq: int | None,
    prev_hash: str | None,
    entry_hash: str | None,
) -> None:
    present = (seq is not None, prev_hash is not None, entry_hash is not None)
    if not any(present):
        return
    if not all(present):
        raise DecisionLogError(f"{owner} must set all or none of seq, prev_hash, and entry_hash")
    if type(seq) is not int or seq < 0:
        raise DecisionLogError(f"{owner}.seq must be a non-negative int, got {seq!r}")
    if prev_hash is None or not _HEX64.fullmatch(prev_hash):
        raise DecisionLogError(f"{owner}.prev_hash must be 64 lowercase hex chars")
    if entry_hash is None or not _HEX64.fullmatch(entry_hash):
        raise DecisionLogError(f"{owner}.entry_hash must be 64 lowercase hex chars")


@dataclass(frozen=True)
class DecisionRecord:
    """One immutable agent decision at an exact UTC decision instant."""

    decision_instant: datetime
    instrument_id: str
    model_id: str
    prompt_hash: str
    run_id: str
    action: DecisionAction | None = None
    target_weight: Decimal | None = None
    provenance: DecisionProvenance = DecisionProvenance.UNVERIFIED
    recorded_at: datetime | None = None
    seq: int | None = None
    prev_hash: str | None = None
    entry_hash: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "decision_instant",
            require_utc_datetime(self.decision_instant, "DecisionRecord.decision_instant"),
        )
        _validate_identity_fields(
            "DecisionRecord",
            self.instrument_id,
            self.model_id,
            self.prompt_hash,
            self.run_id,
        )
        _validate_action_or_weight("DecisionRecord", self.action, self.target_weight)
        _validate_chain_fields("DecisionRecord", self.seq, self.prev_hash, self.entry_hash)
        if self.recorded_at is not None:
            normalized_recorded = require_utc_datetime(
                self.recorded_at, "DecisionRecord.recorded_at"
            )
            object.__setattr__(self, "recorded_at", normalized_recorded)
        if self.provenance is DecisionProvenance.FORWARD_RECORDED:
            if self.recorded_at is None:
                raise DecisionLogError("FORWARD_RECORDED DecisionRecord must carry recorded_at")
            if self.recorded_at < self.decision_instant:
                raise DecisionLogError(
                    "FORWARD_RECORDED DecisionRecord recorded_at cannot precede decision_instant: "
                    f"recorded_at={self.recorded_at.isoformat()} "
                    f"decision_instant={self.decision_instant.isoformat()}"
                )
            if self.recorded_at - self.decision_instant > FORWARD_RECORDING_LAG_CEILING:
                raise DecisionLogError(
                    "FORWARD_RECORDED DecisionRecord recorded_at is more than "
                    f"{FORWARD_RECORDING_LAG_CEILING} after decision_instant; "
                    "label it unverified (append_retrospective)"
                )

    @property
    def visible_from(self) -> datetime:
        """First instant replay may see this decision."""
        if self.provenance is DecisionProvenance.FORWARD_RECORDED and self.recorded_at is not None:
            return self.recorded_at
        return self.decision_instant

    @property
    def is_chained(self) -> bool:
        """True when this record carries v2 hash-chain fields."""
        return self.entry_hash is not None


def _base_payload(record: DecisionRecord) -> dict[str, object]:
    return {
        "decision_instant": record.decision_instant.isoformat(),
        "instrument_id": record.instrument_id,
        "action": None if record.action is None else record.action.value,
        "target_weight": None if record.target_weight is None else str(record.target_weight),
        "model_id": record.model_id,
        "prompt_hash": record.prompt_hash,
        "run_id": record.run_id,
        "provenance": record.provenance.value,
        "recorded_at": None if record.recorded_at is None else record.recorded_at.isoformat(),
    }


def compute_entry_hash(
    record: DecisionRecord,
    *,
    seq: int | None = None,
    prev_hash: str | None = None,
) -> str:
    """Compute the canonical SHA-256 ``entry_hash`` for a chained (v2) :class:`DecisionRecord`."""
    resolved_seq = record.seq if seq is None else seq
    resolved_prev = record.prev_hash if prev_hash is None else prev_hash
    if type(resolved_seq) is not int or resolved_seq < 0:
        raise DecisionLogError(f"seq must be a non-negative int, got {resolved_seq!r}")
    if resolved_prev is None or not _HEX64.fullmatch(resolved_prev):
        raise DecisionLogError("prev_hash must be 64 lowercase hex chars")
    payload = {
        **_base_payload(record),
        "schema_version": CHAINED_DECISION_LOG_SCHEMA_VERSION,
        "seq": resolved_seq,
        "prev_hash": resolved_prev,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def chain_decision_record(
    record: DecisionRecord,
    *,
    seq: int,
    prev_hash: str,
) -> DecisionRecord:
    """Return a chained (v2) copy of ``record`` linked to ``prev_hash`` at ``seq``."""
    entry_hash = compute_entry_hash(record, seq=seq, prev_hash=prev_hash)
    return replace(record, seq=seq, prev_hash=prev_hash, entry_hash=entry_hash)


def serialize_decision_record(record: DecisionRecord) -> str:
    """Serialize one :class:`DecisionRecord` to a canonical single-line JSONL payload."""
    if record.is_chained:
        payload = {
            **_base_payload(record),
            "schema_version": CHAINED_DECISION_LOG_SCHEMA_VERSION,
            "seq": record.seq,
            "prev_hash": record.prev_hash,
            "entry_hash": record.entry_hash,
        }
    else:
        payload = {
            **_base_payload(record),
            "schema_version": DECISION_LOG_SCHEMA_VERSION,
        }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def verify_decision_log_chain(entries: Sequence[DecisionRecord]) -> ChainReport:
    """Verify hash-chain continuity and per-record integrity over ``entries``."""
    if not entries:
        return ChainReport(status=ChainStatus.UNCHAINED, entries_checked=0, head_hash=None)
    chained_flags = [entry.is_chained for entry in entries]
    if not any(chained_flags):
        return ChainReport(
            status=ChainStatus.UNCHAINED, entries_checked=len(entries), head_hash=None
        )
    if not all(chained_flags):
        first_kind = chained_flags[0]
        bad_idx = next(i for i, flag in enumerate(chained_flags) if flag != first_kind)
        return ChainReport(
            status=ChainStatus.TAMPERED,
            entries_checked=bad_idx,
            head_hash=None,
            error_line=bad_idx + 1,
            reason="mixed chained (v2) and unchained (v1) records in the same log",
        )
    expected_prev = GENESIS_HASH
    for idx, entry in enumerate(entries):
        line_no = idx + 1
        if idx == 0 and (entry.seq != 0 or entry.prev_hash != GENESIS_HASH):
            return ChainReport(
                status=ChainStatus.TAMPERED,
                entries_checked=0,
                head_hash=None,
                error_line=line_no,
                reason=(
                    f"leading record(s) deleted or reordered "
                    f"(expected seq 0 with genesis prev_hash, got seq {entry.seq})"
                ),
            )
        if entry.seq != idx or entry.prev_hash != expected_prev:
            if entry.seq is not None and entry.seq > idx and entry.prev_hash != expected_prev:
                detail = (
                    f"record(s) deleted or reordered before this line "
                    f"(expected seq {idx}, got seq {entry.seq}; "
                    f"prev_hash does not match line {idx})"
                )
            else:
                detail = (
                    f"chain link broken (expected seq {idx}, got seq {entry.seq}; "
                    f"prev_hash does not match line {idx}) — record deleted, inserted, or reordered"
                )
            return ChainReport(
                status=ChainStatus.TAMPERED,
                entries_checked=idx,
                head_hash=None,
                error_line=line_no,
                reason=detail,
            )
        expected_hash = compute_entry_hash(entry)
        if entry.entry_hash != expected_hash:
            return ChainReport(
                status=ChainStatus.TAMPERED,
                entries_checked=idx,
                head_hash=None,
                error_line=line_no,
                reason="record contents do not match entry_hash (line was edited)",
            )
        expected_prev = expected_hash
    return ChainReport(
        status=ChainStatus.INTACT,
        entries_checked=len(entries),
        head_hash=entries[-1].entry_hash,
    )


def _parse_iso_utc(raw: str, field_name: str, line_no: int) -> datetime:
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise DecisionLogError(f"line {line_no}: invalid {field_name} {raw!r}") from exc
    return require_utc_datetime(parsed, f"line {line_no}: {field_name}")


def _parse_decimal(raw: str | None, line_no: int) -> Decimal | None:
    if raw is None:
        return None
    try:
        return Decimal(raw)
    except InvalidOperation as exc:
        raise DecisionLogError(f"line {line_no}: invalid target_weight {raw!r}") from exc


def _parse_action(raw: str | None, line_no: int) -> DecisionAction | None:
    if raw is None:
        return None
    try:
        return DecisionAction(raw)
    except ValueError as exc:
        raise DecisionLogError(f"line {line_no}: unknown action {raw!r}") from exc


def _parse_provenance(raw: str, line_no: int) -> DecisionProvenance:
    try:
        return DecisionProvenance(raw)
    except ValueError as exc:
        raise DecisionLogError(f"line {line_no}: unknown provenance {raw!r}") from exc


def parse_decision_record(line: str, line_no: int = 1) -> DecisionRecord:
    """Parse and strictly validate one JSONL decision-log line."""
    if not line.strip():
        raise DecisionLogError(f"line {line_no}: empty line in decision log")
    try:
        wire = _DECISION_RECORD_WIRE.validate_json(line)
    except ValidationError as exc:
        raise DecisionLogError(f"line {line_no}: invalid decision-log JSON record: {exc}") from exc
    recorded_at = (
        None
        if wire.recorded_at is None
        else _parse_iso_utc(wire.recorded_at, "recorded_at", line_no)
    )
    seq = wire.seq if isinstance(wire, _DecisionRecordWireV2) else None
    prev_hash = wire.prev_hash if isinstance(wire, _DecisionRecordWireV2) else None
    entry_hash = wire.entry_hash if isinstance(wire, _DecisionRecordWireV2) else None
    return DecisionRecord(
        decision_instant=_parse_iso_utc(wire.decision_instant, "decision_instant", line_no),
        instrument_id=wire.instrument_id,
        model_id=wire.model_id,
        prompt_hash=wire.prompt_hash,
        run_id=wire.run_id,
        action=_parse_action(wire.action, line_no),
        target_weight=_parse_decimal(wire.target_weight, line_no),
        provenance=_parse_provenance(wire.provenance, line_no),
        recorded_at=recorded_at,
        seq=seq,
        prev_hash=prev_hash,
        entry_hash=entry_hash,
    )


def stamp_forward_decision(
    decision: AgentDecision,
    *,
    recorded_at: datetime,
    decision_instant: datetime | None = None,
    max_recording_lag: timedelta = DEFAULT_MAX_FORWARD_RECORDING_LAG,
) -> DecisionRecord:
    """Stamp a live decision with ``FORWARD_RECORDED`` provenance and bounded recording lag."""
    require_recording_lag(max_recording_lag, "max_recording_lag")
    stamped_at = require_utc_datetime(recorded_at, "recorded_at")
    instant = (
        stamped_at
        if decision_instant is None
        else require_utc_datetime(decision_instant, "decision_instant")
    )
    if instant > stamped_at:
        raise DecisionLogError(
            "forward-recorded decision_instant cannot be ahead of recorder clock: "
            f"decision_instant={instant.isoformat()} clock={stamped_at.isoformat()}"
        )
    if stamped_at - instant > max_recording_lag:
        raise DecisionLogError(
            "decision_instant lags recorder clock beyond max_recording_lag "
            f"({stamped_at - instant} > {max_recording_lag}); use "
            "append_retrospective for historical logs (labelled unverified)"
        )
    return DecisionRecord(
        decision_instant=instant,
        instrument_id=decision.instrument_id,
        model_id=decision.model_id,
        prompt_hash=decision.prompt_hash,
        run_id=decision.run_id,
        action=decision.action,
        target_weight=decision.target_weight,
        provenance=DecisionProvenance.FORWARD_RECORDED,
        recorded_at=stamped_at,
    )


def stamp_retrospective_decision(
    decision: AgentDecision,
    *,
    decision_instant: datetime,
) -> DecisionRecord:
    """Stamp a retrospective decision explicitly labelled ``UNVERIFIED``."""
    return DecisionRecord(
        decision_instant=decision_instant,
        instrument_id=decision.instrument_id,
        model_id=decision.model_id,
        prompt_hash=decision.prompt_hash,
        run_id=decision.run_id,
        action=decision.action,
        target_weight=decision.target_weight,
        provenance=DecisionProvenance.UNVERIFIED,
        recorded_at=None,
    )


def split_jsonl_lines(text: str) -> list[str]:
    """Split JSONL text on LF / CRLF only, preserving Unicode line separators inside strings."""
    if not text:
        return []
    if text.endswith("\r\n"):
        text = text[:-2]
    elif text.endswith("\n"):
        text = text[:-1]
    return [line[:-1] if line.endswith("\r") else line for line in text.split("\n")]


@dataclass(frozen=True)
class DecisionLog:
    """Immutable snapshot of an append-only decision log."""

    entries: tuple[DecisionRecord, ...]

    @property
    def provenance(self) -> DecisionProvenance:
        """``FORWARD_RECORDED`` iff non-empty and every entry was forward-recorded."""
        if self.entries and all(
            entry.provenance is DecisionProvenance.FORWARD_RECORDED for entry in self.entries
        ):
            return DecisionProvenance.FORWARD_RECORDED
        return DecisionProvenance.UNVERIFIED

    @property
    def is_verified_forward(self) -> bool:
        """True only when every entry in a non-empty log was forward-recorded."""
        return self.provenance is DecisionProvenance.FORWARD_RECORDED

    @property
    def run_ids(self) -> tuple[str, ...]:
        """Sorted distinct ``run_id`` values present in this log."""
        return tuple(sorted({entry.run_id for entry in self.entries}))

    @property
    def instruments(self) -> tuple[str, ...]:
        """Sorted distinct ``instrument_id`` values present in this log."""
        return tuple(sorted({entry.instrument_id for entry in self.entries}))

    def visible_as_of(self, as_of: datetime) -> tuple[DecisionRecord, ...]:
        """Return every entry whose ``visible_from <= as_of`` (strict AS_OF cut)."""
        cut = require_utc_datetime(as_of, "as_of")
        return tuple(entry for entry in self.entries if entry.visible_from <= cut)

    @property
    def chain_status(self) -> ChainStatus:
        """Hash-chain verification status across ``entries``."""
        return verify_decision_log_chain(self.entries).status

    @property
    def chain_head(self) -> str | None:
        """``entry_hash`` of the last record when the log is hash-chained, else ``None``."""
        if not self.entries or not self.entries[-1].is_chained:
            return None
        return self.entries[-1].entry_hash

    @classmethod
    def from_jsonl_text(cls, text: str) -> DecisionLog:
        """Parse, strictly validate, and verify hash-chain integrity of JSONL text."""
        text = text.removeprefix("\ufeff")
        if not text:
            return cls(entries=())
        entries = tuple(
            parse_decision_record(line, line_no)
            for line_no, line in enumerate(split_jsonl_lines(text), start=1)
        )
        report = verify_decision_log_chain(entries)
        if report.status is ChainStatus.TAMPERED:
            raise TamperedDecisionLogError(
                report.error_line or 1, report.reason or "hash chain broken"
            )
        return cls(entries=entries)
