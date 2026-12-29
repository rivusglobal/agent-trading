"""Local-filesystem append-only JSONL persistence for :class:`DecisionLog`.

Every record written by :class:`AppendOnlyDecisionLog` is hash-chained (``schema_version == 2``)
to the previous line so later edits, deletions, or reordering break verification. A hash chain
alone does not prove when lines were written; anchor the chain head externally to prove
pre-commitment time.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import BinaryIO

from rivus.core.contracts.decision_log import (
    DEFAULT_MAX_FORWARD_RECORDING_LAG,
    GENESIS_HASH,
    AgentDecision,
    DecisionLog,
    DecisionLogError,
    DecisionRecord,
    TamperedDecisionLogError,
    TornDecisionLogError,
    chain_decision_record,
    compute_entry_hash,
    parse_decision_record,
    require_recording_lag,
    require_utc_datetime,
    serialize_decision_record,
    stamp_forward_decision,
    stamp_retrospective_decision,
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _split_torn_line(data: bytes) -> tuple[bytes, str | None]:
    """``data`` as (lines to parse, cut-off last line). Only an unterminated last line that is
    not JSON was cut off: a cut-off object never parses. Anything else gets the strict parser."""
    if not data or data.endswith(b"\n"):
        return data, None
    head, newline, tail = data.rpartition(b"\n")
    last = tail.decode("utf-8-sig", errors="replace")
    try:
        json.loads(last)
    except json.JSONDecodeError:
        return head + newline, last
    return data, None


def _read_last_line(handle: BinaryIO, size: int) -> tuple[str, int]:
    """Read the last complete line from a file ending in ``\\n`` and its 1-based line number."""
    chunk = 4096
    pos = max(0, size - 1)  # skip the final newline
    tail = b""
    while pos > 0:
        read_start = max(0, pos - chunk)
        handle.seek(read_start)
        piece = handle.read(pos - read_start)
        nl = piece.rfind(b"\n")
        if nl != -1:
            tail = piece[nl + 1 :] + tail
            break
        tail = piece + tail
        pos = read_start
    handle.seek(0)
    line_no = handle.read(size).count(b"\n")
    return tail.decode("utf-8-sig"), line_no


def _next_chain_link(handle: BinaryIO, path: Path) -> tuple[int, str]:
    size = handle.seek(0, os.SEEK_END)
    if size == 0:
        return 0, GENESIS_HASH
    handle.seek(-1, os.SEEK_END)
    if handle.read(1) != b"\n":
        line_no = path.read_bytes().count(b"\n") + 1
        raise TornDecisionLogError(
            f"{path}: line {line_no} has no newline, so an appended record "
            "would join it. Nothing was written; finish or remove that line first."
        )
    last_raw, line_no = _read_last_line(handle, size)
    last = parse_decision_record(last_raw, line_no)
    if not last.is_chained or last.seq is None or last.entry_hash is None:
        raise DecisionLogError(
            f"{path}: cannot append hash-chained (v2) records to a legacy unchained (v1) log; "
            "start a new log file"
        )
    if last.entry_hash != compute_entry_hash(last):
        raise TamperedDecisionLogError(
            line_no, "record contents do not match entry_hash (line was edited)"
        )
    return last.seq + 1, last.entry_hash


def read_decision_log_jsonl(path: Path) -> DecisionLog:
    """Read and strictly validate a JSONL decision-log file from local disk."""
    readable, torn = _split_torn_line(path.read_bytes())
    if torn is not None:
        line_no = readable.count(b"\n") + 1
        raise TornDecisionLogError(
            f"{path}: line {line_no} is half-written ({torn!r}). "
            "AppendOnlyDecisionLog.read_complete_lines() reads the lines before it."
        )
    return DecisionLog.from_jsonl_text(readable.decode("utf-8-sig"))


@dataclass(frozen=True)
class AppendOnlyDecisionLog:
    """Append-only JSONL writer/reader with forward-recording and retrospective modes."""

    path: Path
    clock: Callable[[], datetime] = _utc_now
    max_recording_lag: timedelta = DEFAULT_MAX_FORWARD_RECORDING_LAG

    def __post_init__(self) -> None:
        require_recording_lag(self.max_recording_lag, "AppendOnlyDecisionLog.max_recording_lag")

    def record_forward(
        self,
        decision: AgentDecision,
        *,
        decision_instant: datetime | None = None,
    ) -> DecisionRecord:
        """Record a live decision at decision time, stamping ``FORWARD_RECORDED``."""
        recorded_at = require_utc_datetime(self.clock(), "AppendOnlyDecisionLog.clock()")
        record = stamp_forward_decision(
            decision,
            recorded_at=recorded_at,
            decision_instant=decision_instant,
            max_recording_lag=self.max_recording_lag,
        )
        return self._append_record(record)

    def append_retrospective(
        self,
        decision: AgentDecision,
        *,
        decision_instant: datetime,
    ) -> DecisionRecord:
        """Append a retrospective decision explicitly labelled ``UNVERIFIED``."""
        record = stamp_retrospective_decision(decision, decision_instant=decision_instant)
        return self._append_record(record)

    def append(self, record: DecisionRecord) -> DecisionRecord:
        """Append an already-validated :class:`DecisionRecord` without modifying prior lines.

        An ``OSError`` does not mean the record is absent (the flush may have succeeded):
        re-read the log before retrying.
        """
        return self._append_record(record)

    def read(self) -> DecisionLog:
        """Read the full decision log from disk (empty log when the file does not yet exist)."""
        if not self.path.exists():
            return DecisionLog(entries=())
        return read_decision_log_jsonl(self.path)

    def read_complete_lines(self) -> tuple[DecisionLog, str | None]:
        """The log without a half-written last line, and that line (``None`` when there is
        none) so the caller sees what was left out. Every other line is still validated."""
        if not self.path.exists():
            return DecisionLog(entries=()), None
        readable, torn = _split_torn_line(self.path.read_bytes())
        return DecisionLog.from_jsonl_text(readable.decode("utf-8-sig")), torn

    def _append_record(self, record: DecisionRecord) -> DecisionRecord:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as handle:
            next_seq, next_prev = _next_chain_link(handle, self.path)
            if record.is_chained:
                if record.seq != next_seq or record.prev_hash != next_prev:
                    raise TamperedDecisionLogError(
                        next_seq + 1,
                        f"pre-chained record does not link to log tail "
                        f"(expected seq {next_seq} and prev_hash {next_prev[:12]}...)",
                    )
                if record.entry_hash != compute_entry_hash(record):
                    raise TamperedDecisionLogError(
                        next_seq + 1,
                        "pre-chained record contents do not match entry_hash",
                    )
                chained = record
            else:
                chained = chain_decision_record(record, seq=next_seq, prev_hash=next_prev)
            line = serialize_decision_record(chained) + "\n"
            handle.seek(0, os.SEEK_END)
            handle.write(line.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        return chained
