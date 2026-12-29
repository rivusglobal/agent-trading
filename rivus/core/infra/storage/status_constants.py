"""Named constants for status strings used across the rivus package.

``JobStatus`` and ``CampaignStatus`` are the ONLY definitions of the lifecycle vocabularies and of
which members are terminal or live. ``parse`` is the one boundary function: it accepts a member or
its exact canonical spelling and raises on anything else, so a legacy spelling cannot enter the
system by being tolerated. Kept in a leaf module with no local imports beyond ``row_adapter`` so it
is safe to import from any module in the package without circular dependencies.
"""

from __future__ import annotations

from enum import Enum, StrEnum
from typing import Final

from rivus.core.infra.storage.row_adapter import stored_text


class JobStatus(StrEnum):
    """Lifecycle of a compute job, a backtest or an engine row."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"

    @classmethod
    def parse(cls, raw: object) -> JobStatus:
        """The member spelled ``raw``; raises ``ValueError`` for anything that is not one."""
        text = stored_text(raw)
        if text is None:
            raise ValueError(f"job status must be a string, got {raw!r}")
        try:
            return cls(str.strip(text))
        except ValueError:
            raise ValueError(f"unknown job status {raw!r}") from None

    @classmethod
    def terminal(cls) -> frozenset[JobStatus]:
        return _TERMINAL_JOB_STATUSES

    @classmethod
    def live(cls) -> frozenset[JobStatus]:
        return _LIVE_JOB_STATUSES

    def is_terminal(self) -> bool:
        return self in _TERMINAL_JOB_STATUSES

    def is_live(self) -> bool:
        return self in _LIVE_JOB_STATUSES


_TERMINAL_JOB_STATUSES: Final[frozenset[JobStatus]] = frozenset(
    {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.INTERRUPTED}
)
_LIVE_JOB_STATUSES: Final[frozenset[JobStatus]] = frozenset({JobStatus.QUEUED, JobStatus.RUNNING})

#: The terminal status of a backtest batch PARENT where 0 < successes < windows_declared (a
#: nonempty proper subset of windows failed/cancelled/interrupted). Never a child job row, never
#: the stateful coordinator, and not a ``JobStatus``: UI and MCP readers branch on this spelling.
COMPLETED_WITH_GAPS: Final[str] = "completed_with_gaps"

#: What a backtest row (a child job or a batch parent) can end in.
BACKTEST_TERMINAL_STATUSES: Final[frozenset[str]] = frozenset(
    {*_TERMINAL_JOB_STATUSES, COMPLETED_WITH_GAPS}
)


def backtest_status_is_terminal(status: object) -> bool:
    """True for a terminal job status or the gapped batch parent's ``completed_with_gaps``."""
    return status in BACKTEST_TERMINAL_STATUSES


class CampaignStatus(StrEnum):
    """Lifecycle of a research campaign row.

    ``QUEUED`` waits for a concurrency slot; ``SUSPENDED`` is a driver that left on purpose and
    carries the condition that wakes it (a quota resume time or a parked record); ``FAILED`` and
    ``STOPPED`` are terminal and resumable by their owner.
    """

    QUEUED = "queued"
    RUNNING = "running"
    SUSPENDED = "suspended"
    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"

    @classmethod
    def parse(cls, raw: object) -> CampaignStatus:
        """The member spelled ``raw``; raises ``ValueError`` for anything that is not one."""
        text = stored_text(raw)
        if text is None:
            raise ValueError(f"campaign status must be a string, got {raw!r}")
        try:
            return cls(str.strip(text))
        except ValueError:
            raise ValueError(f"unknown campaign status {raw!r}") from None

    @classmethod
    def terminal(cls) -> frozenset[CampaignStatus]:
        return _TERMINAL_CAMPAIGN_STATUSES

    @classmethod
    def live(cls) -> frozenset[CampaignStatus]:
        return _LIVE_CAMPAIGN_STATUSES

    def is_terminal(self) -> bool:
        return self in _TERMINAL_CAMPAIGN_STATUSES

    def is_live(self) -> bool:
        return self in _LIVE_CAMPAIGN_STATUSES


#: Row field holding who stopped a ``STOPPED`` campaign; ``OPERATOR`` is the one origin that is not
#: resumable by the owner (what the retired ``terminated`` status meant).
STOP_ORIGIN_FIELD: Final[str] = "stop_origin"


class StopOrigin(StrEnum):
    OWNER = "owner"
    CONVERSATION = "conversation"
    COST_CAP = "cost_cap"
    OPERATOR = "operator"


_TERMINAL_CAMPAIGN_STATUSES: Final[frozenset[CampaignStatus]] = frozenset(
    {CampaignStatus.COMPLETED, CampaignStatus.FAILED, CampaignStatus.STOPPED}
)
_LIVE_CAMPAIGN_STATUSES: Final[frozenset[CampaignStatus]] = frozenset(
    {CampaignStatus.QUEUED, CampaignStatus.RUNNING, CampaignStatus.SUSPENDED}
)

#: The two outcomes the agent-worker status callback accepts. ``STOPPED`` is terminal too, but only
#: a stop request writes it, never that callback.
AGENT_CALLBACK_CAMPAIGN_STATUSES: Final[frozenset[CampaignStatus]] = frozenset(
    {CampaignStatus.COMPLETED, CampaignStatus.FAILED}
)

# Statuses an eval job can end in without a result. ``completed`` is deliberately
# absent: an identical re-dispatch of a finished job still dedupes.
# Migration 083's index predicate inlines this set (an index cannot call Python);
# tests/rivus/test_oos_dispatch_key_claim_postgres.py pins the two together.
DEAD_EVAL_JOB_STATUSES: Final[frozenset[JobStatus]] = frozenset(
    {JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.INTERRUPTED}
)


class ContentType(str, Enum):
    """Values stored in the Postgres ``content_type`` attribute."""

    JSON = "json"
    TEXT = "text"


class JobType(str, Enum):
    """Compute-worker job type identifiers."""

    COMPUTE_IC = "compute_ic"


class PoolStatus(str, Enum):
    """Canonical pool_status values for alpha pool entries."""

    ACCEPTED = "accepted"
    REJECTED = "rejected"
    EVALUATING = "evaluating"
    FAULT = "fault"


class AlphaRowVerdict(StrEnum):
    """Stored verdicts of an alpha hypothesis row.

    Research-gate rejection reasons are ``NoIcEvidenceVerdict`` / ``AlphaRejectionReason``.
    ``PROMISING`` is IS-accepted and awaiting OOS admission; ``ACCEPTED`` is only on old rows.
    """

    PROMISING = "PROMISING"
    ACCEPTED = "ACCEPTED"
    ALPHA_ACCEPTED = "ALPHA_ACCEPTED"
    REJECTED = "REJECTED"
    REJECTED_OOS = "REJECTED_OOS"
    REJECTED_OOS_GATE_FAILED = "REJECTED_OOS_GATE_FAILED"
    REJECT_NO_METRICS = "REJECT_NO_METRICS"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    PENDING = "PENDING"
    EVALUATING = "EVALUATING"


#: Verdicts of a row that passed IS.
ACCEPTED_ROW_VERDICTS: Final[frozenset[str]] = frozenset(
    {AlphaRowVerdict.PROMISING, AlphaRowVerdict.ACCEPTED, AlphaRowVerdict.ALPHA_ACCEPTED}
)


class ChatJobKind(StrEnum):
    """``kind`` of a chat ``job`` card block."""

    MINING = "mining"
    TRAINING = "training"


def status_text(value: object) -> str:
    """The plain ``str`` of a status value (enum member or str), ``""`` otherwise.

    Compiled modules refuse an enum member where an exact ``str`` is needed. A text
    adapter, not a validator (``JobStatus.parse`` / ``CampaignStatus.parse`` are); it does
    not case-fold, since it builds storage keys.
    """
    text = stored_text(value)
    if text is None:
        return ""
    return str.strip(text)
