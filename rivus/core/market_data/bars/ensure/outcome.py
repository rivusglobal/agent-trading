"""What ``ensure`` reports per request: an ``Outcome`` with one ``OutcomeStatus``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from rivus.core.market_data.bar_stream.log_safe_exception import raw_exception_text
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.vendor_text import (
    blank_control_characters,
    clean_vendor_text,
    fetch_failure_kind,
    redact_vendor_text,
    transport_label,
)
from rivus.core.market_data.closure.constant import ENSURE_CONSECUTIVE_FETCH_FAILURE_LIMIT
from rivus.core.market_data.closure.types import FetchFailureKind, SkipCause


class OutcomeStatus(StrEnum):
    """``PRESENT``: stored already, nothing fetched. ``FETCHED``: fetched and stored by this call.
    ``EMPTY``: the source answered with nothing (a final answer; remembered when the dataset says
    so). ``NOT_YET``: the source cannot have it yet (an unfinished game, an input not produced):
    never remembered, asked again later. ``PARTIAL``: stored, but the stored span starts after the
    requested start (the source holds nothing earlier); ``detail`` names the stored span and the
    requested start, and the caller must not read it as the full window. ``DEFERRED``: another
    worker holds the fetch claim; nothing was fetched, ask again at ``resume_at``. ``FAILED``: a
    transport/API failure of this one unit, skipped by a caller that survives per-unit failures
    (standing order 13); never stored, never a negative result."""

    PRESENT = "present"
    FETCHED = "fetched"
    PARTIAL = "partial"
    EMPTY = "empty"
    NOT_YET = "not_yet"
    DEFERRED = "deferred"
    FAILED = "failed"


@dataclass(frozen=True)
class Outcome:
    """``version_id`` is set for PRESENT/FETCHED/PARTIAL. ``fetched_at`` is the stamp's fetch time;
    it is ``None`` only for a PRESENT object stored before stamps existed (version id then is its
    content hash). ``detail`` carries the cause of every status but PRESENT/FETCHED, and the stored
    span of PARTIAL. ``resume_at`` is set exactly for DEFERRED. ``skip_cause`` is the closed
    per-instrument cause a fetcher gives an EMPTY or FAILED unit that a caller surviving per-unit
    failures may skip; ``None`` when the fetcher names none."""

    request: BarEnsureRequest
    status: OutcomeStatus
    version_id: str | None
    fetched_at: datetime | None
    detail: str
    resume_at: datetime | None = None
    skip_cause: SkipCause | None = None
    # FAILED / PREWARM_GAP only: the unfilled ``(start, end)`` spans; the rest of the window is
    # stored.
    gap_windows: tuple[tuple[datetime, datetime], ...] = ()
    # FAILED / FETCH_FAILED only: why the fetch failed, shown on the skip reason and in logs.
    failure_kind: FetchFailureKind | None = None

    def __post_init__(self) -> None:
        if (self.status is OutcomeStatus.DEFERRED) != (self.resume_at is not None):
            raise ValueError(
                f"resume_at is set exactly for DEFERRED, got status={self.status.value} "
                f"resume_at={self.resume_at!r}"
            )
        if self.skip_cause is not None and self.status not in (
            OutcomeStatus.EMPTY,
            OutcomeStatus.FAILED,
        ):
            raise ValueError(f"skip_cause is set only for EMPTY or FAILED, got {self.status.value}")

    def describe(self) -> str:
        fetched = "unstamped" if self.fetched_at is None else self.fetched_at.isoformat()
        return (
            f"{self.request.describe()} status={self.status.value} fetched_at={fetched}: "
            f"{clean_vendor_text(self.detail)}"
        )


def fetch_failed_outcome(
    request: BarEnsureRequest, as_of: datetime, cause: BaseException
) -> Outcome:
    """FAILED / FETCH_FAILED: a transport or API failure of this one unit (skippable, never stored,
    never remembered as empty). The detail leads with the typed cause (exception type, HTTP
    status) and the redacted reason, then the request, so a length cap applied by a consumer never
    cuts off the class or the status."""
    detail = (
        f"{transport_label(cause)}: {redact_vendor_text(raw_exception_text(cause))} "
        f"(bar fetch failed {blank_control_characters(request.describe())})"
    )
    return Outcome(
        request,
        OutcomeStatus.FAILED,
        None,
        as_of,
        detail,
        skip_cause=SkipCause.FETCH_FAILED,
        failure_kind=fetch_failure_kind(cause),
    )


def circuit_open_outcome(request: BarEnsureRequest, as_of: datetime) -> Outcome:
    """FAILED / FETCH_FAILED for a unit not asked because the source just failed
    ``ENSURE_CONSECUTIVE_FETCH_FAILURE_LIMIT`` times in a row."""
    detail = f"circuit open after {ENSURE_CONSECUTIVE_FETCH_FAILURE_LIMIT} consecutive failures"
    return Outcome(
        request,
        OutcomeStatus.FAILED,
        None,
        as_of,
        detail,
        skip_cause=SkipCause.FETCH_FAILED,
        failure_kind=FetchFailureKind.VENUE_UNAVAILABLE,
    )
