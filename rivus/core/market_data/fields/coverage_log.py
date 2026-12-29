"""The field-coverage skips one :class:`DataContext` records while a strategy reads fields.

Each skipped read (an undeclared or unknown field, an uncovered instrument, a window that is
not warmed up) is counted exactly and kept as a bounded list of examples. The IC evaluator and
the engine read the log after the run's evaluation; a strategy never does.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Mapping, NotRequired, Sequence, TypedDict

MAX_EVENTS_PER_LOG = 500
MAX_EVENT_VALUE_CHARS = 128


class FieldCoverageReason(StrEnum):
    UNKNOWN_FIELD = "UNKNOWN_FIELD"
    UNDECLARED_FIELD = "UNDECLARED_FIELD"
    ZERO_FIELD_COVERAGE = "ZERO_FIELD_COVERAGE"
    PARTIAL_FIELD_COVERAGE_SKIP = "PARTIAL_FIELD_COVERAGE_SKIP"
    SPLIT_FACTOR_UNKNOWN = "SPLIT_FACTOR_UNKNOWN"


class FieldCoverageEvent(TypedDict):
    """One recorded skip, in the shape result rows store it; unset read dimensions are absent."""

    field_name: str
    instrument_id: str
    timestamp: str
    reason: str
    error_class: str
    lookback: NotRequired[int]
    window: NotRequired[int]
    grid: NotRequired[str]


@dataclass(frozen=True)
class FieldReadShape:
    """The read dimensions a field-coverage skip event records; ``None`` is not recorded."""

    lookback: int | None = None
    window: int | None = None
    grid: str | None = None


@dataclass(frozen=True)
class FieldSkip:
    """One skipped field read: what was read, why it was skipped, and the error that said so."""

    field_name: str
    instrument_id: str
    reason: FieldCoverageReason
    error_class: str
    shape: FieldReadShape


@dataclass(frozen=True)
class SkipRun:
    """Consecutive skips that differ only in instrument; ``skip.instrument_id`` is unused."""

    timestamp: datetime
    skip: FieldSkip
    instrument_ids: Sequence[str]


def bounded(value: str) -> str:
    if len(value) <= MAX_EVENT_VALUE_CHARS:
        return value
    return value[: MAX_EVENT_VALUE_CHARS - 3] + "..."


class FieldCoverageLog:
    """Mutable record of one context's skips: exact counts, capped examples."""

    def __init__(self) -> None:
        self._sampled: list[SkipRun] = []
        self._sampled_count = 0
        self._event_count = 0
        self._reason_counts: dict[FieldCoverageReason, int] = {}
        # (instrument_id, field_name, reason) -> skip count. Uncapped, unlike the sample: the
        # engine builds a fresh context per evaluation, so it holds one evaluation's distinct
        # keys and the run-level cap lives in ``StrategyFieldCoverageTally``.
        self._tally: dict[tuple[str, str, str], int] = {}
        self._untallied: list[SkipRun] = []

    def record(self, timestamp: datetime, skip: FieldSkip) -> None:
        self.record_run(SkipRun(timestamp, skip, (skip.instrument_id,)))

    def record_run(self, run: SkipRun) -> None:
        """Record every skip of ``run``; costs the sample cap at most, not the run's length."""
        count = len(run.instrument_ids)
        if not count:
            return
        reason = run.skip.reason
        self._event_count += count
        self._reason_counts[reason] = self._reason_counts.get(reason, 0) + count
        self._untallied.append(run)
        room = MAX_EVENTS_PER_LOG - self._sampled_count
        if room <= 0:
            return
        self._sampled.append(SkipRun(run.timestamp, run.skip, run.instrument_ids[:room]))
        self._sampled_count += min(count, room)

    def sampled_runs(self) -> Sequence[SkipRun]:
        """The first ``MAX_EVENTS_PER_LOG`` skips, unrendered (ids not yet ``bounded``)."""
        return self._sampled

    def events(self) -> list[FieldCoverageEvent]:
        return [
            _event(run, instrument) for run in self._sampled for instrument in run.instrument_ids
        ]

    def event_count(self) -> int:
        return self._event_count

    def tally(self) -> Mapping[tuple[str, str, str], int]:
        """Exact skip counts by (instrument_id, field_name, reason); the live mapping, no copy."""
        for run in self._untallied:
            field_name = bounded(run.skip.field_name)
            for instrument_id in run.instrument_ids:
                key = (bounded(instrument_id), field_name, run.skip.reason.value)
                self._tally[key] = self._tally.get(key, 0) + 1
        self._untallied.clear()
        return self._tally

    def reason_counts(self) -> dict[str, int]:
        return {reason.value: count for reason, count in self._reason_counts.items()}


def _event(run: SkipRun, instrument_id: str) -> FieldCoverageEvent:
    skip, shape = run.skip, run.skip.shape
    event: FieldCoverageEvent = {
        "field_name": bounded(skip.field_name),
        "instrument_id": bounded(instrument_id),
        "timestamp": run.timestamp.isoformat(),
        "reason": skip.reason.value,
        "error_class": bounded(skip.error_class),
    }
    if shape.lookback is not None:
        event["lookback"] = int(shape.lookback)
    if shape.window is not None:
        event["window"] = int(shape.window)
    if shape.grid is not None:
        event["grid"] = shape.grid
    return event
