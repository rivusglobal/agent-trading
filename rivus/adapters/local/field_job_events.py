"""Shared structured telemetry event emitters for windowed field-ingestion adapter jobs.

Preserves each adapter job's own logger name, event name, and exact payload schema while
eliminating duplicated ``plan_event`` / ``done_event`` construction, logging, and event-list
appending across adapter ingestion jobs.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope

DEFAULT_SAMPLE_INSTRUMENT_LIMIT = 10


@dataclass(frozen=True)
class WindowEventTarget:
    """Shared telemetry target for one windowed adapter ingestion job execution."""

    logger: logging.Logger
    scope: FieldJobScope
    events: list[dict[str, object]] | None
    client: str | None = None


def emit_job_event(
    job_logger: logging.Logger,
    event_name: str,
    fields: Mapping[str, object],
    events: list[dict[str, object]] | None,
) -> dict[str, object]:
    """Log ``event_name`` with ``extra=record`` on ``job_logger`` and append to ``events``."""
    record: dict[str, object] = {"event": event_name, **fields}
    job_logger.info(event_name, extra=record)
    if events is not None:
        events.append(record)
    return record


def emit_window_plan_event(
    target: WindowEventTarget,
    event_name: str,
    *,
    target_instruments: Sequence[str] | None = None,
    extra_fields: Mapping[str, object] | None = None,
    sample_limit: int = DEFAULT_SAMPLE_INSTRUMENT_LIMIT,
) -> dict[str, object]:
    """Emit a windowed dry-run plan event with ``writes=0``."""
    fields: dict[str, object] = {}
    if target.client is not None:
        fields["client"] = target.client
    fields["start"] = target.scope.start.isoformat()
    fields["end"] = target.scope.end.isoformat()
    if target_instruments is not None:
        fields["targets"] = len(target_instruments)
        fields["sample_instruments"] = list(target_instruments[:sample_limit])
    if extra_fields is not None:
        fields.update(extra_fields)
    fields["writes"] = 0
    return emit_job_event(target.logger, event_name, fields, target.events)


def emit_window_done_event(
    target: WindowEventTarget,
    event_name: str,
    *,
    observations_written: int,
    targets: int | None = None,
    extra_fields: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Emit a windowed ingestion completion event."""
    fields: dict[str, object] = {}
    if target.client is not None:
        fields["client"] = target.client
    fields["start"] = target.scope.start.isoformat()
    fields["end"] = target.scope.end.isoformat()
    if targets is not None:
        fields["targets"] = targets
    if extra_fields is not None:
        fields.update(extra_fields)
    fields["observations_written"] = observations_written
    return emit_job_event(target.logger, event_name, fields, target.events)
