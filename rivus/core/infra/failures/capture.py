"""``rivus.core.infra.failures.closed.capture_failure`` bound to the egress redaction policy.

A handler that must PERSIST a failure record (a terminal row, a failure message) cannot use
``fail_closed``: its ``otherwise`` sees only the exception type. It uses this instead and builds
the record from the :class:`~rivus.core.infra.failures.types.FailureRecord` envelope:

* ``summary`` is the exception message through the egress redaction boundary
  (``redact_job_error_text`` then ``redact_and_cap_log_tail``), never raw ``str(exc)``;
* ``detail`` is the site's own PURE projection of the exception (a classification such as
  :func:`rivus.application.infra.database.connection.is_connection_lost`, or a typed redacted
  record shape),
  evaluated inside the one broad handler so the exception object never reaches site code;
* no traceback and no ``__cause__`` is carried, and only an ``Exception`` is captured: every other
  ``BaseException`` (``KeyboardInterrupt``, ``SystemExit``, ``CancelledError``) propagates.

``propagate`` names the defect types that must surface unchanged instead of being captured.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Awaitable, Callable, Mapping
from typing import TypeVar

from rivus.core.infra.failures.caught_exception_log import (
    log_caught_exception,
    log_exception_type_only,
)
from rivus.core.infra.failures.closed import capture_failure as _capture_failure
from rivus.core.infra.failures.closed import capture_failure_async as _capture_failure_async
from rivus.core.infra.failures.constant import FAILURE_SUMMARY_MAX_CHARS
from rivus.core.infra.failures.egress_redaction import (
    redact_and_cap_log_tail,
    redact_job_error_text,
)
from rivus.core.infra.failures.lens import FailureLens, no_emit
from rivus.core.infra.failures.types import FailureRecord
from rivus.core.market_data.bar_stream.log_safe_exception import (
    raw_exception_text,
    render_exception_for_log,
)
from rivus.core.market_data.errors.code import stored_class_name

T = TypeVar("T")
P = TypeVar("P")


def redacted_failure_summary(exc: BaseException) -> str:
    """The message of ``exc`` after egress redaction, capped; never the raw text."""
    return redact_and_cap_log_tail(
        redact_job_error_text(raw_exception_text(exc)), FAILURE_SUMMARY_MAX_CHARS
    )


def persisted_failure_line(exc: BaseException) -> str:
    """``project`` for a site whose persisted record keeps the unredacted ``Type: message`` line."""
    return f"{stored_class_name(exc)}: {raw_exception_text(exc)}"


def no_detail(_exc: BaseException) -> None:
    """``project`` for a site that needs only the summary."""
    return None


def log_emitter(
    log: logging.Logger, event: str, fields: Mapping[str, object], level: int
) -> Callable[[BaseException], None]:
    """``emit`` for a site that logs ``event`` through the redaction boundary and nothing else."""

    def _log(exc: BaseException) -> None:
        log_caught_exception(log, event, exc, level=level, **fields)

    return _log


def log_failure(
    site: str, attempt: Callable[[], object], emit: Callable[[BaseException], None]
) -> FailureRecord[None] | None:
    """Run ``attempt`` and discard its value; a failure is logged through ``emit`` and returned."""

    def _run() -> None:
        attempt()

    return failure_of(site, _run, project=no_detail, emit=emit)


async def log_failure_async(
    site: str, attempt: Callable[[], Awaitable[object]], emit: Callable[[BaseException], None]
) -> FailureRecord[None] | None:
    """Async twin of :func:`log_failure`."""

    async def _run() -> None:
        await attempt()

    return await failure_of_async(site, _run, project=no_detail, emit=emit)


def log_failure_value(
    site: str,
    attempt: Callable[[], T],
    emit: Callable[[BaseException], None],
    propagate: tuple[type[BaseException], ...] = (),
) -> T | None:
    """``attempt()``, or ``None`` after logging its failure through ``emit``."""

    def _try() -> T | None:
        return attempt()

    return _capture_failure(
        site,
        _try,
        lens=FailureLens(redacted_failure_summary, no_detail, emit, propagate),
        otherwise=_no_value,
    )


def _no_value(_record: FailureRecord[None]) -> None:
    return None


def type_only_emitter(
    log: logging.Logger, event: str, fields: Mapping[str, object]
) -> Callable[[BaseException], None]:
    """``emit`` for a site whose exception text may name data no redaction knows (a recipient)."""

    def _log(exc: BaseException) -> None:
        log_exception_type_only(log, event, exc, **fields)

    return _log


async def log_failure_value_async(
    site: str, attempt: Callable[[], Awaitable[T]], emit: Callable[[BaseException], None]
) -> T | None:
    """Async twin of :func:`log_failure_value`."""

    async def _try() -> T | None:
        return await attempt()

    return await _capture_failure_async(
        site,
        _try,
        lens=FailureLens(redacted_failure_summary, no_detail, emit),
        otherwise=_no_value,
    )


def emit_to_stderr(exc: BaseException) -> None:
    """Write the escaped traceback chain to stderr (the job log / the Batch task output)."""
    sys.stderr.write(render_exception_for_log(exc))


def capture_failure(
    site: str,
    attempt: Callable[[], T],
    *,
    project: Callable[[BaseException], P],
    emit: Callable[[BaseException], None] = no_emit,
    otherwise: Callable[[FailureRecord[P]], T],
) -> T:
    """``attempt()``; on a failure return ``otherwise(record)`` (see module docstring)."""
    return _capture_failure(
        site,
        attempt,
        lens=FailureLens(redacted_failure_summary, project, emit),
        otherwise=otherwise,
    )


async def capture_failure_async(
    site: str,
    attempt: Callable[[], Awaitable[T]],
    *,
    project: Callable[[BaseException], P],
    emit: Callable[[BaseException], None] = no_emit,
    otherwise: Callable[[FailureRecord[P]], T],
) -> T:
    """Async twin of :func:`capture_failure`."""
    return await _capture_failure_async(
        site,
        attempt,
        lens=FailureLens(redacted_failure_summary, project, emit),
        otherwise=otherwise,
    )


def failure_of(
    site: str,
    attempt: Callable[[], None],
    *,
    project: Callable[[BaseException], P],
    emit: Callable[[BaseException], None] = no_emit,
    propagate: tuple[type[BaseException], ...] = (),
) -> FailureRecord[P] | None:
    """Run ``attempt``; ``None`` when it completed, else the failure record."""
    return _capture_failure(
        site,
        attempt,
        lens=FailureLens(redacted_failure_summary, project, emit, propagate),
        otherwise=_the_record,
    )


async def failure_of_async(
    site: str,
    attempt: Callable[[], Awaitable[None]],
    *,
    project: Callable[[BaseException], P],
    emit: Callable[[BaseException], None] = no_emit,
    propagate: tuple[type[BaseException], ...] = (),
) -> FailureRecord[P] | None:
    """Async twin of :func:`failure_of`."""
    return await _capture_failure_async(
        site,
        attempt,
        lens=FailureLens(redacted_failure_summary, project, emit, propagate),
        otherwise=_the_record,
    )


def _the_record(record: FailureRecord[P]) -> FailureRecord[P] | None:
    return record


def classify_as(types: tuple[type[BaseException], ...]) -> Callable[[BaseException], bool]:
    """``project`` for a bounded classification: ``True`` when the failure is one of ``types``."""

    def _is_one_of(exc: BaseException) -> bool:
        return issubclass(type(exc), types)

    return _is_one_of


def failure_of_with_signals(
    site: str,
    attempt: Callable[[], None],
    *,
    project: Callable[[BaseException], P],
    emit: Callable[[BaseException], None] = no_emit,
    propagate: tuple[type[BaseException], ...] = (),
) -> FailureRecord[P] | None:
    """:func:`failure_of` that also captures ``KeyboardInterrupt`` / ``CancelledError``.

    Only for a boundary whose old handler caught ``BaseException`` to still write its terminal
    record (the direct job phase): the signal becomes the record, exactly as before. A type in
    ``propagate`` (the phase's ``SystemExit``, its exit code) still surfaces unchanged.
    """
    return _capture_failure(
        site,
        attempt,
        lens=FailureLens(redacted_failure_summary, project, emit, propagate, capture_signals=True),
        otherwise=_the_record,
    )
