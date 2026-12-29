"""The one sanctioned "any failure maps to the conservative value" boundary.

Use it only where the callee set is truly unbounded (a daemon loop, a best-effort probe whose
failure must read as "unknown/unsafe"). A bounded callee set takes a named exception tuple; a
malformed persisted shape takes a typed parse that raises one named error.

This module holds the sanctioned broad, non-reraising handler
(``tests/architecture/test_no_broad_catch_sites.py`` pins that). It stays
lint-clean without a suppression because it logs with ``logger.exception``. The record carries the
site and exception type name as fields and NEVER a traceback (``exc_info=None``): the message and
a chained ``__cause__`` can carry DSN/SAS/venue secrets, and masking filters are not the only
protection. A site that must persist a failure record builds it from the ``FailureRecord`` envelope
(``capture_failure``): the redacted summary plus a pure projection of the exception, never the
exception itself.
Only an ``Exception`` is captured: ``CancelledError``, ``KeyboardInterrupt``, ``SystemExit`` and
any other ``BaseException`` propagate unless the lens sets ``capture_signals`` (only the
direct-phase envelope does).
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

from rivus.core.infra.failures.lens import FailureLens, no_emit
from rivus.core.infra.failures.types import (
    Attempted,
    CapturedFailure,
    FailClosedFailure,
    FailureRecord,
)
from rivus.core.market_data.exception_label import exception_origin, exception_type_name

logger = logging.getLogger(__name__)

T = TypeVar("T")
P = TypeVar("P")


def _no_summary(_exc: BaseException) -> str:
    return ""


def _no_detail(_exc: BaseException) -> None:
    return None


_WITHHELD: FailureLens[None] = FailureLens(_no_summary, _no_detail, no_emit)


def _record(site: str, exc: BaseException, lens: FailureLens[P]) -> FailureRecord[P]:
    lens.emit(exc)
    return FailureRecord(site, exception_type_name(exc), lens.describe(exc), lens.project(exc))


def capture_failure(
    site: str,
    attempt: Callable[[], T],
    *,
    lens: FailureLens[P],
    otherwise: Callable[[FailureRecord[P]], T],
) -> T:
    """``attempt()``; on a failure log it and return ``otherwise(record)``.

    Only ``lens`` sees the exception: ``propagate`` types re-raise first, ``describe`` redacts the
    message.
    """
    try:
        return attempt()
    except lens.propagate:
        raise
    except Exception as exc:
        if not lens.quiet:
            logger.exception(
                "fail_closed",
                exc_info=None,
                extra={"site": site, "error_type": exception_type_name(exc)},
            )
        return otherwise(_record(site, exc, lens))
    except BaseException as exc:
        if not lens.capture_signals:
            raise
        if not lens.quiet:
            logger.exception(
                "fail_closed",
                exc_info=None,
                extra={"site": site, "error_type": exception_type_name(exc)},
            )
        return otherwise(_record(site, exc, lens))


async def capture_failure_async(
    site: str,
    attempt: Callable[[], Awaitable[T]],
    *,
    lens: FailureLens[P],
    otherwise: Callable[[FailureRecord[P]], T],
) -> T:
    """``await attempt()``; on a failure log it and return ``otherwise(record)``."""
    try:
        return await attempt()
    except lens.propagate:
        raise
    except Exception as exc:
        if not lens.quiet:
            logger.exception(
                "fail_closed",
                exc_info=None,
                extra={"site": site, "error_type": exception_type_name(exc)},
            )
        return otherwise(_record(site, exc, lens))
    except BaseException as exc:
        if not lens.capture_signals:
            raise
        if not lens.quiet:
            logger.exception(
                "fail_closed",
                exc_info=None,
                extra={"site": site, "error_type": exception_type_name(exc)},
            )
        return otherwise(_record(site, exc, lens))


def _innermost_frame(exc: BaseException) -> str:
    if exc.__traceback__ is None:
        return ""
    return exception_origin(exc)


def attempt(
    site: str,
    call: Callable[[], T],
    *,
    propagate: tuple[type[BaseException], ...] = (),
) -> Attempted[T]:
    """``call()`` as an :class:`Attempted`: its value, or the :class:`CapturedFailure` of it.

    For a site that must keep going after a failure and branch on it (the kill switch's loop, a
    fill poll that raises a typed error ``from`` the last failure). One ``fail_closed`` ERROR
    record is logged (site and error type, never a traceback); the caller logs its own named
    event from the failure's fields. There is deliberately no caller-supplied projection: a
    callable run inside the handler could raise with the live exception as its ``__context__``.
    ``propagate`` types surface unchanged. No exception object leaves this function.
    """

    def _project(exc: BaseException) -> CapturedFailure:
        return CapturedFailure(site, exception_type_name(exc), _innermost_frame(exc))

    return capture_failure(
        site,
        lambda: Attempted(call(), None),
        lens=FailureLens(_no_summary, _project, no_emit, propagate),
        otherwise=lambda record: Attempted(None, record.detail),
    )


async def attempt_async(
    site: str,
    call: Callable[[], Awaitable[T]],
    *,
    propagate: tuple[type[BaseException], ...] = (),
) -> Attempted[T]:
    """``await call()`` as an :class:`Attempted`; the async twin of :func:`attempt`."""

    def _project(exc: BaseException) -> CapturedFailure:
        return CapturedFailure(site, exception_type_name(exc), _innermost_frame(exc))

    async def _attempted() -> Attempted[T]:
        return Attempted(await call(), None)

    return await capture_failure_async(
        site,
        _attempted,
        lens=FailureLens(_no_summary, _project, no_emit, propagate),
        otherwise=lambda record: Attempted(None, record.detail),
    )


def fail_closed(
    site: str,
    attempt: Callable[[], T],
    *,
    otherwise: Callable[[FailClosedFailure], T],
) -> T:
    """``attempt()``; on any failure log it and return ``otherwise(failure)``."""
    return capture_failure(
        site,
        attempt,
        lens=_WITHHELD,
        otherwise=lambda record: otherwise(FailClosedFailure(record.site, record.error_type)),
    )


async def fail_closed_async(
    site: str,
    attempt: Callable[[], Awaitable[T]],
    *,
    otherwise: Callable[[FailClosedFailure], T],
) -> T:
    """``await attempt()``; on any failure log it and return ``otherwise(failure)``."""
    return await capture_failure_async(
        site,
        attempt,
        lens=_WITHHELD,
        otherwise=lambda record: otherwise(FailClosedFailure(record.site, record.error_type)),
    )
