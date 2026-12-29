"""Logging a caught exception: redacted ``repr`` text and
traceback frames, never the raw message.
"""

from __future__ import annotations

import logging
import traceback
from collections.abc import Mapping

from rivus.core.infra.failures.closed import fail_closed
from rivus.core.infra.failures.egress_redaction import redact_and_cap_log_tail
from rivus.core.infra.failures.request_id import new_request_id, request_id_var
from rivus.core.market_data.errors.code import stored_class_name, stored_repr

# Longest exception text emitted into one log record (after redaction).
LOGGED_ERROR_MAX_CHARS = 4000


def safe_repr(exc: BaseException) -> str:
    """``repr(exc)`` that cannot raise and always returns ``str``.

    ``__repr__`` is user code: it can raise or return a non-str, and an
    exception whose args hold such an object makes ``repr`` fail inside
    ``BaseException.__repr__``. ``str(exc)`` is no safer, so there is no second
    attempt: the fallback names only the type.
    """
    text = fail_closed(
        "public_server_error:repr",
        lambda: stored_repr(exc),
        otherwise=lambda _failure: f"<unrepresentable {stored_class_name(exc)}>",
    )
    if not isinstance(text, str):
        return f"<unrepresentable {stored_class_name(exc)}>"
    return text


def log_exception_at(
    level: int,
    log: logging.Logger,
    event: str,
    exc: BaseException,
    fields: Mapping[str, object],
) -> None:
    """``fields`` carries the caller's extra and the ``correlation_id`` that wins over it."""
    redacted = redact_and_cap_log_tail(safe_repr(exc), LOGGED_ERROR_MAX_CHARS)
    correlation_id = fields["correlation_id"]
    log.log(
        level,
        f"{event}: {stored_class_name(exc)}: {redacted}",
        extra={
            **fields,
            "exception_type": stored_class_name(exc),
            "error": redacted,
            # Same value under the key the access-log line carries.
            "request_id": correlation_id,
            "stack": "".join(traceback.format_tb(exc.__traceback__)),
        },
    )


def log_caught_exception(
    log: logging.Logger,
    event: str,
    exc: BaseException,
    *,
    level: int = logging.ERROR,
    **extra: object,
) -> None:
    """Log a caught exception that is not answered to a caller (redacted text, frames only)."""
    correlation_id = request_id_var.get() or new_request_id()
    log_exception_at(level, log, event, exc, {**extra, "correlation_id": correlation_id})


def log_exception_type_only(
    log: logging.Logger,
    event: str,
    exc: BaseException,
    **extra: object,
) -> None:
    """Log a caught exception by class only: no message, no traceback.

    Reserved keys win over ``extra``.
    """
    correlation_id = request_id_var.get() or new_request_id()
    log.error(
        event,
        extra={
            **extra,
            "exception_type": stored_class_name(exc),
            "correlation_id": correlation_id,
            "request_id": correlation_id,
        },
    )
