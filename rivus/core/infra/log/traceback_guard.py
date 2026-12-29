"""Formatter mixin that keeps traceback text from forging log lines.

Put this mixin BEFORE ``logging.Formatter`` in the bases.
"""

from __future__ import annotations

import logging

from rivus.core.infra.log.traceback_guard_constant import (
    NUL_CHAR,
    NUL_ESCAPE,
    TRACEBACK_LINE_MARKER,
    TRACEBACK_MARKER_RE,
)


def guard_traceback_text(text: str) -> str:
    """Prefix every physical line of ``text`` with the continuation marker. Idempotent: a piece
    that already starts with the marker (it cannot start a record line) is not re-prefixed."""
    return "\n".join(
        (line if line.startswith(TRACEBACK_LINE_MARKER) else TRACEBACK_LINE_MARKER + line).replace(
            NUL_CHAR, NUL_ESCAPE
        )
        for line in text.splitlines()
    )


def strip_traceback_marker(text: str) -> str:
    """Remove the continuation marker from the start of every line (for text consumers that
    line-anchor on traceback shape: the reverse of the guard's prefixing)."""
    return TRACEBACK_MARKER_RE.sub("", text)


class TracebackLineGuardMixin(logging.Formatter):
    """``logging.Formatter`` whose exception and stack text cannot start a log line."""

    def format(self, record: logging.LogRecord) -> str:
        # ``record.exc_text`` may already be cached by a masking filter (log_context,
        # rate_limit_log_filter: secret/user-id masked, but unguarded) or by another handler's
        # formatter. KEEP it (dropping it would re-render the raw, unmasked traceback) and guard it
        # for THIS output only: the guarded text is restored away afterwards, because the markers
        # would break a multi-line secret match (PEM body) in a later handler's masking filter.
        original = record.exc_text
        original_stack = record.stack_info
        if not original and record.exc_info:
            original_text = logging.Formatter.formatException(self, record.exc_info)
            record.exc_text = guard_traceback_text(original_text)
        elif original:
            record.exc_text = guard_traceback_text(original)
        if original_stack:
            record.stack_info = guard_traceback_text(original_stack)
        try:
            return super().format(record)
        finally:
            record.exc_text = original
            record.stack_info = original_stack
