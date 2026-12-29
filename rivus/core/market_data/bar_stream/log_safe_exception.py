"""An exception and traceback rendered with every tenant-reachable string escaped.

``print_exc`` writes raw text, so a message could forge log lines that alerts match.
Message, file and function names go through ``safe_log_text``; source lines,
``SyntaxError.text``, ``__notes__``, group members and text past
``MAX_LOG_DETAIL_CHARS`` are omitted; at most ``MAX_LOG_CHAIN_LINKS`` newest links.
Never raises.
"""

from __future__ import annotations

import traceback

from rivus.core.infra.failures.closed import fail_closed
from rivus.core.market_data.bar_stream.safe_log_text import safe_log_text
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import (
    MAX_LOG_CHAIN_LINKS,
    MAX_LOG_DETAIL_CHARS,
    MAX_LOG_TRACEBACK_FRAMES,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.exception_label import exception_type_name

_HEADER = "Traceback (most recent call last):"
_CAUSE = "The above exception was the direct cause of the following exception:"
_CONTEXT = "During handling of the above exception, another exception occurred:"


def _unprintable(error: BaseException) -> str:
    return f"<unprintable {safe_log_text(stored_class_name(error))}>"


def raw_exception_text(error: BaseException) -> str:
    """``str(error)`` unescaped, for a persisted record; the marker when its ``__str__`` fails."""
    return fail_closed(
        "log_safe_exception:str",
        lambda: str(error),
        otherwise=lambda _failure: _unprintable(error),
    )


def escaped_exception_text(error: BaseException) -> str:
    """The message for a log line: escaped and capped; the marker when ``__str__`` fails."""
    text = raw_exception_text(error)
    if text == _unprintable(error):
        return text
    return safe_log_text(text, MAX_LOG_DETAIL_CHARS)


def render_exception_for_log(exc: BaseException) -> str:
    """The chain ending in ``exc``, oldest first, one escaped line per frame and per message."""
    # Imported here, not at module level: the ``engine`` package ``__init__`` imports
    # ``bar_provider``,

    # (error, text joining it to the next-older error); newest first, at most MAX_LOG_CHAIN_LINKS.
    chain: list[tuple[BaseException, str]] = []
    seen: set[int] = set()
    omitted = 0
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if current.__cause__ is not None:
            joined, older = _CAUSE, current.__cause__
        elif current.__context__ is not None and not current.__suppress_context__:
            joined, older = _CONTEXT, current.__context__
        else:
            joined, older = "", None
        if len(chain) < MAX_LOG_CHAIN_LINKS:
            chain.append((current, joined))
        else:
            omitted += 1
        current = older
    lines: list[str] = []
    if omitted:
        lines.append(f"({omitted} more chained exceptions)")
    for item, joined_to_older in reversed(chain):
        if lines:
            lines.extend(["", joined_to_older, ""])
        lines.append(_HEADER)
        for frame in traceback.extract_tb(item.__traceback__)[-MAX_LOG_TRACEBACK_FRAMES:]:
            lines.append(
                f"  File {safe_log_text(frame.filename, MAX_LOG_DETAIL_CHARS)}, "
                f"line {frame.lineno}, in {safe_log_text(frame.name, MAX_LOG_DETAIL_CHARS)}"
            )
        lines.append(f"{exception_type_name(item)}: {escaped_exception_text(item)}")
    return "\n".join(lines) + "\n"
