"""Constants for ``rivus.core.infra.log.traceback_guard``."""

from __future__ import annotations

import re

# Prefixed to EVERY physical line of a rendered traceback / stack_info, so no line of tenant- or
# vendor-controlled exception text can start at column 0 and pass for a log record's own line.
TRACEBACK_LINE_MARKER = "    | "

# NUL is not a line break for ``str.splitlines`` but is escaped anyway: log viewers truncate on it.
NUL_CHAR = "\x00"
NUL_ESCAPE = "\\x00"

# The marker at a line start, for consumers that line-anchor on traceback text.
TRACEBACK_MARKER_RE = re.compile(r"(?m)^" + re.escape(TRACEBACK_LINE_MARKER))
