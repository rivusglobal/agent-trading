"""Errors of ``rivus.core.strategies.pipeline.alpha``."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Final

from rivus.core.infra.failures.egress_redaction import redact_job_error_text
from rivus.core.market_data.bar_stream.log_safe_exception import raw_exception_text
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.strategies.pipeline.constant import INLINE_ERROR_REASON_MAX_CHARS

if TYPE_CHECKING:
    from rivus.core.strategies.pipeline.alpha.types import AlphaOmission


class AlphaCoverageError(ValueError):
    """Some blended alphas lack scores, leaving fewer instruments than the book needs.

    ``CombinedAlphaFamily`` scores an instrument only when every alpha in the blend
    scores it. When the instruments it had to leave out push the scored set below
    what the portfolio constructor needs, the strategy raises this instead of the
    constructor's generic count error, so the cause (which alphas have no scores,
    since when) is in the failure itself. A ``ValueError`` like the error it
    replaces, so existing handling of a too-small cross-section is unchanged.
    """

    def __init__(
        self,
        *,
        worldview_id: str,
        timestamp: datetime,
        required: int,
        scored: int,
        omissions: Mapping[str, AlphaOmission],
    ) -> None:
        self.worldview_id = worldview_id
        self.timestamp = timestamp
        self.required = required
        self.scored = scored
        self.omitted_instruments = {a: o.instrument_count for a, o in omissions.items()}
        self.first_omitted_at = {a: o.first_omitted_at for a, o in omissions.items()}
        gaps = ", ".join(
            f"{alpha_id} (no score for {count} instrument(s), first at "
            f"{self.first_omitted_at[alpha_id].isoformat()})"
            for alpha_id, count in sorted(self.omitted_instruments.items())
        )
        super().__init__(
            f"Alpha blend in worldview {worldview_id} scored only {scored} instrument(s) at "
            f"{timestamp.isoformat()} but the book needs {required}: an instrument is "
            f"blended only when every alpha scores it, and these alphas lack scores: "
            f"{gaps}. Re-evaluate or backfill those alphas' signals, or drop them from "
            "the blend."
        )


# The formula errors quote the whole formula, ``Formula '<text>' <what is wrong>``.
_QUOTED_FORMULA_RE: Final[re.Pattern[str]] = re.compile(
    r"Formula (['\"]).*?\1 (?=(?:accesses|calls|contains|has|mixes|names|nests|passes|produced"
    r"|references|returned|subscripts|uses) )",
    re.DOTALL,
)
_UNREADABLE_TEXT_RE: Final[re.Pattern[str]] = re.compile(r"Formula ['\"]|Traceback \(")
# For a reason without absolute paths: the marker of the redaction, two or more slashes, or a
# Python file.
_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"\[LOCAL-PATH\][^\s'\"]*|[^\s'\"/]*(?:/[^\s'\"/]+){2,}|[^\s'\"]*\.py\b"
)


def _owner_reason(cause: BaseException) -> str:
    """``Type: message`` in one short line: no secret, absolute path, traceback or formula."""
    kind = stored_class_name(cause)
    text = _QUOTED_FORMULA_RE.sub(
        "the formula ", redact_job_error_text(raw_exception_text(cause)).strip()
    )
    line = text.partition("\n")[0].strip()
    if not line or _UNREADABLE_TEXT_RE.search(line):
        return kind
    # Cut before the path scan (it is not linear) with room for what the scan shortens.
    line = _PATH_RE.sub("[path]", line[: 4 * INLINE_ERROR_REASON_MAX_CHARS])
    if len(line) > INLINE_ERROR_REASON_MAX_CHARS:
        line = line[: INLINE_ERROR_REASON_MAX_CHARS - 1] + "…"
    return f"{kind}: {line}"


class AlphaInlineComputeError(RuntimeError):
    """A pool alpha raised while being loaded or scored inline at a decision instant.

    The run fails: an inline blend never skips an alpha or substitutes a score. The message is
    what the owner of the bot reads; the full error is chained.
    """

    def __init__(
        self, *, alpha_id: str, code_hash: str, timestamp: datetime, cause: BaseException
    ) -> None:
        self.alpha_id = alpha_id
        self.code_hash = code_hash
        self.timestamp = timestamp
        super().__init__(
            f"Signal {alpha_id} failed on the bar at {timestamp.isoformat()}: "
            f"{_owner_reason(cause)}"
        )


class AlphaSourceHashMismatchError(RuntimeError):
    """The staged source file hashes to something other than its pinned ``code_hash``."""

    def __init__(self, *, alpha_id: str, expected: str, actual: str) -> None:
        self.alpha_id = alpha_id
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"Staged source of alpha {alpha_id} hashes to {actual}, but the parent pinned "
            f"{expected}. Refusing to import code that is not the admitted source."
        )


class AlphaSourceNotStagedError(RuntimeError):
    """The trusted parent staged no pinned source for the alpha (or no pin map at all).

    An inline blend never falls back to stored scores or skips the alpha: the run fails.
    """
