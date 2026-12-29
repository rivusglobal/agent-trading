"""Owner-facing counts when a stage skip leaves nothing usable (standing order 13)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping


class NbaBarCoverageError(RuntimeError):
    """Nothing usable remains after stage skips, including a stale bar convention.

    The message is counts only (total, usable, skipped by reason). ``user_safe_error`` keeps
    that sentence whole; it carries no path and no exception text. A stale convention is an
    ordinary skip: this is raised only when no game is left, not at a coverage fraction.
    """


def reason_counts(names: Iterable[str]) -> dict[str, int]:
    """How many skipped games carry each typed reason, in first-seen order."""
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    return counts


def bar_coverage_failure_text(total: int, usable: int, by_reason: Mapping[str, int]) -> str:
    """The sentence a coverage failure shows (any game kind): total, usable, and each reason's
    count."""
    parts = " ".join(f"{reason}={count}" for reason, count in sorted(by_reason.items()))
    return f"bar coverage failed: total={total} usable={usable} skipped {parts}"
