"""The per-call collector of vendor bar rows a fetch skipped, keyed by skip-reason value."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar

# ponytail: a contextvar is not inherited by worker threads started without copy_context(); a
# fetch run on such a thread still logs its skips but cannot reach the collector.
_SKIP_COLLECTOR: ContextVar[dict[str, int] | None] = ContextVar(
    "bar_row_skip_collector", default=None
)


@contextmanager
def collect_skipped_bar_rows() -> Iterator[dict[str, int]]:
    """Collect ``{reason: count}`` for every bar row the adapters skip inside the block."""
    collected: dict[str, int] = {}
    token = _SKIP_COLLECTOR.set(collected)
    try:
        yield collected
    finally:
        _SKIP_COLLECTOR.reset(token)


def record_skipped_bar_rows(skipped_by_reason: Mapping[str, int]) -> None:
    """Add ``skipped_by_reason`` to the active collector; no collector active records nothing."""
    collected = _SKIP_COLLECTOR.get()
    if collected is None:
        return
    for reason, count in skipped_by_reason.items():
        collected[reason] = collected.get(reason, 0) + count
