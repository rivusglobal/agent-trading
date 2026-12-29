"""Scoped collector for the write-back reports a prewarm produces."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

from rivus.core.research.features.bar.types import BarWriteReport

# ponytail: a contextvar is not inherited by worker threads started without copy_context(); a
# write-back on such a thread still logs its outcome but cannot reach the collector.
_COLLECTOR: ContextVar[list[BarWriteReport] | None] = ContextVar(
    "bar_write_report_collector", default=None
)


@contextmanager
def collect_bar_write_reports() -> Iterator[list[BarWriteReport]]:
    collected: list[BarWriteReport] = []
    token = _COLLECTOR.set(collected)
    try:
        yield collected
    finally:
        _COLLECTOR.reset(token)


def record_bar_write_report(report: BarWriteReport) -> None:
    collected = _COLLECTOR.get()
    if collected is not None:
        collected.append(report)
