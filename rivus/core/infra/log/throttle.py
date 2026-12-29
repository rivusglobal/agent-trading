"""Handler-level rate limiter for repeated log records.

Known limitation, and why the repo convention matters: an f-string log call
produces a unique ``record.msg`` per call, so every record gets its own key and
nothing is ever throttled. That reinforces (it does not replace) the standing
convention of always writing ``logger.warning("event", extra={...})`` rather
than an f-string for anything that can repeat in a hot loop.

Two caveats a future debugger will want spelled out where the mechanism lives:

1. ``install_log_throttle`` attaches ONE SHARED ``LogThrottleFilter`` instance
   to every root handler, and ``filter()`` runs once per handler per record.
   With N attached handlers, the effective process-wide aggregate ceiling is
   ``max_total_records_per_window / N``, not the configured value — the
   filter has no notion of "this is the same logical record, already counted
   for another handler." N is per-record, not a constant: ``callHandlers``
   checks each handler's level before ``handle()``, so with a DEBUG file
   handler alongside a stream handler at a higher level, a DEBUG record is
   counted once and an INFO record twice. A corollary at the boundary — the
   record that takes the counter from ``max - 1`` to ``max`` is allowed on the
   first handler and dropped on the second, so two sinks can differ by one
   record there.
2. Once the aggregate ceiling (``max_total_records_per_window``) is hit,
   WARNING/INFO records are dropped for the rest of that window regardless of
   key — including a brand-new key that has never been seen before, and a key
   still under its own per-key budget. Only ERROR/CRITICAL keep flowing. A
   gap in WARNING/INFO output during a burst is this mechanism working as
   designed, not a bug.
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from typing import Dict, List, Tuple

# Deliberately loose. This is a runaway-spam ceiling, not a log budget: a real hot loop emits
# millions per minute (35.7M in one backtest window), so 100/min still cuts five orders of magnitude
# while leaving ordinary per-run operator output untouched. NOTE: that five-orders figure is about
# THIS per-key limit against a single repeated message. It does not describe the aggregate ceiling
# below, which is a far looser bound — see its own comment for that arithmetic.
DEFAULT_MAX_RECORDS_PER_WINDOW = 100
DEFAULT_WINDOW_SECONDS = 60.0
DEFAULT_THROTTLE_AT_OR_BELOW_LEVEL = logging.WARNING

# Blast-radius backstop for total per-process log volume: the per-key ceiling
# above bounds any ONE key, but a process using N distinct keys (or an
# f-string call site producing a unique key per call) can still emit
# N * max_records_per_window records per window. This ceiling bounds the
# TOTAL regardless of key count.
#
# The arithmetic behind 10_000/min, so the next person tuning it has a basis
# rather than a guess: ~600k lines/hr, at ~200 B/line ~= 120 MB/hr/process,
# ~= $0.06/hr of CloudWatch ingest per process at $0.50/GB. Against a
# 35.7M-line runaway that is roughly one to one-and-a-half orders of
# magnitude, NOT the five the per-key comment above cites. It is a first
# backstop chosen to sit far above any legitimate job's output, not a tuned
# cost target; across a large concurrent Batch fleet it is still real money
# against the credit runway, so tighten it if fleet ingest stays high.
DEFAULT_MAX_TOTAL_RECORDS_PER_WINDOW = 10_000

SUMMARY_EVENT = "log_throttle_suppressed"

_Key = Tuple[str, int, object]


class LogThrottleFilter(logging.Filter):
    """Pass the first N records per key per window; drop the rest, then report.

    Emitted totals are not a complete cost-attribution ledger.
    """

    def __init__(
        self,
        max_records_per_window: int = DEFAULT_MAX_RECORDS_PER_WINDOW,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        throttle_at_or_below_level: int = DEFAULT_THROTTLE_AT_OR_BELOW_LEVEL,
        max_total_records_per_window: int = DEFAULT_MAX_TOTAL_RECORDS_PER_WINDOW,
    ) -> None:
        super().__init__()
        if max_records_per_window < 1:
            raise ValueError(f"max_records_per_window must be >= 1, got {max_records_per_window}")
        if window_seconds <= 0:
            raise ValueError(f"window_seconds must be > 0, got {window_seconds}")
        if max_total_records_per_window < 1:
            raise ValueError(
                f"max_total_records_per_window must be >= 1, got {max_total_records_per_window}"
            )
        self._max_records_per_window = max_records_per_window
        self._window_seconds = window_seconds
        self._throttle_at_or_below_level = throttle_at_or_below_level
        self._max_total_records_per_window = max_total_records_per_window
        self._lock = threading.Lock()
        self._window_start = time.monotonic()
        self._seen: Dict[_Key, int] = {}
        self._suppressed: Dict[_Key, int] = {}
        self._total_allowed = 0
        self._total_suppressed = 0
        # The handler(s) this filter instance is attached to (populated by
        # ``attach_to``). Summaries are emitted straight to these via
        # ``Handler.emit`` — never via ``logging.getLogger(name).log(...)``,
        # which would re-enter that logger's full handler list, including any
        # handler an unrelated caller (e.g. a test) has attached directly to
        # that exact logger name, not just the root handlers this filter
        # actually backstops. Held weakly: a job's log handler is removed and its
        # file closed when the job ends, and must stop being a summary target.
        self._handlers: "weakref.WeakSet[logging.Handler]" = weakref.WeakSet()

    def attach_to(self, handler: logging.Handler) -> None:
        """Add this filter to ``handler`` and remember it as a summary target.

        The only correct way to wire a ``LogThrottleFilter`` to a handler —
        calling ``handler.addFilter(throttle)`` directly leaves ``_handlers``
        empty and summaries silently go nowhere.
        """
        handler.addFilter(self)
        self._handlers.add(handler)

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno > self._throttle_at_or_below_level:
            return True
        if record.msg == SUMMARY_EVENT:
            return True

        key: _Key = (record.name, record.levelno, record.msg)
        with self._lock:
            key_summaries, aggregate_suppressed_on_rollover = self._roll_window_if_due(
                time.monotonic()
            )
            if self._total_allowed >= self._max_total_records_per_window:
                # Aggregate ceiling hit: drop without touching `_seen`/
                # `_suppressed` at all, so a flood of never-before-seen keys
                # (the f-string case) cannot grow the key dict once the
                # ceiling binds.
                self._total_suppressed += 1
                allowed = False
            else:
                seen = self._seen.get(key, 0) + 1
                self._seen[key] = seen
                if seen > self._max_records_per_window:
                    self._suppressed[key] = self._suppressed.get(key, 0) + 1
                    allowed = False
                else:
                    allowed = True
                    self._total_allowed += 1

        # Emitted OUTSIDE self._lock (already released above) so handler I/O
        # never happens while holding this filter's own lock.
        for name, levelno, suppressed_count in key_summaries:
            self._emit_summary(name, levelno, suppressed_count)
        if aggregate_suppressed_on_rollover > 0:
            self._emit_summary(
                __name__, logging.WARNING, aggregate_suppressed_on_rollover, aggregate=True
            )
        return allowed

    def _emit_summary(
        self, name: str, levelno: int, suppressed_count: int, aggregate: bool = False
    ) -> None:
        """Write a summary record straight to each handler via ``emit()`` (not ``handle()``,
        which would re-run filters), bracketed by ``acquire``/``release`` so it cannot
        interleave with other records.
        """
        summary = logging.LogRecord(
            name=name,
            level=levelno,
            pathname=__file__,
            lineno=0,
            msg=SUMMARY_EVENT,
            args=(),
            exc_info=None,
        )
        summary.suppressed_count = suppressed_count
        summary.window_seconds = self._window_seconds
        summary.aggregate = aggregate
        if aggregate:
            summary.max_total_records_per_window = self._max_total_records_per_window
        else:
            summary.max_records_per_window = self._max_records_per_window
        for handler in self._handlers:
            if summary.levelno >= handler.level:
                handler.acquire()
                try:
                    handler.emit(summary)
                finally:
                    handler.release()

    def _roll_window_if_due(self, now: float) -> Tuple[List[Tuple[str, int, int]], int]:
        """Reset per-key and aggregate state when the window elapsed (which also bounds the key
        dict); return the summaries to emit. Caller holds ``self._lock``.
        """
        if now - self._window_start < self._window_seconds:
            return [], 0
        summaries = [
            (name, levelno, count) for (name, levelno, _msg), count in self._suppressed.items()
        ]
        aggregate_suppressed = self._total_suppressed
        self._window_start = now
        self._seen = {}
        self._suppressed = {}
        self._total_allowed = 0
        self._total_suppressed = 0
        return summaries, aggregate_suppressed


def install_log_throttle(
    max_records_per_window: int = DEFAULT_MAX_RECORDS_PER_WINDOW,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
    max_total_records_per_window: int = DEFAULT_MAX_TOTAL_RECORDS_PER_WINDOW,
) -> None:
    """Attach one :class:`LogThrottleFilter` to every current root handler (idempotent).

    pytest's handlers are skipped: they are not billed egress, and throttling them would
    empty later tests' ``caplog``.
    """
    throttle = LogThrottleFilter(
        max_records_per_window=max_records_per_window,
        window_seconds=window_seconds,
        max_total_records_per_window=max_total_records_per_window,
    )
    for handler in logging.getLogger().handlers:
        if type(handler).__module__.split(".")[0] == "_pytest":
            continue
        if any(isinstance(f, LogThrottleFilter) for f in handler.filters):
            continue
        throttle.attach_to(handler)
