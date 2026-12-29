"""``RequestTimingBudget``: where one slow request actually spent its time.

Reading the totals:

* Every ``*_ms`` field is summed thread time, not wall time: compare fields to each
  other, not to ``duration_ms``.
* Not covered: sync ``def`` endpoints, dedicated pools and ``run_in_executor`` (no
  context copy), streaming bodies, blob writes, middleware outside
  ``_prometheus_middleware``, ``copy_expert``/``callproc``/named-cursor fetches and
  cursors with an explicit ``cursor_factory``.
* ``t_loopback_ms`` and ``t_downstream_ms`` are wall time of outbound HTTP.
* ``t_blocking_ms`` sums ``run_blocking`` thread run time (queue wait excluded,
  single-flight lock wait included); subtract in-thread fields for the remainder, but
  not the async job-status proxy's ``t_downstream_ms`` (it runs on the event loop).
* ``t_gc_ms`` charges every in-flight request the same process-wide pause.
* ``db_ms`` covers statements, ``db_txn_ms`` commit/rollback.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from rivus.core.infra.instrumentation.timing_sections import (
    FLAG_FIELD_PREFIX,
    FLAGS,
    SECTION_FIELD_PREFIX,
    SECTION_FIELD_SUFFIX,
    SECTIONS,
)


@dataclass
class RequestTimingBudget:
    """Mutable, thread-safe totals for one HTTP request (durations in ms).

    Deliberately not frozen: it is an accumulator shared by reference across the
    threads one request fans out to (the ``ContextVar`` carries the same object
    into ``asyncio.to_thread``), so it must be updated in place under its lock.
    """

    slot_wait_ms: float = 0.0
    slot_acquires: int = 0
    db_connect_ms: float = 0.0
    db_new_connections: int = 0
    db_txn_ms: float = 0.0
    db_txn_ops: int = 0
    db_queries: int = 0
    db_ms: float = 0.0
    db_slowest_query_ms: float = 0.0
    blob_gets: int = 0
    blob_bytes: int = 0
    blob_ms: float = 0.0
    # Object-store metadata calls: listings and HEAD-style lookups (exists, last_modified).
    blob_meta_calls: int = 0
    blob_meta_ms: float = 0.0
    executor_wait_ms: float = 0.0
    executor_calls: int = 0
    # Wall time of the MCP tools' HTTP calls back into this server (``_mcp_http_post``).
    # The inner request logs its own line; this makes the outer line show the gap.
    loopback_ms: float = 0.0
    loopback_calls: int = 0
    # Wall time of outbound HTTP to the compute worker (not a loopback into this server).
    downstream_ms: float = 0.0
    downstream_calls: int = 0
    # Wall time of the functions run via ``run_blocking`` (queue wait is ``executor_wait_ms``).
    blocking_ms: float = 0.0
    # Registered name of the MCP tool a ``POST /mcp`` request ran, so slow tools
    # can be ranked from the access log. Name only: no arguments, no user data.
    # A log field, never a metrics label.
    mcp_tool: str | None = None
    # ``section_start`` stamp of the hosted MCP tool's return; the response start charges the
    # serialization gap from it. Never logged.
    tool_returned_at: float | None = None
    # Method-qualified route template of the request (``GET /api/alphas/{slug}``), so a store
    # lock timeout can be attributed to a route. Template only: no ids, no user data.
    route: str | None = None
    # Per-section summed thread time and 0/1 flags (names: ``timing_sections``). Only the
    # sections a route touched are logged; the key set is closed, so the line stays bounded.
    section_ms: dict[str, float] = field(default_factory=dict)
    flags: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def add_slot_wait(self, ms: float, *, acquired: bool) -> None:
        """Time spent waiting for a connection slot; ``acquired`` is False when the
        wait timed out, so the count stays the number of slots actually taken."""
        with self._lock:
            self.slot_wait_ms += ms
            if acquired:
                self.slot_acquires += 1

    def add_connect(self, ms: float, *, new_socket: bool) -> None:
        """Time spent obtaining a usable socket: a dial (``new_socket``) or the
        liveness ping of a reused idle one."""
        with self._lock:
            self.db_connect_ms += ms
            if new_socket:
                self.db_new_connections += 1

    def add_txn(self, ms: float) -> None:
        with self._lock:
            self.db_txn_ms += ms
            self.db_txn_ops += 1

    def add_query(self, ms: float) -> None:
        with self._lock:
            self.db_queries += 1
            self.db_ms += ms
            self.db_slowest_query_ms = max(self.db_slowest_query_ms, ms)

    def add_blob(self, size_bytes: int, ms: float) -> None:
        with self._lock:
            self.blob_gets += 1
            self.blob_bytes += size_bytes
            self.blob_ms += ms

    def add_blob_meta(self, ms: float) -> None:
        with self._lock:
            self.blob_meta_calls += 1
            self.blob_meta_ms += ms

    def add_executor_wait(self, ms: float) -> None:
        with self._lock:
            self.executor_calls += 1
            self.executor_wait_ms += ms

    def add_loopback(self, ms: float) -> None:
        with self._lock:
            self.loopback_calls += 1
            self.loopback_ms += ms

    def add_downstream(self, ms: float) -> None:
        with self._lock:
            self.downstream_calls += 1
            self.downstream_ms += ms

    def add_blocking(self, ms: float) -> None:
        with self._lock:
            self.blocking_ms += ms

    def add_section(self, name: str, ms: float) -> None:
        if name not in SECTIONS:
            raise ValueError(f"unknown timing section {name!r}")
        with self._lock:
            self.section_ms[name] = self.section_ms.get(name, 0.0) + ms

    def set_flag(self, name: str, value: bool) -> None:
        if name not in FLAGS:
            raise ValueError(f"unknown timing flag {name!r}")
        with self._lock:
            self.flags[name] = int(value)

    def set_tool_returned_at(self, stamp: float) -> None:
        with self._lock:
            self.tool_returned_at = stamp

    def set_mcp_tool(self, name: str) -> None:
        with self._lock:
            self.mcp_tool = name

    def log_fields(self) -> dict[str, float | int | str]:
        """Boundary adapter: the ``extra=`` fields for the access log line.

        ``mcp_tool`` is emitted only when a hosted MCP tool ran on this request. The
        ``t_sec_*_ms`` / ``t_flag_*`` fields are emitted only for the sections and flags a
        route recorded (``timing_sections``: a closed set).
        """
        with self._lock:
            fields: dict[str, float | int | str] = {
                "t_slot_wait_ms": round(self.slot_wait_ms, 1),
                "t_slot_acquires": self.slot_acquires,
                "t_db_connect_ms": round(self.db_connect_ms, 1),
                "t_db_new_connections": self.db_new_connections,
                "t_db_txn_ms": round(self.db_txn_ms, 1),
                "t_db_txn_ops": self.db_txn_ops,
                "t_db_queries": self.db_queries,
                "t_db_ms": round(self.db_ms, 1),
                "t_db_slowest_query_ms": round(self.db_slowest_query_ms, 1),
                "t_blob_gets": self.blob_gets,
                "t_blob_bytes": self.blob_bytes,
                "t_blob_ms": round(self.blob_ms, 1),
                "t_blob_meta_calls": self.blob_meta_calls,
                "t_blob_meta_ms": round(self.blob_meta_ms, 1),
                "t_executor_wait_ms": round(self.executor_wait_ms, 1),
                "t_executor_calls": self.executor_calls,
                "t_loopback_ms": round(self.loopback_ms, 1),
                "t_loopback_calls": self.loopback_calls,
                "t_downstream_ms": round(self.downstream_ms, 1),
                "t_downstream_calls": self.downstream_calls,
                "t_blocking_ms": round(self.blocking_ms, 1),
            }
            for name in sorted(self.section_ms):
                fields[f"{SECTION_FIELD_PREFIX}{name}{SECTION_FIELD_SUFFIX}"] = round(
                    self.section_ms[name], 1
                )
            for name in sorted(self.flags):
                fields[f"{FLAG_FIELD_PREFIX}{name}"] = self.flags[name]
            if self.mcp_tool is not None:
                fields["mcp_tool"] = self.mcp_tool
            return fields
