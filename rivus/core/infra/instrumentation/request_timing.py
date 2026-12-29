"""The current request's ``RequestTimingBudget``, carried in a ``ContextVar``."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from rivus.core.infra.instrumentation.request_timing_budget import RequestTimingBudget

__all__ = [
    "begin_request",
    "charge_blob_meta",
    "charge_blob_read",
    "charge_section",
    "current_budget",
    "mark_tool_returned",
    "record_flag",
    "section_start",
    "timed_section",
    "timed_downstream",
    "timed_loopback",
]

_CURRENT: ContextVar[RequestTimingBudget | None] = ContextVar("request_timing_budget", default=None)


def begin_request() -> RequestTimingBudget:
    """Open a fresh budget for the current request context."""
    budget = RequestTimingBudget()
    _CURRENT.set(budget)
    return budget


def current_budget() -> RequestTimingBudget | None:
    """The budget of the request this context belongs to, or None outside one."""
    return _CURRENT.get()


@contextmanager
def timed_loopback() -> Iterator[None]:
    """Charge the enclosed HTTP round trip to ``t_loopback_ms``."""
    started = time.perf_counter()
    try:
        yield
    finally:
        budget = current_budget()
        if budget is not None:
            budget.add_loopback((time.perf_counter() - started) * 1000)


@contextmanager
def timed_downstream() -> Iterator[None]:
    """Charge the enclosed outbound HTTP round trip to ``t_downstream_ms``."""
    started = time.perf_counter()
    try:
        yield
    finally:
        budget = current_budget()
        if budget is not None:
            budget.add_downstream((time.perf_counter() - started) * 1000)


def charge_blob_read(size_bytes: int, started: float) -> None:
    """Charge one object-store GET begun at ``started`` (``time.perf_counter()``).

    Called on success or failure (a failed read passes ``size_bytes=0``); outside a
    request nothing is charged. HEADs and listings go to ``charge_blob_meta``; writes and
    deletes are not charged, so ``t_blob_*`` understates object-store time.
    """
    budget = current_budget()
    if budget is not None:
        budget.add_blob(size_bytes, (time.perf_counter() - started) * 1000)


def charge_blob_meta(started: float) -> None:
    """Charge one object-store listing or HEAD begun at ``started`` (``time.perf_counter()``)."""
    budget = current_budget()
    if budget is not None:
        budget.add_blob_meta((time.perf_counter() - started) * 1000)


def _perf_counter() -> float:
    """``time.perf_counter`` looked up at call time, so a test that replaces this module's
    ``time`` still controls every section that was not given a clock."""
    return time.perf_counter()


@contextmanager
def timed_section(name: str, clock: Callable[[], float] = _perf_counter) -> Iterator[None]:
    """Charge the enclosed block to ``t_sec_<name>_ms`` (a ``timing_sections`` name).

    Wall time in seconds from ``clock`` (a test injects a fake one), success or failure;
    nothing is charged outside a request. Adds to the section when a block runs more than
    once (a loop, parallel threads).
    """
    started = clock()
    try:
        yield
    finally:
        budget = current_budget()
        if budget is not None:
            budget.add_section(name, (clock() - started) * 1000)


def section_start() -> float:
    """The start stamp for :func:`charge_section`, on the same clock as :func:`timed_section`."""
    return _perf_counter()


def charge_section(name: str, started: float) -> None:
    """Charge the time since ``started`` (a :func:`section_start` stamp) to section ``name``."""
    budget = current_budget()
    if budget is not None:
        budget.add_section(name, (_perf_counter() - started) * 1000)


def mark_tool_returned() -> None:
    """Stamp the moment the hosted MCP tool returned, so the response start can charge the gap."""
    budget = current_budget()
    if budget is not None:
        budget.set_tool_returned_at(_perf_counter())


def record_flag(name: str, value: bool) -> None:
    """Set ``t_flag_<name>`` to 0/1 on the current request; no-op outside a request."""
    budget = current_budget()
    if budget is not None:
        budget.set_flag(name, value)
