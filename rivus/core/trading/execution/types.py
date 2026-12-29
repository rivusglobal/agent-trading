"""Small value types and enums of ``rivus.core.trading.execution``."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class HttpCallBudget:
    """Connect, per-receive and whole-call limits for one network call.

    ``connect_seconds`` and ``read_seconds`` are applied by the transport
    (``requests``' ``timeout=(connect, read)``, or the client library's own
    configured timeouts). Neither bounds the call: ``read_seconds`` restarts on
    every received byte, so a peer dripping one byte per interval never trips
    it. ``total_seconds`` is the wall-clock bound on the WHOLE call, enforced
    by :class:`~rivus.adapters.local.bounded_caller.BoundedCaller`'s
    join, and it is also the DNS budget: ``socket.getaddrinfo`` takes no
    timeout, so the only bound on a hanging resolver is the caller's join.
    """

    connect_seconds: float
    read_seconds: float
    total_seconds: float

    def __post_init__(self) -> None:
        for name in ("connect_seconds", "read_seconds", "total_seconds"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a positive finite number of seconds, got {value}")


@dataclass(frozen=True)
class PositionsPageQuery:
    """``cursor`` is the previous page's ``next_cursor`` (None for the first page). See the
    prediction venue's positions page fetch.
    """

    funder: str
    cursor: str | None
