"""Small value types and enums of ``rivus.core.trading.engine.polymarket``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReconcileRetry:
    """``attempts`` failed reads so far; no new read before ``next_attempt_at``
    (``time.monotonic()`` seconds, stamped after the failed read returned)."""

    attempts: int
    next_attempt_at: float
