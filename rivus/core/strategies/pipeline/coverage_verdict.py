"""CoverageVerdict: whether a family's panel can fill the book this bar."""

from __future__ import annotations

from enum import StrEnum


class CoverageVerdict(StrEnum):
    """READY: the panel is sufficient. AWAITING_WARMUP: it is short only because blended
    alphas have not started scoring, so the caller holds flat for this bar."""

    READY = "ready"
    AWAITING_WARMUP = "awaiting_warmup"
