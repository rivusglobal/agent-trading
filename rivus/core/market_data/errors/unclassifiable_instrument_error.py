"""An instrument id whose prefix names no bar-prewarm venue (a data fact about one instrument)."""

from __future__ import annotations


class UnclassifiableInstrumentError(ValueError):
    """Typed so a caller that survives per-unit failures (standing order 13) can skip the
    instrument."""
