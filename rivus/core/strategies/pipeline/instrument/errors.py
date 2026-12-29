"""Errors of ``rivus.core.strategies.pipeline.instrument``."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime


class InstrumentCoverageGapError(ValueError):
    """Nothing usable joined the requested instruments, so the book is not admitted."""

    def __init__(
        self,
        *,
        worldview_id: str,
        timestamp: datetime,
        requested: Sequence[str],
        unjoined: Sequence[str],
        frame_keys: Sequence[str],
    ) -> None:
        self.worldview_id = worldview_id
        self.timestamp = timestamp
        self.requested = tuple(requested)
        self.unjoined = tuple(unjoined)
        self.frame_keys = tuple(frame_keys)
        named = ", ".join(self.unjoined) if self.unjoined else ", ".join(self.requested)
        keys = ", ".join(self.frame_keys) if self.frame_keys else "(none)"
        super().__init__(
            f"instrument-coverage gap in worldview {worldview_id}: 0 of "
            f"{len(self.requested)} requested instruments are scored at "
            f"{timestamp.isoformat()}. No usable score joined for {named}. "
            f"Signal frames are keyed by {keys}."
        )
