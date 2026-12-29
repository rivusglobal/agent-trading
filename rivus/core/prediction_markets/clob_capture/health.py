"""Health of the capture process as read from its published status, with no stream access."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from rivus.core.prediction_markets.clob_capture.records import CaptureStatus

# The status is rewritten every few seconds by a live process.
PROCESS_STALE_MS = 60_000
# Crypto 5m books change many times a minute; two silent minutes means the feed is dead.
FEED_STALE_MS = 120_000


class CaptureProblem(StrEnum):
    NO_STATUS = "no_status"
    PROCESS_STALE = "process_stale"
    NO_FRAME_YET = "no_frame_yet"
    FEED_STALE = "feed_stale"


@dataclass(frozen=True)
class CaptureHealth:
    problems: tuple[CaptureProblem, ...]

    @property
    def healthy(self) -> bool:
        return not self.problems


def evaluate_health(status: CaptureStatus | None, now_ms: int) -> CaptureHealth:
    if status is None:
        return CaptureHealth((CaptureProblem.NO_STATUS,))
    if now_ms - status.written_at_ms > PROCESS_STALE_MS:
        return CaptureHealth((CaptureProblem.PROCESS_STALE,))
    if status.last_frame_ms is None:
        return CaptureHealth((CaptureProblem.NO_FRAME_YET,))
    if now_ms - status.last_frame_ms > FEED_STALE_MS:
        return CaptureHealth((CaptureProblem.FEED_STALE,))
    return CaptureHealth(())
