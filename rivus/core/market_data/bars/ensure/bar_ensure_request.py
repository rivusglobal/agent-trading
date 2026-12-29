"""One (instrument, frequency, UTC window) of bars a run requires."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True)
class BarEnsureRequest:
    """``client`` names the ensurer family; the window is half-open ``[window_start, window_end)``
    UTC."""

    client: str
    instrument_id: str
    frequency: str
    window_start: datetime
    window_end: datetime

    def __post_init__(self) -> None:
        for name in ("window_start", "window_end"):
            value = getattr(self, name)
            if value.tzinfo is None or value.utcoffset() != timedelta(0):
                raise ValueError(f"{name} must be a UTC-aware datetime, got {value!r}")
        if self.window_end <= self.window_start:
            raise ValueError(
                f"window_end {self.window_end.isoformat()} is not after window_start "
                f"{self.window_start.isoformat()} for {self.instrument_id!r}"
            )

    def describe(self) -> str:
        return (
            f"client={self.client} instrument={self.instrument_id} frequency={self.frequency} "
            f"window=[{self.window_start.isoformat()}, {self.window_end.isoformat()})"
        )
