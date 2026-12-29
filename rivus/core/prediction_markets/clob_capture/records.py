"""Rows, window identity and the status document of the CLOB capture."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

WINDOW_SECONDS = 300


class CaptureKind(StrEnum):
    """One parquet file family per window: top-of-book rows, trade rows, or recorded gaps."""

    L1 = "l1"
    TRADE = "trade"
    GAP = "gap"


class Outcome(StrEnum):
    """Which token of the window's market a row belongs to."""

    UP = "up"
    DOWN = "down"


@dataclass(frozen=True)
class WindowKey:
    """One rolling direction market: asset (``btc``) and its UTC window start in epoch seconds."""

    asset: str
    window_start: int

    def __post_init__(self) -> None:
        if not self.asset or not self.asset.isalnum() or self.asset != self.asset.lower():
            raise ValueError(f"asset must be a lowercase alphanumeric slug, got {self.asset!r}")
        if self.window_start % WINDOW_SECONDS != 0:
            raise ValueError(f"window_start {self.window_start} is not on a 5m boundary")

    @property
    def window_end(self) -> int:
        return self.window_start + WINDOW_SECONDS


@dataclass(frozen=True)
class L1Quote:
    """Best bid and ask with sizes after one change; an empty side is bid 0 / ask 1 at size 0."""

    ts_ms: int
    recv_ms: int
    token_id: str
    outcome: Outcome
    bid: float
    bid_sz: float
    ask: float
    ask_sz: float


@dataclass(frozen=True)
class TradePrint:
    """One venue trade print on one token; ``side`` is the taker side, ``buy`` or ``sell``."""

    ts_ms: int
    recv_ms: int
    token_id: str
    outcome: Outcome
    price: float
    size: float
    side: str


@dataclass(frozen=True)
class CaptureGap:
    """``[start_ms, end_ms)`` during which the feed was down or the book was not anchored."""

    start_ms: int
    end_ms: int
    reason: str

    def __post_init__(self) -> None:
        if self.end_ms <= self.start_ms:
            raise ValueError(f"gap end {self.end_ms} must be after start {self.start_ms}")


@dataclass(frozen=True)
class CaptureStatus:
    """What the recorder last reported about itself; read by the health check."""

    written_at_ms: int
    started_ms: int
    last_frame_ms: int | None
    reconnects: int
    open_windows: int
    l1_rows: int
    trade_rows: int
    gaps: int
