"""ClobCaptureRecorder: turns stream events into deduped per-window L1, trade and gap rows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.prediction_markets.clob_capture.records import (
    CaptureGap,
    CaptureKind,
    CaptureStatus,
    L1Quote,
    Outcome,
    TradePrint,
    WindowKey,
)


class CaptureStore(Protocol):
    """Persistence contract required by ``ClobCaptureRecorder``."""

    def write_part(
        self,
        kind: CaptureKind,
        key: WindowKey,
        rows: Sequence[L1Quote | TradePrint | CaptureGap],
        flush_ms: int,
    ) -> str: ...
    def write_status(self, status: CaptureStatus) -> None: ...
    def read_status(self) -> CaptureStatus | None: ...


# Late trades print after the window closes, so a window is sealed this long after its end.
SEAL_GRACE_MS = 60_000
# A window still open is written out in parts this often, bounding what a SIGKILL loses.
PART_INTERVAL_MS = 120_000


@dataclass(frozen=True)
class CaptureTarget:
    """Where one subscribed token's rows go."""

    window: WindowKey
    outcome: Outcome
    token_id: str


@dataclass
class _WindowBuffer:
    l1: list[L1Quote] = field(default_factory=list)
    trades: list[TradePrint] = field(default_factory=list)
    gaps: list[CaptureGap] = field(default_factory=list)
    tokens: set[str] = field(default_factory=set)
    last_flush_ms: int = 0

    def is_empty(self) -> bool:
        return not (self.l1 or self.trades or self.gaps)


def _top(levels: list[list[float]], empty_price: float) -> tuple[float, float]:
    return (levels[0][0], levels[0][1]) if levels else (empty_price, 0.0)


class ClobCaptureRecorder:
    """Single-consumer: call every method from one thread."""

    def __init__(self, store: CaptureStore, started_ms: int) -> None:
        self._store = store
        self._started_ms = started_ms
        self._windows: dict[WindowKey, _WindowBuffer] = {}
        self._last_top: dict[str, tuple[float, float, float, float]] = {}
        self._last_frame_ms: int | None = None
        self.reconnects = 0
        self.l1_rows = 0
        self.trade_rows = 0
        self.gaps = 0
        self.late_dropped = 0

    def track(self, window: WindowKey, now_ms: int) -> None:
        """Start buffering ``window``; a tracked window with no rows still receives gaps."""
        self._windows.setdefault(window, _WindowBuffer(last_flush_ms=now_ms))

    def record(self, event: MarketEvent, target: CaptureTarget) -> None:
        buffer = self._windows.get(target.window)
        if buffer is None:
            self.late_dropped += 1
            return
        ts_ms = int(event.timestamp.timestamp() * 1000)
        recv_ms = int(event.arrival_timestamp.timestamp() * 1000)
        self._last_frame_ms = recv_ms
        if event.event_type is EventType.BOOK_L2:
            bid, bid_sz = _top(event.payload["bids"], 0.0)
            ask, ask_sz = _top(event.payload["asks"], 1.0)
            top = (bid, bid_sz, ask, ask_sz)
            if self._last_top.get(target.token_id) == top:
                return
            self._last_top[target.token_id] = top
            buffer.tokens.add(target.token_id)
            buffer.l1.append(L1Quote(ts_ms, recv_ms, target.token_id, target.outcome, *top))
            self.l1_rows += 1
        elif event.event_type is EventType.TRADE:
            buffer.trades.append(
                TradePrint(
                    ts_ms,
                    recv_ms,
                    target.token_id,
                    target.outcome,
                    float(event.payload["price"]),
                    float(event.payload["size"]),
                    str(event.payload["side"]),
                )
            )
            self.trade_rows += 1
        else:
            raise ValueError(f"unsupported event type {event.event_type} for {target.token_id}")

    def record_gap(self, start_ms: int, end_ms: int, reason: str) -> None:
        """A feed gap hits every open window and forgets the tops, so the next book re-anchors."""
        gap = CaptureGap(start_ms, end_ms, reason)
        for buffer in self._windows.values():
            buffer.gaps.append(gap)
        self._last_top.clear()
        self.gaps += 1

    def note_reconnect(self) -> None:
        self.reconnects += 1

    def maintain(self, now_ms: int) -> list[WindowKey]:
        """Write out sealed windows and aged open buffers; return the windows sealed now."""
        sealed: list[WindowKey] = []
        for window, buffer in list(self._windows.items()):
            if now_ms >= window.window_end * 1000 + SEAL_GRACE_MS:
                self._flush(window, buffer, now_ms)
                del self._windows[window]
                for token_id in buffer.tokens:
                    self._last_top.pop(token_id, None)
                sealed.append(window)
            elif now_ms - buffer.last_flush_ms >= PART_INTERVAL_MS:
                self._flush(window, buffer, now_ms)
        return sealed

    def flush_all(self, now_ms: int) -> None:
        """Shutdown path: write every open window's buffered rows as a part."""
        for window, buffer in self._windows.items():
            self._flush(window, buffer, now_ms)

    def previous_status(self) -> CaptureStatus | None:
        """What the last process published, read before this one overwrites it."""
        return self._store.read_status()

    def publish_status(self, now_ms: int) -> None:
        self._store.write_status(self._status(now_ms))

    def _status(self, now_ms: int) -> CaptureStatus:
        return CaptureStatus(
            written_at_ms=now_ms,
            started_ms=self._started_ms,
            last_frame_ms=self._last_frame_ms,
            reconnects=self.reconnects,
            open_windows=len(self._windows),
            l1_rows=self.l1_rows,
            trade_rows=self.trade_rows,
            gaps=self.gaps,
        )

    def _flush(self, window: WindowKey, buffer: _WindowBuffer, now_ms: int) -> None:
        for kind, rows in (
            (CaptureKind.L1, buffer.l1),
            (CaptureKind.TRADE, buffer.trades),
            (CaptureKind.GAP, buffer.gaps),
        ):
            if rows:
                self._store.write_part(kind, window, rows, now_ms)
                rows.clear()
        buffer.last_flush_ms = now_ms
