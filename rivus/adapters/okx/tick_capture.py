"""TickCaptureService — continuous tick/depth capture to the archive.

Restart safety: process stop/start boundaries are NOT visible on the live stream,
so :meth:`reconcile_startup_gaps` reads the last archived trade timestamp and
writes a gap ``[last_archived_ts, now)`` per instrument before consuming the
stream. Call it once at startup. A SIGTERM handler (installed by :func:`main`)
flushes buffers on graceful shutdown; SIGKILL can still lose the in-memory
buffer, so deployments that cannot tolerate that should use a small
``flush_every``.

Production wiring uses :class:`OKXTickEventSource` (own module). Tests inject a
deterministic fake. Capture is a STANDALONE opt-in process, not an always-on
service wired into the default local stack.
Gaps are recorded, never interpolated.

``events()`` yields ``MarketEvent`` or ``("gap_open", reason)`` / ``("gap_close", None)``. A
disconnect writes one ``GapRecord`` per captured channel.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Callable, Iterable, Iterator, Protocol

from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.market_data.ticks.records import BookL2Tick, GapRecord, TickChannel, TradeTick

if TYPE_CHECKING:
    from rivus.core.market_data.ticks.archive_store import TickArchiveStore

logger = logging.getLogger(__name__)

# A stream item is either a MarketEvent or a gap sentinel ("gap_open"/"gap_close", payload).
StreamItem = object

# Which channel a given MarketEvent belongs to.
_TRADE_TYPES = (EventType.TRADE,)
_BOOK_TYPES = (EventType.BOOK_L2, EventType.BOOK_L1)


# Unsupported-event ERROR logging: the first few, then every Nth (the counter stays exact).
_UNSUPPORTED_LOG_FIRST = 10
_UNSUPPORTED_LOG_EVERY = 100


class TickEventSource(Protocol):
    """Protocol for a capture event source."""

    is_connected: bool

    def events(self) -> Iterator[StreamItem]: ...


def _channel_for_event(event: MarketEvent) -> TickChannel:
    if event.event_type in _TRADE_TYPES:
        return TickChannel.TRADES
    if event.event_type in _BOOK_TYPES:
        return TickChannel.BOOKS
    raise ValueError(
        f"Capture received unsupported event_type {event.event_type} for {event.instrument_id}"
    )


class _OpenGap:
    """Mutable holder for an in-progress gap awaiting its close timestamp."""

    __slots__ = ("start", "reason")

    def __init__(self, start: datetime, reason: str) -> None:
        self.start = start
        self.reason = reason


class TickCaptureService:
    """Archives a MarketEvent stream as trades/books/gaps."""

    def __init__(
        self,
        store: "TickArchiveStore",
        instruments: Iterable[str],
        source: TickEventSource,
        flush_every: int = 500,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if flush_every < 1:
            raise ValueError(f"flush_every must be >= 1, got {flush_every}")
        self._store = store
        self._instruments = list(instruments)
        self._source = source
        self._flush_every = flush_every
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        # Events of a type the archive cannot store (recorded as gaps, see
        # _record_unsupported_event).
        self.unsupported_event_count = 0

        self._trade_buf: list[TradeTick] = []
        self._book_buf: list[BookL2Tick] = []
        self._gap_buf: list[GapRecord] = []

        # Per-(instrument, channel) last-seen timestamp, for gap-window anchoring.
        self._last_ts: dict[tuple[str, TickChannel], datetime] = {}
        # Per-(instrument, channel) open gap awaiting a close event.
        self._open_gaps: dict[tuple[str, TickChannel], _OpenGap] = {}

    def reconcile_startup_gaps(self, now: datetime | None = None) -> int:
        """Record a gap for the (unobservable) process-down window per instrument.

        On start, for each instrument, find the most recent archived trade
        timestamp and record a ``[last_archived_ts, now)`` gap on the TRADES
        channel. This closes the hole a deploy/crash/restart would otherwise
        leave silent. Instruments with no prior archive have no anchor, so no
        gap is written for them (there is no known-good "before" to bracket).
        Call once, before consuming the stream.
        """
        if now is None:
            now = datetime.now(timezone.utc)

        written = 0
        for instrument_id in self._instruments:
            last_ts = self._last_archived_trade_ts(instrument_id, now)
            if last_ts is None:
                continue
            if last_ts >= now:
                # Clock skew or a same-instant archive; nothing to bracket.
                continue
            self._gap_buf.append(
                GapRecord(
                    instrument_id=instrument_id,
                    channel=TickChannel.TRADES,
                    gap_start=last_ts,
                    gap_end=now,
                    reason="process_restart",
                )
            )
            written += 1
            logger.warning(
                "Startup reconciliation gap recorded",
                extra={
                    "instrument": instrument_id,
                    "gap_start": last_ts.isoformat(),
                    "gap_end": now.isoformat(),
                },
            )
        self.flush()
        return written

    def _last_archived_trade_ts(self, instrument_id: str, now: datetime) -> datetime | None:
        """Most recent archived trade timestamp for ``instrument_id``."""
        horizon_days = 30
        today = now.astimezone(timezone.utc).date()
        for back in range(horizon_days + 1):
            day = (today - timedelta(days=back)).isoformat()
            if not self._store.has_trades(instrument_id, day):
                continue
            trades = self._store.load_trades(instrument_id, day)
            if trades:
                return max(t.timestamp for t in trades)
        return None

    def run_until_source_exhausted(self) -> None:
        """Drain the source, archiving everything, then flush remaining buffers."""
        try:
            for item in self._source.events():
                self._handle(item)
                if self._pending_count() >= self._flush_every:
                    self.flush()
        finally:
            # Also on a source error or SystemExit (the SIGTERM handler): the capture stopped
            # observing here, so a gap still open is a hole that must reach the archive.
            self._close_gaps_open_at_stream_end()
            self.flush()

    def _close_gaps_open_at_stream_end(self) -> None:
        """SO-13: a gap with no later real event is still a hole; write it up to the drain end."""
        drain_end = self._clock()
        for (instrument_id, channel), gap in list(self._open_gaps.items()):
            if drain_end <= gap.start:
                logger.warning(
                    "Open gap not after its start at stream end; discarding degenerate gap",
                    extra={"instrument": instrument_id, "channel": channel.value},
                )
                continue
            self._gap_buf.append(
                GapRecord(
                    instrument_id=instrument_id,
                    channel=channel,
                    gap_start=gap.start,
                    gap_end=drain_end,
                    reason=f"{gap.reason}:unclosed_at_stream_end",
                )
            )
        self._open_gaps.clear()

    def _handle(self, item: StreamItem) -> None:
        if isinstance(item, MarketEvent):
            self._handle_event(item)
            return
        if isinstance(item, tuple) and len(item) == 2:
            kind, payload = item
            if kind == "gap_open":
                self._on_gap_open(str(payload))
                return
            if kind == "gap_close":
                # Each channel's gap closes at its next real event; nothing now.
                return
        raise ValueError(f"Unrecognized stream item: {item!r}")

    def _handle_event(self, event: MarketEvent) -> None:
        if event.event_type not in _TRADE_TYPES and event.event_type not in _BOOK_TYPES:
            self._record_unsupported_event(event)
            return
        channel = _channel_for_event(event)

        # If this (instrument, channel) has an open gap, this event closes it.
        gap_key = (event.instrument_id, channel)
        open_gap = self._open_gaps.pop(gap_key, None)
        if open_gap is not None:
            self._close_gap(event.instrument_id, channel, open_gap, event.timestamp)

        if channel == TickChannel.TRADES:
            self._trade_buf.append(_trade_tick_from_event(event))
        else:
            self._book_buf.append(_book_tick_from_event(event))
        self._last_ts[gap_key] = event.timestamp

    def _record_unsupported_event(self, event: MarketEvent) -> None:
        """SO-13: an event the archive cannot store is an explicit gap, never a silent drop.

        The event is counted and logged at ERROR (the first ``_UNSUPPORTED_LOG_FIRST`` events,
        then every ``_UNSUPPORTED_LOG_EVERY``-th, so a flooding feed cannot flood the log; the
        counter stays exact). For every channel already seen on this instrument a gap is opened
        at that channel's last-seen timestamp (reason ``unsupported_event_type:<type>``) unless
        one is already open; it closes at the channel's next real event through the normal
        path, so consecutive unsupported events and an overlapping disconnect gap coalesce into
        one record and replay fails loud over the window. A channel never seen on this
        instrument has nothing to anchor on; the counter and log still surface it. One
        unsupported event does not stop the drain.
        """
        self.unsupported_event_count += 1
        count = self.unsupported_event_count
        if count <= _UNSUPPORTED_LOG_FIRST or count % _UNSUPPORTED_LOG_EVERY == 0:
            logger.error(
                "capture_unsupported_event",
                extra={
                    "instrument": event.instrument_id,
                    "event_type": event.event_type.value,
                    "event_ts": event.timestamp.isoformat(),
                    "unsupported_total": count,
                },
            )
        reason = f"unsupported_event_type:{event.event_type.value}"
        for (instrument_id, channel), last_ts in self._last_ts.items():
            key = (instrument_id, channel)
            if instrument_id == event.instrument_id and key not in self._open_gaps:
                self._open_gaps[key] = _OpenGap(start=last_ts, reason=reason)

    def _on_gap_open(self, reason: str) -> None:
        # A disconnect drops every captured channel. Open one gap per
        # (instrument, channel) we have seen data for, anchored at that
        # channel's last-seen timestamp.
        opened = 0
        for (instrument_id, channel), last_ts in self._last_ts.items():
            key = (instrument_id, channel)
            if key in self._open_gaps:
                continue  # Already tracking a gap for this stream.
            self._open_gaps[key] = _OpenGap(start=last_ts, reason=reason)
            opened += 1
        if opened == 0:
            logger.warning("Gap opened before any data seen; nothing to anchor — skipping")
            return
        logger.warning("Capture gap opened", extra={"reason": reason, "streams": opened})

    def _close_gap(
        self,
        instrument_id: str,
        channel: TickChannel,
        gap: "_OpenGap",
        gap_end: datetime,
    ) -> None:
        if gap_end <= gap.start:
            # Out-of-order print inside the gap window — cannot bracket; drop it.
            logger.warning(
                "Gap close event not after gap start; discarding degenerate gap",
                extra={
                    "instrument": instrument_id,
                    "channel": channel.value,
                    "gap_start": gap.start.isoformat(),
                    "event_ts": gap_end.isoformat(),
                },
            )
            return
        record = GapRecord(
            instrument_id=instrument_id,
            channel=channel,
            gap_start=gap.start,
            gap_end=gap_end,
            reason=gap.reason,
        )
        self._gap_buf.append(record)
        logger.warning(
            "Capture gap closed",
            extra={
                "instrument": instrument_id,
                "channel": channel.value,
                "gap_start": record.gap_start.isoformat(),
                "gap_end": record.gap_end.isoformat(),
                "reason": record.reason,
            },
        )

    def _pending_count(self) -> int:
        return len(self._trade_buf) + len(self._book_buf) + len(self._gap_buf)

    def flush(self) -> None:
        if self._trade_buf:
            self._store.append_trades(self._trade_buf)
            self._trade_buf = []
        if self._book_buf:
            self._store.append_books(self._book_buf)
            self._book_buf = []
        if self._gap_buf:
            self._store.append_gaps(self._gap_buf)
            self._gap_buf = []


def _trade_tick_from_event(event: MarketEvent) -> TradeTick:
    payload = event.payload
    return TradeTick(
        instrument_id=event.instrument_id,
        timestamp=event.timestamp,
        sequence=event.sequence,
        price=Decimal(str(payload["price"])),
        size=Decimal(str(payload["size"])),
        side=str(payload["side"]),
        trade_id=str(payload["trade_id"]),
    )


def _book_tick_from_event(event: MarketEvent) -> BookL2Tick:
    payload = event.payload
    return BookL2Tick(
        instrument_id=event.instrument_id,
        timestamp=event.timestamp,
        sequence=event.sequence,
        bids=[(Decimal(str(p)), Decimal(str(s))) for p, s in payload["bids"]],
        asks=[(Decimal(str(p)), Decimal(str(s))) for p, s in payload["asks"]],
        # checksum is genuinely optional in the OKX book payload boundary.
        checksum=str(payload["checksum"]) if "checksum" in payload else None,
    )
