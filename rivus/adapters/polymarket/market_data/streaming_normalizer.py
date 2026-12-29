"""Normalize Polymarket market-channel frames into canonical V3 events."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Callable, Iterable, Mapping

from rivus.core.contracts.market_event import EventHeader, MarketEvent
from rivus.core.infra.storage.json_value import JsonValue


class PolymarketMarketEventType(StrEnum):
    """Event and control payload types emitted on the market channel."""

    BOOK = "book"
    PRICE_CHANGE = "price_change"
    LAST_TRADE_PRICE = "last_trade_price"
    PONG = "pong"
    SUBSCRIBED = "subscribed"
    ERROR = "error"
    BEST_BID_ASK = "best_bid_ask"
    NEW_MARKET = "new_market"
    MARKET_RESOLVED = "market_resolved"
    TICK_SIZE_CHANGE = "tick_size_change"


_NON_MARKET_FRAME_TYPES = frozenset(
    {
        PolymarketMarketEventType.PONG,
        PolymarketMarketEventType.SUBSCRIBED,
        PolymarketMarketEventType.BEST_BID_ASK,
        PolymarketMarketEventType.NEW_MARKET,
        PolymarketMarketEventType.MARKET_RESOLVED,
        PolymarketMarketEventType.TICK_SIZE_CHANGE,
    }
)

# A booked token's ``book`` arrives within 0.16-0.36s of any kind of subscribe. A token still
# without one after this is resubscribed, with the wait doubling to the cap (closed markets never
# get a book).
_FIRST_BOOK_TIMEOUT_SEC = 10.0
_MAX_RESUBSCRIBE_DELAY_SEC = 300.0
# A match the venue splits over two frames disagrees with its own top for one frame
# (10 of 40,546 checks; the next frame healed each with the same timestamp).
_TOP_MISMATCH_GRACE_SEC = 1.0

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PolymarketTradePrint:
    """One last-trade print as the venue sent it; ``side`` is the venue's BUY/SELL text."""

    price: float
    size: float
    side: str
    trade_id: str


@dataclass
class _TokenBook:
    """One token's book, anchored on a ``book`` frame of the current subscription."""

    bids: dict[float, float]
    asks: dict[float, float]
    anchor_ts: datetime
    last_ts: datetime
    level_ts: dict[tuple[str, float], datetime] = field(default_factory=dict)
    mismatch_since: float | None = None


class PolymarketStreamingNormalizer:
    """Thread-safe order-book state and token-to-contract event normalization.

    The market channel carries no ordering id, so ``sequence`` is a local per-token
    ordinal. A ``book`` frame is the only anchor: changes without one are dropped.
    Each ``price_change`` states the venue's best bid and ask after it; a book that
    still disagrees on the following frame, or after the grace period, is discarded
    and its token resubscribed.
    """

    PROVIDER = "polymarket"

    def __init__(
        self,
        token_to_instrument: Mapping[str, str] | None = None,
        *,
        ignored_token_ids: Iterable[str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._token_to_instrument: dict[str, str] = {}
        self._ignored_token_ids: set[str] = set()
        self._books: dict[str, _TokenBook] = {}
        # token -> (when to resubscribe it if it has no book, how long to wait after that).
        # Kept across snapshots: only a change that agrees with the venue's top clears it.
        self._awaiting_book: dict[str, tuple[float, float]] = {}
        self._warned_unanchored: set[str] = set()
        self._clock = clock
        self.unanchored_changes_dropped = 0
        self.stale_updates_dropped = 0
        self._seq: dict[str, int] = {}
        self._lock = threading.Lock()
        self.register_tokens(
            token_to_instrument or {},
            ignored_token_ids=ignored_token_ids,
        )

    def register_tokens(
        self,
        token_to_instrument: Mapping[str, str],
        *,
        ignored_token_ids: Iterable[str] | None = None,
    ) -> None:
        """Publish accepted YES and ignored sibling-NO tokens before subscribing."""
        accepted_tokens = set(token_to_instrument)
        ignored_tokens = set(ignored_token_ids or ())
        with self._lock:
            conflicts = {
                token: (self._token_to_instrument[token], instrument)
                for token, instrument in token_to_instrument.items()
                if token in self._token_to_instrument
                and self._token_to_instrument[token] != instrument
            }
            if conflicts:
                raise ValueError(f"Conflicting Polymarket token mappings {conflicts}")
            role_conflicts = (
                accepted_tokens.intersection(ignored_tokens)
                | accepted_tokens.intersection(self._ignored_token_ids)
                | ignored_tokens.intersection(self._token_to_instrument)
            )
            if role_conflicts:
                raise ValueError(
                    "Polymarket tokens cannot be both accepted and ignored: "
                    f"{sorted(role_conflicts)}"
                )
            self._token_to_instrument.update(token_to_instrument)
            self._ignored_token_ids.update(ignored_tokens)

    def expect_books(self, token_ids: Iterable[str]) -> None:
        """Discard these tokens' books and wait for the snapshot of a new subscription."""
        with self._lock:
            for token_id in token_ids:
                self._books.pop(token_id, None)
                self._awaiting_book[token_id] = (
                    self._clock() + _FIRST_BOOK_TIMEOUT_SEC,
                    _FIRST_BOOK_TIMEOUT_SEC * 2,
                )

    def reset_books(self, token_ids: Iterable[str]) -> None:
        """A new connection: drop every book and expect one for each subscribed token."""
        with self._lock:
            self._books.clear()
            self._awaiting_book.clear()
        self.expect_books(token_ids)

    def forget_books(self, token_ids: Iterable[str]) -> None:
        """Drop unsubscribed tokens' books."""
        with self._lock:
            for token_id in token_ids:
                self._books.pop(token_id, None)
                self._awaiting_book.pop(token_id, None)

    def due_resubscriptions(self) -> list[str]:
        """Tokens to unsubscribe and subscribe again to get a fresh snapshot."""
        with self._lock:
            now = self._clock()
            for token_id, book in list(self._books.items()):
                since = book.mismatch_since
                if since is not None and now - since >= _TOP_MISMATCH_GRACE_SEC:
                    self._discard_for_resync_locked(token_id, now)
            due = [
                token
                for token, (due_at, _) in self._awaiting_book.items()
                if due_at <= now and token not in self._books
            ]
            for token_id in due:
                delay = self._awaiting_book[token_id][1]
                self._awaiting_book[token_id] = (
                    now + delay,
                    min(delay * 2, _MAX_RESUBSCRIBE_DELAY_SEC),
                )
            return sorted(due)

    def apply_ws_book_snapshot(
        self,
        token_id: str,
        bids: list[dict[str, str]],
        asks: list[dict[str, str]],
        ts: datetime,
    ) -> MarketEvent | None:
        """Anchor the token's book; ``None`` for one older than an applied change."""
        instrument_id = self._canonical_instrument(token_id)
        with self._lock:
            current = self._books.get(token_id)
            if current is not None and ts < current.last_ts:
                self.stale_updates_dropped += 1
                logger.warning("polymarket_book_older_than_applied", extra={"token": token_id})
                return None
            book = _TokenBook(
                bids=self._levels(bids), asks=self._levels(asks), anchor_ts=ts, last_ts=ts
            )
            self._books[token_id] = book
            self._warned_unanchored.discard(token_id)
            return self._book_event_locked(token_id, instrument_id, ts, book.bids, book.asks)

    def apply_price_change(
        self,
        token_id: str,
        changes: list[dict[str, str]],
        ts: datetime,
    ) -> MarketEvent | None:
        """Apply one frame's changes for a token and return the book to publish, if any.

        An empty book withdraws the published one: the result disagreed with the
        venue's own best bid and ask.
        """
        instrument_id = self._canonical_instrument(token_id)
        parsed: list[tuple[str, float, float]] = []
        for change in changes:
            if not {"price", "size", "side"}.issubset(change):
                raise ValueError("Polymarket price_change entry is missing price, size, or side")
            side = str(change["side"]).upper()
            if side not in {"BUY", "SELL"}:
                raise ValueError(f"Unsupported Polymarket book side {side!r}")
            parsed.append((side, float(change["price"]), float(change["size"])))
        with self._lock:
            book = self._books.get(token_id)
            if book is None:
                self.unanchored_changes_dropped += len(parsed)
                if token_id not in self._warned_unanchored:
                    self._warned_unanchored.add(token_id)
                    logger.warning(
                        "polymarket_price_change_before_book",
                        extra={"token": token_id, "changes": len(parsed)},
                    )
                return None
            applied = 0
            for side, price, size in parsed:
                # An older change never overwrites a newer size of the same level.
                if ts < book.level_ts.get((side, price), book.anchor_ts):
                    self.stale_updates_dropped += 1
                    continue
                book.level_ts[(side, price)] = ts
                target = book.bids if side == "BUY" else book.asks
                if size == 0.0:
                    target.pop(price, None)
                else:
                    target[price] = size
                applied += 1
            if not applied:
                return None
            book.last_ts = max(book.last_ts, ts)
            if self._top_matches(book, changes[-1]):
                book.mismatch_since = None
                self._awaiting_book.pop(token_id, None)  # healthy: the backoff starts over
                return self._book_event_locked(
                    token_id, instrument_id, book.last_ts, book.bids, book.asks
                )
            if book.mismatch_since is None:
                book.mismatch_since = self._clock()
                return self._book_event_locked(token_id, instrument_id, book.last_ts, {}, {})
            self._discard_for_resync_locked(token_id, self._clock())
            return None

    def _discard_for_resync_locked(self, token_id: str, now: float) -> None:
        logger.warning("polymarket_book_top_mismatch", extra={"token": token_id})
        del self._books[token_id]
        # At once the first time; an entry already there keeps its later time and longer wait.
        self._awaiting_book.setdefault(token_id, (now, _FIRST_BOOK_TIMEOUT_SEC))

    @staticmethod
    def _top_matches(book: _TokenBook, change: dict[str, str]) -> bool:
        if "best_bid" not in change or "best_ask" not in change:
            return True
        # The venue states an empty side as best_bid "0" or best_ask "1".
        return float(change["best_bid"]) == max(book.bids, default=0.0) and float(
            change["best_ask"]
        ) == min(book.asks, default=1.0)

    @staticmethod
    def _levels(entries: list[dict[str, str]]) -> dict[float, float]:
        return {
            float(entry["price"]): float(entry["size"])
            for entry in entries
            if float(entry["size"]) > 0
        }

    def _book_event_locked(
        self,
        token_id: str,
        instrument_id: str,
        ts: datetime,
        bids: Mapping[float, float],
        asks: Mapping[float, float],
    ) -> MarketEvent:
        return MarketEvent.create_book_l2_event(
            EventHeader(
                instrument_id=instrument_id,
                timestamp=ts,
                sequence=self._next_seq(token_id),
                provider=self.PROVIDER,
            ),
            bids=[[price, bids[price]] for price in sorted(bids, reverse=True)],
            asks=[[price, asks[price]] for price in sorted(asks)],
        )

    def make_trade_event(
        self, token_id: str, trade: PolymarketTradePrint, ts: datetime
    ) -> MarketEvent:
        instrument_id = self._canonical_instrument(token_id)
        normalized_side = trade.side.upper()
        if normalized_side not in {"BUY", "SELL"}:
            raise ValueError(f"Unsupported Polymarket trade side {trade.side!r}")
        with self._lock:
            sequence = self._next_seq(token_id)
        return MarketEvent.create_trade_event(
            EventHeader(
                instrument_id=instrument_id, timestamp=ts, sequence=sequence, provider=self.PROVIDER
            ),
            price=trade.price,
            size=trade.size,
            side="buy" if normalized_side == "BUY" else "sell",
            trade_id=trade.trade_id,
        )

    def normalize_ws_frames(
        self,
        raw: JsonValue,
        *,
        connection_sequence: int = 0,
    ) -> list[MarketEvent]:
        """Normalize one server payload; timestamps are strictly milliseconds."""
        frames = raw if isinstance(raw, list) else [raw]
        events: list[MarketEvent] = []
        for frame_ordinal, frame in enumerate(frames):
            if not isinstance(frame, dict):
                raise TypeError("Polymarket WebSocket batch contains a non-object frame")
            frame_type = self._frame_type(frame)
            if frame_type in _NON_MARKET_FRAME_TYPES:
                continue
            if frame_type == PolymarketMarketEventType.ERROR:
                raise ConnectionError("Polymarket WebSocket returned an error frame")
            timestamp = self._parse_timestamp_ms(frame.get("timestamp"))
            events.extend(
                self._market_frame_events(
                    frame, frame_type, timestamp, connection_sequence, frame_ordinal
                )
            )
        return events

    @staticmethod
    def _frame_type(frame: dict[str, Any]) -> PolymarketMarketEventType:
        raw_frame_type = frame.get("event_type") or frame.get("type")
        try:
            return PolymarketMarketEventType(str(raw_frame_type))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Unsupported Polymarket subscribed event type {raw_frame_type!r}"
            ) from exc

    def _market_frame_events(
        self,
        frame: dict[str, Any],
        frame_type: PolymarketMarketEventType,
        timestamp: datetime,
        connection_sequence: int,
        frame_ordinal: int,
    ) -> list[MarketEvent]:
        """Events one book / last-trade / price-change frame yields (none for an ignored token)."""
        if frame_type == PolymarketMarketEventType.BOOK:
            token_id = self._required_token(frame)
            if self._is_ignored_token(token_id):
                return []
            book = self.apply_ws_book_snapshot(
                token_id,
                self._required_list(frame, "bids"),
                self._required_list(frame, "asks"),
                timestamp,
            )
            return [] if book is None else [book]
        if frame_type == PolymarketMarketEventType.LAST_TRADE_PRICE:
            token_id = self._required_token(frame)
            if self._is_ignored_token(token_id):
                return []
            price = self._positive_number(frame, "price")
            size = self._positive_number(frame, "size")
            trade_id = self._trade_id(token_id, frame, connection_sequence, frame_ordinal)
            return [
                self.make_trade_event(
                    token_id,
                    PolymarketTradePrint(price, size, str(frame.get("side", "")), trade_id),
                    timestamp,
                )
            ]
        events: list[MarketEvent] = []
        if frame_type == PolymarketMarketEventType.PRICE_CHANGE:
            changes_by_token: dict[str, list[dict[str, str]]] = {}
            for change in self._required_list(frame, "price_changes"):
                if not isinstance(change, dict):
                    raise TypeError("Polymarket price_changes contains a non-object entry")
                token_id = self._required_token(change)
                if not self._is_ignored_token(token_id):
                    changes_by_token.setdefault(token_id, []).append(change)
            for token_id, changes in changes_by_token.items():
                event = self.apply_price_change(token_id, changes, timestamp)
                if event is not None:
                    events.append(event)
        return events

    def normalize_ws_frame(self, raw: dict[str, JsonValue]) -> MarketEvent | None:
        """Compatibility wrapper for callers expecting at most one event."""
        events = self.normalize_ws_frames(raw)
        if len(events) > 1:
            raise ValueError("Frame normalized to multiple events; use normalize_ws_frames()")
        return events[0] if events else None

    def _canonical_instrument(self, token_id: str) -> str:
        if not token_id:
            raise ValueError("Polymarket event is missing asset_id")
        if self._token_to_instrument:
            with self._lock:
                try:
                    return self._token_to_instrument[token_id]
                except KeyError as exc:
                    raise ValueError(f"Unknown Polymarket YES token {token_id!r}") from exc
        return f"polymarket:{token_id}"

    def _is_ignored_token(self, token_id: str) -> bool:
        with self._lock:
            return token_id in self._ignored_token_ids

    @staticmethod
    def _parse_timestamp_ms(value: object) -> datetime:
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise TypeError("Polymarket event timestamp must be numeric milliseconds")
        try:
            milliseconds = float(value)
        except ValueError as exc:
            raise ValueError("Polymarket event timestamp must be numeric milliseconds") from exc
        if milliseconds < 1_000_000_000_000:
            raise ValueError("Polymarket event timestamp must use milliseconds")
        return datetime.fromtimestamp(milliseconds / 1000.0, tz=timezone.utc)

    @staticmethod
    def _required_token(frame: dict[str, Any]) -> str:
        token_id = frame.get("asset_id")
        if not isinstance(token_id, str) or not token_id.strip():
            raise ValueError("Polymarket subscribed event is missing asset_id")
        return token_id

    @staticmethod
    def _required_list(frame: dict[str, Any], field: str) -> list[Any]:
        value = frame.get(field)
        if not isinstance(value, list):
            raise TypeError(f"Polymarket event field {field!r} must be a list")
        return value

    @staticmethod
    def _positive_number(frame: dict[str, Any], field: str) -> float:
        try:
            value = float(frame[field])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Polymarket trade field {field!r} must be numeric") from exc
        if value <= 0:
            raise ValueError(f"Polymarket trade field {field!r} must be positive")
        return value

    @staticmethod
    def _trade_id(
        token_id: str,
        frame: dict[str, Any],
        connection_sequence: int,
        ordinal: int,
    ) -> str:
        stable = "|".join(
            (
                token_id,
                str(frame.get("timestamp")),
                str(frame.get("price")),
                str(frame.get("size")),
                str(frame.get("side")),
                str(frame.get("trade_id", "")),
                str(connection_sequence),
                str(ordinal),
            )
        )
        return f"polymarket-{hashlib.sha256(stable.encode()).hexdigest()[:32]}"

    def _next_seq(self, token_id: str) -> int:
        sequence = self._seq.get(token_id, -1) + 1
        self._seq[token_id] = sequence
        return sequence
