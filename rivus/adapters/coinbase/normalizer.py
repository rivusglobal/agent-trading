"""Coinbase WebSocket normalizer: level2 books (sequence-gap resync) and market_trades."""

from __future__ import annotations

import heapq
import logging
import time
from collections import OrderedDict
from datetime import datetime, timezone
from decimal import Decimal
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple, TypedDict

from rivus.adapters.coinbase.constant import (
    COINBASE_BOOK_EMIT_DEPTH,
    COINBASE_FIRST_BOOK_TIMEOUT_SECONDS,
    COINBASE_GAP_MAX_HELD_MESSAGES,
    COINBASE_GAP_MAX_WAIT_SECONDS,
    COINBASE_MAX_RESUBSCRIBE_DELAY_SECONDS,
    COINBASE_SEEN_TRADES_MAX_PER_PRODUCT,
)
from rivus.core.contracts.market_event import (
    EventHeader,
    EventType,
    MarketEvent,
    top_n_book_checksum,
)

logger = logging.getLogger(__name__)


class CoinbaseLevelUpdate(TypedDict):
    side: str
    price_level: str
    new_quantity: str


class CoinbaseMarketTrade(TypedDict):
    trade_id: str
    product_id: str
    price: str
    size: str
    side: str
    time: str


class CoinbaseChannelEvent(TypedDict, total=False):
    type: str
    product_id: str
    updates: list[CoinbaseLevelUpdate]
    trades: list[CoinbaseMarketTrade]


class CoinbaseFrame(TypedDict, total=False):
    """One decoded websocket message; ``message`` carries the text of an error frame."""

    channel: str
    type: str
    message: str
    sequence_num: int
    timestamp: str
    events: list[CoinbaseChannelEvent]


class CoinbaseNormalizer:
    """Normalize Coinbase WebSocket messages to MarketEvent format.

    level2 sends one snapshot per product and then only changed levels (``new_quantity`` 0 deletes
    one), so the full book is kept here and each event carries its top levels. Updates before a
    snapshot are dropped. ``on_resync`` asks for new snapshots of the products without a book: at
    once after a discard, then with a doubling wait. ``market_trades`` events are never held; each
    batch is deduplicated by ``trade_id`` across reconnects and emitted oldest-first by trade time.
    ``sequence_num`` is one counter per connection across every channel and product, so continuity
    is checked on the connection. On a hole the books are withdrawn and later book messages held
    until it fills; past the bound the books are discarded.
    """

    def __init__(
        self,
        *,
        on_resync: Callable[[List[str]], None],
        clock: Callable[[], float] = time.monotonic,
    ):
        self._on_resync = on_resync
        self._clock = clock
        self.unanchored_updates_dropped = 0
        # Exchange-global per-product trade dedup and live-start floor survive connection resets so
        # reconnect snapshots never double-count trades or replay pre-subscription history.
        self._seen_trades: Dict[str, OrderedDict[str, None]] = {}
        self._trade_floor_time: Dict[str, datetime] = {}
        self.reset()

    def reset(self) -> None:
        """Forget the connection: sequence numbers restart and books need new snapshots."""
        self._books: Dict[str, Tuple[Dict[float, float], Dict[float, float]]] = {}
        # Products this connection subscribed (``expect_books``).
        self._products: Set[str] = set()
        self._warned_unanchored: Set[str] = set()
        # While a product has no book: (when to resubscribe, how long to wait after that).
        self._resync: Optional[Tuple[float, float]] = None
        self._expected_sequence: Optional[int] = None
        # Messages past a hole by sequence_num; ``None`` marks one already delivered.
        self._held: Dict[int, Optional[CoinbaseFrame]] = {}
        self._gap_since: Optional[float] = None

    def withdraw_books(self) -> List[MarketEvent]:
        """An empty book for every book of this connection, which has ended; then reset."""
        sequence = self._expected_sequence
        events = [] if sequence is None else self._withdrawals(datetime.now(timezone.utc), sequence)
        self.reset()
        return events

    def expect_books(self, product_ids: Sequence[str]) -> None:
        """Declare the connection's subscribed products; each is asked for until it has a book."""
        self._products.update(product_ids)

    def normalize_batch(self, raw_message: CoinbaseFrame) -> List[MarketEvent]:
        """Convert Coinbase message to a list of MarketEvents."""
        events = self._sequenced_events(raw_message)
        # Checked on every message: heartbeats keep arriving when no book does.
        self._resubscribe_missing_books()
        return events

    def _resubscribe_missing_books(self) -> None:
        missing = sorted(self._products - self._books.keys())
        if not missing:
            self._resync = None
            return
        now = self._clock()
        if self._resync is None:
            wait = COINBASE_FIRST_BOOK_TIMEOUT_SECONDS
            self._resync = (now + wait, wait * 2)
        due_at, delay = self._resync
        if now < due_at:
            return
        self._resync = (now + delay, min(delay * 2, COINBASE_MAX_RESUBSCRIBE_DELAY_SECONDS))
        logger.warning(
            "coinbase_book_resubscribe",
            extra={"products": missing, "updates_dropped": self.unanchored_updates_dropped},
        )
        self._on_resync(missing)

    def _sequenced_events(self, raw_message: CoinbaseFrame) -> List[MarketEvent]:
        if "sequence_num" not in raw_message:
            logger.warning(
                "coinbase_unsequenced_message",
                extra={
                    "message_type": raw_message.get("type"),
                    "detail": raw_message.get("message"),
                },
            )
            return []
        sequence = raw_message["sequence_num"]
        if self._expected_sequence is None:
            self._expected_sequence = sequence
        if sequence < self._expected_sequence:
            logger.warning(
                "coinbase_stale_message",
                extra={"sequence_num": sequence, "expected": self._expected_sequence},
            )
            return []
        if sequence > self._expected_sequence:
            return self._hold(sequence, raw_message)

        events = self._apply_message(raw_message)
        self._expected_sequence += 1
        if self._gap_since is None:
            return events
        while self._expected_sequence in self._held:
            held = self._held.pop(self._expected_sequence)
            if held is not None:
                events.extend(self._apply_message(held))
            self._expected_sequence += 1
        trades = [event for event in events if event.event_type == EventType.TRADE]
        if self._held:
            return trades
        self._gap_since = None
        timestamp = self._parse_timestamp(raw_message["timestamp"])
        return trades + [
            self._book_event(product_id, timestamp, self._expected_sequence - 1, book)
            for product_id, book in self._books.items()
        ]

    def _hold(self, sequence: int, message: CoinbaseFrame) -> List[MarketEvent]:
        """A message past a hole: pass trades, hold the rest, give up past the bound."""
        events: List[MarketEvent] = []
        if self._gap_since is None:
            self._gap_since = self._clock()
            logger.warning(
                "coinbase_sequence_gap",
                extra={"expected": self._expected_sequence, "received": sequence},
            )
            events = self._withdrawals(self._parse_timestamp(message["timestamp"]), sequence)
        if message.get("channel") == "market_trades":
            events.extend(self._apply_message(message))
            self._held[sequence] = None
        else:
            self._held[sequence] = message
        if (
            len(self._held) > COINBASE_GAP_MAX_HELD_MESSAGES
            or self._clock() - self._gap_since > COINBASE_GAP_MAX_WAIT_SECONDS
        ):
            logger.warning(
                "coinbase_book_resync",
                extra={"missing_from": self._expected_sequence, "held": len(self._held)},
            )
            self._expected_sequence = max(self._held) + 1
            self._books.clear()
            self._held.clear()
            self._gap_since = None
            # Due now: normalize_batch asks for the snapshots before it returns.
            self._resync = (self._clock(), COINBASE_FIRST_BOOK_TIMEOUT_SECONDS)
        return events

    def _apply_message(self, raw_message: CoinbaseFrame) -> List[MarketEvent]:
        channel = raw_message.get("channel")
        if channel == "l2_data":
            return self._normalize_l2_events(raw_message)
        elif channel == "market_trades":
            return self._normalize_market_trade_events(raw_message)
        elif channel in ("subscriptions", "heartbeats"):
            return []
        else:
            logger.warning(f"Unknown channel: {channel}")
            return []

    def _normalize_l2_events(self, message: CoinbaseFrame) -> List[MarketEvent]:
        """Apply every L2 event of the message and emit each resulting book."""
        timestamp = self._parse_timestamp(message["timestamp"])
        sequence = message["sequence_num"]

        result: List[MarketEvent] = []
        for event in message.get("events", []):
            product_id = event["product_id"]
            if event["type"] == "snapshot":
                self._books[product_id] = ({}, {})
                self._warned_unanchored.discard(product_id)
            elif product_id not in self._books:
                self.unanchored_updates_dropped += 1
                if product_id not in self._warned_unanchored:
                    self._warned_unanchored.add(product_id)
                    logger.warning(
                        "coinbase_l2_update_before_snapshot",
                        extra={"product_id": product_id, "sequence_num": sequence},
                    )
                continue
            book = self._books[product_id]
            sides = {"bid": book[0], "offer": book[1]}
            for update in event["updates"]:
                levels = sides[update["side"]]
                price = float(update["price_level"])
                size = float(update["new_quantity"])
                if size == 0:
                    levels.pop(price, None)
                else:
                    levels[price] = size
            result.append(self._book_event(product_id, timestamp, sequence, book))

        return result

    def _withdrawals(self, timestamp: datetime, sequence: int) -> List[MarketEvent]:
        return [
            self._book_event(product_id, timestamp, sequence, ({}, {}))
            for product_id in self._books
        ]

    def _book_event(
        self,
        product_id: str,
        timestamp: datetime,
        sequence: int,
        book: Tuple[Dict[float, float], Dict[float, float]],
    ) -> MarketEvent:
        bid_levels, ask_levels = book
        bids = [
            [price, bid_levels[price]]
            for price in heapq.nlargest(COINBASE_BOOK_EMIT_DEPTH, bid_levels)
        ]
        asks = [
            [price, ask_levels[price]]
            for price in heapq.nsmallest(COINBASE_BOOK_EMIT_DEPTH, ask_levels)
        ]
        return MarketEvent.create_book_l2_event(
            EventHeader(
                instrument_id=self._format_instrument_id(product_id),
                timestamp=timestamp,
                sequence=sequence,
                provider="coinbase",
                arrival_timestamp=datetime.now(timezone.utc),
            ),
            bids=bids,
            asks=asks,
            checksum=top_n_book_checksum(bids, asks),
        )

    def _record_seen_trade(self, product_id: str, trade_id: str) -> bool:
        """Record ``trade_id`` for ``product_id``; return False if already seen."""
        seen = self._seen_trades.setdefault(product_id, OrderedDict())
        if trade_id in seen:
            return False
        if len(seen) >= COINBASE_SEEN_TRADES_MAX_PER_PRODUCT:
            seen.popitem(last=False)
        seen[trade_id] = None
        return True

    def _trade_sort_key(self, trade: CoinbaseMarketTrade) -> Tuple[datetime, int, int, str]:
        ts = self._parse_timestamp(trade["time"])
        tid = trade["trade_id"]
        if tid.isascii() and tid.isdigit():
            return (ts, 0, int(tid), tid)
        return (ts, 1, 0, tid)

    def _normalize_market_trade_events(self, message: CoinbaseFrame) -> List[MarketEvent]:
        """Normalize every market_trades event, deduped by trade_id and sorted oldest-first."""
        sequence = message["sequence_num"]
        arrival = datetime.now(timezone.utc)
        emitted: List[Tuple[Tuple[datetime, int, int, str], MarketEvent]] = []

        for event in message.get("events", []):
            is_snapshot = event.get("type") == "snapshot"
            raw_trades = event.get("trades", [])
            if not raw_trades:
                continue
            ordered = sorted(
                ((self._trade_sort_key(trade), trade) for trade in raw_trades),
                key=lambda item: item[0],
            )
            initial_snapshot_products: Set[str] = (
                {
                    trade["product_id"]
                    for _, trade in ordered
                    if trade["product_id"] not in self._trade_floor_time
                }
                if is_snapshot
                else set()
            )
            for sort_key, trade in ordered:
                ts = sort_key[0]
                product_id = trade["product_id"]
                trade_id = trade["trade_id"]
                if product_id in initial_snapshot_products:
                    self._record_seen_trade(product_id, trade_id)
                    floor = self._trade_floor_time.get(product_id)
                    if floor is None or ts > floor:
                        self._trade_floor_time[product_id] = ts
                    continue
                if is_snapshot and ts < self._trade_floor_time[product_id]:
                    continue
                if not self._record_seen_trade(product_id, trade_id):
                    continue
                if product_id not in self._trade_floor_time:
                    self._trade_floor_time[product_id] = ts

                instrument_id = self._format_instrument_id(product_id)
                price = float(Decimal(trade["price"]))
                size = float(Decimal(trade["size"]))
                raw_side = trade.get("side", "").lower()
                side = raw_side if raw_side in ("buy", "sell") else "unknown"
                emitted.append(
                    (
                        sort_key,
                        MarketEvent.create_trade_event(
                            EventHeader(
                                instrument_id=instrument_id,
                                timestamp=ts,
                                sequence=sequence,
                                provider="coinbase",
                                arrival_timestamp=arrival,
                            ),
                            price=price,
                            size=size,
                            side=side,
                            trade_id=trade_id,
                        ),
                    )
                )

        emitted.sort(key=lambda item: item[0])
        return [ev for _, ev in emitted]

    def _format_instrument_id(self, product_id: str) -> str:
        """Format Coinbase product_id, e.g. 'BTC-USD' -> 'coinbase_spot:BTC-USD'."""
        return f"coinbase_spot:{product_id}"

    def _parse_timestamp(self, timestamp_str: str) -> datetime:
        """Parse Coinbase ISO timestamp to datetime (nanoseconds truncated)."""
        try:
            # Try parsing with full precision
            return datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
        except ValueError:
            # Strip nanoseconds beyond Python's microsecond resolution
            if "." in timestamp_str:
                parts = timestamp_str.split(".")
                timestamp_str = f"{parts[0]}.{parts[1][:6]}Z"
            return datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
