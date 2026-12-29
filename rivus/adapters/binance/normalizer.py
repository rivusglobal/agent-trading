"""Binance WebSocket normalizer: raw trade, depth and kline payloads to ``MarketEvent``."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from decimal import Decimal
from typing import Dict, List, Optional, TypedDict

from rivus.core.contracts.market_event import (
    EventHeader,
    MarketEvent,
    top_n_book_checksum,
)

logger = logging.getLogger(__name__)


class BinanceKline(TypedDict, total=False):
    x: bool  # the kline is closed
    t: int
    T: int
    c: str
    v: str
    i: str


class BinanceFrame(TypedDict, total=False):
    """One decoded websocket payload; which keys are present depends on the message kind."""

    stream: str
    data: BinanceFrame
    id: int
    result: object
    e: str
    s: str
    T: int
    p: str
    q: str
    m: bool
    t: int
    k: BinanceKline
    lastUpdateId: int
    bids: list[list[str]]
    asks: list[list[str]]


class BinanceNormalizer:
    """
    Normalize Binance WebSocket messages to MarketEvent format.

    Binance messages differ from OKX/Coinbase:
    - The combined stream wraps each payload as ``{"stream", "data"}``
    - Event type is in "e" field (e.g., "trade", "kline")
    - Symbol is in "s" field (uppercase, e.g., "BTCUSDT")
    - Timestamps are Unix milliseconds as integers (not strings)
    - Trade side is inferred from "m" (is_buyer_maker) field
    - Subscription confirmations have an "id" field with "result": null
    - A partial-depth payload (``<symbol>@depth5``) is a full book with only
      ``lastUpdateId``, ``bids`` and ``asks``: the symbol comes from the stream
      name, the time is the arrival time and the sequence is ``lastUpdateId``
    - Trades and klines get a local per-instrument ordinal
    """

    def __init__(self):
        self._sequence_trackers: Dict[str, int] = {}
        # ``lastUpdateId`` of the book last emitted per instrument on this connection.
        self._book_update_ids: Dict[str, int] = {}

    @property
    def provider(self) -> str:
        return "binance"

    def normalize_batch(self, raw_message: BinanceFrame) -> List[MarketEvent]:
        """Convert Binance WebSocket message to a list of MarketEvents."""
        event: Optional[MarketEvent] = None

        if "stream" in raw_message:
            stream, data = raw_message["stream"], raw_message["data"]
            if "lastUpdateId" in data:
                event = self._normalize_partial_depth(stream, data)
                return [event] if event is not None else []
            raw_message = data

        # Handle subscription confirmations ({"id": 1, "result": null})
        if "id" in raw_message and "e" not in raw_message:
            self._handle_subscription_message(raw_message)
            return []

        event_type = raw_message.get("e")
        if event_type is None:
            logger.warning("Message has no 'e' (event type) field")
            return []

        if event_type == "trade":
            event = self._normalize_trade(raw_message)
        elif event_type == "kline":
            event = self._normalize_kline(raw_message)
        else:
            logger.warning(f"Unknown Binance event type: {event_type}")
            return []

        return [event] if event is not None else []

    def _handle_subscription_message(self, message: BinanceFrame) -> Optional[MarketEvent]:
        """Handle Binance subscription confirmation messages."""
        result = message.get("result")
        msg_id = message.get("id")

        if result is None:
            logger.debug(f"Binance subscription confirmation received (id={msg_id})")
        else:
            logger.warning(f"Binance subscription error: id={msg_id}, result={result}")
        return None

    def _normalize_trade(self, trade_data: BinanceFrame) -> MarketEvent:
        """Normalize a single Binance trade."""
        symbol = trade_data["s"]
        instrument_id = self._format_instrument_id(symbol)
        timestamp = self._parse_timestamp(trade_data["T"])
        sequence = self._next_sequence(instrument_id)

        price = float(Decimal(trade_data["p"]))
        size = float(Decimal(trade_data["q"]))
        # m=true means buyer is maker, so the aggressor is seller
        side = "sell" if trade_data["m"] else "buy"
        trade_id = str(trade_data["t"])

        return MarketEvent.create_trade_event(
            EventHeader(
                instrument_id=instrument_id,
                timestamp=timestamp,
                sequence=sequence,
                provider="binance",
                arrival_timestamp=datetime.now(timezone.utc),
            ),
            price=price,
            size=size,
            side=side,
            trade_id=trade_id,
        )

    def withdraw_books(self) -> List[MarketEvent]:
        """An empty book for every book served on this connection, which has ended."""
        now = datetime.now(timezone.utc)
        events = [
            self._book_event(instrument_id, now, update_id, [], [])
            for instrument_id, update_id in self._book_update_ids.items()
        ]
        self._book_update_ids.clear()
        return events

    def _normalize_partial_depth(self, stream: str, data: BinanceFrame) -> Optional[MarketEvent]:
        """Normalize a partial-depth book; ``None`` for one older than the last."""
        instrument_id = self._format_instrument_id(stream.split("@", 1)[0].upper())
        update_id = int(data["lastUpdateId"])
        if (
            instrument_id in self._book_update_ids
            and update_id < self._book_update_ids[instrument_id]
        ):
            logger.warning(
                "binance_book_older_than_last",
                extra={"instrument_id": instrument_id, "last_update_id": update_id},
            )
            return None
        self._book_update_ids[instrument_id] = update_id
        return self._book_event(
            instrument_id, datetime.now(timezone.utc), update_id, data["bids"], data["asks"]
        )

    def _book_event(
        self,
        instrument_id: str,
        timestamp: datetime,
        sequence: int,
        raw_bids: List[List[str]],
        raw_asks: List[List[str]],
    ) -> MarketEvent:
        bids = [[float(Decimal(price)), float(Decimal(size))] for price, size in raw_bids]
        asks = [[float(Decimal(price)), float(Decimal(size))] for price, size in raw_asks]
        bids.sort(reverse=True, key=lambda x: x[0])
        asks.sort(key=lambda x: x[0])
        return MarketEvent.create_book_l2_event(
            EventHeader(
                instrument_id=instrument_id,
                timestamp=timestamp,
                sequence=sequence,
                provider="binance",
                arrival_timestamp=datetime.now(timezone.utc),
            ),
            bids=bids,
            asks=asks,
            checksum=top_n_book_checksum(bids, asks),
        )

    def _normalize_kline(self, kline_data: BinanceFrame) -> Optional[MarketEvent]:
        """Normalize Binance kline/candlestick data. Only closed klines emit events."""
        k = kline_data.get("k", {})

        if not k.get("x", False):
            return None

        symbol = kline_data["s"]
        instrument_id = self._format_instrument_id(symbol)
        # Binance kline ``T`` is close time inclusive (bar end minus 1 ms).
        # The engine convention is the exclusive bar-end timestamp.
        timestamp = self._parse_timestamp(int(k["T"]) + 1)
        sequence = self._next_sequence(instrument_id)

        close_price = float(Decimal(k["c"]))
        volume = float(Decimal(k["v"]))
        interval = k.get("i", "unknown")
        trade_id = f"kline_{symbol}_{k['t']}_{interval}"

        return MarketEvent.create_trade_event(
            EventHeader(
                instrument_id=instrument_id,
                timestamp=timestamp,
                sequence=sequence,
                provider="binance",
                arrival_timestamp=datetime.now(timezone.utc),
            ),
            price=close_price,
            size=volume,
            side="unknown",
            trade_id=trade_id,
        )

    def _format_instrument_id(self, symbol: str) -> str:
        """Format Binance symbol to instrument_id, e.g. 'BTCUSDT' -> 'binance_spot:BTCUSDT'."""
        return f"binance_spot:{symbol}"

    def _parse_timestamp(self, ms: int) -> datetime:
        """Parse Binance timestamp (Unix milliseconds as int) to UTC datetime."""
        return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)

    def _next_sequence(self, instrument_id: str) -> int:
        """Get next auto-incrementing sequence number for an instrument."""
        seq = self._sequence_trackers.get(instrument_id, -1) + 1
        self._sequence_trackers[instrument_id] = seq
        return seq
