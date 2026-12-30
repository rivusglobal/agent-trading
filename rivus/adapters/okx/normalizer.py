"""OKX WebSocket normalizer: raw trade and order-book payloads to the shared ``MarketEvent``."""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Dict, List, Optional, Set, TypedDict

from rivus.adapters.okx.volume_units import (
    OkxVolumeUnitError,
    okx_candle_base_volume,
    okx_trade_base_size,
)
from rivus.core.contracts.market_event import (
    EventHeader,
    MarketEvent,
    top_n_book_checksum,
)

logger = logging.getLogger(__name__)


class OkxArg(TypedDict, total=False):
    channel: str
    instId: str


class OkxDataRow(TypedDict, total=False):
    """One ``trades`` or ``books5`` data item (a candle item is a list of strings)."""

    ts: str
    px: str
    sz: str
    side: str
    tradeId: str
    seqId: int
    bids: list[list[str]]
    asks: list[list[str]]


class OkxFrame(TypedDict, total=False):
    event: str
    code: str
    msg: str
    arg: OkxArg
    data: list[OkxDataRow | list[str]]


class OKXNormalizer:
    """Normalize OKX WebSocket messages to MarketEvent format.

    - A books5 event's sequence is OKX's ``seqId``. books5 carries no
      ``prevSeqId`` and every push is a full book, so there is no gap to
      detect; a push with an older ``ts`` than the last one is dropped.
      Trades and candles get a local per-instrument ordinal (one trade
      ``seqId`` can cover several trades).
    """

    # Channel duration mapping: OKX candle channel suffix to seconds
    _CHANNEL_DURATION_SECONDS: Dict[str, int] = {
        "1m": 60,
        "3m": 180,
        "5m": 300,
        "15m": 900,
        "30m": 1800,
        "1H": 3600,
        "2H": 7200,
        "4H": 14400,
        "6H": 21600,
        "12H": 43200,
        "1D": 86400,
        "1W": 604800,
    }

    def __init__(self):
        # Auto-incrementing sequence counters per instrument
        self._sequence_trackers: Dict[str, int] = {}
        self._last_book_ts: Dict[str, datetime] = {}
        # OKX instId (e.g. "DOGE-USDT-SWAP") -> prefix (e.g. "okx_perp")
        self._instrument_prefix_map: Dict[str, str] = {}
        # Runtime OKX instId -> base units per contract (ctVal * ctMult) for derivatives absent
        # from the static table.
        self._contract_sizes: Dict[str, Decimal] = {}
        # Trade counts per instrument for sampled logging
        self._trade_counts: Dict[str, int] = {}
        # Thread-safe first-trade-seen tracking
        self._first_trade_seen: Set[str] = set()
        self._trade_lock = threading.Lock()

    def update_prefix_map(self, prefix_map: Dict[str, str]) -> None:
        """Register instId -> prefix mappings so instrument IDs are formatted
        correctly (e.g. "DOGE-USDT-SWAP" -> "okx_perp:DOGE-USDT-SWAP").
        """
        self._instrument_prefix_map.update(prefix_map)

    def update_contract_sizes(self, contract_sizes: Mapping[str, Decimal]) -> None:
        """Register OKX instId -> base units per contract (``ctVal * ctMult``)."""
        validated: Dict[str, Decimal] = {}
        for inst_id, size in contract_sizes.items():
            if not isinstance(size, Decimal) or not size.is_finite() or size <= 0:
                raise OkxVolumeUnitError(
                    f"Invalid contract size {size!r} for OKX instId {inst_id!r}: "
                    "must be a finite positive Decimal"
                )
            validated[inst_id] = size
        with self._trade_lock:
            self._contract_sizes.update(validated)

    def _contract_size_for(self, inst_id: str) -> Optional[Decimal]:
        with self._trade_lock:
            return self._contract_sizes.get(inst_id)

    def normalize_batch(self, raw_message: OkxFrame) -> List[MarketEvent]:
        """Convert OKX message to list of MarketEvents (one per data item)."""
        event_type = raw_message.get("event")
        if event_type is not None:
            self._handle_event_message(raw_message)
            return []

        arg = raw_message.get("arg")
        if arg is None:
            logger.warning("Message has neither 'arg' nor 'event' key")
            return []

        channel = arg.get("channel")
        if channel is None:
            logger.warning("Message 'arg' missing 'channel' key")
            return []

        if "data" not in raw_message:
            raise ValueError(f"OKX data message for channel '{channel}' missing 'data' array")

        data = raw_message["data"]
        if not data:
            return []

        if channel != "trades" and channel != "books5" and not channel.startswith("candle"):
            logger.warning(f"Unknown OKX channel: {channel}")
            return []

        inst_id = arg.get("instId", "")
        events: List[MarketEvent] = []

        for item in data:
            event: Optional[MarketEvent] = None
            if channel == "trades" and isinstance(item, dict):
                event = self._normalize_trade(inst_id, item)
            elif channel == "books5" and isinstance(item, dict):
                event = self._normalize_book(inst_id, item)
            elif channel.startswith("candle") and isinstance(item, list):
                event = self._normalize_candle(channel, inst_id, item)
            else:
                raise ValueError(f"OKX {channel!r} data item is a {type(item).__name__}")

            if event is not None:
                events.append(event)

        return events

    def _handle_event_message(self, message: OkxFrame) -> Optional[MarketEvent]:
        """Handle OKX event messages (subscribe, error, etc.)."""
        event_type = message.get("event")

        if event_type == "subscribe":
            logger.debug("OKX subscription confirmation received")
            return None
        elif event_type == "error":
            code = message.get("code", "unknown")
            msg = message.get("msg", "unknown")
            logger.warning(f"OKX error: code={code}, msg={msg}")
            return None
        else:
            logger.debug(f"OKX event: {event_type}")
            return None

    def _normalize_trade(self, inst_id: str, trade_data: OkxDataRow) -> MarketEvent:
        """Normalize a single OKX trade."""
        instrument_id = self._format_instrument_id(inst_id)
        timestamp = self._parse_timestamp(trade_data["ts"])

        price = float(Decimal(trade_data["px"]))
        contract_size = self._contract_size_for(inst_id)
        size = float(
            okx_trade_base_size(
                instrument_id, Decimal(trade_data["sz"]), contract_size=contract_size
            )
        )
        side = trade_data["side"]
        trade_id = trade_data["tradeId"]

        # Thread-safe access to all mutable state: sequence, count, first-trade tracking
        with self._trade_lock:
            sequence = self._next_sequence(instrument_id)
            count = self._trade_counts.get(instrument_id, 0) + 1
            self._trade_counts[instrument_id] = count
            is_first = instrument_id not in self._first_trade_seen
            if is_first:
                self._first_trade_seen.add(instrument_id)

        if is_first:
            logger.info(
                "First trade received for %s: px=%s sz=%s",
                instrument_id,
                price,
                size,
            )
        if count % 500 == 0:
            logger.debug(
                "Trade #%d for %s: px=%s sz=%s",
                count,
                instrument_id,
                price,
                size,
            )

        return MarketEvent.create_trade_event(
            EventHeader(
                instrument_id=instrument_id,
                timestamp=timestamp,
                sequence=sequence,
                provider="okx",
                arrival_timestamp=datetime.now(timezone.utc),
            ),
            price=price,
            size=size,
            side=side,
            trade_id=trade_id,
        )

    def _normalize_book(self, inst_id: str, book_data: OkxDataRow) -> Optional[MarketEvent]:
        """Normalize OKX order book snapshot (books5); ``None`` for one older than the last."""
        instrument_id = self._format_instrument_id(inst_id)
        timestamp = self._parse_timestamp(book_data["ts"])
        sequence = int(book_data["seqId"])
        with self._trade_lock:
            if (
                instrument_id in self._last_book_ts
                and timestamp < self._last_book_ts[instrument_id]
            ):
                logger.warning(
                    "okx_book_older_than_last",
                    extra={"instrument_id": instrument_id, "seq_id": sequence},
                )
                return None
            self._last_book_ts[instrument_id] = timestamp

        contract_size = self._contract_size_for(inst_id)
        bids = []
        for level in book_data.get("bids", []):
            price = float(Decimal(level[0]))
            size = float(
                okx_trade_base_size(instrument_id, Decimal(level[1]), contract_size=contract_size)
            )
            bids.append([price, size])

        asks = []
        for level in book_data.get("asks", []):
            price = float(Decimal(level[0]))
            size = float(
                okx_trade_base_size(instrument_id, Decimal(level[1]), contract_size=contract_size)
            )
            asks.append([price, size])

        bids.sort(reverse=True, key=lambda x: x[0])
        asks.sort(key=lambda x: x[0])

        checksum = top_n_book_checksum(bids, asks)

        return MarketEvent.create_book_l2_event(
            EventHeader(
                instrument_id=instrument_id,
                timestamp=timestamp,
                sequence=sequence,
                provider="okx",
                arrival_timestamp=datetime.now(timezone.utc),
            ),
            bids=bids,
            asks=asks,
            checksum=checksum,
        )

    def _normalize_candle(
        self, channel: str, inst_id: str, candle_data: list[str]
    ) -> Optional[MarketEvent]:
        """Normalize OKX candlestick data."""
        confirm = candle_data[8]
        if confirm != "1":
            return None

        instrument_id = self._format_instrument_id(inst_id)
        ts_str = candle_data[0]
        # Parse timestamp and shift from bar start to bar end convention
        bar_duration_secs = self._parse_channel_duration(channel)
        timestamp = self._parse_timestamp(ts_str) + timedelta(seconds=bar_duration_secs)
        with self._trade_lock:
            sequence = self._next_sequence(instrument_id)

        close_price = float(Decimal(candle_data[4]))
        volume = okx_candle_base_volume(instrument_id, candle_data)
        trade_id = f"{channel}_{inst_id}_{ts_str}"

        return MarketEvent.create_trade_event(
            EventHeader(
                instrument_id=instrument_id,
                timestamp=timestamp,
                sequence=sequence,
                provider="okx",
                arrival_timestamp=datetime.now(timezone.utc),
            ),
            price=close_price,
            size=volume,
            side="unknown",
            trade_id=trade_id,
        )

    def _format_instrument_id(self, inst_id: str) -> str:
        """Format OKX instId to instrument_id using the registered prefix map.

        An unregistered instId has no known size unit (spot base units vs swap contracts), so
        it raises rather than guessing spot.
        """
        if inst_id not in self._instrument_prefix_map:
            raise OkxVolumeUnitError(
                f"OKX instId {inst_id!r} is not registered with the normalizer; its size unit "
                "(spot base units vs swap contracts) cannot be determined"
            )
        return f"{self._instrument_prefix_map[inst_id]}:{inst_id}"

    def _parse_timestamp(self, ts_str: str) -> datetime:
        """Parse OKX timestamp (Unix milliseconds as string) to UTC datetime."""
        millis = int(ts_str)
        return datetime.fromtimestamp(millis / 1000, tz=timezone.utc)

    def _parse_channel_duration(self, channel: str) -> int:
        """Parse bar duration in seconds from OKX candle channel name."""
        bar_size = channel.replace("candle", "")
        return self._CHANNEL_DURATION_SECONDS.get(bar_size, 60)

    def _next_sequence(self, instrument_id: str) -> int:
        """Get next auto-incrementing sequence number for an instrument."""
        seq = self._sequence_trackers.get(instrument_id, -1) + 1
        self._sequence_trackers[instrument_id] = seq
        return seq
