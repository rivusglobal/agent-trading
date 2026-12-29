"""Bar Builder - OHLCV Aggregation"""

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from functools import cached_property
from types import MappingProxyType
from typing import (
    Callable,
    Dict,
    Final,
    Generic,
    List,
    Mapping,
    Optional,
    TypeAlias,
    TypeVar,
)

from rivus.core.contracts.market_event import MarketEvent
from rivus.core.market_data.client import Bar as PlainBar

logger = logging.getLogger(__name__)

# A builder counts every late trade; it logs the first and then one per this many, so a replay
# burst cannot flood the log per stream (the counter stays exact).
LATE_TRADE_LOG_EVERY: Final[int] = 1000

# Canonical timestamp convention: ``Bar.timestamp`` is the interval **start**
# (bucket open), matching vendors and the archived tick tape. The engine rule
# is that ``timestamp`` is for windowing/fetch/join contexts, while the
# derived ``Bar.end_ts`` (bucket end / close) is the single
# evaluation/fill/actionability instant. Sealing predicates operate on the
# bucket end; stamped ``Bar.timestamp`` values are start-aligned.


class Frequency(str, Enum):
    """Tier-1 frequencies"""

    MS_250 = "250ms"
    S_1 = "1s"
    S_2 = "2s"
    S_5 = "5s"
    S_15 = "15s"
    S_30 = "30s"
    S_60 = "60s"
    M_1 = "1m"
    M_5 = "5m"
    M_15 = "15m"
    M_30 = "30m"
    H_1 = "1h"
    H_2 = "2h"
    H_4 = "4h"
    H_6 = "6h"
    D_1 = "1d"


# Frequency to timedelta mapping. Read-only: submitted code imports it, so it must not be writable.
FREQUENCY_DELTAS: Mapping[Frequency, timedelta] = MappingProxyType(
    {
        Frequency.MS_250: timedelta(milliseconds=250),
        Frequency.S_1: timedelta(seconds=1),
        Frequency.S_2: timedelta(seconds=2),
        Frequency.S_5: timedelta(seconds=5),
        Frequency.S_15: timedelta(seconds=15),
        Frequency.S_30: timedelta(seconds=30),
        Frequency.S_60: timedelta(seconds=60),
        Frequency.M_1: timedelta(minutes=1),
        Frequency.M_5: timedelta(minutes=5),
        Frequency.M_15: timedelta(minutes=15),
        Frequency.M_30: timedelta(minutes=30),
        Frequency.H_1: timedelta(hours=1),
        Frequency.H_2: timedelta(hours=2),
        Frequency.H_4: timedelta(hours=4),
        Frequency.H_6: timedelta(hours=6),
        Frequency.D_1: timedelta(days=1),
    }
)


Numeric: TypeAlias = float | Decimal
# The one kind a stream's prices and sizes share; float and Decimal do not mix.
_Kind = TypeVar("_Kind", float, Decimal)

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def bar_interval(start: datetime, frequency: Frequency) -> tuple[datetime, datetime]:
    """The one definition of a bar's time span: UTC-aware ``(start, end)`` with
    ``end == start + FREQUENCY_DELTAS[frequency]``.
    The bar covers ``[start, end)`` and is actionable at ``end``.
    """
    if start.tzinfo is None:
        raise ValueError(f"bar start must be timezone-aware, got naive {start!r}")
    start_utc = start if start.tzinfo is timezone.utc else start.astimezone(timezone.utc)
    return start_utc, start_utc + FREQUENCY_DELTAS[frequency]


def bucket_start_for_timestamp(timestamp: datetime, bucket_delta: timedelta) -> datetime:
    """Epoch-aligned bucket start of ``timestamp``; the one implementation shared with
    ``BarDataProducer`` alignment checks.
    """
    total_seconds = (timestamp - _EPOCH).total_seconds()
    bucket_seconds = bucket_delta.total_seconds()
    bucket_index = int(total_seconds // bucket_seconds)
    return _EPOCH + timedelta(seconds=bucket_index * bucket_seconds)


def bucket_sealed_by_threshold(bucket_end: datetime, threshold: datetime) -> bool:
    """The single shared close predicate: a bucket ending at ``bucket_end`` is
    sealed once ``threshold`` (event-time watermark or wall-clock ``now``,
    minus any sealing delay) reaches or passes it.
    """
    return bucket_end <= threshold


def bar_end_instant(bar: "Bar | PlainBar", frequency: Optional[Frequency] = None) -> datetime:
    """The close/actionable instant of ``bar``: ``end_ts`` for stage-a bars, else
    ``timestamp + FREQUENCY_DELTAS[frequency]``, raising ``ValueError`` if ``frequency``
    is omitted for a plain bar.
    """

    if not isinstance(bar, PlainBar):
        return bar.end_ts
    if frequency is None:
        raise ValueError(
            "frequency is required to derive the end instant for a plain market_data_client.Bar"
        )
    return bar_interval(bar.timestamp, frequency)[1]


def float_or_nan(value: Optional[Numeric]) -> float:
    """``float(value)``, or NaN when the source did not carry it (``None``)."""
    return float("nan") if value is None else float(value)


def vwap_from_quote_volume(quote_volume: Numeric, base_volume: Numeric) -> float:
    """Bar VWAP as ``quote_volume / base_volume``; NaN when either is missing or base is 0.

    Never ``close`` and never 0 as a stand-in: a proxy VWAP would silently
    turn every ``$vwap`` alpha into a close-based one.
    """
    quote, base = float(quote_volume), float(base_volume)
    if math.isnan(quote) or math.isnan(base) or base == 0.0:
        return float("nan")
    return quote / base


def resolve_bar_vwap(vwap: Optional[Numeric], quote_volume: Numeric, base_volume: Numeric) -> float:
    """Return finite positive native/persisted ``vwap``, else ``quote_volume / base_volume``.

    Never substitutes ``close``, ``typical_price``, or 0.
    """
    if vwap is not None:
        value = float(vwap)
        if math.isfinite(value) and value > 0.0:
            return value
    return vwap_from_quote_volume(quote_volume, base_volume)


@dataclass(frozen=True)
class Bar:
    """Immutable OHLCV bar."""

    instrument_id: str
    # Bucket start (open) time — the interval the bar samples (start-aligned convention)
    timestamp: datetime
    frequency: Frequency

    # OHLCV
    open: Numeric
    high: Numeric
    low: Numeric
    close: Numeric
    volume: Numeric  # Total size

    # Metadata
    trade_count: int = 0
    # Volume-weighted average price. NaN (not 0.0) when unknown: a 0.0 default
    # would pass a NaN-only coverage check as data. compare=False: NaN != NaN.
    vwap: Numeric = field(default=float("nan"), compare=False)
    is_sealed: bool = False  # Whether bucket is finalized
    # Quote-currency turnover; NaN when the source did not carry
    # it, never 0. Last field, defaulted, so every existing construction
    # site stays valid. ``compare=False``: NaN != NaN, so two bars that both lack it
    # (or a bar and its spill round-trip) would otherwise compare unequal.
    quote_volume: Numeric = field(default=float("nan"), compare=False)
    # Base-currency volume; NaN when not carried. VWAP denominator.
    base_volume: Numeric = field(default=float("nan"), compare=False)
    # Taker-buy / taker-sell split of ``volume`` in YES-equivalent shares (prediction-market bars
    # from the combined trade tape only); NaN when the source did not carry it, never 0.
    # Read only under a side ``FillVolumeBasis``.
    buy_volume: Numeric = field(default=float("nan"), compare=False)
    sell_volume: Numeric = field(default=float("nan"), compare=False)
    # What the vendor divided this daily bar's prices by for later splits; NaN when not carried.
    split_factor: Numeric = field(default=float("nan"), compare=False)
    # Price-adjustment multiplier applied to OHLC while ``volume`` remains in raw shares
    # (``price_adj = price_raw * price_scale_factor``); NaN when prices and volume share a basis.
    price_scale_factor: Numeric = field(default=float("nan"), compare=False)

    @cached_property
    def end_ts(self) -> datetime:
        """Bar close / actionable instant (bucket end)."""
        ts = self.timestamp
        if ts.tzinfo is None:
            raise ValueError(f"bar start must be timezone-aware, got naive {ts!r}")
        start_utc = ts if ts.tzinfo is timezone.utc else ts.astimezone(timezone.utc)
        return start_utc + FREQUENCY_DELTAS[self.frequency]

    @property
    def typical_price(self) -> Numeric:
        """Typical price: (high + low + close) / 3"""
        high, low, close = self.high, self.low, self.close
        if isinstance(high, Decimal) and isinstance(low, Decimal) and isinstance(close, Decimal):
            return (high + low + close) / 3
        return (float(high) + float(low) + float(close)) / 3


@dataclass
class BucketState(Generic[_Kind]):
    """Mutable state for an open bucket."""

    bucket_start: datetime
    open: Optional[_Kind] = None
    high: Optional[_Kind] = None
    low: Optional[_Kind] = None
    close: Optional[_Kind] = None
    volume: Optional[_Kind] = None
    trade_count: int = 0
    vwap_numerator: Optional[_Kind] = None  # For computing VWAP
    open_time: Optional[datetime] = None  # exchange time of the trade holding ``open``
    close_time: Optional[datetime] = None  # exchange time of the trade holding ``close``

    def add_trade(self, price: _Kind, size: _Kind) -> None:
        """Add a trade to this bucket"""
        if self.open is None:
            self.open = price
        self.high = price if self.high is None else max(self.high, price)
        self.low = price if self.low is None else min(self.low, price)
        self.close = price
        self.volume = size if self.volume is None else self.volume + size
        self.trade_count += 1
        trade_notional = price * size
        self.vwap_numerator = (
            trade_notional if self.vwap_numerator is None else self.vwap_numerator + trade_notional
        )

    def add_trade_at(self, price: _Kind, size: _Kind, timestamp: datetime) -> None:
        """:meth:`add_trade` for a feed that can deliver trades out of order."""
        previous_close = self.close
        self.add_trade(price, size)
        if self.open_time is None or timestamp < self.open_time:
            self.open, self.open_time = price, timestamp
        if self.close_time is None or timestamp >= self.close_time:
            self.close_time = timestamp
        else:
            self.close = previous_close

    @property
    def vwap(self) -> _Kind | float:
        """Compute VWAP; NaN when nothing with positive size was traded."""
        if self.volume is not None and self.volume > 0 and self.vwap_numerator is not None:
            return self.vwap_numerator / self.volume
        return type(self.volume)("NaN") if self.volume is not None else float("nan")

    def to_bar(
        self,
        instrument_id: str,
        frequency: Frequency,
        bucket_start: datetime,
        is_sealed: bool = False,
    ) -> Optional[Bar]:
        """Convert to immutable Bar"""
        if self.open is None or self.high is None or self.low is None or self.close is None:
            return None  # No trades in bucket

        return Bar(
            instrument_id=instrument_id,
            timestamp=bucket_start,
            frequency=frequency,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume if self.volume is not None else 0.0,
            trade_count=self.trade_count,
            vwap=self.vwap,
            is_sealed=is_sealed,
        )


class BarBuilder:
    """Stateful builder for OHLCV bars at tier-1 frequencies."""

    def __init__(
        self,
        instrument_id: str,
        frequency: Frequency,
        sealing_delay_seconds: int = 0,
        on_bar_sealed: Optional[Callable[[str, Frequency, "Bar"], None]] = None,
    ):
        """Initialize bar builder."""
        self.instrument_id = instrument_id
        self.frequency = frequency
        self.sealing_delay_seconds = sealing_delay_seconds
        self.bucket_delta = FREQUENCY_DELTAS[frequency]
        self.on_bar_sealed = on_bar_sealed

        # State
        self._buckets: Dict[
            datetime, BucketState[float] | BucketState[Decimal]
        ] = {}  # bucket_start -> state
        self._watermark: Optional[datetime] = None
        self._sealed_through: Optional[datetime] = None  # max bucket_end ever sealed

        # Statistics
        self.total_trades = 0
        self.sealed_bars = 0
        self.late_trades_rejected = 0

    def apply_trade(self, event: MarketEvent) -> List[Bar]:
        """Apply trade event and emit sealed bars.

        Raises:
            ValueError: If event is not a trade or instrument mismatch
        """
        # Validate event type
        if not event.is_trade:
            raise ValueError(f"Expected trade event, got: {event.event_type}")

        # Validate instrument
        if event.instrument_id != self.instrument_id:
            raise ValueError(
                f"Instrument mismatch: expected {self.instrument_id}, got {event.instrument_id}"
            )

        # Extract trade data
        price = event.payload["price"]
        size = event.payload["size"]
        timestamp = event.timestamp

        # Determine bucket
        bucket_start = self.bucket_for_timestamp(timestamp)
        bucket_end = bucket_start + self.bucket_delta

        # Reject (do not raise, do not mutate) trades for a bucket that has
        # already been sealed by either the event-time or clock-time path.
        if self._sealed_through is not None and bucket_end <= self._sealed_through:
            self.late_trades_rejected += 1
            if self.late_trades_rejected % LATE_TRADE_LOG_EVERY == 1:
                logger.warning(
                    "late_trade_rejected",
                    extra={
                        "instrument_id": self.instrument_id,
                        "frequency": self.frequency.value,
                        "trade_timestamp": timestamp.isoformat(),
                        "bucket_start": bucket_start.isoformat(),
                        "bucket_end": bucket_end.isoformat(),
                        "sealed_through": self._sealed_through.isoformat(),
                        "late_trades_rejected": self.late_trades_rejected,
                    },
                )
            return []

        self.total_trades += 1

        # Create bucket if doesn't exist
        if bucket_start not in self._buckets:
            self._buckets[bucket_start] = BucketState(bucket_start=bucket_start)

        # Add trade to bucket
        self._buckets[bucket_start].add_trade_at(price, size, timestamp)

        # Update watermark
        if self._watermark is None or timestamp > self._watermark:
            self._watermark = timestamp

        # Seal old buckets using the event-time watermark threshold
        threshold = self._watermark - timedelta(seconds=self.sealing_delay_seconds)
        return self._seal_buckets_through(threshold)

    def seal_through(self, now: datetime) -> List[Bar]:
        """Seal every open bucket whose close predicate is satisfied by wall-clock
        ``now``, using the exact same close predicate as event-time sealing.

        Idempotent: calling this twice with the same ``now``, or after an
        event-time seal of the same bucket, does not produce a duplicate bar.
        """
        threshold = now - timedelta(seconds=self.sealing_delay_seconds)
        return self._seal_buckets_through(threshold)

    def bucket_for_timestamp(self, timestamp: datetime) -> datetime:
        """Compute bucket start time for a timestamp."""
        return bucket_start_for_timestamp(timestamp, self.bucket_delta)

    def _seal_buckets_through(self, threshold: datetime) -> List[Bar]:
        """Seal every open bucket whose close predicate is satisfied by ``threshold``."""
        sealed_bars = []
        buckets_to_remove = []

        for bucket_start, bucket_state in self._buckets.items():
            # Bucket end time
            bucket_end = bucket_start + self.bucket_delta

            # Seal if bucket ended before threshold
            if bucket_sealed_by_threshold(bucket_end, threshold):
                bar = bucket_state.to_bar(
                    instrument_id=self.instrument_id,
                    frequency=self.frequency,
                    bucket_start=bucket_start,
                    is_sealed=True,
                )
                if bar:
                    sealed_bars.append(bar)
                    self.sealed_bars += 1
                    # Notify callback if registered
                    if self.on_bar_sealed:
                        self.on_bar_sealed(self.instrument_id, self.frequency, bar)
                buckets_to_remove.append(bucket_start)
                if self._sealed_through is None or bucket_end > self._sealed_through:
                    self._sealed_through = bucket_end

        # Remove sealed buckets
        for bucket_start in buckets_to_remove:
            del self._buckets[bucket_start]

        # Sort by timestamp
        sealed_bars.sort(key=lambda b: b.timestamp)

        return sealed_bars

    def force_seal_all(self) -> List[Bar]:
        """Force seal all open buckets."""
        bars = []

        for bucket_start in sorted(self._buckets.keys()):
            bucket_state = self._buckets[bucket_start]
            bar = bucket_state.to_bar(
                instrument_id=self.instrument_id,
                frequency=self.frequency,
                bucket_start=bucket_start,
                is_sealed=True,
            )
            if bar:
                bars.append(bar)
                self.sealed_bars += 1
                # Notify callback if registered
                if self.on_bar_sealed:
                    self.on_bar_sealed(self.instrument_id, self.frequency, bar)

        # Clear all buckets
        self._buckets.clear()

        return bars

    def get_open_buckets(self) -> List[Bar]:
        """Get current open (unsealed) buckets as bars."""
        bars = []

        for bucket_start in sorted(self._buckets.keys()):
            bucket_state = self._buckets[bucket_start]
            bar = bucket_state.to_bar(
                instrument_id=self.instrument_id,
                frequency=self.frequency,
                bucket_start=bucket_start,
                is_sealed=False,
            )
            if bar:
                bars.append(bar)

        return bars

    @property
    def latest_bar(self) -> Optional[Bar]:
        """Get most recent bar (may be unsealed)"""
        if not self._buckets:
            return None

        latest_bucket_start = max(self._buckets.keys())
        bucket_state = self._buckets[latest_bucket_start]
        return bucket_state.to_bar(
            instrument_id=self.instrument_id,
            frequency=self.frequency,
            bucket_start=latest_bucket_start,
            is_sealed=False,
        )
