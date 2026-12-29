"""One sealed bar as carried on the shared bar stream."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from types import MappingProxyType
from typing import Final, Mapping, Optional

from rivus.core.contracts.market_event import BarValues, EventHeader, MarketEvent
from rivus.core.market_data.bar_stream.constant import (
    BAR_FOLD_VERSION,
    PRODUCER_PROVIDER_NAME,
    VENDOR_FETCH_FOLD_VERSION,
    VWAP_RANGE_RELATIVE_TOLERANCE,
)
from rivus.core.market_data.bar_stream.errors import InvalidSegmentError, VersionMismatchError
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bar_stream.types import NumericKind, PriceAdjustment
from rivus.core.market_data.bars.bar_builder import (
    FREQUENCY_DELTAS,
    Bar,
    Frequency,
    Numeric,
    bar_interval,
    bucket_start_for_timestamp,
)

SHARED_BAR_SCHEMA_VERSION: Final[int] = 1
# Additive: a vendor record carries ``adjustment`` and may omit trade_count / vwap.
VENDOR_BAR_SCHEMA_VERSION: Final[int] = 2
# The one schema each fold writes. Anything outside this table is a version this build refuses.
SCHEMA_VERSION_BY_FOLD: Final[Mapping[int, int]] = MappingProxyType(
    {
        BAR_FOLD_VERSION: SHARED_BAR_SCHEMA_VERSION,
        VENDOR_FETCH_FOLD_VERSION: VENDOR_BAR_SCHEMA_VERSION,
    }
)


def _is_nan(value: Numeric) -> bool:
    return value.is_nan() if isinstance(value, Decimal) else math.isnan(value)


def _is_finite(value: Numeric) -> bool:
    return value.is_finite() if isinstance(value, Decimal) else math.isfinite(value)


def encode_numeric(value: Numeric) -> str:
    """Lossless text form: ``repr`` round-trips a float, ``str`` a Decimal."""
    return str(value) if isinstance(value, Decimal) else repr(float(value))


def decode_numeric(text: str, kind: NumericKind) -> Numeric:
    return Decimal(text) if kind is NumericKind.DECIMAL else float(text)


@dataclass(frozen=True)
class SealedBarRecord:
    """A sealed bar plus the stream bookkeeping a reader needs.

    ``start`` is the interval start. The taker split is ``None`` when the
    bar did not carry it (the in-engine ``Bar`` holds NaN there).
    """

    instrument_id: str
    frequency: Frequency
    start: datetime
    numeric_kind: NumericKind
    open: Numeric
    high: Numeric
    low: Numeric
    close: Numeric
    volume: Numeric
    trade_count: Optional[int]
    vwap: Optional[Numeric]
    buy_volume: Optional[Numeric]
    sell_volume: Optional[Numeric]
    seq: int
    producer_epoch: int
    fold_version: int
    schema_version: int = SHARED_BAR_SCHEMA_VERSION
    adjustment: Optional[PriceAdjustment] = None

    def __post_init__(self) -> None:
        if SCHEMA_VERSION_BY_FOLD.get(self.fold_version) != self.schema_version:
            raise VersionMismatchError(
                f"SealedBarRecord {safe_log_text(self.instrument_id)} {self.start.isoformat()}: "
                f"fold_version={self.fold_version} schema_version={self.schema_version}; "
                f"valid (fold_version: schema_version) pairs are {dict(SCHEMA_VERSION_BY_FOLD)}"
            )
        wanted = Decimal if self.numeric_kind is NumericKind.DECIMAL else float
        values = [self.open, self.high, self.low, self.close, self.volume]
        if self.vwap is not None:
            values.append(self.vwap)
        if self.buy_volume is not None:
            values.append(self.buy_volume)
        if self.sell_volume is not None:
            values.append(self.sell_volume)
        wrong = [v for v in values if type(v) is not wanted]
        if wrong:
            raise ValueError(
                f"SealedBarRecord {safe_log_text(self.instrument_id)} {self.start.isoformat()}: "
                f"{self.numeric_kind.value} bar carries values of another type: {wrong!r}"
            )
        if (self.buy_volume is None) != (self.sell_volume is None):
            raise ValueError("taker split must carry both buy_volume and sell_volume or neither")
        is_vendor = self.schema_version == VENDOR_BAR_SCHEMA_VERSION
        if is_vendor != (self.adjustment is not None):
            raise ValueError(
                f"schema_version {self.schema_version}: adjustment must be declared exactly on "
                f"vendor records, got {self.adjustment!r}"
            )
        if not is_vendor and (self.trade_count is None) != (self.vwap is None):
            raise ValueError("a trade-folded record must carry trade_count and vwap, or neither")
        self._validate_content()

    def _validate_content(self) -> None:
        """A stored bar must be a possible bar; the store trusts nothing it decodes."""
        where = (
            f"{safe_log_text(self.instrument_id)} {self.frequency.value} {self.start.isoformat()}"
        )
        numbers = [self.open, self.high, self.low, self.close, self.volume]
        if self.vwap is not None:
            numbers.append(self.vwap)
        if self.buy_volume is not None and self.sell_volume is not None:
            numbers += [self.buy_volume, self.sell_volume]
        if not all(_is_finite(v) for v in numbers):
            raise InvalidSegmentError(f"{where}: non-finite value in {numbers!r}")
        if self.low <= 0 or self.high < max(self.open, self.close, self.low):
            raise InvalidSegmentError(f"{where}: impossible high/low {self.high}/{self.low}")
        if self.low > min(self.open, self.close, self.high):
            raise InvalidSegmentError(f"{where}: low {self.low} above open/close/high")
        if self.vwap is not None:
            low, high, vwap = float(self.low), float(self.high), float(self.vwap)
            slack = VWAP_RANGE_RELATIVE_TOLERANCE
            if not (low * (1 - slack) <= vwap <= high * (1 + slack)):
                raise InvalidSegmentError(
                    f"{where}: vwap {self.vwap} outside [{self.low}, {self.high}]"
                )
        if self.volume < 0 or (self.trade_count is not None and self.trade_count < 0):
            raise InvalidSegmentError(f"{where}: negative volume or trade_count")
        delta = FREQUENCY_DELTAS[self.frequency]
        if bucket_start_for_timestamp(self.start, delta) != self.start:
            raise InvalidSegmentError(f"{where}: start is not aligned to {self.frequency.value}")

    @property
    def stream(self) -> StreamKey:
        return StreamKey(self.instrument_id, self.frequency.value)

    @property
    def end_ts(self) -> datetime:
        return bar_interval(self.start, self.frequency)[1]

    @classmethod
    def from_bar(
        cls, bar: Bar, *, seq: int, producer_epoch: int, fold_version: int
    ) -> "SealedBarRecord":
        """Record a trade-folded sealed bar; refuses fields the store cannot carry."""
        if not bar.is_sealed:
            raise ValueError(
                f"only sealed bars are stored: {safe_log_text(bar.instrument_id)} {bar.timestamp}"
            )
        if not (_is_nan(bar.quote_volume) and _is_nan(bar.base_volume)):
            raise ValueError(
                f"{safe_log_text(bar.instrument_id)} {bar.timestamp.isoformat()} carries "
                f"quote/base volume, "
                "which the shared bar schema does not store"
            )
        kind = NumericKind.DECIMAL if isinstance(bar.open, Decimal) else NumericKind.FLOAT
        has_split = not _is_nan(bar.buy_volume)
        return cls(
            instrument_id=bar.instrument_id,
            frequency=bar.frequency,
            start=bar.timestamp,
            numeric_kind=kind,
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            volume=bar.volume,
            trade_count=bar.trade_count,
            vwap=bar.vwap,
            buy_volume=bar.buy_volume if has_split else None,
            sell_volume=bar.sell_volume if has_split else None,
            seq=seq,
            producer_epoch=producer_epoch,
            fold_version=fold_version,
        )

    def content_key(self) -> tuple[str, ...]:
        """Everything that makes two records the same bar (NaN-safe, bookkeeping excluded)."""
        split = (
            ()
            if self.buy_volume is None or self.sell_volume is None
            else (encode_numeric(self.buy_volume), encode_numeric(self.sell_volume))
        )
        return (
            self.numeric_kind.value,
            *(encode_numeric(v) for v in (self.open, self.high, self.low, self.close, self.volume)),
            str(self.trade_count),
            "None" if self.vwap is None else encode_numeric(self.vwap),
            *split,
            *(() if self.adjustment is None else (self.adjustment.value,)),
        )

    def to_event(self, *, sequence: int) -> MarketEvent:
        """The ``EventType.BAR`` event the engine folds (``BarDataProducer._fold_bar_event``)."""
        return MarketEvent.create_bar_event(
            EventHeader(
                instrument_id=self.instrument_id,
                timestamp=self.start,
                sequence=sequence,
                provider=PRODUCER_PROVIDER_NAME,
                arrival_timestamp=self.end_ts,
            ),
            frequency=self.frequency,
            values=BarValues(
                open=self.open,
                high=self.high,
                low=self.low,
                close=self.close,
                volume=self.volume,
                buy_volume=self.buy_volume,
                sell_volume=self.sell_volume,
                trade_count=self.trade_count,
                vwap=self.vwap,
            ),
        )
