"""Maker/taker fee breakdown and deterministic post-fill markout diagnostics (1m / 3m / 5m).

Signed post-fill markout for a fill of signed ``quantity`` at ``fill_price`` and instant ``t0``:

    markout(H) = sign(quantity) * (close(t0 + H) - fill_price)

where ``H`` is ``+60s`` (``1m``), ``+180s`` (``3m``), or ``+300s`` (``5m``):
- On ``15s`` cadence: exact bar offsets ``+4``, ``+12``, ``+20``.
- On ``1m`` cadence: exact bar offsets ``+1``, ``+3``, ``+5``.
- On sparse streams (e.g. sports ``game_market``): resolves against the first finite bar for the
  same instrument whose close instant is ``>= t0 + H``; never looks backward and stays ``None``
  when no bar reaches ``t0 + H`` (short-tail end of series) or when the cadence is coarser than
  ``H``.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Dict, Final, List, Mapping, Optional, Sequence, Tuple

from rivus.core.contracts.portfolio import Trade, TradeFillType
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Bar, Frequency

_ZERO: Final[Decimal] = Decimal("0")
_ONE: Final[Decimal] = Decimal("1")
_NEG_ONE: Final[Decimal] = Decimal("-1")
_BPS_SCALE: Final[Decimal] = Decimal("10000")
_EXCLUDED_FILL_TYPES: Final[frozenset[TradeFillType]] = frozenset({"settlement"})

MARKOUT_HORIZONS: Final[Tuple[Tuple[str, timedelta], ...]] = (
    ("1m", timedelta(seconds=60)),
    ("3m", timedelta(seconds=180)),
    ("5m", timedelta(seconds=300)),
)


@dataclass(frozen=True)
class MakerTakerSummary:
    """Maker vs taker fill count, notional, and fee split across a run's trades."""

    maker_fill_count: int = 0
    taker_fill_count: int = 0
    unclassified_fill_count: int = 0
    maker_fees: Decimal = _ZERO
    taker_fees: Decimal = _ZERO
    unclassified_fees: Decimal = _ZERO
    maker_notional: Decimal = _ZERO
    taker_notional: Decimal = _ZERO

    @property
    def total_classified_fills(self) -> int:
        return self.maker_fill_count + self.taker_fill_count

    @property
    def maker_fill_ratio(self) -> Optional[float]:
        total = self.total_classified_fills
        if total == 0:
            return None
        return self.maker_fill_count / total

    @property
    def total_fees(self) -> Decimal:
        return self.maker_fees + self.taker_fees + self.unclassified_fees

    def to_block(self) -> dict[str, object]:
        return {
            "maker_fill_count": self.maker_fill_count,
            "taker_fill_count": self.taker_fill_count,
            "unclassified_fill_count": self.unclassified_fill_count,
            "maker_fill_ratio": self.maker_fill_ratio,
            "maker_fees": str(self.maker_fees),
            "taker_fees": str(self.taker_fees),
            "unclassified_fees": str(self.unclassified_fees),
            "maker_notional": str(self.maker_notional),
            "taker_notional": str(self.taker_notional),
        }


def summarize_maker_taker(trades: Sequence[Trade]) -> MakerTakerSummary:
    """Aggregate maker vs taker fill counts, notional, and fees from ``trades``."""
    maker_fills = 0
    taker_fills = 0
    unclassified_fills = 0
    maker_fees = _ZERO
    taker_fees = _ZERO
    unclassified_fees = _ZERO
    maker_notional = _ZERO
    taker_notional = _ZERO
    for trade in trades:
        if trade.is_maker is True:
            maker_fills += 1
            maker_fees += trade.fees
            maker_notional += trade.notional_value
        elif trade.is_maker is False:
            taker_fills += 1
            taker_fees += trade.fees
            taker_notional += trade.notional_value
        else:
            unclassified_fills += 1
            unclassified_fees += trade.fees
    return MakerTakerSummary(
        maker_fill_count=maker_fills,
        taker_fill_count=taker_fills,
        unclassified_fill_count=unclassified_fills,
        maker_fees=maker_fees,
        taker_fees=taker_fees,
        unclassified_fees=unclassified_fees,
        maker_notional=maker_notional,
        taker_notional=taker_notional,
    )


@dataclass(frozen=True)
class TradeMarkout:
    """Signed post-fill price markouts for a single execution leg."""

    trade_id: str
    instrument_id: str
    timestamp: datetime
    quantity: Decimal
    fill_price: Decimal
    is_maker: Optional[bool]
    markout_1m: Optional[Decimal] = None
    markout_3m: Optional[Decimal] = None
    markout_5m: Optional[Decimal] = None

    def to_block(self) -> dict[str, object]:
        return {
            "trade_id": self.trade_id,
            "instrument_id": self.instrument_id,
            "timestamp": self.timestamp.isoformat(),
            "quantity": str(self.quantity),
            "fill_price": str(self.fill_price),
            "is_maker": self.is_maker,
            "markout_1m": None if self.markout_1m is None else str(self.markout_1m),
            "markout_3m": None if self.markout_3m is None else str(self.markout_3m),
            "markout_5m": None if self.markout_5m is None else str(self.markout_5m),
        }


@dataclass(frozen=True)
class HorizonMarkoutSummary:
    """Aggregate signed post-fill markout statistics at one horizon."""

    horizon: str
    horizon_seconds: int
    sample_count: int = 0
    missing_count: int = 0
    mean_markout: Optional[float] = None
    mean_markout_bps: Optional[float] = None
    notional_weighted_markout_bps: Optional[float] = None
    maker_sample_count: int = 0
    maker_mean_markout: Optional[float] = None
    taker_sample_count: int = 0
    taker_mean_markout: Optional[float] = None

    def to_block(self) -> dict[str, object]:
        return {
            "horizon": self.horizon,
            "horizon_seconds": self.horizon_seconds,
            "sample_count": self.sample_count,
            "missing_count": self.missing_count,
            "mean_markout": self.mean_markout,
            "mean_markout_bps": self.mean_markout_bps,
            "notional_weighted_markout_bps": self.notional_weighted_markout_bps,
            "maker_sample_count": self.maker_sample_count,
            "maker_mean_markout": self.maker_mean_markout,
            "taker_sample_count": self.taker_sample_count,
            "taker_mean_markout": self.taker_mean_markout,
        }


@dataclass(frozen=True)
class MarkoutDiagnostics:
    """Post-fill 1m / 3m / 5m markout diagnostics for a run."""

    cadence: str
    markout_1m: HorizonMarkoutSummary
    markout_3m: HorizonMarkoutSummary
    markout_5m: HorizonMarkoutSummary
    per_trade: Tuple[TradeMarkout, ...] = ()

    @property
    def has_samples(self) -> bool:
        return (
            self.markout_1m.sample_count > 0
            or self.markout_3m.sample_count > 0
            or self.markout_5m.sample_count > 0
        )

    def to_block(self) -> dict[str, object]:
        return {
            "cadence": self.cadence,
            "markout_1m": self.markout_1m.to_block(),
            "markout_3m": self.markout_3m.to_block(),
            "markout_5m": self.markout_5m.to_block(),
        }


@dataclass
class _PendingTradeMarkout:
    trade_id: str
    instrument_id: str
    timestamp: datetime
    quantity: Decimal
    fill_price: Decimal
    is_maker: Optional[bool]
    markouts: Dict[str, Decimal] = field(default_factory=dict)


def _summarize_horizon(
    records: Sequence[_PendingTradeMarkout],
    label: str,
    horizon_seconds: int,
) -> HorizonMarkoutSummary:
    sample_count = 0
    missing_count = 0
    sum_markout = _ZERO
    bps_count = 0
    sum_bps = _ZERO
    weighted_bps_num = _ZERO
    weighted_bps_den = _ZERO
    maker_count = 0
    maker_sum = _ZERO
    taker_count = 0
    taker_sum = _ZERO

    for rec in records:
        value = rec.markouts.get(label)
        if value is None:
            missing_count += 1
            continue
        sample_count += 1
        sum_markout += value
        if rec.fill_price > _ZERO:
            bps = (value / rec.fill_price) * _BPS_SCALE
            bps_count += 1
            sum_bps += bps
            notional = abs(rec.quantity) * rec.fill_price
            weighted_bps_num += bps * notional
            weighted_bps_den += notional
        if rec.is_maker is True:
            maker_count += 1
            maker_sum += value
        elif rec.is_maker is False:
            taker_count += 1
            taker_sum += value

    return HorizonMarkoutSummary(
        horizon=label,
        horizon_seconds=horizon_seconds,
        sample_count=sample_count,
        missing_count=missing_count,
        mean_markout=float(sum_markout / sample_count) if sample_count > 0 else None,
        mean_markout_bps=float(sum_bps / bps_count) if bps_count > 0 else None,
        notional_weighted_markout_bps=(
            float(weighted_bps_num / weighted_bps_den) if weighted_bps_den > _ZERO else None
        ),
        maker_sample_count=maker_count,
        maker_mean_markout=float(maker_sum / maker_count) if maker_count > 0 else None,
        taker_sample_count=taker_count,
        taker_mean_markout=float(taker_sum / taker_count) if taker_count > 0 else None,
    )


class PostFillMarkoutTracker:
    """Streaming O(open 5m window) tracker resolving 1m / 3m / 5m post-fill markouts."""

    def __init__(self, primary_frequency: str) -> None:
        self._cadence = primary_frequency
        bar_delta = FREQUENCY_DELTAS[Frequency(primary_frequency)]
        self._observable_horizons: Tuple[Tuple[str, timedelta], ...] = tuple(
            (label, delta) for label, delta in MARKOUT_HORIZONS if bar_delta <= delta
        )
        self._records: List[_PendingTradeMarkout] = []
        # instrument_id -> min-heap of (target_ts, record_index, horizon_label)
        self._open_by_instrument: Dict[str, List[Tuple[datetime, int, str]]] = {}

    def record_fill(self, trade: Trade) -> None:
        """Register a real execution leg for subsequent 1m / 3m / 5m markout observation."""
        if trade.fill_type in _EXCLUDED_FILL_TYPES or trade.quantity == _ZERO:
            return
        if not trade.price.is_finite():
            return
        rec_index = len(self._records)
        self._records.append(
            _PendingTradeMarkout(
                trade_id=trade.trade_id,
                instrument_id=trade.instrument_id,
                timestamp=trade.timestamp,
                quantity=trade.quantity,
                fill_price=trade.price,
                is_maker=trade.is_maker,
            )
        )
        if not self._observable_horizons:
            return
        heap = self._open_by_instrument.setdefault(trade.instrument_id, [])
        for label, delta in self._observable_horizons:
            heapq.heappush(heap, (trade.timestamp + delta, rec_index, label))

    def on_bar(self, bar: Bar, bar_end: datetime) -> None:
        """Resolve any open markout targets whose horizon instant is at or before ``bar_end``."""
        heap = self._open_by_instrument.get(bar.instrument_id)
        if not heap or heap[0][0] > bar_end:
            return
        close_f = float(bar.close)
        if not math.isfinite(close_f):
            return
        close_price = Decimal(str(close_f))
        while heap and heap[0][0] <= bar_end:
            _, rec_index, label = heapq.heappop(heap)
            rec = self._records[rec_index]
            sign = _ONE if rec.quantity > _ZERO else _NEG_ONE
            rec.markouts[label] = sign * (close_price - rec.fill_price)
        if not heap:
            self._open_by_instrument.pop(bar.instrument_id, None)

    def summary(self) -> MarkoutDiagnostics:
        """Build the immutable ``MarkoutDiagnostics`` snapshot for all fills recorded so far."""
        per_trade = tuple(
            TradeMarkout(
                trade_id=rec.trade_id,
                instrument_id=rec.instrument_id,
                timestamp=rec.timestamp,
                quantity=rec.quantity,
                fill_price=rec.fill_price,
                is_maker=rec.is_maker,
                markout_1m=rec.markouts.get("1m"),
                markout_3m=rec.markouts.get("3m"),
                markout_5m=rec.markouts.get("5m"),
            )
            for rec in self._records
        )
        return MarkoutDiagnostics(
            cadence=self._cadence,
            markout_1m=_summarize_horizon(self._records, "1m", 60),
            markout_3m=_summarize_horizon(self._records, "3m", 180),
            markout_5m=_summarize_horizon(self._records, "5m", 300),
            per_trade=per_trade,
        )


def compute_post_fill_markouts(
    trades: Sequence[Trade],
    bars_by_instrument: Mapping[str, Sequence[Bar]],
    primary_frequency: str,
) -> MarkoutDiagnostics:
    """Pure offline computation of 1m / 3m / 5m post-fill markouts from bars and trades."""
    tracker = PostFillMarkoutTracker(primary_frequency)
    bar_delta = FREQUENCY_DELTAS[Frequency(primary_frequency)]
    events: List[Tuple[datetime, int, int, Optional[Bar], Optional[Trade]]] = []
    seq = 0
    for trade in trades:
        events.append((trade.timestamp, 1, seq, None, trade))
        seq += 1
    for inst_bars in bars_by_instrument.values():
        for bar in inst_bars:
            bar_end = bar.end_ts if type(bar) is Bar else bar.timestamp + bar_delta
            events.append((bar_end, 0, seq, bar, None))
            seq += 1
    events.sort(key=lambda item: (item[0], item[1], item[2]))
    for event_ts, _, _, bar_item, trade_item in events:
        if bar_item is not None:
            tracker.on_bar(bar_item, event_ts)
        elif trade_item is not None:
            tracker.record_fill(trade_item)
    return tracker.summary()
