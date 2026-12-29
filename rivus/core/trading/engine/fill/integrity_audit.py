"""Streaming fill-integrity audit for simulated backtest fills.

Checks four zero-tolerance invariants in O(1) per fill while the engine still holds the
exact ``Bar`` OHLCV:

1. ``fills_beating_bar_range``: non-settlement buy filled below ``bar.low`` or sell filled
   above ``bar.high``. Adverse slippage or continuous-market ``AT_LIMIT`` fills on the worse
   side of ``[bar.low, bar.high]`` are legitimate and are not counted.
2. ``bars_exceeding_volume``: aggregate non-settlement filled quantity for one
   ``(instrument_id, bar)`` exceeding ``bar.volume * max_participation_rate``.
3. ``zero_volume_fills``: non-settlement fill executed on a bar with ``bar.volume <= 0``.
4. ``same_bar_decision_fills``: non-settlement, non-``exit_on_arm`` fill whose fill timestamp
   is not strictly after ``order.created_bar_timestamp``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Final, Optional

from rivus.core.contracts.portfolio import Trade, TradeFillType
from rivus.core.infra.wire_adapter import JsonMapping, JsonObject, is_mapping
from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.trading.engine.fill.allowance import (
    PriceScaleFactorResolver,
    resolve_volume_price_scale,
)

FILL_INTEGRITY_AUDIT_SUMMARY_KEY: Final[str] = "fill_integrity_audit"
_WINDOW_END_REASON: Final[str] = "end_of_backtest_settlement"
_SETTLEMENT_FILL_TYPES: Final[frozenset[TradeFillType]] = frozenset({"settlement"})
_ZERO: Final[Decimal] = Decimal("0")
_ONE: Final[Decimal] = Decimal("1")
_BPS_SCALE: Final[Decimal] = Decimal("10000")
_VOLUME_ROUNDING_TOLERANCE: Final[Decimal] = Decimal("1.000000001")


class FillIntegrityViolationKind(StrEnum):
    """Category of a zero-tolerance simulated fill-integrity violation."""

    BEAT_BAR_RANGE = "beat_bar_range"
    EXCEEDED_BAR_VOLUME = "exceeded_bar_volume"
    ZERO_VOLUME_BAR = "zero_volume_bar"
    SAME_BAR_DECISION = "same_bar_decision"


@dataclass(frozen=True)
class FillIntegrityViolation:
    """First recorded fill-integrity violation, for diagnostics and rejection notes."""

    kind: FillIntegrityViolationKind
    instrument_id: str
    timestamp: datetime
    detail: str

    def to_block(self) -> dict[str, str]:
        return {
            "kind": self.kind.value,
            "instrument_id": self.instrument_id,
            "timestamp": self.timestamp.isoformat(),
            "detail": self.detail,
        }

    @classmethod
    def from_block(cls, raw: JsonMapping) -> FillIntegrityViolation:
        return cls(
            kind=FillIntegrityViolationKind(str(raw["kind"])),
            instrument_id=str(raw["instrument_id"]),
            timestamp=datetime.fromisoformat(str(raw["timestamp"])),
            detail=str(raw["detail"]),
        )


@dataclass(frozen=True)
class FillIntegrityAudit:
    """Immutable run-level summary of simulated fill-integrity invariants."""

    fills_checked: int = 0
    fills_beating_bar_range: int = 0
    max_beat_bar_bps: Decimal = _ZERO
    bars_exceeding_volume: int = 0
    zero_volume_fills: int = 0
    same_bar_decision_fills: int = 0
    first_violation: Optional[FillIntegrityViolation] = None

    @property
    def total_violations(self) -> int:
        return (
            self.fills_beating_bar_range
            + self.bars_exceeding_volume
            + self.zero_volume_fills
            + self.same_bar_decision_fills
        )

    @property
    def has_violations(self) -> bool:
        return self.total_violations > 0

    def to_block(self) -> JsonObject:
        return {
            "fills_checked": self.fills_checked,
            "fills_beating_bar_range": self.fills_beating_bar_range,
            "max_beat_bar_bps": str(self.max_beat_bar_bps),
            "bars_exceeding_volume": self.bars_exceeding_volume,
            "zero_volume_fills": self.zero_volume_fills,
            "same_bar_decision_fills": self.same_bar_decision_fills,
            "has_violations": self.has_violations,
            "first_violation": (
                None if self.first_violation is None else self.first_violation.to_block()
            ),
        }

    @classmethod
    def from_block(cls, raw: JsonMapping) -> FillIntegrityAudit:
        first_raw = raw.get("first_violation")
        first = FillIntegrityViolation.from_block(first_raw) if is_mapping(first_raw) else None
        return cls(
            fills_checked=int(str(raw["fills_checked"])),
            fills_beating_bar_range=int(str(raw["fills_beating_bar_range"])),
            max_beat_bar_bps=Decimal(str(raw["max_beat_bar_bps"])),
            bars_exceeding_volume=int(str(raw["bars_exceeding_volume"])),
            zero_volume_fills=int(str(raw["zero_volume_fills"])),
            same_bar_decision_fills=int(str(raw["same_bar_decision_fills"])),
            first_violation=first,
        )


def _is_settlement_fill(trade: Trade) -> bool:
    return trade.fill_type in _SETTLEMENT_FILL_TYPES or trade.reason == _WINDOW_END_REASON


class FillIntegrityAuditor:
    """Streaming O(instruments_in_step) auditor updated as simulated fills are booked."""

    def __init__(
        self,
        *,
        price_scale_factor_resolver: Optional[PriceScaleFactorResolver] = None,
    ) -> None:
        self._fills_checked: int = 0
        self._fills_beating_bar_range: int = 0
        self._max_beat_bar_bps: Decimal = _ZERO
        self._bars_exceeding_volume: int = 0
        self._zero_volume_fills: int = 0
        self._same_bar_decision_fills: int = 0
        self._first_violation: Optional[FillIntegrityViolation] = None
        # Per-instrument latest bar volume state: (bar.timestamp, cumulative_qty, exceeded).
        self._last_bar_volume: dict[str, tuple[datetime, Decimal, bool]] = {}
        self._price_scale_factor_resolver = price_scale_factor_resolver

    def _note_first(
        self,
        kind: FillIntegrityViolationKind,
        trade: Trade,
        detail: str,
    ) -> None:
        if self._first_violation is None:
            self._first_violation = FillIntegrityViolation(
                kind=kind,
                instrument_id=trade.instrument_id,
                timestamp=trade.timestamp,
                detail=detail,
            )

    def _check_price(self, trade: Trade, bar: Bar) -> None:
        if not trade.price.is_finite():
            return
        low_f = float(bar.low)
        high_f = float(bar.high)
        if not (math.isfinite(low_f) and math.isfinite(high_f)):
            return
        bar_low = Decimal(str(low_f))
        bar_high = Decimal(str(high_f))
        if trade.quantity > _ZERO and trade.price < bar_low:
            self._fills_beating_bar_range += 1
            if bar_low > _ZERO:
                bps = (bar_low - trade.price) / bar_low * _BPS_SCALE
                if bps > self._max_beat_bar_bps:
                    self._max_beat_bar_bps = bps
            self._note_first(
                FillIntegrityViolationKind.BEAT_BAR_RANGE,
                trade,
                f"buy filled at {trade.price} below bar.low {bar_low}",
            )
        elif trade.quantity < _ZERO and trade.price > bar_high:
            self._fills_beating_bar_range += 1
            if bar_high > _ZERO:
                bps = (trade.price - bar_high) / bar_high * _BPS_SCALE
                if bps > self._max_beat_bar_bps:
                    self._max_beat_bar_bps = bps
            self._note_first(
                FillIntegrityViolationKind.BEAT_BAR_RANGE,
                trade,
                f"sell filled at {trade.price} above bar.high {bar_high}",
            )

    def _check_volume(
        self,
        trade: Trade,
        bar: Bar,
        max_participation_rate: Decimal,
    ) -> None:
        override_scale = (
            None
            if self._price_scale_factor_resolver is None
            else self._price_scale_factor_resolver(trade.instrument_id, bar)
        )
        scale = resolve_volume_price_scale(bar, override_scale)
        vol_f = float(bar.volume)
        if not math.isfinite(vol_f):
            return
        raw_bar_vol = Decimal(str(vol_f))
        if raw_bar_vol <= _ZERO:
            self._zero_volume_fills += 1
            self._note_first(
                FillIntegrityViolationKind.ZERO_VOLUME_BAR,
                trade,
                f"filled {abs(trade.quantity)} on bar with volume {raw_bar_vol}",
            )
            return
        bar_vol = raw_bar_vol if scale == _ONE else raw_bar_vol / scale
        prev = self._last_bar_volume.get(trade.instrument_id)
        if prev is not None and prev[0] == bar.timestamp:
            used = prev[1] + abs(trade.quantity)
            already_exceeded = prev[2]
        else:
            used = abs(trade.quantity)
            already_exceeded = False
        cap = bar_vol * max_participation_rate * _VOLUME_ROUNDING_TOLERANCE
        exceeded = already_exceeded
        if used > cap and not already_exceeded:
            exceeded = True
            self._bars_exceeding_volume += 1
            vol_detail = (
                f"bar.volume={bar_vol}"
                if scale == _ONE
                else (
                    f"bar.volume={raw_bar_vol}, price_scale_factor={scale}, "
                    f"aligned_volume={bar_vol}"
                )
            )
            self._note_first(
                FillIntegrityViolationKind.EXCEEDED_BAR_VOLUME,
                trade,
                f"aggregate bar fill {used} exceeded volume allowance "
                f"{bar_vol * max_participation_rate} ({vol_detail})",
            )
        self._last_bar_volume[trade.instrument_id] = (bar.timestamp, used, exceeded)

    def record_fill(
        self,
        trade: Trade,
        bar: Bar,
        *,
        created_bar_timestamp: Optional[datetime] = None,
        max_participation_rate: Decimal = _ONE,
        allow_same_bar: bool = False,
    ) -> None:
        """Audit one simulated fill against ``bar``."""
        if _is_settlement_fill(trade) or trade.quantity == _ZERO:
            return
        self._fills_checked += 1
        self._check_price(trade, bar)
        self._check_volume(trade, bar, max_participation_rate)
        if (
            not allow_same_bar
            and created_bar_timestamp is not None
            and trade.timestamp <= created_bar_timestamp
        ):
            self._same_bar_decision_fills += 1
            self._note_first(
                FillIntegrityViolationKind.SAME_BAR_DECISION,
                trade,
                f"fill timestamp {trade.timestamp.isoformat()} is not after "
                f"order created_bar_timestamp {created_bar_timestamp.isoformat()}",
            )

    def snapshot(self) -> FillIntegrityAudit:
        """Return an immutable snapshot of all accumulated counters."""
        return FillIntegrityAudit(
            fills_checked=self._fills_checked,
            fills_beating_bar_range=self._fills_beating_bar_range,
            max_beat_bar_bps=self._max_beat_bar_bps,
            bars_exceeding_volume=self._bars_exceeding_volume,
            zero_volume_fills=self._zero_volume_fills,
            same_bar_decision_fills=self._same_bar_decision_fills,
            first_violation=self._first_violation,
        )


class FillIntegrityViolationError(RuntimeError):
    """Hard rejection raised when simulated fills violate Tier-1 physical bar invariants."""

    def __init__(self, audit: FillIntegrityAudit) -> None:
        self.audit = audit
        parts: list[str] = []
        if audit.fills_beating_bar_range:
            parts.append(
                f"fills_beating_bar_range={audit.fills_beating_bar_range} "
                f"(max {audit.max_beat_bar_bps:.2f} bps)"
            )
        if audit.bars_exceeding_volume:
            parts.append(f"bars_exceeding_volume={audit.bars_exceeding_volume}")
        if audit.zero_volume_fills:
            parts.append(f"zero_volume_fills={audit.zero_volume_fills}")
        if audit.same_bar_decision_fills:
            parts.append(f"same_bar_decision_fills={audit.same_bar_decision_fills}")
        first_part = ""
        if audit.first_violation is not None:
            fv = audit.first_violation
            first_part = (
                f"; first violation [{fv.kind.value}] {fv.instrument_id} @ "
                f"{fv.timestamp.isoformat()}: {fv.detail}"
            )
        super().__init__(f"Simulated fill-integrity audit failed ({', '.join(parts)}){first_part}")


def merge_fill_integrity_audits(audits: Iterable[FillIntegrityAudit]) -> FillIntegrityAudit:
    """Aggregate per-window ``FillIntegrityAudit`` summaries across a batched backtest."""
    fills_checked = 0
    fills_beating_bar_range = 0
    max_beat_bar_bps = _ZERO
    bars_exceeding_volume = 0
    zero_volume_fills = 0
    same_bar_decision_fills = 0
    first_violation: Optional[FillIntegrityViolation] = None
    for audit in audits:
        fills_checked += audit.fills_checked
        fills_beating_bar_range += audit.fills_beating_bar_range
        if audit.max_beat_bar_bps > max_beat_bar_bps:
            max_beat_bar_bps = audit.max_beat_bar_bps
        bars_exceeding_volume += audit.bars_exceeding_volume
        zero_volume_fills += audit.zero_volume_fills
        same_bar_decision_fills += audit.same_bar_decision_fills
        if first_violation is None and audit.first_violation is not None:
            first_violation = audit.first_violation
    return FillIntegrityAudit(
        fills_checked=fills_checked,
        fills_beating_bar_range=fills_beating_bar_range,
        max_beat_bar_bps=max_beat_bar_bps,
        bars_exceeding_volume=bars_exceeding_volume,
        zero_volume_fills=zero_volume_fills,
        same_bar_decision_fills=same_bar_decision_fills,
        first_violation=first_violation,
    )
