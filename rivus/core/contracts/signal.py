"""Signal Contract"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from enum import Enum, StrEnum
from typing import Optional

from rivus.core.contracts.informational_value import refuse_informational
from rivus.core.contracts.target_weight_domain import (
    STRUCTURAL_TARGET_WEIGHT_DOMAIN,
    is_target_weight_admitted,
)


class SignalType(str, Enum):
    """Types of trading signals"""

    TARGET_WEIGHT = "target_weight"  # % of portfolio (e.g., 0.05 = 5%)
    TARGET_NOTIONAL = "target_notional"  # Dollar amount (e.g., $10,000)
    TARGET_QUANTITY = "target_quantity"  # Exact shares/contracts
    ALPHA_SCORE = "alpha_score"  # Raw score, platform sizes
    PROBABILITY = "probability"  # P(up) for binary classifiers


class SignalOrderType(str, Enum):
    """
    Signal order type hint.

    Indicates how the signal should be executed. This is a hint for the
    backtest/execution engine, not the actual order type used by brokers.
    """

    MARKET = "market"  # Execute at current market price + slippage
    LIMIT = "limit"  # Execute only if price reaches limit_price
    STOP = "stop"  # Execute when price reaches stop_price (protective exits)
    TRAIL = "trail"  # Protective exit params for engine-layer evaluation
    CANCEL = "cancel"  # Cancel pending limit orders for this instrument


class CancelSide(StrEnum):
    """Optional side filter on a ``SignalOrderType.CANCEL`` signal."""

    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True)
class Signal:
    """Immutable trading signal."""

    signal_id: str
    strategy_id: str
    instrument_id: str
    timestamp: datetime

    # Signal value and type
    signal_type: SignalType
    value: Decimal  # Precise decimal for financial calculations
    confidence: float  # [0, 1] confidence in signal

    # Horizon
    horizon_seconds: int = 3600  # Signal validity period (default 1 hour)

    # Order execution type
    order_type: SignalOrderType = SignalOrderType.MARKET  # Default to market order
    limit_price: Optional[Decimal] = None  # Required for LIMIT orders
    stop_price: Optional[Decimal] = None  # Required for STOP orders

    # Trail stop params (TRAIL orders only)
    trail_distance: Optional[Decimal] = None
    arm_distance: Optional[Decimal] = None
    hard_stop_distance: Optional[Decimal] = None
    stop_limit_slip_bps: int = 10
    exit_on_arm: bool = False
    min_hold_bars: int = 1
    min_hold_seconds: int = 900

    # Optional constraints
    max_position_size: Optional[Decimal] = None
    stop_loss_pct: Optional[float] = None

    # Optional reason label (used for exit reason tagging)
    reason: Optional[str] = None

    # Lineage (which data version produced this signal)
    data_version: str = ""

    # Signal strength/confidence metric (strategy-specific semantics)
    # Auto-persisted in timeline.signals for correlation analysis across strategies
    score: Optional[float] = None

    # CANCEL scope discriminator. True only for a CANCEL
    # produced from a pipeline OrderType.CANCEL intent, which retracts pending
    # entries. False keeps the legacy signal-level CANCEL behaviour: cancel every
    # pending LIMIT for the instrument, exits included.
    entries_only: bool = False

    # Time-bounded entry. The engine stamps the resulting
    # PendingOrder.expires_at = decision step end + valid_for; None = the
    # order is bounded only by its bar-count TTL, exactly as before.
    valid_for: Optional[timedelta] = None

    # Passive-only LIMIT directive: decline instead of crossing the book on arrival.
    post_only: bool = False

    # Side-specific CANCEL scope: None cancels both sides; BUY/SELL cancels only
    # that side's pending limit orders without dropping the opposite side.
    cancel_side: Optional[CancelSide] = None

    def __post_init__(self):
        """Validate signal invariants"""
        # An order is never sized or priced from informational positions.
        refuse_informational(
            "Signal",
            value=self.value,
            limit_price=self.limit_price,
            stop_price=self.stop_price,
            max_position_size=self.max_position_size,
            # the engine's protective exit does arithmetic on these after the entry fills
            trail_distance=self.trail_distance,
            arm_distance=self.arm_distance,
            hard_stop_distance=self.hard_stop_distance,
        )
        self._check_instrument_and_finite()
        self._check_ranges()
        self._check_signal_type_bounds()
        self._check_order_type_fields()

    def _check_instrument_and_finite(self) -> None:
        if ":" not in self.instrument_id:
            raise ValueError(
                f"instrument_id must be 'market:feedcode' format, got: {self.instrument_id}"
            )

        # Validate float fields are finite (reject NaN/Inf). Downstream math
        # silently propagates NaN/Inf and produces garbage otherwise.
        if math.isnan(self.confidence) or math.isinf(self.confidence):
            raise ValueError(f"confidence must be finite, got NaN/Inf: {self.confidence}")
        if self.score is not None and (math.isnan(self.score) or math.isinf(self.score)):
            raise ValueError(f"score must be finite, got NaN/Inf: {self.score}")
        if self.stop_loss_pct is not None and (
            math.isnan(self.stop_loss_pct) or math.isinf(self.stop_loss_pct)
        ):
            raise ValueError(f"stop_loss_pct must be finite, got NaN/Inf: {self.stop_loss_pct}")
        # Validate value (Decimal) is finite — Decimal has its own NaN/Inf.
        if self.value.is_nan() or not self.value.is_finite():
            raise ValueError(f"value must be finite, got {self.value!r}")

    def _check_ranges(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got: {self.confidence}")

        if self.valid_for is not None and self.valid_for <= timedelta(0):
            raise ValueError(f"valid_for must be > 0, got: {self.valid_for}")

        if self.horizon_seconds <= 0:
            raise ValueError(f"horizon_seconds must be > 0, got: {self.horizon_seconds}")

    def _check_signal_type_bounds(self) -> None:
        if self.signal_type == SignalType.TARGET_WEIGHT:
            # Structural bound delegated to the shared predicate --
            # message text intentionally unchanged from the earlier inline raise.
            if not is_target_weight_admitted(STRUCTURAL_TARGET_WEIGHT_DOMAIN, self.value):
                raise ValueError(f"TARGET_WEIGHT should be in [-1, 1], got: {self.value}")

        elif self.signal_type == SignalType.PROBABILITY:
            if not 0.0 <= float(self.value) <= 1.0:
                raise ValueError(f"PROBABILITY must be in [0, 1], got: {self.value}")

    def _check_order_type_fields(self) -> None:
        if self.order_type == SignalOrderType.LIMIT and self.limit_price is None:
            raise ValueError("LIMIT orders must specify limit_price")

        if self.order_type == SignalOrderType.STOP and self.stop_price is None:
            raise ValueError("STOP orders must specify stop_price")

        if self.order_type == SignalOrderType.TRAIL:
            if self.trail_distance is None:
                raise ValueError("TRAIL orders must specify trail_distance")
            if self.arm_distance is None:
                raise ValueError("TRAIL orders must specify arm_distance")
            if self.hard_stop_distance is None:
                raise ValueError("TRAIL orders must specify hard_stop_distance")

        if self.post_only and self.order_type != SignalOrderType.LIMIT:
            raise ValueError(f"post_only is only valid on LIMIT orders, got {self.order_type}")

        if self.cancel_side is not None and self.order_type != SignalOrderType.CANCEL:
            raise ValueError(f"cancel_side is only valid on CANCEL orders, got {self.order_type}")

    @property
    def is_long(self) -> bool:
        """Check if signal is long (positive)"""
        return float(self.value) > 0

    @property
    def is_short(self) -> bool:
        """Check if signal is short (negative)"""
        return float(self.value) < 0

    @property
    def is_flat(self) -> bool:
        """Check if signal is flat (zero)"""
        return float(self.value) == 0

    def is_expired(self, current_time: datetime) -> bool:
        """Check if signal has expired"""
        from datetime import timedelta

        expiry_time = self.timestamp + timedelta(seconds=self.horizon_seconds)
        return current_time > expiry_time
