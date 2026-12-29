"""Protective-exit values: the params a strategy sends and the state the engine keeps."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Optional


@dataclass(frozen=True)
class ProtectiveExitParams:
    """Immutable params sent by strategy each bar; they apply from the next bar.

    A negative ``hard_stop_distance`` means no hard stop, a negative ``trail_distance`` or
    ``arm_distance`` no trailing stop.
    """

    instrument_id: str
    trail_distance: Decimal  # atr_1h * activity_scale (price distance from extreme)
    arm_distance: Decimal  # atr_1h * arm_atr_multiplier (favorable move to arm)
    hard_stop_distance: Decimal  # atr_1h * hard_stop_atr_mult (from entry)
    stop_limit_slip_bps: int = 10
    exit_on_arm: bool = False  # Hypothesis A: market exit when trail arms
    min_hold_bars: int = 1
    min_hold_seconds: int = 900  # 15 min default

    @classmethod
    def from_signal(cls, signal) -> "ProtectiveExitParams":
        """Create ProtectiveExitParams from a TRAIL signal."""
        return cls(
            instrument_id=signal.instrument_id,
            trail_distance=signal.trail_distance,
            arm_distance=signal.arm_distance,
            hard_stop_distance=signal.hard_stop_distance,
            stop_limit_slip_bps=signal.stop_limit_slip_bps,
            exit_on_arm=signal.exit_on_arm,
            min_hold_bars=signal.min_hold_bars,
            min_hold_seconds=signal.min_hold_seconds,
        )


@dataclass
class ProtectiveExitState:
    """Engine-managed mutable state per instrument."""

    instrument_id: str
    entry_price: Decimal
    position_side: int  # +1 long, -1 short
    entry_bar_index: int
    entry_timestamp: datetime
    highest_since_entry: Decimal
    lowest_since_entry: Decimal
    trail_stop: Optional[Decimal] = None
    trail_armed: bool = False
    trail_active: bool = False
    arm_exit_emitted: bool = False
    bars_since_entry: int = 0
    params: Optional[ProtectiveExitParams] = None
    armed_at_recovery: bool = False
    unparameterized_warned: bool = False
    # Why an exit was decided at the last close; it goes out as a market order on the next bar.
    decided_exit: Optional[str] = None
