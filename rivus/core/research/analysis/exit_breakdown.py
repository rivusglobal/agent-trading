"""Exit-reason breakdown of a backtest's closing fills, as summable statistics.

``*_legs`` count FIFO closing legs; ``*_net_pnl`` is realised net P&L after fees. Stop
gaps are ADVERSE-positive (``trigger - fill`` for a long's sell stop, ``fill -
trigger`` for a short's buy stop). ``stop_gap_sum`` is in price units (mixed scales);
``stop_gap_bps_sum`` is per-leg ``gap / trigger`` in bps.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal

from rivus.core.infra.storage.block_field import bounded_count, read_block_field, stored_money
from rivus.core.research.analysis.constant import (
    EXIT_BREAKDOWN_BPS_PER_UNIT,
    EXIT_BREAKDOWN_VERSION,
    TRADE_BREAKDOWN_FRACTION_PLACES,
    ExitLegSkipCause,
)
from rivus.core.research.analysis.trade.analyzer import RoundTripTrade

logger = logging.getLogger(__name__)

_ZERO = Decimal("0")
_QUANTUM = Decimal(1).scaleb(-TRADE_BREAKDOWN_FRACTION_PLACES)


def _q(value: Decimal) -> Decimal:
    return value.quantize(_QUANTUM)


@dataclass(frozen=True)
class ExitBreakdown:
    stop_legs: int
    stop_net_pnl: Decimal
    stop_gap_sum: Decimal
    stop_gap_bps_sum: Decimal
    settlement_legs: int
    settlement_net_pnl: Decimal
    other_legs: int
    other_net_pnl: Decimal
    # Stop legs with no usable trigger, left out of every bucket above (standing order 13). Any
    # skipped leg makes the block PARTIAL; the block states their count, P&L and fixed reason.
    skipped_legs: int = 0
    skipped_net_pnl: Decimal = _ZERO

    def __post_init__(self) -> None:
        if min(self.stop_legs, self.settlement_legs, self.other_legs, self.skipped_legs) < 0:
            raise ValueError("exit breakdown leg counts must be >= 0")

    @property
    def mean_stop_gap(self) -> Decimal | None:
        """Mean adverse stop gap in price units; ``None`` with no stop-outs."""
        return None if self.stop_legs == 0 else self.stop_gap_sum / self.stop_legs

    @property
    def mean_stop_gap_bps(self) -> Decimal | None:
        """Mean adverse stop gap in bps of the trigger; ``None`` with no stop-outs."""
        return None if self.stop_legs == 0 else self.stop_gap_bps_sum / self.stop_legs

    def to_block(self) -> dict[str, object]:  # backtest summary boundary
        mean_gap, mean_bps = self.mean_stop_gap, self.mean_stop_gap_bps
        block: dict[str, object] = {  # backtest summary boundary
            "version": EXIT_BREAKDOWN_VERSION,
            "stop": {
                "legs": self.stop_legs,
                "net_pnl": str(_q(self.stop_net_pnl)),
                "gap_sum": str(_q(self.stop_gap_sum)),
                "gap_bps_sum": str(_q(self.stop_gap_bps_sum)),
                "mean_gap": None if mean_gap is None else str(_q(mean_gap)),
                "mean_gap_bps": None if mean_bps is None else str(_q(mean_bps)),
            },
            "settlement": {
                "legs": self.settlement_legs,
                "net_pnl": str(_q(self.settlement_net_pnl)),
            },
            "other": {"legs": self.other_legs, "net_pnl": str(_q(self.other_net_pnl))},
        }
        if self.skipped_legs:
            block["skipped"] = {
                "legs": self.skipped_legs,
                "net_pnl": str(_q(self.skipped_net_pnl)),
                "reason": ExitLegSkipCause.STOP_WITHOUT_TRIGGER.value,
            }
            block["partial"] = True
        return block

    @classmethod
    def from_block(
        cls,
        block: Mapping[str, object],  # backtest summary boundary
    ) -> ExitBreakdown:
        """Parse :meth:`to_block` output; a missing or malformed field, or a foreign version,
        raises ``ValueError`` naming the field."""
        name = "exit_breakdown"
        if read_block_field(block, "version", name) != EXIT_BREAKDOWN_VERSION:
            raise ValueError(
                f"unsupported {name} version; this reader understands {EXIT_BREAKDOWN_VERSION}"
            )
        stop: object = read_block_field(block, "stop", name)
        settlement: object = read_block_field(block, "settlement", name)
        other: object = read_block_field(block, "other", name)
        legs, money = bounded_count, stored_money
        # An absent key is a clean block (nothing skipped), not a fabricated default.
        skipped_legs, skipped_net_pnl = 0, _ZERO
        if "skipped" in block:
            skipped: object = block["skipped"]
            skipped_legs = read_block_field(skipped, "legs", f"{name}.skipped", legs)
            skipped_net_pnl = read_block_field(skipped, "net_pnl", f"{name}.skipped", money)
        return cls(
            skipped_legs=skipped_legs,
            skipped_net_pnl=skipped_net_pnl,
            stop_legs=read_block_field(stop, "legs", f"{name}.stop", legs),
            stop_net_pnl=read_block_field(stop, "net_pnl", f"{name}.stop", money),
            stop_gap_sum=read_block_field(stop, "gap_sum", f"{name}.stop", money),
            stop_gap_bps_sum=read_block_field(stop, "gap_bps_sum", f"{name}.stop", money),
            settlement_legs=read_block_field(settlement, "legs", f"{name}.settlement", legs),
            settlement_net_pnl=read_block_field(settlement, "net_pnl", f"{name}.settlement", money),
            other_legs=read_block_field(other, "legs", f"{name}.other", legs),
            other_net_pnl=read_block_field(other, "net_pnl", f"{name}.other", money),
        )


def is_unpriced_stop_leg(leg: RoundTripTrade) -> bool:
    """A stop-closed leg whose requested (trigger) price is missing or not positive."""
    trigger = leg.exit_requested_price
    return leg.exit_fill_type == "stop" and (trigger is None or trigger <= _ZERO)


def build_exit_breakdown(legs: Iterable[RoundTripTrade]) -> ExitBreakdown:
    """Attribute every closing leg to the engine path of its closing fill."""
    stop_legs = settlement_legs = other_legs = unpriced_stop_legs = 0
    stop_pnl = settlement_pnl = other_pnl = gap_sum = gap_bps_sum = skipped_pnl = _ZERO
    for leg in legs:
        if leg.exit_fill_type == "stop":
            trigger = leg.exit_requested_price
            if trigger is None or trigger <= _ZERO:
                # Standing order 13: one stop leg whose requested price is unusable (user code can
                # emit stop_price <= 0) is skipped and counted, never fatal to the report; the
                # block is then partial.
                unpriced_stop_legs += 1
                skipped_pnl += leg.net_pnl
                continue
            gap = trigger - leg.exit_price if leg.direction == "long" else leg.exit_price - trigger
            stop_legs += 1
            stop_pnl += leg.net_pnl
            gap_sum += gap
            gap_bps_sum += gap / trigger * EXIT_BREAKDOWN_BPS_PER_UNIT
        elif leg.exit_fill_type == "settlement":
            settlement_legs += 1
            settlement_pnl += leg.net_pnl
        else:
            other_legs += 1
            other_pnl += leg.net_pnl
    if unpriced_stop_legs:
        logger.warning(
            "exit_breakdown_stop_legs_skipped",
            extra={
                "n_legs": unpriced_stop_legs,
                "reason": ExitLegSkipCause.STOP_WITHOUT_TRIGGER.value,
            },
        )
    return ExitBreakdown(
        stop_legs=stop_legs,
        # Stored at a fixed quantum so a block round-trips and merges exactly.
        stop_net_pnl=_q(stop_pnl),
        stop_gap_sum=_q(gap_sum),
        stop_gap_bps_sum=_q(gap_bps_sum),
        settlement_legs=settlement_legs,
        settlement_net_pnl=_q(settlement_pnl),
        other_legs=other_legs,
        other_net_pnl=_q(other_pnl),
        skipped_legs=unpriced_stop_legs,
        skipped_net_pnl=_q(skipped_pnl),
    )


def merge_exit_breakdowns(parts: Iterable[ExitBreakdown]) -> ExitBreakdown:
    """Sum independent windows' blocks (never average their means)."""
    items = list(parts)
    if not items:
        raise ValueError("cannot merge zero exit_breakdown blocks")
    return ExitBreakdown(
        stop_legs=sum(p.stop_legs for p in items),
        stop_net_pnl=sum((p.stop_net_pnl for p in items), _ZERO),
        stop_gap_sum=sum((p.stop_gap_sum for p in items), _ZERO),
        stop_gap_bps_sum=sum((p.stop_gap_bps_sum for p in items), _ZERO),
        settlement_legs=sum(p.settlement_legs for p in items),
        settlement_net_pnl=sum((p.settlement_net_pnl for p in items), _ZERO),
        other_legs=sum(p.other_legs for p in items),
        other_net_pnl=sum((p.other_net_pnl for p in items), _ZERO),
        skipped_legs=sum(p.skipped_legs for p in items),
        skipped_net_pnl=sum((p.skipped_net_pnl for p in items), _ZERO),
    )
