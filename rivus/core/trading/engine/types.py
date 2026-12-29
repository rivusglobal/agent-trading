"""Small value types and enums of ``rivus.core.trading.engine``."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from rivus.core.strategies.pipeline.constraint_resolver import ConstraintAdjustment


@dataclass(frozen=True)
class AdmissionVerdict:
    """The signed quantity to queue (zero means suppressed) and the clip record, if clipped."""

    quantity: Decimal
    adjustment: Optional[ConstraintAdjustment]


@dataclass(frozen=True)
class WorkingRecoveredOrders:
    """Instruments with a venue order live recovery restored, working or ended: startup does not
    flatten them, because the order's own fills or its settlement against the venue position
    decide the book. And the subset of working ones whose spot book startup leaves to that
    order's fills: a sell locks the coins, so they are missing from the available balance, and an
    order that filled before the restart is settled against the book from all its fills, which
    the balance already holds."""

    instruments: frozenset[str]
    left_to_fills: frozenset[str]
