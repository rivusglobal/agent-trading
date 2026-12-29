"""Small value types and enums of ``rivus.core.trading.engine.stop``."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Callable, Optional

from rivus.core.market_data.bars.bar_builder import Bar

# (instrument, signed exit quantity, bar) -> how much of the exit may trade on that bar.
StopSize = Callable[[str, Decimal, Bar], Decimal]


def whole_exit(_instrument_id: str, quantity: Decimal, _bar: Bar) -> Decimal:
    return quantity


def stop_crossed(quantity: Decimal, trigger: Decimal, observed: Decimal) -> bool:
    """The one trigger rule of quotes and finished bars, simulated and live: a sell stop crosses at
    or below its trigger, a buy stop at or above. ``observed`` is the best price for the trigger: a
    bid or a bar's low for a sell, an ask or a bar's high for a buy."""
    if quantity < 0:
        return observed <= trigger
    if quantity > 0:
        return observed >= trigger
    return False


class StopFillModel(StrEnum):
    # Today's behaviour: protective exits are stop-limits at stop*(1 -/+ slip).
    LEGACY_STOP_LIMIT = "legacy_stop_limit"
    # Mirrors live (reduce-only MARKET): fills at the worst price of the bar
    # path (gap-through-the-stop), capped by the bar's volume allowance.
    MARKET_WORST_OF_BAR = "market_worst_of_bar"


@dataclass(frozen=True)
class StopFillRequest:
    """``order_id`` is the engine-assigned ``PendingOrder.order_id``.

    ``limit_price`` is ``None`` for a plain stop, else the stop-limit price cap.
    ``triggered_at`` is when an earlier bar or quote triggered this stop-limit; ``None`` until then.
    ``reference_bar`` is the instrument's bar before the one that is offered.
    ``is_marketable`` is :attr:`PendingOrder.is_marketable`.
    """

    instrument_id: str
    order_id: str
    quantity: Decimal
    stop_price: Decimal
    limit_price: Optional[Decimal]
    triggered_at: Optional[datetime] = None
    reference_bar: Optional[Bar] = None
    is_marketable: bool = False
