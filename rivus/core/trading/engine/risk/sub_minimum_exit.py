"""Sub-minimum exit handling: alert, accept, or top-up-and-sell.

A position wholly below the venue minimum order size cannot be exited by any
order. This handler owns what happens then — it never places an order itself;
the engine queues the top-up buy it asks for. State is in-memory: after a
restart the strategy re-emits its exit and the engine re-evaluates from the
venue-reported position.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Dict, Optional

from rivus.core.trading.engine.venue.order_rules import (
    ResidualOutcome,
    SubMinimumExitDisposition,
    VenueOrderRules,
)


@dataclass(frozen=True)
class SubMinimumPosition:
    """``held_quantity`` of ``instrument_id`` at ``price`` as of ``timestamp``, under
    ``venue_minimum``."""

    instrument_id: str
    held_quantity: Decimal
    price: Decimal
    venue_minimum: Decimal
    timestamp: datetime


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SubMinimumResidual:
    """A position the venue minimum leaves un-exitable, and how it was handled."""

    instrument_id: str
    quantity: Decimal  # signed, as held
    venue_minimum: Decimal
    disposition: SubMinimumExitDisposition
    outcome: ResidualOutcome
    timestamp: datetime


@dataclass(frozen=True)
class SubMinimumDecision:
    residual: SubMinimumResidual
    # Signed quantity of the top-up order the engine must queue (same direction
    # as the held position), or None when no order is to be placed.
    top_up_quantity: Optional[Decimal]


class SubMinimumExitHandler:
    def __init__(self, rules: VenueOrderRules):
        self._rules = rules
        self._residuals: Dict[str, SubMinimumResidual] = {}
        # instrument -> the exact position the top-up buy must produce; the
        # follow-up sell is only queued when the position equals it.
        self._top_ups_in_flight: Dict[str, Decimal] = {}

    @property
    def residuals(self) -> Dict[str, SubMinimumResidual]:
        return dict(self._residuals)

    @property
    def top_ups_in_flight(self) -> Dict[str, Decimal]:
        return dict(self._top_ups_in_flight)

    def handle(
        self,
        instrument_id: str,
        held_quantity: Decimal,
        price: Decimal,
        venue_minimum: Decimal,
        timestamp: datetime,
    ) -> SubMinimumDecision:
        """Decide the disposition for a wholly-sub-minimum position.

        The top-up is one venue-minimum lot, so its cost ``venue_minimum * price`` is what is
        compared with ``max_topup_cost_usd``.
        """
        disposition = self._rules.sub_minimum_exit
        top_up_quantity: Optional[Decimal] = None
        cost = venue_minimum * price
        if disposition is SubMinimumExitDisposition.ALERT_ONLY:
            outcome = ResidualOutcome.UNRESOLVED_ALERTED
        elif disposition is SubMinimumExitDisposition.REFUSED_ACCEPT_RESIDUAL:
            outcome = ResidualOutcome.ACCEPTED
        elif instrument_id in self._top_ups_in_flight:
            outcome = ResidualOutcome.TOP_UP_QUEUED
        elif self._rules.max_topup_cost_usd is not None and cost <= self._rules.max_topup_cost_usd:
            outcome = ResidualOutcome.TOP_UP_QUEUED
            top_up_quantity = venue_minimum if held_quantity > 0 else -venue_minimum
            self._top_ups_in_flight[instrument_id] = held_quantity + top_up_quantity
        else:
            outcome = ResidualOutcome.TOP_UP_OVER_CAP

        residual = SubMinimumResidual(
            instrument_id=instrument_id,
            quantity=held_quantity,
            venue_minimum=venue_minimum,
            disposition=disposition,
            outcome=outcome,
            timestamp=timestamp,
        )
        previous = self._residuals.get(instrument_id)
        self._residuals[instrument_id] = residual
        # Log once per (instrument, size, outcome): a stop re-fires every bar.
        if previous is None or (previous.quantity, previous.outcome) != (
            residual.quantity,
            residual.outcome,
        ):
            self._log(residual, price, cost)
        return SubMinimumDecision(residual=residual, top_up_quantity=top_up_quantity)

    def clear_if_flat(self, instrument_id: str, held_quantity: Decimal) -> None:
        if held_quantity == 0:
            self._residuals.pop(instrument_id, None)
            self._top_ups_in_flight.pop(instrument_id, None)

    def top_up_done(self, instrument_id: str) -> None:
        self._top_ups_in_flight.pop(instrument_id, None)

    def _log(self, residual: SubMinimumResidual, price: Decimal, top_up_cost: Decimal) -> None:
        log = (
            logger.warning
            if residual.outcome in (ResidualOutcome.ACCEPTED, ResidualOutcome.TOP_UP_QUEUED)
            else logger.error
        )
        log(
            "sub_minimum_exit_refused",
            extra={
                "instrument_id": residual.instrument_id,
                "residual_quantity": str(residual.quantity),
                "venue_minimum": str(residual.venue_minimum),
                "disposition": residual.disposition.value,
                "outcome": residual.outcome.value,
                "price": str(price),
                "top_up_cost_usd": str(top_up_cost),
                "max_topup_cost_usd": (
                    None
                    if self._rules.max_topup_cost_usd is None
                    else str(self._rules.max_topup_cost_usd)
                ),
            },
        )
