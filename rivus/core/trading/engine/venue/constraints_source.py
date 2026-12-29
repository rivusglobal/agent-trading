"""Where the engine reads a venue's order-size constraints from.

Backtest and paper use the static ``VenueOrderRules`` minimum, live the venue's per-token
``min_order_size`` through ``ExecutionEngine``; one interface, so sizing cannot diverge by mode.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional, Protocol

from rivus.core.infra.failures.closed import fail_closed
from rivus.core.infra.failures.types import FailClosedFailure
from rivus.core.trading.engine.venue.instrument import is_equity_instrument
from rivus.core.trading.engine.venue.order_rules import VenueOrderConstraints

logger = logging.getLogger(__name__)


class VenueConstraintsSource(Protocol):
    def constraints_for(self, instrument_id: str) -> Optional[VenueOrderConstraints]: ...


@dataclass(frozen=True)
class NoVenueConstraints:
    """The venue (or simulation) models no minimum order size."""

    def constraints_for(self, instrument_id: str) -> Optional[VenueOrderConstraints]:
        return None


@dataclass(frozen=True)
class StaticVenueConstraints:
    min_size: Decimal
    whole_share_only: bool = False

    def constraints_for(self, instrument_id: str) -> Optional[VenueOrderConstraints]:
        return VenueOrderConstraints(self.min_size, whole_share_only=self.whole_share_only)


@dataclass(frozen=True)
class WholeShareEquityConstraints:
    """Whole-share rule for equity orders only; non-equity instruments (e.g. crypto) stay exempt."""

    min_size: Decimal = Decimal("1")

    def constraints_for(self, instrument_id: str) -> Optional[VenueOrderConstraints]:
        if not is_equity_instrument(instrument_id):
            return None
        return VenueOrderConstraints(self.min_size, whole_share_only=True)


class _MinimumReader(Protocol):
    def unplaceable_below(self, instrument_id: str) -> Decimal: ...


@dataclass(frozen=True)
class ExecutionEngineVenueConstraints:
    """Live: the minimum the venue reports for the instrument's token.

    An unreadable minimum is None, not fatal: the adapter's pre-submission decline still applies.
    It is logged at ERROR, never silent.
    """

    execution_engine: _MinimumReader

    def constraints_for(self, instrument_id: str) -> Optional[VenueOrderConstraints]:
        minimum: Optional[Decimal] = fail_closed(
            "venue_constraints.unplaceable_below",
            lambda: self.execution_engine.unplaceable_below(instrument_id),
            otherwise=lambda failure: self._unreadable(instrument_id, failure),
        )
        # Outside the boundary: a venue that reports a non-positive minimum is a config fault.
        return None if minimum is None else VenueOrderConstraints(minimum)

    def _unreadable(self, instrument_id: str, failure: FailClosedFailure) -> None:
        logger.error(
            "venue_minimum_read_failed",
            extra={"instrument_id": instrument_id, "error_type": failure.error_type},
        )
        return None


def static_or_none(min_order_size: Optional[Decimal]) -> VenueConstraintsSource:
    if min_order_size is None:
        return NoVenueConstraints()
    return StaticVenueConstraints(min_order_size)
