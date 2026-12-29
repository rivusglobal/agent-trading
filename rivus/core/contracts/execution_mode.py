"""The engine execution mode and what each mode is allowed to do.

Every mode-dependent branch in Product reads a capability property of ``ExecutionMode`` (or
compares against a member) instead of comparing the raw mode string. A mode declares every
capability explicitly in ``_CAPABILITIES``; there are no defaults, so a member added without a
declaration fails ``test_execution_mode`` and the exhaustive ``assert_never`` dispatch in
``create_runtime_components``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True)
class ModeCapabilities:
    is_simulated: bool
    routes_to_venue: bool
    requires_order_approval: bool
    is_realtime: bool


# Refusal text shared by the engine boot (``create_runtime_components``) and the launch/restart
# gates that refuse the same config earlier, so a live/confirm outbox launch reads alike everywhere.
ROUTING_IS_PAPER_ONLY = "trade-intent routing is supported only by paper"


class ExecutionMode(StrEnum):
    """Valid execution modes for the V3 trading system.

    Member order is the wire order of ``RivusConfig``'s ``VALID_MODES``.
    """

    PAPER = "paper"
    LIVE = "live"
    BACKTEST = "backtest"
    CONFIRM = "confirm"

    @classmethod
    def is_realtime_value(cls, raw: object) -> bool:
        """``is_realtime`` of a raw stored value; an unknown or missing value is not realtime."""
        return isinstance(raw, str) and raw in cls and cls(raw).is_realtime

    @classmethod
    def routes_to_venue_value(cls, raw: object) -> bool:
        """``routes_to_venue`` of a raw stored value; an unknown or missing value never routes."""
        return isinstance(raw, str) and raw in cls and cls(raw).routes_to_venue

    @classmethod
    def requires_order_approval_value(cls, raw: object) -> bool:
        """``requires_order_approval`` of a raw stored value; an unknown or missing value never
        needs approval (it routes nowhere either)."""
        return isinstance(raw, str) and raw in cls and cls(raw).requires_order_approval

    @property
    def is_simulated(self) -> bool:
        """Fills come from a simulator, never from a venue."""
        return _CAPABILITIES[self].is_simulated

    @property
    def routes_to_venue(self) -> bool:
        """Orders reach a real venue: the real-money arming condition.

        Must be True for every mode that places real orders: credential, consent and waitlist
        gates key on it."""
        return _CAPABILITIES[self].routes_to_venue

    @property
    def requires_order_approval(self) -> bool:
        """A user must approve each order before it is sent."""
        return _CAPABILITIES[self].requires_order_approval

    @property
    def is_realtime(self) -> bool:
        """Runs as a streaming engine on live data (paper, live or confirm), not a historical
        replay."""
        return _CAPABILITIES[self].is_realtime


_CAPABILITIES: dict[ExecutionMode, ModeCapabilities] = {
    ExecutionMode.BACKTEST: ModeCapabilities(
        is_simulated=True,
        routes_to_venue=False,
        requires_order_approval=False,
        is_realtime=False,
    ),
    ExecutionMode.PAPER: ModeCapabilities(
        is_simulated=True,
        routes_to_venue=False,
        requires_order_approval=False,
        is_realtime=True,
    ),
    ExecutionMode.LIVE: ModeCapabilities(
        is_simulated=False,
        routes_to_venue=True,
        requires_order_approval=False,
        is_realtime=True,
    ),
    ExecutionMode.CONFIRM: ModeCapabilities(
        is_simulated=False,
        routes_to_venue=True,
        requires_order_approval=True,
        is_realtime=True,
    ),
}
