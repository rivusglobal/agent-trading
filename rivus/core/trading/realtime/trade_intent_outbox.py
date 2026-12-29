"""The trade-intent outbox an intent-emitting engine writes to (design: private-library-return).

Intents are keyed by ``(user_id, strategy_id, mode, intent_id)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Callable, Optional, Protocol

from rivus.core.contracts.execution_mode import ExecutionMode
from rivus.core.contracts.trade_intent import IntentStatus, TradeIntent


class TradeIntentConflictError(Exception):
    """Raised when a status-transition CAS loses: the stored status did not
    match the caller's expected status. Callers must NOT retry blindly —
    re-read the current record and decide whether the transition is still
    valid."""


@dataclass(frozen=True)
class OutboxIntentRecord:
    """What the engine reads back about one stored intent. Every stored intent is delivered as a
    LIMIT order, so ``(quantity, limit_price)`` is its durable economic identity."""

    intent_id: str
    instrument_id: str
    status: IntentStatus
    quantity: Decimal
    limit_price: Decimal


class TradeIntentOutbox(Protocol):
    """Create-once intent records with a PENDING -> CANCELLED supersession."""

    def create_intent(self, user_id: str, mode: ExecutionMode, intent: TradeIntent) -> None: ...

    def get(
        self, user_id: str, strategy_id: str, mode: ExecutionMode, intent_id: str
    ) -> Optional[OutboxIntentRecord]: ...

    def list_pending(
        self, user_id: str, strategy_id: str, mode: ExecutionMode
    ) -> list[OutboxIntentRecord]: ...

    def supersede_intent(
        self, user_id: str, strategy_id: str, mode: ExecutionMode, intent_id: str
    ) -> None:
        """Raises :class:`TradeIntentConflictError` when the intent is no longer PENDING."""
        ...

    # Filled intents stay the stored rows: ``UnifiedRealtimeEngine._trade_from_filled_record`` is
    # the parsing boundary that refuses a malformed fill by field name before any mutation.
    def list_filled(
        self, user_id: str, strategy_id: str, mode: ExecutionMode
    ) -> list[dict[str, object]]: ...

    def list_unapplied_fills(
        self, user_id: str, strategy_id: str, mode: ExecutionMode
    ) -> list[dict[str, object]]: ...

    def mark_applied_to_portfolio(
        self, user_id: str, strategy_id: str, mode: ExecutionMode, intent_id: str
    ) -> None: ...


# Called once when a run that routes trade intents builds its routing.
TradeIntentOutboxFactory = Callable[[], TradeIntentOutbox]
