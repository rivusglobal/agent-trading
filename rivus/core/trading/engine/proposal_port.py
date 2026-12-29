"""What the engine's confirm gate may do to proposals.

The engine child has no store DSN: the real implementation routes through the parent process.
This Protocol is deliberately narrower than the store: it has no approve, no reject and no
user-side edit, so nothing the engine holds can approve its own proposal. Every call is made
as ENGINE (or SYSTEM) by the implementation, never as USER. It has no APPROVED -> SUBMITTED move
either: the parent-side signing gateway makes that one transition, inside the one send of the
order the user approved. ``fail`` and ``fill`` are refused by the
parent over the real link (``ProposalTransitionError``): the gateway settles a sent order from the
broker's own order replies, so a child cannot end a SUBMITTED proposal on its say-so. Every
method may raise :class:`ProposalStoreUnavailableError` when the store cannot be reached.
"""

from decimal import Decimal
from typing import Protocol

from rivus.core.trading.confirmations.trade_proposal import TradeProposal
from rivus.core.trading.confirmations.transition_outcome import TransitionOutcome


class EngineProposalPort(Protocol):
    def create(self, proposal: TradeProposal) -> TransitionOutcome:
        """Store a PENDING proposal; one already stored for the engine order id is returned
        with ``moved`` False."""
        ...

    def get_by_engine_order(
        self, user_id: str, engine_id: str, engine_order_id: str
    ) -> TradeProposal | None: ...

    def open_proposals(self, user_id: str, engine_id: str) -> tuple[TradeProposal, ...]:
        """The engine's PENDING, APPROVED and SUBMITTED proposals (restart reconciliation)."""
        ...

    def reprice(
        self, user_id: str, engine_id: str, proposal_id: str, limit_price: Decimal, reason_code: str
    ) -> TradeProposal:
        """Back to PENDING at ``limit_price`` with a new revision and order hash. Refused with
        :class:`ProposalTransitionError` when the port's revision or drift cap is reached."""
        ...

    def supersede(
        self, user_id: str, engine_id: str, proposal_id: str, reason_code: str
    ) -> TransitionOutcome: ...

    def fail(
        self, user_id: str, engine_id: str, proposal_id: str, reason_code: str
    ) -> TransitionOutcome:
        """Refused for the engine child (the parent settles a SUBMITTED proposal)."""
        ...

    def fill(
        self, user_id: str, engine_id: str, proposal_id: str, reason_code: str
    ) -> TransitionOutcome:
        """Refused for the engine child (the parent settles a SUBMITTED proposal)."""
        ...
