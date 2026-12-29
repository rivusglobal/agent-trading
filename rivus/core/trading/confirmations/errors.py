"""Errors of ``rivus.core.trading.confirmations``."""

from rivus.core.trading.confirmations.types import ProposalStatus, TransitionActor


class OrderHashMismatchError(ValueError):
    """The approver saw a different order than the one stored (the price moved, say)."""

    def __init__(self, proposal_id: str) -> None:
        super().__init__(f"order_hash of proposal {proposal_id!r} differs from the one approved")
        self.proposal_id = proposal_id


class ProposalConflictError(RuntimeError):
    """Another writer changed the proposal between this caller's read and its write. Nothing was
    changed; the caller re-reads and decides again."""

    def __init__(self, proposal_id: str) -> None:
        super().__init__(f"proposal {proposal_id!r} changed concurrently; re-read and retry")
        self.proposal_id = proposal_id


class ProposalNotFoundError(LookupError):
    def __init__(self, proposal_id: str) -> None:
        super().__init__(f"no proposal {proposal_id!r} for this user")
        self.proposal_id = proposal_id


class ProposalTransitionError(RuntimeError):
    """The proposal may not move to ``target``: its status does not allow it, or
    ``actor`` may not make that move at all (``current`` is then None, nothing was read)."""

    def __init__(
        self,
        proposal_id: str,
        current: ProposalStatus | None,
        target: ProposalStatus,
        actor: TransitionActor | None = None,
    ) -> None:
        was = "an unread status" if current is None else current.value
        by = "" if actor is None else f" by {actor}"
        super().__init__(f"proposal {proposal_id!r} is {was}; cannot move to {target.value}{by}")
        self.proposal_id = proposal_id
        self.current = current
        self.target = target
        self.actor = actor
