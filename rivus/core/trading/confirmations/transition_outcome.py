from dataclasses import dataclass

from rivus.core.trading.confirmations.trade_proposal import TradeProposal


@dataclass(frozen=True)
class TransitionOutcome:
    """The proposal after a transition call. ``moved`` is True only for the one caller whose
    compare-and-set changed the row; a repeat returns the stored row with ``moved`` False, so a
    caller that must act exactly once (the engine's send) acts only when it is True."""

    proposal: TradeProposal
    moved: bool
