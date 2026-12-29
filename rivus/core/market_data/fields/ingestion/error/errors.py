"""Errors of ``rivus.core.market_data.fields.ingestion.error``."""

from __future__ import annotations

from pathlib import Path


class ActivationInstantUnreadableError(Exception):
    """NEEDS_ATTENTION: the copy start of a seeded series is missing or corrupt.

    The follower never falls back to "now": a silent re-activation would drop the flow since the
    true activation or copy flow that was already copied.
    """

    def __init__(self, path: Path, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(
            f"NEEDS_ATTENTION: the activation instant {path} is {reason}. The follower will not "
            "copy until an operator restores it; it is never recomputed."
        )


class WalletPositionsActivationMissingError(RuntimeError):
    """``ctx.get_wallet_positions(wallet)`` was called in a run that has a positions reader but
    no activation A. Without A every holding would look new, so the read refuses instead of
    answering with the wallet's full holdings."""

    def __init__(self, wallet: str) -> None:
        super().__init__(
            f"wallet {wallet!r}: this run installed no positions activation A, so "
            "ctx.get_wallet_positions cannot separate new activity from the holdings the wallet "
            "already had; it refuses rather than return them. Full holdings are available only "
            "as informational data (include_pre_activation=True), never to size from"
        )
