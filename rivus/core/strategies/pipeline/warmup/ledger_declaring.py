"""``WarmupLedgerDeclaring`` — a strategy/family declares the warmup-hold ledgers of a run.

Read in exactly one place, :func:`collect_warmup_ledgers`, checked with ``isinstance`` like
:class:`~rivus.core.strategies.pipeline.warmup.declaration.WarmupDeclaring`.
A wrapper that holds a declaring strategy must itself declare (and forward) its ledgers;
one that does not is simply not checked.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rivus.core.strategies.pipeline.warmup.hold_ledger import WarmupHoldLedger


@runtime_checkable
class WarmupLedgerDeclaring(Protocol):
    """Declares every :class:`WarmupHoldLedger` the object (and what it wraps) keeps."""

    def warmup_ledgers(self) -> tuple[WarmupHoldLedger, ...]:
        """Return the ledgers the engine checks when the backtest window ends."""
        ...


def collect_warmup_ledgers(strategy: object) -> tuple[WarmupHoldLedger, ...]:
    """The ledgers a strategy declares via WarmupLedgerDeclaring, else ``()``."""
    if isinstance(strategy, WarmupLedgerDeclaring):
        return strategy.warmup_ledgers()
    return ()
