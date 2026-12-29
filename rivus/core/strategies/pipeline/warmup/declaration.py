"""``WarmupDeclaring``: how much history, per frequency, a pipeline ``Strategy`` needs.

Read in one place,
:func:`rivus.core.strategies.capabilities.strategy_required_warmup_bars`. A pipeline
strategy that does not implement it is UNDECLARED, and every caller raises
:class:`~rivus.core.market_data.warmup.UndeclaredWarmupError` rather than substituting
a default.
"""

from __future__ import annotations

from typing import Mapping, Protocol, runtime_checkable


@runtime_checkable
class WarmupDeclaring(Protocol):
    """Declares the per-frequency bar history a strategy needs before it can trade."""

    def required_warmup_bars(self) -> Mapping[str, int]:
        """Return ``{frequency: bars}`` for EVERY frequency the strategy reads.

        The mapping must cover every frequency the run configures for this
        strategy. ``0`` is a legitimate declaration ("this strategy needs no
        history"); an ABSENT frequency is an error, never a zero.
        """
        ...
