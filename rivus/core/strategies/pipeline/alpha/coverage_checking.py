"""``CoverageChecking`` — a family that can explain a too-small scored panel.

Declared and checked with ``isinstance`` the way
:class:`~rivus.core.strategies.pipeline.warmup.declaration.WarmupDeclaring` is:
the :class:`~rivus.core.strategies.pipeline.family_protocol.AlphaFamilyLike`
contract stays ``compute`` only, and a family that leaves instruments out for a
reason the strategy cannot see (``CombinedAlphaFamily``'s every-alpha rule)
declares this so the strategy fails with that reason instead of a bare count.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.strategies.pipeline.coverage_verdict import CoverageVerdict


@runtime_checkable
class CoverageChecking(Protocol):
    """Raises a typed coverage error when its last panel cannot fill the book."""

    def require_scored(self, ctx: DataContext, required: int) -> CoverageVerdict:
        """Raise when the panel ``compute(ctx)`` returned holds fewer than ``required``
        instruments because of the family's own omissions, unless they are only
        leading warmup, in which case return AWAITING_WARMUP (hold flat this bar).
        Return READY when the panel is sufficient."""
        ...
