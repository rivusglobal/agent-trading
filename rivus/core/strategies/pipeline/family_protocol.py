"""AlphaFamilyLike: the structural seam to alpha families, so
:class:`CrossSectionalStrategy` depends on no concrete family class.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rivus.core.market_data.fields.data_context import DataContext


@runtime_checkable
class AlphaFamilyLike(Protocol):
    """Structural protocol for an alpha family WS-D can compose."""

    def compute(self, ctx: DataContext) -> dict[str, dict[str, float]]:
        """Return ``{instrument_id: {feature_name: score}}`` for the universe."""
        ...
