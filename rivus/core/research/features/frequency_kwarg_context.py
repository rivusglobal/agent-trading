"""Boundary shim for stored alpha source that still passes ``frequency=`` to
``get_bars``.

Stored source is content-addressed and immutable. The shim applies only to the replay
context (new source still fails in the validator). The literal is checked: equal to
the provisioned frequency it is discarded, different it raises
``LegacyFrequencyLiteralMismatchError``, never computing IC on the wrong bars.
"""

from __future__ import annotations

from rivus.core.market_data.bars.bar_builder import Bar
from rivus.core.research.features.alpha.context import SimpleBarContext
from rivus.core.research.features.errors import LegacyFrequencyLiteralMismatchError


class LegacyFrequencyKwargContext(SimpleBarContext):
    """A :class:`SimpleBarContext` that cross-checks the removed ``frequency`` kwarg.

    Subclasses so type tests keep working; it is not a ``MarketContext``.
    """

    def get_bars(
        self,
        instrument_id: str,
        lookback: int,
        frequency: str | None = None,
    ) -> list[Bar]:
        """``get_bars`` after checking ``frequency``. Absent instruments read empty unchecked;
        multi-frequency ones are left to ``super()`` to raise.
        """
        if frequency is not None:
            provisioned = self._bars.get(instrument_id)
            if provisioned is not None and len(provisioned) == 1:
                (only,) = provisioned
                if frequency != only:
                    raise LegacyFrequencyLiteralMismatchError(
                        instrument_id, frequency, only, lookback
                    )
        return super().get_bars(instrument_id, lookback)

    def bars(self, instrument_id: str, *, lookback: int, frequency: str | None = None) -> list[Bar]:
        """``context.bars(...)`` with its ``frequency`` literal cross-checked like ``get_bars``."""
        return self.get_bars(instrument_id, lookback, frequency)
