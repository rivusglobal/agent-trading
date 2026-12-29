"""The z-score band and net-exposure cap of an ``exceptional`` selection."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ExceptionalBand:
    """Entry/exit z thresholds and the net-exposure cap that define an exceptional book."""

    entry_z: float
    exit_z: float
    max_net_exposure: float

    @classmethod
    def from_options(
        cls,
        entry_z: Decimal | float | None,
        exit_z: Decimal | float | None,
        max_net_exposure: Decimal | float | None,
    ) -> ExceptionalBand | None:
        """The band, or ``None`` when any option is unset (``top_n`` selection)."""
        if entry_z is None or exit_z is None or max_net_exposure is None:
            return None
        return cls(float(entry_z), float(exit_z), float(max_net_exposure))
