"""What one signal write evaluated: its span and its requested cross-section."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Sequence


@dataclass(frozen=True)
class LineageWindow:
    """The evaluated span and requested instruments one write records in its lineage entry.

    None fields record null, never the previous write's value.
    """

    evaluated_start: Optional[datetime]
    evaluated_end: Optional[datetime]
    requested_instruments: Optional[Sequence[str]]
