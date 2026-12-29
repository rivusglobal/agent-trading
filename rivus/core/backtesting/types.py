"""Small value types and enums of ``rivus.core.backtesting``."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.market_data.closure.types import SkipCause


@dataclass(frozen=True)
class UnusableBarUnit:
    """A declared bar key the replay must not use, with its fixed cause and a human detail.

    ``detail`` never reaches the skip reason, which is built from ``cause`` alone.
    """

    instrument_id: str
    frequency: str
    cause: SkipCause
    detail: str
