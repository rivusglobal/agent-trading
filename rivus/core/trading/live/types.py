"""Small value types and enums of ``rivus.core.trading.live``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeclineCount:
    """``count``: exact consecutive declines of this instrument for this reason.
    ``due``: whether the caller logs this decline (see ``DeclineLogThrottle``)."""

    count: int
    due: bool
