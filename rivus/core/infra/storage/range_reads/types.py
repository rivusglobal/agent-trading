"""Small value types and enums of ``rivus.core.infra.storage.range_reads``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RangeReadStat:
    """``size`` bytes at ``version`` (the backend's opaque version token, an ETag on Azure)."""

    size: int
    version: str
