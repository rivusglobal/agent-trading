"""Result of ``WindowedBarSource.scan_prewarmed``: usable coverage plus unusable keys."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Tuple

from rivus.core.backtesting.types import UnusableBarUnit

if TYPE_CHECKING:
    from rivus.core.backtesting.windowed_bar_source import RealizedBarCoverage


@dataclass(frozen=True)
class PrewarmScan:
    """Per-key realized coverage for every usable key, and the keys that are not usable.

    ``realized`` holds the keys that had bars in the window; ``unusable`` the declared keys that
    cannot be replayed (no resolved contract spec, manifest gap, bars outside the window, no bars).
    A key is in exactly one of the two.
    """

    realized: Mapping[Tuple[str, str], RealizedBarCoverage]
    unusable: Tuple[UnusableBarUnit, ...]
