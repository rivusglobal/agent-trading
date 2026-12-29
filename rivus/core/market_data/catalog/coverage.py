"""Catalog completeness: what a universe holds against what it should, and the approved gaps."""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from rivus.core.market_data.catalog.seed_data import CoverageException

COVERAGE_REPORT_KEY: Final = "catalog_coverage/latest.json"
# A venue dates a game by local day; the scoreboard may date it one day either side.
_GAME_DATE_SLACK: Final = (0, -1, 1)


@dataclass(frozen=True)
class UniverseCoverage:
    universe: str
    members: int
    no_catalog_row: tuple[str, ...]
    no_bars: tuple[str, ...]
    stale: tuple[str, ...]
    exceptions: frozenset[str]
    # Members no scheduled source keeps current: not judged for bars.
    unscheduled: int

    @property
    def above_exceptions(self) -> tuple[str, ...]:
        """Members with a gap that no approved exception covers, sorted."""
        if "*" in self.exceptions:
            return ()
        gaps = {*self.no_catalog_row, *self.no_bars, *self.stale}
        return tuple(sorted(gaps - self.exceptions))

    def to_counts(self) -> dict[str, str | int]:
        return {
            "universe": self.universe,
            "members": self.members,
            "no_catalog_row": len(self.no_catalog_row),
            "no_bars": len(self.no_bars),
            "stale_bars": len(self.stale),
            "unscheduled": self.unscheduled,
            "above_exceptions": len(self.above_exceptions),
        }


@dataclass(frozen=True)
class CatalogGaps:
    no_catalog_row: Collection[str] = ()
    no_bars: Collection[str] = ()
    stale: Collection[str] = ()
    unscheduled: int = 0


def universe_coverage(
    universe: str,
    exceptions: Sequence[CoverageException],
    members: int,
    gaps: CatalogGaps,
) -> UniverseCoverage:
    return UniverseCoverage(
        universe=universe,
        members=members,
        no_catalog_row=tuple(sorted(gaps.no_catalog_row)),
        no_bars=tuple(sorted(gaps.no_bars)),
        stale=tuple(sorted(gaps.stale)),
        exceptions=frozenset(e.symbol for e in exceptions if e.index_id == universe),
        unscheduled=gaps.unscheduled,
    )


def unheld_games(finished: Mapping[dt.date, int], held: Mapping[dt.date, int]) -> tuple[str, ...]:
    """``"<date>#<n>"`` per finished game no stored game matches, by date (not by team)."""
    spare = Counter(held)
    unmatched = dict(finished)
    # Every same-day match first, so a neighbouring day never takes another day's own game.
    for offset in _GAME_DATE_SLACK:
        for day in sorted(unmatched):
            other = day + dt.timedelta(days=offset)
            used = min(unmatched[day], spare[other])
            unmatched[day] -= used
            spare[other] -= used
    return tuple(
        f"{day.isoformat()}#{n}" for day in sorted(unmatched) for n in range(unmatched[day])
    )
