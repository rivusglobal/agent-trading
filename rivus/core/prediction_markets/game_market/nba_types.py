"""Small value types and enums of the NBA game-market files."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.market_data.constant import NbaDenyKind


@dataclass(frozen=True)
class NbaDenylistEntry:
    """``et_date`` is the US/Eastern calendar date of the game; a DATE row has no ``game_id``."""

    kind: NbaDenyKind
    game_id: str
    et_date: str
    rule: str
    reason: str
    evidence: str


@dataclass(frozen=True)
class NbaDenylistedGame:
    """``game_id`` plus the row that denies it (kind, rule, ET date, reason, evidence)."""

    game_id: str
    entry: NbaDenylistEntry

    def describe(self) -> str:
        e = self.entry
        return f"{self.game_id}: {e.kind.value} row, rule {e.rule}, ET date {e.et_date}: {e.reason}"
