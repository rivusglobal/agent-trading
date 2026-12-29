"""Whole-name team matcher shared by the prediction venue's sport catalogs (NBA, MLB).

Team names are matched as whole words only, so "Hornets" can never match "nets" and "Reds" can
never match "hundreds". One team table in, one matcher out; no catalog does its own string tests.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from rivus.core.prediction_markets.data.constant import (
    NON_DECOMPOSING_LETTER_FOLDS,
    TeamMatchStatus,
)
from rivus.core.prediction_markets.data.types import TeamMatch


class TeamNameError(ValueError):
    """A string names no team (or more than one); the message carries the string."""


def normalize_team_text(text: str) -> str:
    """Lowercase, fold diacritics, drop punctuation, collapse whitespace."""
    lowered = text.lower().translate(str.maketrans(NON_DECOMPOSING_LETTER_FOLDS))
    folded = "".join(
        ch for ch in unicodedata.normalize("NFKD", lowered) if not unicodedata.combining(ch)
    )
    return " ".join(re.sub(r"[^a-z0-9]+", " ", folded).split())


@dataclass(frozen=True)
class TeamNameMatcher:
    """Resolve free text to team ids from a table of ``id -> [full name, city, nickname, ...]``.

    ``names[id][0]`` must be the team's full name; ``aliases`` add extra spellings. A name may
    belong to one team only (construction raises otherwise).
    """

    league: str
    names: Mapping[str, Sequence[str]]
    aliases: Mapping[str, Sequence[str]]
    bare_city_names: FrozenSet[str] = field(init=False)
    _exact_ids: Mapping[str, str] = field(init=False)
    _names_longest_first: Tuple[Tuple[str, str], ...] = field(init=False)

    def __post_init__(self) -> None:
        owner: Dict[str, str] = {}
        for team_id, variants in [*self.names.items(), *self.aliases.items()]:
            for variant in variants:
                key = normalize_team_text(variant)
                if owner.setdefault(key, team_id) != team_id:
                    raise RuntimeError(
                        f"{self.league} team name {variant!r} maps to both {owner[key]} and "
                        f"{team_id}"
                    )
        # Bare city = the leading part of the full name minus its nickname ("Golden State" of
        # "Golden State Warriors"). Valid as a single team outcome but excluded when scanning free
        # text, where "Washington" or "Boston" is as likely a non-league market.
        cities: Set[str] = set()
        for variants in self.names.values():
            full = normalize_team_text(variants[0])
            cities.update(
                n for n in map(normalize_team_text, variants[1:]) if full.startswith(n + " ")
            )
        object.__setattr__(self, "bare_city_names", frozenset(cities))
        object.__setattr__(self, "_exact_ids", dict(owner))
        ordered = sorted(owner.items(), key=lambda kv: (-len(kv[0]), kv[0]))
        object.__setattr__(self, "_names_longest_first", tuple(ordered))

    def ids_in_text(self, text: str, *, include_cities: bool) -> List[str]:
        """Distinct team ids whose NAME appears as whole words in
        ``text``, in order of appearance.
        """
        remaining = f" {normalize_team_text(text)} "
        found: List[Tuple[int, str]] = []
        for name, team_id in self._names_longest_first:
            if not include_cities and name in self.bare_city_names:
                continue
            needle = f" {name} "
            while (pos := remaining.find(needle)) != -1:
                found.append((pos, team_id))
                remaining = (
                    remaining[: pos + 1] + "#" * len(name) + remaining[pos + 1 + len(name) :]
                )
        found.sort()
        return list(dict.fromkeys(team_id for _, team_id in found))

    def exact_id(self, text: str) -> Optional[str]:
        """The team whose full name / city / nickname / alias IS ``text`` (normalized), else None.

        For fields that must BE a team name (a market's team fields, its outcomes). Unlike
        ``unique_id`` it rejects text that merely contains one ("Texas Tech" is not Texas).
        """
        return self._exact_ids.get(normalize_team_text(text))

    def match(self, text: str) -> TeamMatch:
        """THE typed resolution of one team string: MATCHED / UNRESOLVED / AMBIGUOUS.

        The only place a string becomes a team.
        """
        ids = tuple(self.ids_in_text(text, include_cities=True))
        status = (
            TeamMatchStatus.MATCHED
            if len(ids) == 1
            else TeamMatchStatus.UNRESOLVED
            if not ids
            else TeamMatchStatus.AMBIGUOUS
        )
        return TeamMatch(status, text, ids[0] if len(ids) == 1 else None, ids)

    def unique_id(self, text: str) -> Optional[str]:
        """The one team ``text`` names, else None (no team OR several: use ``match`` to tell)."""
        return self.match(text).team_id

    def resolve(self, name: str) -> str:
        """Team id for ONE team name; raises ``TeamNameError`` naming the string otherwise."""
        found = self.match(name)
        if found.team_id is None:
            raise TeamNameError(
                f"{name!r} resolves to {len(found.candidates)} {self.league} teams "
                f"{list(found.candidates)} ({found.status.value}), expected exactly 1"
            )
        return found.team_id
