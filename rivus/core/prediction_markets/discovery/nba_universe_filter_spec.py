"""NBA universe filter value: the declarative game selector and its pure matching.

Split from ``nba_universe_filter`` so callers that only parse or inspect a stored filter
(for example the worldview contract check) do not pull in the schedule and denylist I/O.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Mapping, Optional, Sequence, Tuple

from rivus.core.infra.numeric_coerce import to_int
from rivus.core.infra.storage.block_field import optional_stored_text, stored_list
from rivus.core.prediction_markets.data.nba_schedule_constant import game_type_name_for_id
from rivus.core.prediction_markets.data.types import NbaWindowGame
from rivus.core.prediction_markets.discovery.constant import NBA_ASSET_CLASS

logger = logging.getLogger(__name__)


def _required_score(game: NbaWindowGame, key: Literal["home_score", "away_score"]) -> int:
    raw = game.get(key)
    if raw is None:
        raise ValueError(f"NBA game {game.get('game_id')!r} has no {key}")
    return to_int(raw)


@dataclass(frozen=True)
class NbaUniverseFilter:
    """Declarative filter for NBA moneyline games in a backtest window."""

    asset_class: str
    game_types: Tuple[str, ...] = ("playoff",)
    teams: Tuple[str, ...] = ()
    team_match: str = "either"
    calendar_years: Tuple[int, ...] = ()
    wins_team: Optional[str] = None
    min_wins: Optional[int] = None
    max_wins: Optional[int] = None
    min_games_played: Optional[int] = None
    require_venue_prices: bool = True

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "NbaUniverseFilter":
        if "require_bars" in d:
            logger.warning("require_bars_ignored", extra={"asset_class": "nba"})
        raw_types = d.get("game_types")
        game_types: tuple[str, ...]
        if raw_types is None:
            game_types = ("playoff",)
        else:
            game_types = tuple(str(t) for t in stored_list(raw_types))
        raw_teams = d.get("teams") or []
        teams = tuple(str(t).upper() for t in stored_list(raw_teams))
        raw_years = d.get("calendar_years") or []
        calendar_years = tuple(to_int(y) for y in stored_list(raw_years))
        wins_team = d.get("wins_team")
        min_wins = d.get("min_wins")
        max_wins = d.get("max_wins")
        min_games_played = d.get("min_games_played")
        return cls(
            asset_class=str(d.get("asset_class", NBA_ASSET_CLASS)),
            game_types=game_types,
            teams=teams,
            team_match=str(d.get("team_match", "either")),
            calendar_years=calendar_years,
            wins_team=str(wins_team).upper() if wins_team else None,
            min_wins=to_int(min_wins) if min_wins is not None else None,
            max_wins=to_int(max_wins) if max_wins is not None else None,
            min_games_played=to_int(min_games_played) if min_games_played is not None else None,
            require_venue_prices=bool(d.get("require_polymarket_prices", True)),
        )

    def _game_type_ok(self, game: NbaWindowGame) -> bool:
        named = game_type_name_for_id(
            str(game.get("game_id", "")), optional_stored_text(game.get("game_type"))
        )
        return named in self.game_types

    def _team_ok(self, game: NbaWindowGame) -> bool:
        if not self.teams:
            return True
        home = str(game.get("home_team", "")).upper()
        away = str(game.get("away_team", "")).upper()
        if self.team_match == "home":
            return home in self.teams
        if self.team_match == "away":
            return away in self.teams
        return home in self.teams or away in self.teams

    def _calendar_year_ok(self, game: NbaWindowGame) -> bool:
        if not self.calendar_years:
            return True
        year = int(str(game.get("date", ""))[:4])
        return year in self.calendar_years

    def _min_games_played_ok(
        self, game: NbaWindowGame, season_games: Sequence[NbaWindowGame]
    ) -> bool:
        if self.min_games_played is None:
            return True
        game_date = str(game.get("date", ""))
        game_id = str(game.get("game_id", ""))
        home_team = str(game.get("home_team", "")).upper()
        away_team = str(game.get("away_team", "")).upper()
        home_count = 0
        away_count = 0
        for prior in sorted(season_games, key=lambda g: (g.get("date", ""), g.get("game_id", ""))):
            if str(prior.get("date", "")) >= game_date:
                break
            if str(prior.get("game_id", "")) == game_id:
                break
            prior_home = str(prior.get("home_team", "")).upper()
            prior_away = str(prior.get("away_team", "")).upper()
            if home_team in (prior_home, prior_away):
                home_count += 1
            if away_team in (prior_home, prior_away):
                away_count += 1
        return home_count >= self.min_games_played and away_count >= self.min_games_played

    def _wins_ok(self, game: NbaWindowGame, season_games: Sequence[NbaWindowGame]) -> bool:
        if self.wins_team is None or (self.min_wins is None and self.max_wins is None):
            return True
        team = self.wins_team
        game_date = str(game.get("date", ""))
        game_id = str(game.get("game_id", ""))
        wins = 0
        for prior in sorted(season_games, key=lambda g: (g.get("date", ""), g.get("game_id", ""))):
            if str(prior.get("date", "")) >= game_date:
                break
            if str(prior.get("game_id", "")) == game_id:
                break
            home = str(prior.get("home_team", "")).upper()
            away = str(prior.get("away_team", "")).upper()
            hs = _required_score(prior, "home_score")
            aws = _required_score(prior, "away_score")
            if hs == aws:
                continue
            winner = home if hs > aws else away
            if winner == team:
                wins += 1
        if self.min_wins is not None and wins < self.min_wins:
            return False
        if self.max_wins is not None and wins > self.max_wins:
            return False
        return True

    def matches_game(
        self,
        game: NbaWindowGame,
        season_games: Sequence[NbaWindowGame] = (),
    ) -> bool:
        if not self._game_type_ok(game):
            return False
        if not self._team_ok(game):
            return False
        if not self._calendar_year_ok(game):
            return False
        if not self._wins_ok(game, season_games):
            return False
        if not self._min_games_played_ok(game, season_games):
            return False
        return True
