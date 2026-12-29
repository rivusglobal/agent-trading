from collections.abc import Mapping
from datetime import date

from rivus.adapters.espn.market_data.scoreboard_games import espn_scoreboard_games
from rivus.adapters.polymarket.game_markets.join import join_games
from rivus.adapters.polymarket.game_markets.types import GammaGame
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.game_market.league_table import LEAGUE_BY_CODE


def _scoreboard(url: str, params: Mapping[str, str]) -> dict[str, JsonValue]:
    def team(name: str, home: str) -> dict[str, JsonValue]:
        full = f"Atlanta {name}" if name == "Hawks" else f"Brooklyn {name}"
        return {"homeAway": home, "team": {"displayName": full, "shortDisplayName": name}}

    return {
        "events": [
            {
                "id": "401809985",
                "competitions": [{"competitors": [team("Nets", "home"), team("Hawks", "away")]}],
            }
        ]
    }


def test_nba_slug_joins_the_espn_event_by_gamma_nickname() -> None:
    nba = LEAGUE_BY_CODE["nba"]
    day = date(2025, 10, 29)
    espn = espn_scoreboard_games(nba, day, day, _scoreboard)
    gamma = [GammaGame("nba-atl-bkn-2025-10-29", frozenset({"Hawks", "Nets"}))]

    joined = join_games(nba, gamma, espn)

    assert [(m.slug, m.espn_event_id, m.home_name) for m in joined.matched] == [
        ("nba-atl-bkn-2025-10-29", "401809985", "Nets")
    ]
    assert joined.excluded == ()
