"""Polymarket NBA Game Market Catalog"""

import logging
from typing import Dict, List

from rivus.core.prediction_markets.data.team_name_matcher import TeamNameMatcher
from rivus.core.prediction_markets.data.types import TeamMatch

logger = logging.getLogger(__name__)

CLOB_API_URL = "https://clob.polymarket.com"

# NBA tricode → canonical name variants (longest first for matching)
_TEAM_NAMES: Dict[str, List[str]] = {
    "ATL": ["Atlanta Hawks", "Atlanta", "Hawks"],
    "BOS": ["Boston Celtics", "Boston", "Celtics"],
    "BKN": ["Brooklyn Nets", "Brooklyn", "Nets"],
    "CHA": ["Charlotte Hornets", "Charlotte", "Hornets"],
    "CHI": ["Chicago Bulls", "Chicago", "Bulls"],
    "CLE": ["Cleveland Cavaliers", "Cleveland", "Cavaliers"],
    "DAL": ["Dallas Mavericks", "Dallas", "Mavericks"],
    "DEN": ["Denver Nuggets", "Denver", "Nuggets"],
    "DET": ["Detroit Pistons", "Detroit", "Pistons"],
    "GSW": ["Golden State Warriors", "Golden State", "GS Warriors", "Warriors"],
    "HOU": ["Houston Rockets", "Houston", "Rockets"],
    "IND": ["Indiana Pacers", "Indiana", "Pacers"],
    "LAC": ["LA Clippers", "Los Angeles Clippers", "Clippers"],
    "LAL": ["LA Lakers", "Los Angeles Lakers", "Lakers"],
    "MEM": ["Memphis Grizzlies", "Memphis", "Grizzlies"],
    "MIA": ["Miami Heat", "Miami", "Heat"],
    "MIL": ["Milwaukee Bucks", "Milwaukee", "Bucks"],
    "MIN": ["Minnesota Timberwolves", "Minnesota", "Timberwolves"],
    "NOP": ["New Orleans Pelicans", "New Orleans", "Pelicans"],
    "NYK": ["New York Knicks", "New York", "Knicks"],
    "OKC": ["Oklahoma City Thunder", "Oklahoma City", "Thunder"],
    "ORL": ["Orlando Magic", "Orlando", "Magic"],
    "PHI": ["Philadelphia 76ers", "Philadelphia", "76ers", "Sixers"],
    "PHX": ["Phoenix Suns", "Phoenix", "Suns"],
    "POR": ["Portland Trail Blazers", "Portland", "Trail Blazers"],
    "SAC": ["Sacramento Kings", "Sacramento", "Kings"],
    "SAS": ["San Antonio Spurs", "San Antonio", "Spurs"],
    "TOR": ["Toronto Raptors", "Toronto", "Raptors"],
    "UTA": ["Utah Jazz", "Utah", "Jazz"],
    "WAS": ["Washington Wizards", "Washington", "Wizards"],
}

# Variants Polymarket / feeds use beyond the official names above.
_TEAM_ALIASES: Dict[str, List[str]] = {
    "CLE": ["Cavs"],
    "DAL": ["Mavs"],
    "MIN": ["Wolves", "Twolves", "T-Wolves"],
    "POR": ["Blazers"],
}


_MATCHER = TeamNameMatcher("NBA", _TEAM_NAMES, _TEAM_ALIASES)


def tricodes_in_text(text: str, *, include_cities: bool) -> List[str]:
    """Distinct tricodes whose team NAME appears as whole words in ``text``, in order of
    appearance."""
    return _MATCHER.ids_in_text(text, include_cities=include_cities)


def match_tricode(text: str) -> TeamMatch:
    """Typed resolution of ONE team string: MATCHED(tricode) / UNRESOLVED / AMBIGUOUS."""
    return _MATCHER.match(text)
