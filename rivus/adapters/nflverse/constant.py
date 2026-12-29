"""Constants for nflverse public weekly NFL injury ingestion."""

from __future__ import annotations

from datetime import timedelta
from typing import Final

from rivus.adapters.kalshi.market_data.constant import POLYMARKET_NFL_TEAM_CODES

CLIENT_NFLVERSE_INJURIES: Final[str] = "nflverse_injuries"
NFLVERSE_INJURIES_CLI_NAME: Final[str] = "nflverse-injuries"
NFLVERSE_INJURIES_OWNED_SCOPE: Final[tuple[str, ...]] = ("nfl",)

NFLVERSE_INJURIES_SEED_LOOKBACK_DAYS: Final[int] = 14
NFLVERSE_INJURIES_DAILY_MAX_WINDOW_DAYS: Final[int] = 14
NFLVERSE_INJURIES_LIVE_GAME_LOOKAHEAD_DAYS: Final[int] = 7

# Pre-kickoff causal cutoff: strict >= 2h before kickoff (never includes 90m post-inactives).
NFLVERSE_INJURIES_CUTOFF_LEAD: Final[timedelta] = timedelta(hours=2)

# Unauthenticated $0 GitHub release assets for weekly nflverse injuries.
NFLVERSE_INJURIES_RELEASE_URL_TEMPLATE: Final[str] = (
    "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{season}.csv.gz"
)
NFLVERSE_MIN_SEASON: Final[int] = 2009
NFLVERSE_MAX_SEASON: Final[int] = 2100
NFLVERSE_INJURIES_ALLOWED_HOSTS: Final[frozenset[str]] = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }
)
NFLVERSE_MAX_REDIRECTS: Final[int] = 5
NFLVERSE_INJURIES_HTTP_TIMEOUT_SECONDS: Final[float] = 25.0
NFLVERSE_INJURIES_MAX_BODY_BYTES: Final[int] = 16 * 1024 * 1024
NFLVERSE_INJURIES_MAX_DECOMPRESSED_BYTES: Final[int] = 64 * 1024 * 1024
NFLVERSE_INJURIES_CHUNK_BYTES: Final[int] = 64 * 1024

NFLVERSE_CANONICAL_TEAM_CODES: Final[frozenset[str]] = frozenset(
    code.upper() for code in POLYMARKET_NFL_TEAM_CODES
)

# Normalized uppercase NFL position buckets matching nflverse CSV values.
NFLVERSE_QB_POSITIONS: Final[frozenset[str]] = frozenset({"QB"})
NFLVERSE_OL_POSITIONS: Final[frozenset[str]] = frozenset({"C", "G", "T", "OL", "OT", "OG"})
NFLVERSE_SKILL_POSITIONS: Final[frozenset[str]] = frozenset({"RB", "FB", "WR", "TE"})
NFLVERSE_DEF_POSITIONS: Final[frozenset[str]] = frozenset(
    {"DE", "DT", "DL", "NT", "LB", "ILB", "OLB", "MLB", "CB", "S", "FS", "SS", "DB"}
)

NFLVERSE_STATUS_OUT: Final[str] = "Out"
NFLVERSE_STATUS_DOUBTFUL: Final[str] = "Doubtful"
NFLVERSE_STATUS_QUESTIONABLE: Final[str] = "Questionable"

# Field names (16 EVENT / FFILL fields for 1m BarGrid alignment).
NFL_HOME_QB_OUT: Final[str] = "nfl_home_qb_out"
NFL_AWAY_QB_OUT: Final[str] = "nfl_away_qb_out"
NFL_HOME_QB_QUESTIONABLE: Final[str] = "nfl_home_qb_questionable"
NFL_AWAY_QB_QUESTIONABLE: Final[str] = "nfl_away_qb_questionable"
NFL_HOME_OL_OUT: Final[str] = "nfl_home_ol_out"
NFL_AWAY_OL_OUT: Final[str] = "nfl_away_ol_out"
NFL_HOME_SKILL_OUT: Final[str] = "nfl_home_skill_out"
NFL_AWAY_SKILL_OUT: Final[str] = "nfl_away_skill_out"
NFL_HOME_DEF_OUT: Final[str] = "nfl_home_def_out"
NFL_AWAY_DEF_OUT: Final[str] = "nfl_away_def_out"
NFL_HOME_TOTAL_OUT: Final[str] = "nfl_home_total_out"
NFL_AWAY_TOTAL_OUT: Final[str] = "nfl_away_total_out"
NFL_HOME_TOTAL_DOUBTFUL: Final[str] = "nfl_home_total_doubtful"
NFL_AWAY_TOTAL_DOUBTFUL: Final[str] = "nfl_away_total_doubtful"
NFL_HOME_TOTAL_QUESTIONABLE: Final[str] = "nfl_home_total_questionable"
NFL_AWAY_TOTAL_QUESTIONABLE: Final[str] = "nfl_away_total_questionable"

NFLVERSE_INJURIES_FIELD_NAMES: Final[tuple[str, ...]] = (
    NFL_HOME_QB_OUT,
    NFL_AWAY_QB_OUT,
    NFL_HOME_QB_QUESTIONABLE,
    NFL_AWAY_QB_QUESTIONABLE,
    NFL_HOME_OL_OUT,
    NFL_AWAY_OL_OUT,
    NFL_HOME_SKILL_OUT,
    NFL_AWAY_SKILL_OUT,
    NFL_HOME_DEF_OUT,
    NFL_AWAY_DEF_OUT,
    NFL_HOME_TOTAL_OUT,
    NFL_AWAY_TOTAL_OUT,
    NFL_HOME_TOTAL_DOUBTFUL,
    NFL_AWAY_TOTAL_DOUBTFUL,
    NFL_HOME_TOTAL_QUESTIONABLE,
    NFL_AWAY_TOTAL_QUESTIONABLE,
)
