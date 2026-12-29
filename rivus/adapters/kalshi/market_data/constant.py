"""Constants for public unauthenticated Kalshi sports (NFL, NBA, NHL, CBB & Tennis) market-data
ingestion."""

from __future__ import annotations

from datetime import timedelta
from typing import Final

# Public unauthenticated Kalshi Elections REST API v2 base URL (zero API keys, zero spend).
KALSHI_PUBLIC_API_HOST: Final[str] = "api.elections.kalshi.com"
KALSHI_PUBLIC_API_BASE_URL: Final[str] = f"https://{KALSHI_PUBLIC_API_HOST}/trade-api/v2"

# HTTP safety bounds & rate-limit pacing (observed x-ratelimit: 600/0.25s, cost 50/candlestick).
KALSHI_HTTP_TIMEOUT_SECONDS: Final[float] = 10.0
KALSHI_FETCH_DEADLINE_SECONDS: Final[float] = 30.0
KALSHI_MAX_BODY_BYTES: Final[int] = 16 * 1024 * 1024
KALSHI_FETCH_CHUNK_BYTES: Final[int] = 64 * 1024
KALSHI_MIN_REQUEST_INTERVAL_SECONDS: Final[float] = 0.25
KALSHI_MAX_RATE_LIMIT_RETRIES: Final[int] = 3
KALSHI_DEFAULT_RETRY_AFTER_SECONDS: Final[float] = 1.0
KALSHI_MAX_RETRY_AFTER_SECONDS: Final[float] = 30.0
KALSHI_MAX_MARKET_PAGES: Final[int] = 100
KALSHI_MARKETS_PAGE_LIMIT: Final[int] = 1000
KALSHI_CANDLESTICK_PERIOD_MINUTES: Final[int] = 1
KALSHI_CANDLESTICK_MAX_SPAN_SECONDS: Final[int] = 2400 * 60
KALSHI_BATCH_CANDLESTICKS_MAX_TICKERS: Final[int] = 100
KALSHI_BATCH_CANDLESTICKS_MAX_TOTAL: Final[int] = 10_000

# Kalshi NFL game-winner & public championship series tickers.
KALSHI_NFL_GAME_SERIES: Final[str] = "KXNFLGAME"
KALSHI_NFL_CHAMPIONSHIP_SERIES: Final[tuple[str, ...]] = (
    "KXSB",
    "KXNFLAFCCHAMP",
    "KXNFLNFCCHAMP",
    "KXAFC",
    "KXNFC",
)

# Kalshi NBA game-winner & NBA Cup championship series tickers.
KALSHI_NBA_GAME_SERIES: Final[str] = "KXNBAGAME"
KALSHI_NBA_CUP_SERIES: Final[tuple[str, ...]] = ("KXNBACUP",)

# Kalshi NHL game-winner series ticker (playoff series games are covered 100% in KXNHLGAME;
# season-long Stanley Cup futures KXNHL are intentionally excluded).
KALSHI_NHL_GAME_SERIES: Final[str] = "KXNHLGAME"

# Kalshi CBB game-winner series ticker (March Madness futures KXMARMAD, spread/total series
# KXNCAAMBSPREAD / KXNCAAMBTOTAL, and women's KXNCAAWBGAME are intentionally excluded).
KALSHI_CBB_GAME_SERIES: Final[str] = "KXNCAAMBGAME"

# Kalshi Tennis singles match-winner series tickers (main tour + Challenger).
KALSHI_ATP_MATCH_SERIES: Final[str] = "KXATPMATCH"
KALSHI_ATP_CHALLENGER_SERIES: Final[str] = "KXATPCHALLENGERMATCH"
KALSHI_WTA_MATCH_SERIES: Final[str] = "KXWTAMATCH"
KALSHI_WTA_CHALLENGER_SERIES: Final[str] = "KXWTACHALLENGERMATCH"
KALSHI_ATP_TENNIS_SERIES: Final[tuple[str, ...]] = (
    KALSHI_ATP_MATCH_SERIES,
    KALSHI_ATP_CHALLENGER_SERIES,
)
KALSHI_WTA_TENNIS_SERIES: Final[tuple[str, ...]] = (
    KALSHI_WTA_MATCH_SERIES,
    KALSHI_WTA_CHALLENGER_SERIES,
)
KALSHI_TENNIS_SERIES_BY_TOUR: Final[dict[str, tuple[str, ...]]] = {
    "atp": KALSHI_ATP_TENNIS_SERIES,
    "wta": KALSHI_WTA_TENNIS_SERIES,
}

# Client / CLI identifiers for the Kalshi NFL odds FieldStore ingestion source.
CLIENT_KALSHI_NFL_ODDS: Final[str] = "kalshi_nfl_odds"
KALSHI_NFL_ODDS_CLI_NAME: Final[str] = "kalshi-nfl-odds"
KALSHI_NFL_OWNED_SCOPE: Final[tuple[str, ...]] = ("nfl",)
KALSHI_NFL_SEED_LOOKBACK_DAYS: Final[int] = 7
KALSHI_NFL_DAILY_MAX_WINDOW_DAYS: Final[int] = 7

# Client / CLI identifiers for the Kalshi NBA odds FieldStore ingestion source.
CLIENT_KALSHI_NBA_ODDS: Final[str] = "kalshi_nba_odds"
KALSHI_NBA_ODDS_CLI_NAME: Final[str] = "kalshi-nba-odds"
KALSHI_NBA_OWNED_SCOPE: Final[tuple[str, ...]] = ("nba",)
KALSHI_NBA_SEED_LOOKBACK_DAYS: Final[int] = 7
KALSHI_NBA_DAILY_MAX_WINDOW_DAYS: Final[int] = 7

# Client / CLI identifiers for the Kalshi NHL odds FieldStore ingestion source.
CLIENT_KALSHI_NHL_ODDS: Final[str] = "kalshi_nhl_odds"
KALSHI_NHL_ODDS_CLI_NAME: Final[str] = "kalshi-nhl-odds"
KALSHI_NHL_OWNED_SCOPE: Final[tuple[str, ...]] = ("nhl",)
KALSHI_NHL_SEED_LOOKBACK_DAYS: Final[int] = 7
KALSHI_NHL_DAILY_MAX_WINDOW_DAYS: Final[int] = 7

# Client / CLI identifiers for the Kalshi CBB odds FieldStore ingestion source.
CLIENT_KALSHI_CBB_ODDS: Final[str] = "kalshi_cbb_odds"
KALSHI_CBB_ODDS_CLI_NAME: Final[str] = "kalshi-cbb-odds"
KALSHI_CBB_OWNED_SCOPE: Final[tuple[str, ...]] = ("cbb",)
KALSHI_CBB_SEED_LOOKBACK_DAYS: Final[int] = 7
KALSHI_CBB_DAILY_MAX_WINDOW_DAYS: Final[int] = 7

# Client / CLI identifiers for the Kalshi Tennis odds FieldStore ingestion source.
CLIENT_KALSHI_TENNIS_ODDS: Final[str] = "kalshi_tennis_odds"
KALSHI_TENNIS_ODDS_CLI_NAME: Final[str] = "kalshi-tennis-odds"
KALSHI_TENNIS_OWNED_SCOPE: Final[tuple[str, ...]] = ("atp", "wta")
KALSHI_TENNIS_SEED_LOOKBACK_DAYS: Final[int] = 7
KALSHI_TENNIS_DAILY_MAX_WINDOW_DAYS: Final[int] = 7

# Live 1-minute cross-venue BAR fields (keyed on polymarket_sports:<slug>, home-team YES).
KALSHI_HOME_MID: Final[str] = "kalshi_home_mid"
KALSHI_HOME_BID: Final[str] = "kalshi_home_bid"
KALSHI_HOME_ASK: Final[str] = "kalshi_home_ask"
KALSHI_HOME_VOLUME: Final[str] = "kalshi_home_volume"
KALSHI_HOME_OPEN_INTEREST: Final[str] = "kalshi_home_open_interest"

KALSHI_SPORTS_BAR_FIELD_NAMES: Final[tuple[str, ...]] = (
    KALSHI_HOME_MID,
    KALSHI_HOME_BID,
    KALSHI_HOME_ASK,
    KALSHI_HOME_VOLUME,
    KALSHI_HOME_OPEN_INTEREST,
)
KALSHI_NFL_BAR_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_BAR_FIELD_NAMES
KALSHI_NBA_BAR_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_BAR_FIELD_NAMES
KALSHI_NHL_BAR_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_BAR_FIELD_NAMES
KALSHI_CBB_BAR_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_BAR_FIELD_NAMES
KALSHI_TENNIS_BAR_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_BAR_FIELD_NAMES

# Pre-start sharp snapshot EVENT fields (stamped strictly at start_utc - offset).
KALSHI_PREGAME_T30M_HOME_PROB: Final[str] = "kalshi_pregame_t30m_home_prob"
KALSHI_PREGAME_T10M_HOME_PROB: Final[str] = "kalshi_pregame_t10m_home_prob"
KALSHI_PREGAME_T2M_HOME_PROB: Final[str] = "kalshi_pregame_t2m_home_prob"

KALSHI_PREGAME_SNAPSHOT_OFFSETS: Final[tuple[tuple[str, timedelta], ...]] = (
    (KALSHI_PREGAME_T30M_HOME_PROB, timedelta(minutes=30)),
    (KALSHI_PREGAME_T10M_HOME_PROB, timedelta(minutes=10)),
    (KALSHI_PREGAME_T2M_HOME_PROB, timedelta(minutes=2)),
)

KALSHI_SPORTS_EVENT_FIELD_NAMES: Final[tuple[str, ...]] = (
    KALSHI_PREGAME_T30M_HOME_PROB,
    KALSHI_PREGAME_T10M_HOME_PROB,
    KALSHI_PREGAME_T2M_HOME_PROB,
)
KALSHI_NFL_EVENT_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_EVENT_FIELD_NAMES
KALSHI_NBA_EVENT_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_EVENT_FIELD_NAMES
KALSHI_NHL_EVENT_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_EVENT_FIELD_NAMES
KALSHI_CBB_EVENT_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_EVENT_FIELD_NAMES
KALSHI_TENNIS_EVENT_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_EVENT_FIELD_NAMES

KALSHI_SPORTS_ODDS_FIELD_NAMES: Final[tuple[str, ...]] = (
    *KALSHI_SPORTS_BAR_FIELD_NAMES,
    *KALSHI_SPORTS_EVENT_FIELD_NAMES,
)
KALSHI_NFL_ODDS_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_ODDS_FIELD_NAMES
KALSHI_NBA_ODDS_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_ODDS_FIELD_NAMES
KALSHI_NHL_ODDS_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_ODDS_FIELD_NAMES
KALSHI_CBB_ODDS_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_ODDS_FIELD_NAMES
KALSHI_TENNIS_ODDS_FIELD_NAMES: Final[tuple[str, ...]] = KALSHI_SPORTS_ODDS_FIELD_NAMES

# Window & PIT guard bounds.
KALSHI_PREGAME_SNAPSHOT_MAX_LOOKBACK: Final[timedelta] = timedelta(minutes=180)
KALSHI_CANDLESTICK_PRE_KICKOFF_WINDOW: Final[timedelta] = timedelta(hours=4)
KALSHI_CANDLESTICK_POST_KICKOFF_WINDOW: Final[timedelta] = timedelta(hours=6)
KALSHI_SLUG_DATE_TOLERANCE_DAYS: Final[int] = 1
KALSHI_TENNIS_SLUG_DATE_TOLERANCE_DAYS: Final[int] = 2
KALSHI_EXPECTED_GAME_DURATION: Final[timedelta] = timedelta(hours=3)
KALSHI_GAME_END_MAX_DELTA: Final[timedelta] = timedelta(hours=16)
KALSHI_TENNIS_EXPECTED_MATCH_DURATION: Final[timedelta] = timedelta(hours=2)
KALSHI_TENNIS_MATCH_END_MAX_EARLY: Final[timedelta] = timedelta(hours=2)
KALSHI_TENNIS_MATCH_END_MAX_LATE: Final[timedelta] = timedelta(hours=48)
KALSHI_CHAMPIONSHIP_CLOSE_BEFORE_DAYS: Final[int] = 1
KALSHI_CHAMPIONSHIP_CLOSE_AFTER_DAYS: Final[int] = 2
KALSHI_CHAMPIONSHIP_PAIR_CLOSE_MAX_DELTA: Final[timedelta] = timedelta(hours=24)
KALSHI_PAIR_SUM_TOLERANCE: Final[float] = 0.08
KALSHI_MIN_PAIR_OVERLAP_FOR_CHECK: Final[int] = 3

# Kalshi team-code aliases -> Polymarket NFL slug lowercase codes.
KALSHI_TO_POLYMARKET_NFL_TEAM: Final[dict[str, str]] = {
    "jac": "jax",
    "lar": "la",
}

# Canonical 32-team Polymarket NFL slug codes.
POLYMARKET_NFL_TEAM_CODES: Final[frozenset[str]] = frozenset(
    {
        "ari",
        "atl",
        "bal",
        "buf",
        "car",
        "chi",
        "cin",
        "cle",
        "dal",
        "den",
        "det",
        "gb",
        "hou",
        "ind",
        "jax",
        "kc",
        "la",
        "lac",
        "lv",
        "mia",
        "min",
        "ne",
        "no",
        "nyg",
        "nyj",
        "phi",
        "pit",
        "sea",
        "sf",
        "tb",
        "ten",
        "was",
    }
)

# ESPN NFL scoreboard display names -> canonical Polymarket slug team code (orientation verify).
ESPN_NFL_TEAM_NAME_TO_CODE: Final[dict[str, str]] = {
    "arizona cardinals": "ari",
    "atlanta falcons": "atl",
    "baltimore ravens": "bal",
    "buffalo bills": "buf",
    "carolina panthers": "car",
    "chicago bears": "chi",
    "cincinnati bengals": "cin",
    "cleveland browns": "cle",
    "dallas cowboys": "dal",
    "denver broncos": "den",
    "detroit lions": "det",
    "green bay packers": "gb",
    "houston texans": "hou",
    "indianapolis colts": "ind",
    "jacksonville jaguars": "jax",
    "kansas city chiefs": "kc",
    "los angeles rams": "la",
    "los angeles chargers": "lac",
    "las vegas raiders": "lv",
    "miami dolphins": "mia",
    "minnesota vikings": "min",
    "new england patriots": "ne",
    "new orleans saints": "no",
    "new york giants": "nyg",
    "new york jets": "nyj",
    "philadelphia eagles": "phi",
    "pittsburgh steelers": "pit",
    "seattle seahawks": "sea",
    "san francisco 49ers": "sf",
    "tampa bay buccaneers": "tb",
    "tennessee titans": "ten",
    "washington commanders": "was",
}

# Kalshi / alternate NBA team-code aliases -> canonical Polymarket NBA 3-letter slug codes.
KALSHI_TO_POLYMARKET_NBA_TEAM: Final[dict[str, str]] = {
    "brk": "bkn",
    "gs": "gsw",
    "no": "nop",
    "ny": "nyk",
    "pho": "phx",
    "sa": "sas",
    "utah": "uta",
    "wsh": "was",
}

# Canonical 30-team Polymarket NBA slug codes (identical to Kalshi KXNBAGAME / KXNBACUP codes).
POLYMARKET_NBA_TEAM_CODES: Final[frozenset[str]] = frozenset(
    {
        "atl",
        "bkn",
        "bos",
        "cha",
        "chi",
        "cle",
        "dal",
        "den",
        "det",
        "gsw",
        "hou",
        "ind",
        "lac",
        "lal",
        "mem",
        "mia",
        "mil",
        "min",
        "nop",
        "nyk",
        "okc",
        "orl",
        "phi",
        "phx",
        "por",
        "sac",
        "sas",
        "tor",
        "uta",
        "was",
    }
)

# ESPN NBA scoreboard shortDisplayName & displayName -> canonical Polymarket NBA slug team code.
ESPN_NBA_TEAM_NAME_TO_CODE: Final[dict[str, str]] = {
    "hawks": "atl",
    "atlanta hawks": "atl",
    "nets": "bkn",
    "brooklyn nets": "bkn",
    "celtics": "bos",
    "boston celtics": "bos",
    "hornets": "cha",
    "charlotte hornets": "cha",
    "bulls": "chi",
    "chicago bulls": "chi",
    "cavaliers": "cle",
    "cleveland cavaliers": "cle",
    "mavericks": "dal",
    "dallas mavericks": "dal",
    "nuggets": "den",
    "denver nuggets": "den",
    "pistons": "det",
    "detroit pistons": "det",
    "warriors": "gsw",
    "golden state warriors": "gsw",
    "rockets": "hou",
    "houston rockets": "hou",
    "pacers": "ind",
    "indiana pacers": "ind",
    "clippers": "lac",
    "la clippers": "lac",
    "los angeles clippers": "lac",
    "lakers": "lal",
    "la lakers": "lal",
    "los angeles lakers": "lal",
    "grizzlies": "mem",
    "memphis grizzlies": "mem",
    "heat": "mia",
    "miami heat": "mia",
    "bucks": "mil",
    "milwaukee bucks": "mil",
    "timberwolves": "min",
    "minnesota timberwolves": "min",
    "pelicans": "nop",
    "new orleans pelicans": "nop",
    "knicks": "nyk",
    "new york knicks": "nyk",
    "thunder": "okc",
    "oklahoma city thunder": "okc",
    "magic": "orl",
    "orlando magic": "orl",
    "76ers": "phi",
    "philadelphia 76ers": "phi",
    "suns": "phx",
    "phoenix suns": "phx",
    "trail blazers": "por",
    "portland trail blazers": "por",
    "kings": "sac",
    "sacramento kings": "sac",
    "spurs": "sas",
    "san antonio spurs": "sas",
    "raptors": "tor",
    "toronto raptors": "tor",
    "jazz": "uta",
    "utah jazz": "uta",
    "wizards": "was",
    "washington wizards": "was",
}

# Kalshi team-code aliases -> canonical Polymarket NHL slug lowercase codes.
# Kalshi has used both 2-letter and 3-letter suffixes for LA/NJ/TB across history.
KALSHI_TO_POLYMARKET_NHL_TEAM: Final[dict[str, str]] = {
    "cgy": "cal",
    "la": "lak",
    "mtl": "mon",
    "njd": "nj",
    "tbl": "tb",
    "uta": "utah",
    "vgk": "las",
}

# Canonical 32-team Polymarket NHL slug codes.
POLYMARKET_NHL_TEAM_CODES: Final[frozenset[str]] = frozenset(
    {
        "ana",
        "bos",
        "buf",
        "cal",
        "car",
        "cbj",
        "chi",
        "col",
        "dal",
        "det",
        "edm",
        "fla",
        "lak",
        "las",
        "min",
        "mon",
        "nj",
        "nsh",
        "nyi",
        "nyr",
        "ott",
        "phi",
        "pit",
        "sea",
        "sj",
        "stl",
        "tb",
        "tor",
        "utah",
        "van",
        "wpg",
        "wsh",
    }
)

# ESPN NHL scoreboard shortDisplayName & displayName -> canonical Polymarket NHL slug team code.
ESPN_NHL_TEAM_NAME_TO_CODE: Final[dict[str, str]] = {
    "ducks": "ana",
    "anaheim ducks": "ana",
    "bruins": "bos",
    "boston bruins": "bos",
    "sabres": "buf",
    "buffalo sabres": "buf",
    "flames": "cal",
    "calgary flames": "cal",
    "hurricanes": "car",
    "carolina hurricanes": "car",
    "blue jackets": "cbj",
    "columbus blue jackets": "cbj",
    "blackhawks": "chi",
    "chicago blackhawks": "chi",
    "avalanche": "col",
    "colorado avalanche": "col",
    "stars": "dal",
    "dallas stars": "dal",
    "red wings": "det",
    "detroit red wings": "det",
    "oilers": "edm",
    "edmonton oilers": "edm",
    "panthers": "fla",
    "florida panthers": "fla",
    "kings": "lak",
    "la kings": "lak",
    "los angeles kings": "lak",
    "golden knights": "las",
    "vegas golden knights": "las",
    "wild": "min",
    "minnesota wild": "min",
    "canadiens": "mon",
    "montreal canadiens": "mon",
    "montréal canadiens": "mon",
    "devils": "nj",
    "new jersey devils": "nj",
    "predators": "nsh",
    "nashville predators": "nsh",
    "islanders": "nyi",
    "new york islanders": "nyi",
    "rangers": "nyr",
    "new york rangers": "nyr",
    "senators": "ott",
    "ottawa senators": "ott",
    "flyers": "phi",
    "philadelphia flyers": "phi",
    "penguins": "pit",
    "pittsburgh penguins": "pit",
    "kraken": "sea",
    "seattle kraken": "sea",
    "sharks": "sj",
    "san jose sharks": "sj",
    "blues": "stl",
    "st. louis blues": "stl",
    "st louis blues": "stl",
    "lightning": "tb",
    "tampa bay lightning": "tb",
    "maple leafs": "tor",
    "toronto maple leafs": "tor",
    "mammoth": "utah",
    "utah mammoth": "utah",
    "utah hockey club": "utah",
    "hockey club": "utah",
    "utah": "utah",
    "canucks": "van",
    "vancouver canucks": "van",
    "jets": "wpg",
    "winnipeg jets": "wpg",
    "capitals": "wsh",
    "washington capitals": "wsh",
}
