"""ESPN sports feed constants: NBA scoreboard tables and the NFL summary poller bounds."""

from __future__ import annotations

from datetime import timedelta
from typing import Final

from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameType

# ESPN public, unauthenticated per-game summary endpoint: ``.format(sport=, league=)`` from a
# league's scoreboard sport and league.
ESPN_SUMMARY_URL_TEMPLATE: Final[str] = (
    "https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/summary"
)

# ESPN public, unauthenticated Core API v2 per-game sportsbook odds endpoint (CBB, NFL, NBA & NHL).
ESPN_CORE_ODDS_HOST: Final[str] = "sports.core.api.espn.com"
ESPN_CORE_ODDS_URL_TEMPLATE: Final[str] = (
    f"https://{ESPN_CORE_ODDS_HOST}/v2/sports/{{sport}}/leagues/{{league}}"
    "/events/{event_id}/competitions/{event_id}/odds"
)
ESPN_CORE_ODDS_HTTP_TIMEOUT_SECONDS: Final[float] = 10.0
ESPN_CORE_ODDS_FETCH_DEADLINE_SECONDS: Final[float] = 30.0
ESPN_CORE_ODDS_MAX_BODY_BYTES: Final[int] = 4 * 1024 * 1024
ESPN_CORE_ODDS_FETCH_CHUNK_BYTES: Final[int] = 64 * 1024
ESPN_CORE_ODDS_MAX_ITEMS: Final[int] = 50

# ESPN live-odds provider IDs (in-game lines, never pre-game open/close).
# 59 = "ESPN Bet - Live Odds", 200 = "Draft Kings - Live Odds" (carries priority=0 on live NBA!).
ESPN_CORE_ODDS_LIVE_PROVIDER_IDS: Final[frozenset[str]] = frozenset({"59", "200"})
# Deterministic pre-game sportsbook preference order when multiple non-live providers are listed:
# Draft Kings (100), ESPN BET (58), Caesars (38), BetMGM (47), FanDuel (1001), Consensus (1000).
ESPN_CORE_ODDS_PREFERRED_PROVIDER_IDS: Final[tuple[str, ...]] = (
    "100",
    "58",
    "38",
    "47",
    "1001",
    "1000",
)

# Numerical sanity bounds on parsed sportsbook lines (reject corrupt/hostile vendor payloads).
ESPN_CORE_ODDS_MIN_ABS_AMERICAN_ML: Final[float] = 100.0
ESPN_CORE_ODDS_MAX_ABS_AMERICAN_ML: Final[float] = 100_000.0
ESPN_CORE_ODDS_MAX_ABS_SPREAD: Final[float] = 100.0
ESPN_CORE_ODDS_MAX_TOTAL: Final[float] = 500.0

# ESPN Core Odds FieldStore field names (EVENT cadence, FFILL alignment).
ESPN_ODDS_OPEN_HOME_SPREAD: Final[str] = "espn_odds_open_home_spread"
ESPN_ODDS_OPEN_TOTAL: Final[str] = "espn_odds_open_total"
ESPN_ODDS_OPEN_HOME_MONEYLINE: Final[str] = "espn_odds_open_home_moneyline"
ESPN_ODDS_OPEN_AWAY_MONEYLINE: Final[str] = "espn_odds_open_away_moneyline"
ESPN_ODDS_OPEN_HOME_IMPLIED_PROB: Final[str] = "espn_odds_open_home_implied_prob"
ESPN_ODDS_CLOSE_HOME_SPREAD: Final[str] = "espn_odds_close_home_spread"
ESPN_ODDS_CLOSE_TOTAL: Final[str] = "espn_odds_close_total"
ESPN_ODDS_CLOSE_HOME_MONEYLINE: Final[str] = "espn_odds_close_home_moneyline"
ESPN_ODDS_CLOSE_AWAY_MONEYLINE: Final[str] = "espn_odds_close_away_moneyline"
ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB: Final[str] = "espn_odds_close_home_implied_prob"

ESPN_CORE_ODDS_FIELD_NAMES: Final[tuple[str, ...]] = (
    ESPN_ODDS_OPEN_HOME_SPREAD,
    ESPN_ODDS_OPEN_TOTAL,
    ESPN_ODDS_OPEN_HOME_MONEYLINE,
    ESPN_ODDS_OPEN_AWAY_MONEYLINE,
    ESPN_ODDS_OPEN_HOME_IMPLIED_PROB,
    ESPN_ODDS_CLOSE_HOME_SPREAD,
    ESPN_ODDS_CLOSE_TOTAL,
    ESPN_ODDS_CLOSE_HOME_MONEYLINE,
    ESPN_ODDS_CLOSE_AWAY_MONEYLINE,
    ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB,
)

CLIENT_ESPN_CORE_ODDS: Final[str] = "espn_core_odds"
ESPN_CORE_ODDS_CLI_NAME: Final[str] = "espn-core-odds"
ESPN_CORE_ODDS_EVENT_INSTRUMENT_PREFIX: Final[str] = "espn:"
ESPN_CORE_ODDS_OWNED_SCOPE: Final[tuple[str, ...]] = ("cbb", "nba", "nfl", "nhl")
ESPN_CORE_ODDS_SEED_LOOKBACK_DAYS: Final[int] = 7
ESPN_CORE_ODDS_DAILY_MAX_WINDOW_DAYS: Final[int] = 7

# ESPN NBA pre-tipoff schedule fatigue FieldStore source (Package B: $0 spend, strict < tipoff PIT).
CLIENT_ESPN_NBA_SCHEDULE_FATIGUE: Final[str] = "espn_nba_schedule_fatigue"
ESPN_NBA_SCHEDULE_FATIGUE_CLI_NAME: Final[str] = "espn-nba-schedule-fatigue"
ESPN_NBA_SCHEDULE_FATIGUE_OWNED_SCOPE: Final[tuple[str, ...]] = ("nba",)
ESPN_NBA_SCHEDULE_FATIGUE_SEED_LOOKBACK_DAYS: Final[int] = 7
ESPN_NBA_SCHEDULE_FATIGUE_DAILY_MAX_WINDOW_DAYS: Final[int] = 7
ESPN_NBA_SCHEDULE_FATIGUE_LOOKBACK_DAYS: Final[int] = 7
ESPN_NBA_SCHEDULE_FATIGUE_FOUR_NIGHT_WINDOW_DAYS: Final[int] = 4
ESPN_NBA_REST_DAYS_CAP: Final[float] = 7.0

# Competitive NBA game types counted toward schedule fatigue (excludes preseason & All-Star).
ESPN_NBA_SCHEDULE_FATIGUE_COUNTED_GAME_TYPES: Final[frozenset[NbaGameType]] = frozenset(
    {
        NbaGameType.REGULAR,
        NbaGameType.CUP_FINAL,
        NbaGameType.PLAY_IN,
        NbaGameType.PLAYOFF,
    }
)

# ESPN NBA pre-tipoff schedule fatigue EVENT field names (FFILL + UNBOUNDED_CARRY for 15s BarGrid).
ESPN_NBA_HOME_REST_DAYS: Final[str] = "nba_home_rest_days"
ESPN_NBA_AWAY_REST_DAYS: Final[str] = "nba_away_rest_days"
ESPN_NBA_HOME_IS_B2B: Final[str] = "nba_home_is_b2b"
ESPN_NBA_AWAY_IS_B2B: Final[str] = "nba_away_is_b2b"
ESPN_NBA_HOME_GAMES_IN_4_NIGHTS: Final[str] = "nba_home_games_in_4_nights"
ESPN_NBA_AWAY_GAMES_IN_4_NIGHTS: Final[str] = "nba_away_games_in_4_nights"

ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES: Final[tuple[str, ...]] = (
    ESPN_NBA_HOME_REST_DAYS,
    ESPN_NBA_AWAY_REST_DAYS,
    ESPN_NBA_HOME_IS_B2B,
    ESPN_NBA_AWAY_IS_B2B,
    ESPN_NBA_HOME_GAMES_IN_4_NIGHTS,
    ESPN_NBA_AWAY_GAMES_IN_4_NIGHTS,
)


# ESPN NBA in-game PBP features FieldStore source (Package A: $0 spend, strict causal wallclock).
CLIENT_ESPN_NBA_PBP_FEATURES: Final[str] = "espn_nba_pbp_features"
ESPN_NBA_PBP_FEATURES_CLI_NAME: Final[str] = "espn-nba-pbp-features"
ESPN_NBA_PBP_FEATURES_OWNED_SCOPE: Final[tuple[str, ...]] = ("nba",)
ESPN_NBA_PBP_FEATURES_SEED_LOOKBACK_DAYS: Final[int] = 7
ESPN_NBA_PBP_FEATURES_DAILY_MAX_WINDOW_DAYS: Final[int] = 7

# NBA Four Factors & official game-rule constants for causal PBP feature derivation.
ESPN_NBA_FOUR_FACTORS_FTA_WEIGHT: Final[float] = 0.44
ESPN_NBA_REGULATION_PERIODS: Final[int] = 4
ESPN_NBA_REGULATION_BONUS_FOUL_THRESHOLD: Final[int] = 4
ESPN_NBA_OVERTIME_BONUS_FOUL_THRESHOLD: Final[int] = 3
ESPN_NBA_LAST_TWO_MINUTES_SECONDS: Final[int] = 120
ESPN_NBA_LAST_TWO_MINUTES_BONUS_FOUL_THRESHOLD: Final[int] = 1
ESPN_NBA_REGULATION_TIMEOUTS: Final[int] = 7
ESPN_NBA_Q4_MAX_TIMEOUTS: Final[int] = 4
ESPN_NBA_Q4_FINAL_3M_SECONDS: Final[int] = 180
ESPN_NBA_Q4_FINAL_3M_MAX_TIMEOUTS: Final[int] = 2
ESPN_NBA_OVERTIME_TIMEOUTS: Final[int] = 2
ESPN_NBA_STARTERS_PER_TEAM: Final[int] = 5

# Package A EVENT field names (FFILL + UNBOUNDED_CARRY for strict causal 15s BarGrid parity).
ESPN_NBA_HOME_EFG_PCT: Final[str] = "nba_home_efg_pct"
ESPN_NBA_AWAY_EFG_PCT: Final[str] = "nba_away_efg_pct"
ESPN_NBA_HOME_TOV_PCT: Final[str] = "nba_home_tov_pct"
ESPN_NBA_AWAY_TOV_PCT: Final[str] = "nba_away_tov_pct"
ESPN_NBA_HOME_ORB_PCT: Final[str] = "nba_home_orb_pct"
ESPN_NBA_AWAY_ORB_PCT: Final[str] = "nba_away_orb_pct"
ESPN_NBA_HOME_FTR: Final[str] = "nba_home_ftr"
ESPN_NBA_AWAY_FTR: Final[str] = "nba_away_ftr"
ESPN_NBA_HOME_STL: Final[str] = "nba_home_stl"
ESPN_NBA_AWAY_STL: Final[str] = "nba_away_stl"
ESPN_NBA_HOME_BLK: Final[str] = "nba_home_blk"
ESPN_NBA_AWAY_BLK: Final[str] = "nba_away_blk"
ESPN_NBA_HOME_QUARTER_FOULS: Final[str] = "nba_home_quarter_fouls"
ESPN_NBA_AWAY_QUARTER_FOULS: Final[str] = "nba_away_quarter_fouls"
ESPN_NBA_HOME_BONUS: Final[str] = "nba_home_bonus"
ESPN_NBA_AWAY_BONUS: Final[str] = "nba_away_bonus"
ESPN_NBA_HOME_MAX_PLAYER_FOULS: Final[str] = "nba_home_max_player_fouls"
ESPN_NBA_AWAY_MAX_PLAYER_FOULS: Final[str] = "nba_away_max_player_fouls"
ESPN_NBA_HOME_ON_COURT_MAX_FOULS: Final[str] = "nba_home_on_court_max_fouls"
ESPN_NBA_AWAY_ON_COURT_MAX_FOULS: Final[str] = "nba_away_on_court_max_fouls"
ESPN_NBA_HOME_TIMEOUTS_USED: Final[str] = "nba_home_timeouts_used"
ESPN_NBA_AWAY_TIMEOUTS_USED: Final[str] = "nba_away_timeouts_used"
ESPN_NBA_HOME_TIMEOUTS_REMAINING: Final[str] = "nba_home_timeouts_remaining"
ESPN_NBA_AWAY_TIMEOUTS_REMAINING: Final[str] = "nba_away_timeouts_remaining"
ESPN_NBA_HOME_POSSESSION: Final[str] = "nba_home_possession"
ESPN_NBA_HOME_STARTERS_ON_COURT: Final[str] = "nba_home_starters_on_court"
ESPN_NBA_AWAY_STARTERS_ON_COURT: Final[str] = "nba_away_starters_on_court"

ESPN_NBA_PBP_FEATURES_FIELD_NAMES: Final[tuple[str, ...]] = (
    ESPN_NBA_HOME_EFG_PCT,
    ESPN_NBA_AWAY_EFG_PCT,
    ESPN_NBA_HOME_TOV_PCT,
    ESPN_NBA_AWAY_TOV_PCT,
    ESPN_NBA_HOME_ORB_PCT,
    ESPN_NBA_AWAY_ORB_PCT,
    ESPN_NBA_HOME_FTR,
    ESPN_NBA_AWAY_FTR,
    ESPN_NBA_HOME_STL,
    ESPN_NBA_AWAY_STL,
    ESPN_NBA_HOME_BLK,
    ESPN_NBA_AWAY_BLK,
    ESPN_NBA_HOME_QUARTER_FOULS,
    ESPN_NBA_AWAY_QUARTER_FOULS,
    ESPN_NBA_HOME_BONUS,
    ESPN_NBA_AWAY_BONUS,
    ESPN_NBA_HOME_MAX_PLAYER_FOULS,
    ESPN_NBA_AWAY_MAX_PLAYER_FOULS,
    ESPN_NBA_HOME_ON_COURT_MAX_FOULS,
    ESPN_NBA_AWAY_ON_COURT_MAX_FOULS,
    ESPN_NBA_HOME_TIMEOUTS_USED,
    ESPN_NBA_AWAY_TIMEOUTS_USED,
    ESPN_NBA_HOME_TIMEOUTS_REMAINING,
    ESPN_NBA_AWAY_TIMEOUTS_REMAINING,
    ESPN_NBA_HOME_POSSESSION,
    ESPN_NBA_HOME_STARTERS_ON_COURT,
    ESPN_NBA_AWAY_STARTERS_ON_COURT,
)


# ESPN NBA plus-minus: backfill only. In-game on-court mean (EVENT, at play wallclock) and the
# pre-tipoff rolling mean of the previous game's starters (at tipoff - 3h).
CLIENT_ESPN_NBA_PLUS_MINUS: Final[str] = "espn_nba_plus_minus"
ESPN_NBA_PLUS_MINUS_CLI_NAME: Final[str] = "espn-nba-plus-minus"
ESPN_NBA_HOME_ON_COURT_PLUS_MINUS: Final[str] = "nba_home_on_court_plus_minus"
ESPN_NBA_AWAY_ON_COURT_PLUS_MINUS: Final[str] = "nba_away_on_court_plus_minus"
ESPN_NBA_HOME_PREV_STARTER_PLUS_MINUS: Final[str] = "nba_home_prev_starter_plus_minus"
ESPN_NBA_AWAY_PREV_STARTER_PLUS_MINUS: Final[str] = "nba_away_prev_starter_plus_minus"
ESPN_NBA_ON_COURT_PLUS_MINUS_FIELD_NAMES: Final[tuple[str, ...]] = (
    ESPN_NBA_HOME_ON_COURT_PLUS_MINUS,
    ESPN_NBA_AWAY_ON_COURT_PLUS_MINUS,
)
ESPN_NBA_PREV_STARTER_PLUS_MINUS_FIELD_NAMES: Final[tuple[str, ...]] = (
    ESPN_NBA_HOME_PREV_STARTER_PLUS_MINUS,
    ESPN_NBA_AWAY_PREV_STARTER_PLUS_MINUS,
)
ESPN_NBA_PLUS_MINUS_FIELD_NAMES: Final[tuple[str, ...]] = (
    ESPN_NBA_ON_COURT_PLUS_MINUS_FIELD_NAMES + ESPN_NBA_PREV_STARTER_PLUS_MINUS_FIELD_NAMES
)
ESPN_NBA_PLUS_MINUS_WINDOW_GAMES: Final[int] = 10
ESPN_NBA_PLUS_MINUS_MIN_GAMES: Final[int] = 5
# ESPN names a season by its end year; no season starts before September of the year before.
ESPN_NBA_SEASON_EARLIEST_START_MONTH: Final[int] = 9


# ESPN tennis game/set state FieldStore source ($0, unauthenticated scoreboard; no point score).
CLIENT_ESPN_TENNIS_GAMESTATE: Final[str] = "espn_tennis_gamestate"
ESPN_TENNIS_GAMESTATE_CLI_NAME: Final[str] = "espn-tennis-gamestate"
ESPN_TENNIS_OWNED_SCOPE: Final[tuple[str, ...]] = ("atp", "wta")
ESPN_TENNIS_SEED_LOOKBACK_DAYS: Final[int] = 3
ESPN_TENNIS_DAILY_MAX_WINDOW_DAYS: Final[int] = 3
ESPN_TENNIS_SINGLES_GROUPING_SLUGS: Final[frozenset[str]] = frozenset(
    {"mens-singles", "womens-singles"}
)
# Slug date vs ESPN start date (UTC) tolerance: Polymarket dates by local match day.
ESPN_TENNIS_JOIN_DAY_TOLERANCE: Final[int] = 1
# Live polling: 30 s while any joined match is in play, 60 s while only pre-match ones remain.
ESPN_TENNIS_LIVE_POLL_SECONDS: Final[float] = 30.0
ESPN_TENNIS_IDLE_POLL_SECONDS: Final[float] = 60.0
# Under the 6 h field_ingestion pod deadline, so a live run ends and flushes its availability.
ESPN_TENNIS_LIVE_MAX_RUNTIME_SECONDS: Final[float] = 5 * 3600.0
ESPN_TENNIS_MAX_CONSECUTIVE_FETCH_FAILURES: Final[int] = 5
# Scheduled live run (cron job): each run polls for at most the window and must end before the
# next fires (cron every 10 min, replica timeout 570 s), so runs never overlap. A joined match
# not yet in play keeps the run alive only when it starts within the horizon (one cron interval).
ESPN_TENNIS_LIVE_WINDOW_SECONDS: Final[float] = 510.0
ESPN_TENNIS_LIVE_START_HORIZON_SECONDS: Final[float] = 600.0
ESPN_TENNIS_LIVE_DISCOVERY_DAYS: Final[int] = 1
# Writes are buffered and flushed every N polls (each flush rewrites parquet under a claim).
ESPN_TENNIS_LIVE_FLUSH_EVERY_POLLS: Final[int] = 4
ESPN_TENNIS_TIEBREAK_GAMES: Final[int] = 6

ESPN_TENNIS_STATUS: Final[str] = "tennis_status"
ESPN_TENNIS_SET_NO: Final[str] = "tennis_set_no"
ESPN_TENNIS_GAMES_P1: Final[str] = "tennis_games_p1"
ESPN_TENNIS_GAMES_P2: Final[str] = "tennis_games_p2"
ESPN_TENNIS_SETS_WON_P1: Final[str] = "tennis_sets_won_p1"
ESPN_TENNIS_SETS_WON_P2: Final[str] = "tennis_sets_won_p2"
ESPN_TENNIS_IN_TIEBREAK: Final[str] = "tennis_in_tiebreak"
ESPN_TENNIS_TIEBREAK_P1: Final[str] = "tennis_tiebreak_p1"
ESPN_TENNIS_TIEBREAK_P2: Final[str] = "tennis_tiebreak_p2"
ESPN_TENNIS_SERVER: Final[str] = "tennis_server"
ESPN_TENNIS_FEED_DELAY_S: Final[str] = "tennis_feed_delay_s"
ESPN_TENNIS_IS_BACKFILL: Final[str] = "tennis_is_backfill"

ESPN_TENNIS_STATE_FIELD_NAMES: Final[tuple[str, ...]] = (
    ESPN_TENNIS_STATUS,
    ESPN_TENNIS_SET_NO,
    ESPN_TENNIS_GAMES_P1,
    ESPN_TENNIS_GAMES_P2,
    ESPN_TENNIS_SETS_WON_P1,
    ESPN_TENNIS_SETS_WON_P2,
    ESPN_TENNIS_IN_TIEBREAK,
    ESPN_TENNIS_TIEBREAK_P1,
    ESPN_TENNIS_TIEBREAK_P2,
    ESPN_TENNIS_SERVER,
)
ESPN_TENNIS_GAMESTATE_FIELD_NAMES: Final[tuple[str, ...]] = (
    *ESPN_TENNIS_STATE_FIELD_NAMES,
    ESPN_TENNIS_FEED_DELAY_S,
    ESPN_TENNIS_IS_BACKFILL,
)


# ESPN tennis pre-match enrichment (Gamma tournament table + ESPN round/seed/workload; $0).
CLIENT_ESPN_TENNIS_PREMATCH: Final[str] = "espn_tennis_prematch"
ESPN_TENNIS_PREMATCH_CLI_NAME: Final[str] = "espn-tennis-prematch"
# Stamped this long before ESPN's scheduled start: prior matches are only used if over by then.
ESPN_TENNIS_PREMATCH_LEAD: Final[timedelta] = timedelta(hours=2)
# A singles match is treated as over this long after its scheduled start (no end time exists).
ESPN_TENNIS_MAX_MATCH_DURATION: Final[timedelta] = timedelta(hours=8)
ESPN_TENNIS_WORKLOAD_LOOKBACK_DAYS: Final[int] = 7

ESPN_TENNIS_TIER: Final[str] = "tennis_tier"
ESPN_TENNIS_SURFACE: Final[str] = "tennis_surface"
ESPN_TENNIS_IS_INDOOR: Final[str] = "tennis_is_indoor"
ESPN_TENNIS_IS_QUALIFYING: Final[str] = "tennis_is_qualifying"
ESPN_TENNIS_BEST_OF: Final[str] = "tennis_best_of"
ESPN_TENNIS_FINAL_SET_TIEBREAK_POINTS: Final[str] = "tennis_final_set_tiebreak_points"
ESPN_TENNIS_ROUND_TO_FINAL: Final[str] = "tennis_round_to_final"
ESPN_TENNIS_P1_SEED: Final[str] = "tennis_p1_seed"
ESPN_TENNIS_P2_SEED: Final[str] = "tennis_p2_seed"
ESPN_TENNIS_P1_PRIOR_MATCHES_7D: Final[str] = "tennis_p1_prior_matches_7d"
ESPN_TENNIS_P2_PRIOR_MATCHES_7D: Final[str] = "tennis_p2_prior_matches_7d"
ESPN_TENNIS_P1_PRIOR_GAMES_7D: Final[str] = "tennis_p1_prior_games_7d"
ESPN_TENNIS_P2_PRIOR_GAMES_7D: Final[str] = "tennis_p2_prior_games_7d"
ESPN_TENNIS_P1_LAST_MATCH_GAMES: Final[str] = "tennis_p1_last_match_games"
ESPN_TENNIS_P2_LAST_MATCH_GAMES: Final[str] = "tennis_p2_last_match_games"
ESPN_TENNIS_P1_LAST_MATCH_SETS: Final[str] = "tennis_p1_last_match_sets"
ESPN_TENNIS_P2_LAST_MATCH_SETS: Final[str] = "tennis_p2_last_match_sets"

ESPN_TENNIS_TOURNAMENT_FIELD_NAMES: Final[tuple[str, ...]] = (
    ESPN_TENNIS_TIER,
    ESPN_TENNIS_SURFACE,
    ESPN_TENNIS_IS_INDOOR,
    ESPN_TENNIS_IS_QUALIFYING,
    ESPN_TENNIS_BEST_OF,
    ESPN_TENNIS_FINAL_SET_TIEBREAK_POINTS,
)
ESPN_TENNIS_ESPN_PREMATCH_FIELD_NAMES: Final[tuple[str, ...]] = (
    ESPN_TENNIS_ROUND_TO_FINAL,
    ESPN_TENNIS_P1_SEED,
    ESPN_TENNIS_P2_SEED,
    ESPN_TENNIS_P1_PRIOR_MATCHES_7D,
    ESPN_TENNIS_P2_PRIOR_MATCHES_7D,
    ESPN_TENNIS_P1_PRIOR_GAMES_7D,
    ESPN_TENNIS_P2_PRIOR_GAMES_7D,
    ESPN_TENNIS_P1_LAST_MATCH_GAMES,
    ESPN_TENNIS_P2_LAST_MATCH_GAMES,
    ESPN_TENNIS_P1_LAST_MATCH_SETS,
    ESPN_TENNIS_P2_LAST_MATCH_SETS,
)
ESPN_TENNIS_PREMATCH_FIELD_NAMES: Final[tuple[str, ...]] = (
    *ESPN_TENNIS_TOURNAMENT_FIELD_NAMES,
    *ESPN_TENNIS_ESPN_PREMATCH_FIELD_NAMES,
)

# ESPN ``round.displayName`` -> rounds before the final (Final = 0). Any other label is null.
ESPN_TENNIS_ROUNDS_TO_FINAL: Final[dict[str, int]] = {
    "Final": 0,
    "Semifinal": 1,
    "Semifinals": 1,
    "Quarterfinal": 2,
    "Quarterfinals": 2,
    "Round of 16": 3,
    "Round of 32": 4,
    "Round of 64": 5,
    "Round of 128": 6,
}


ESPN_NFL_HTTP_TIMEOUT_SECONDS: Final[float] = 10.0


ESPN_NFL_MAX_BODY_BYTES: Final[int] = 10 * 1024 * 1024


ESPN_NFL_FETCH_CHUNK_BYTES: Final[int] = 64 * 1024


# Plays accepted from one summary payload; a larger one is invalid, not a slow parse.
ESPN_NFL_MAX_PLAYS_PER_PAYLOAD: Final[int] = 2000


# Wall-clock budget of one whole summary fetch; ``timeout=`` only bounds each socket read, so a
# slow-drip body would otherwise hold the polling thread.
ESPN_NFL_FETCH_DEADLINE_SECONDS: Final[float] = 30.0


# ESPN-only reconciliation: swept over 152 real ESPN-only games, exactly the 2 games whose
# ESPN list is itself wrong (0022400218 short 3 points; 0022500232 four extra made shots) differ, by
# 3 and 8 points; every other game by 0. Tolerance 0.
NBA_MAX_ESPN_ONLY_FINAL_SCORE_MISMATCH_POINTS: Final[int] = 0


NBA_DISCOVERY_SOURCE_ESPN: Final[str] = "espn_scoreboard"


# ESPN scoreboard vocabulary (measured on the public scoreboard/team-schedule payloads):
# ``season.type`` 1 preseason / 2 regular / 3 playoffs / 5 play-in, and ``status.type.state`` pre /
# in / post mapped to the NBA ``gameStatus`` integers the feed clients read (1 / 2 / 3). ESPN marks
# the All-Star game and the NBA Cup final by the COMPETITION type (``ALLSTAR`` / ``CC``, both under
# season type 2); that wins over the season type. An event whose types are in neither table is
# skipped with an ERROR, never typed by guess.
ESPN_NBA_GAME_TYPE_BY_SEASON_TYPE: Final[dict[int, NbaGameType]] = {
    1: NbaGameType.PRESEASON,
    2: NbaGameType.REGULAR,
    3: NbaGameType.PLAYOFF,
    5: NbaGameType.PLAY_IN,
}


ESPN_NBA_GAME_TYPE_BY_COMPETITION_TYPE: Final[dict[str, NbaGameType]] = {
    "ALLSTAR": NbaGameType.ALL_STAR,
    "CC": NbaGameType.CUP_FINAL,
}


ESPN_NBA_EXHIBITION_ABBREVIATIONS: Final[frozenset[str]] = frozenset(
    {"WORLD", "STARS", "STRIPES", "CHK", "KEN", "CAN", "SHQ"}
)


ESPN_NBA_GAME_STATUS_BY_STATE: Final[dict[str, int]] = {"pre": 1, "in": 2, "post": 3}

# ESPN public, unauthenticated NFL scoreboard endpoint (matches league_spec("nfl")).
ESPN_NFL_SCOREBOARD_URL: Final[str] = (
    "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
)

# ESPN NFL Pro Bowl / All-Star exhibition identifiers skipped by the strict NFL scoreboard parser.
ESPN_NFL_SCOREBOARD_EXHIBITION_REASON: Final[str] = "nfl exhibition / all-star game"
ESPN_NFL_ALLSTAR_COMPETITION_TYPE: Final[str] = "ALLSTAR"
ESPN_NFL_PRO_BOWL_TEAM_ID_TO_CONFERENCE: Final[dict[str, str]] = {
    "31": "AFC",
    "32": "NFC",
}
ESPN_NFL_PRO_BOWL_ABBR_TO_CONFERENCE: Final[dict[str, str]] = {
    "AFC": "AFC",
    "NFC": "NFC",
}
ESPN_NFL_PRO_BOWL_NAME_TO_CONFERENCE: Final[dict[str, str]] = {
    "afc": "AFC",
    "nfc": "NFC",
    "afc all-stars": "AFC",
    "nfc all-stars": "NFC",
}

# ESPN NFL pre-kickoff schedule fatigue & static PIT-safe venue metadata (Package B: $0 spend).
CLIENT_ESPN_NFL_SCHEDULE_FATIGUE: Final[str] = "espn_nfl_schedule_fatigue"
ESPN_NFL_SCHEDULE_FATIGUE_CLI_NAME: Final[str] = "espn-nfl-schedule-fatigue"
ESPN_NFL_SCHEDULE_FATIGUE_OWNED_SCOPE: Final[tuple[str, ...]] = ("nfl",)
ESPN_NFL_SCHEDULE_FATIGUE_SEED_LOOKBACK_DAYS: Final[int] = 14
ESPN_NFL_SCHEDULE_FATIGUE_DAILY_MAX_WINDOW_DAYS: Final[int] = 14
ESPN_NFL_SCHEDULE_FATIGUE_LOOKBACK_DAYS: Final[int] = 21
ESPN_NFL_REST_DAYS_CAP: Final[float] = 14.0
ESPN_NFL_SHORT_WEEK_MAX_REST_DAYS: Final[int] = 5
ESPN_NFL_BYE_MIN_REST_DAYS: Final[int] = 12
ESPN_NFL_SEASON_TYPE_REGULAR: Final[int] = 2
ESPN_NFL_SEASON_TYPE_POSTSEASON: Final[int] = 3
ESPN_NFL_SCHEDULE_FATIGUE_COUNTED_SEASON_TYPES: Final[frozenset[int]] = frozenset(
    {
        ESPN_NFL_SEASON_TYPE_REGULAR,
        ESPN_NFL_SEASON_TYPE_POSTSEASON,
    }
)

# ESPN NFL pre-kickoff EVENT field names (FFILL + UNBOUNDED_CARRY for 1m BarGrid).
ESPN_NFL_HOME_REST_DAYS: Final[str] = "nfl_home_rest_days"
ESPN_NFL_AWAY_REST_DAYS: Final[str] = "nfl_away_rest_days"
ESPN_NFL_HOME_IS_SHORT_WEEK: Final[str] = "nfl_home_is_short_week"
ESPN_NFL_AWAY_IS_SHORT_WEEK: Final[str] = "nfl_away_is_short_week"
ESPN_NFL_HOME_IS_POST_BYE: Final[str] = "nfl_home_is_post_bye"
ESPN_NFL_AWAY_IS_POST_BYE: Final[str] = "nfl_away_is_post_bye"
ESPN_NFL_IS_NEUTRAL_SITE: Final[str] = "nfl_is_neutral_site"
ESPN_NFL_ROOF_TYPE: Final[str] = "nfl_roof_type"
ESPN_NFL_SURFACE: Final[str] = "nfl_surface"

ESPN_NFL_SCHEDULE_FATIGUE_FIELD_NAMES: Final[tuple[str, ...]] = (
    ESPN_NFL_HOME_REST_DAYS,
    ESPN_NFL_AWAY_REST_DAYS,
    ESPN_NFL_HOME_IS_SHORT_WEEK,
    ESPN_NFL_AWAY_IS_SHORT_WEEK,
    ESPN_NFL_HOME_IS_POST_BYE,
    ESPN_NFL_AWAY_IS_POST_BYE,
    ESPN_NFL_IS_NEUTRAL_SITE,
    ESPN_NFL_ROOF_TYPE,
    ESPN_NFL_SURFACE,
)

# ESPN NFL in-game PBP features FieldStore source (Package A: $0 spend, strict causal wallclock).
CLIENT_ESPN_NFL_PBP_FEATURES: Final[str] = "espn_nfl_pbp_features"
ESPN_NFL_PBP_FEATURES_CLI_NAME: Final[str] = "espn-nfl-pbp-features"
ESPN_NFL_PBP_FEATURES_OWNED_SCOPE: Final[tuple[str, ...]] = ("nfl",)
ESPN_NFL_PBP_FEATURES_SEED_LOOKBACK_DAYS: Final[int] = 14
ESPN_NFL_PBP_FEATURES_DAILY_MAX_WINDOW_DAYS: Final[int] = 14

ESPN_NFL_CORE_PLAYS_HOST: Final[str] = ESPN_CORE_ODDS_HOST
ESPN_NFL_CORE_PLAYS_URL_TEMPLATE: Final[str] = (
    f"https://{ESPN_CORE_ODDS_HOST}/v2/sports/football/leagues/nfl"
    "/events/{event_id}/competitions/{event_id}/plays"
)
ESPN_NFL_CORE_PLAYS_PAGE_LIMIT: Final[int] = 300
ESPN_NFL_CORE_PLAYS_MAX_PAGES: Final[int] = 10

# Official NFL timeout & Q1+3m QB confirmation constants.
ESPN_NFL_HALF_TIMEOUTS: Final[int] = 3
ESPN_NFL_REG_OT_TIMEOUTS: Final[int] = 2
ESPN_NFL_POST_OT_TIMEOUTS: Final[int] = 3
ESPN_NFL_REGULATION_PERIODS: Final[int] = 4
ESPN_NFL_QUARTER_SECONDS: Final[int] = 900
ESPN_NFL_Q1_CONFIRM_ELAPSED_SECONDS: Final[int] = 180
ESPN_NFL_QB_POSITION_ID: Final[str] = "8"

# GSIS / legacy ESPN PBP text abbreviations -> header tricode equivalents.
ESPN_NFL_TEXT_ABBR_ALIASES: Final[dict[str, str]] = {
    "ARZ": "ARI",
    "BLT": "BAL",
    "CLV": "CLE",
    "HST": "HOU",
    "JAC": "JAX",
    "LA": "LAR",
    "OAK": "LV",
    "SD": "LAC",
    "SL": "LAR",
    "WAS": "WSH",
    "WSH": "WAS",
}

# NFL Package A EVENT field names (FFILL + UNBOUNDED_CARRY for strict causal 1m BarGrid parity).
ESPN_NFL_HOME_TIMEOUTS_USED: Final[str] = "nfl_home_timeouts_used"
ESPN_NFL_AWAY_TIMEOUTS_USED: Final[str] = "nfl_away_timeouts_used"
ESPN_NFL_HOME_TIMEOUTS_REMAINING: Final[str] = "nfl_home_timeouts_remaining"
ESPN_NFL_AWAY_TIMEOUTS_REMAINING: Final[str] = "nfl_away_timeouts_remaining"
ESPN_NFL_HOME_PASS_ATTEMPTS: Final[str] = "nfl_home_pass_attempts"
ESPN_NFL_AWAY_PASS_ATTEMPTS: Final[str] = "nfl_away_pass_attempts"
ESPN_NFL_HOME_COMPLETIONS: Final[str] = "nfl_home_completions"
ESPN_NFL_AWAY_COMPLETIONS: Final[str] = "nfl_away_completions"
ESPN_NFL_HOME_NET_PASS_YARDS: Final[str] = "nfl_home_net_pass_yards"
ESPN_NFL_AWAY_NET_PASS_YARDS: Final[str] = "nfl_away_net_pass_yards"
ESPN_NFL_HOME_RUSH_ATTEMPTS: Final[str] = "nfl_home_rush_attempts"
ESPN_NFL_AWAY_RUSH_ATTEMPTS: Final[str] = "nfl_away_rush_attempts"
ESPN_NFL_HOME_RUSH_YARDS: Final[str] = "nfl_home_rush_yards"
ESPN_NFL_AWAY_RUSH_YARDS: Final[str] = "nfl_away_rush_yards"
ESPN_NFL_HOME_SACKS_TAKEN: Final[str] = "nfl_home_sacks_taken"
ESPN_NFL_AWAY_SACKS_TAKEN: Final[str] = "nfl_away_sacks_taken"
ESPN_NFL_HOME_TURNOVERS: Final[str] = "nfl_home_turnovers"
ESPN_NFL_AWAY_TURNOVERS: Final[str] = "nfl_away_turnovers"
ESPN_NFL_HOME_PENALTY_YARDS: Final[str] = "nfl_home_penalty_yards"
ESPN_NFL_AWAY_PENALTY_YARDS: Final[str] = "nfl_away_penalty_yards"
ESPN_NFL_HOME_QB_STARTED: Final[str] = "nfl_home_qb_started"
ESPN_NFL_AWAY_QB_STARTED: Final[str] = "nfl_away_qb_started"
ESPN_NFL_HOME_Q1_3M_QB_CONFIRMED: Final[str] = "nfl_home_q1_3m_qb_confirmed"
ESPN_NFL_AWAY_Q1_3M_QB_CONFIRMED: Final[str] = "nfl_away_q1_3m_qb_confirmed"
ESPN_NFL_HOME_QB_CHANGED: Final[str] = "nfl_home_qb_changed"
ESPN_NFL_AWAY_QB_CHANGED: Final[str] = "nfl_away_qb_changed"

ESPN_NFL_PBP_FEATURES_FIELD_NAMES: Final[tuple[str, ...]] = (
    ESPN_NFL_HOME_TIMEOUTS_USED,
    ESPN_NFL_AWAY_TIMEOUTS_USED,
    ESPN_NFL_HOME_TIMEOUTS_REMAINING,
    ESPN_NFL_AWAY_TIMEOUTS_REMAINING,
    ESPN_NFL_HOME_PASS_ATTEMPTS,
    ESPN_NFL_AWAY_PASS_ATTEMPTS,
    ESPN_NFL_HOME_COMPLETIONS,
    ESPN_NFL_AWAY_COMPLETIONS,
    ESPN_NFL_HOME_NET_PASS_YARDS,
    ESPN_NFL_AWAY_NET_PASS_YARDS,
    ESPN_NFL_HOME_RUSH_ATTEMPTS,
    ESPN_NFL_AWAY_RUSH_ATTEMPTS,
    ESPN_NFL_HOME_RUSH_YARDS,
    ESPN_NFL_AWAY_RUSH_YARDS,
    ESPN_NFL_HOME_SACKS_TAKEN,
    ESPN_NFL_AWAY_SACKS_TAKEN,
    ESPN_NFL_HOME_TURNOVERS,
    ESPN_NFL_AWAY_TURNOVERS,
    ESPN_NFL_HOME_PENALTY_YARDS,
    ESPN_NFL_AWAY_PENALTY_YARDS,
    ESPN_NFL_HOME_QB_STARTED,
    ESPN_NFL_AWAY_QB_STARTED,
    ESPN_NFL_HOME_Q1_3M_QB_CONFIRMED,
    ESPN_NFL_AWAY_Q1_3M_QB_CONFIRMED,
    ESPN_NFL_HOME_QB_CHANGED,
    ESPN_NFL_AWAY_QB_CHANGED,
)
