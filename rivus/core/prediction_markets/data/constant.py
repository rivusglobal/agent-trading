"""Constants for the NBA Polymarket trade tape and the offline NBA fetchers."""

from enum import StrEnum

# What one malformed external record can raise while it is parsed into a contract/event: a missing
# or null field (KeyError, TypeError, AttributeError), a bad value (ValueError, including the
# contracts' own range checks) and a non-numeric Decimal (decimal.InvalidOperation is an
# ArithmeticError). Anything else is a defect and propagates.
MALFORMED_RECORD_ERRORS = (ArithmeticError, AttributeError, KeyError, TypeError, ValueError)

# Directory under RIVUS_DATA_ROOT holding one trade tape per NBA game.
TAPE_DIRNAME = "polymarket_nba_trades"

# Tape schema version written into every completeness record. 2 = the COMBINED YES-equivalent tape
# (every taker trade of BOTH tokens; NO rows normalised to price 1 - q with the side flipped, the
# original token kept in the ``asset_id`` column). A record with no
# ``schema_version`` is the legacy YES-taker-only tape (version 1, never stamped) and is refused.
TAPE_SCHEMA_VERSION = 2

# Values of the tape's ``side`` column: the taker side of YES after normalisation (a NO-token BUY is
# stored as a sell of YES). Single definition; the bar producer's buy/sell volume split reads them.
TAKER_BUY = "buy"
TAKER_SELL = "sell"

# Legacy -> combined tape migration (scripts/migrate_nba_trade_tapes.py): public-API pacing, and the
# combined/YES row ratio (used only to ESTIMATE pages).
NBA_TAPE_MIGRATION_REQUESTS_PER_SECOND = 1.0
NBA_TAPE_MIGRATION_ROWS_PER_LEGACY_ROW = 2.2

# Upper bound on concurrent games reading the Data API trade tape, offline fetcher and live feed
# alike: public API pacing (a bulk fetch has drawn HTTP 429, see NBA_INGEST_TAPE_WORKERS).
NBA_TRADE_FETCH_MAX_WORKERS = 4
# Concurrent ESPN completion checks in one live sweep: low because ESPN throttles with 403/429 and
# publishes no limit, yet a 19-game slate still needs only five rounds.
NBA_LIVE_COMPLETION_MAX_WORKERS = 4

# Letters NFKD does not decompose into base + combining mark; folded to ASCII before matching so
# "Swiatek"/"Świątek", "Djokovic"/"Đoković" and "Rune"/"Rúne" compare equal.
NON_DECOMPOSING_LETTER_FOLDS: dict[str, str | int | None] = {
    "ł": "l",
    "ø": "o",
    "đ": "d",
    "ð": "d",
    "ß": "ss",
    "æ": "ae",
    "œ": "oe",
}


class GameMarketSkipReason(StrEnum):
    """Why a game produced no Polymarket data in the NBA fetchers / game catalogs (stable string
    values)."""

    NO_EVENT = "no_event"
    EVENT_FETCH_ERROR = "event_fetch_error"
    NO_MONEYLINE_MARKET = "no_moneyline_market"
    # nba_game_event_resolver: no Gamma event of the game's ET date carries a moneyline of its two
    # teams / more than one does (never picked between).
    NO_MONEYLINE_EVENT = "no_moneyline_event"
    AMBIGUOUS_EVENT = "ambiguous_event"
    NO_CONDITION_ID = "no_condition_id"
    CLOB_MARKET_ERROR = "clob_market_error"
    MALFORMED_TOKEN = "malformed_token"
    UNRECOGNIZED_OUTCOME = "unrecognized_outcome"
    # An outcome (or market team string) whose text names MORE than one team; never guessed.
    AMBIGUOUS_OUTCOME = "ambiguous_outcome"
    # The schedule row has no home or away team (neutral-site / Cup rows): no slug can be built.
    UNRESOLVED_GAME_TEAMS = "unresolved_game_teams"
    OUTCOMES_NOT_GAME_TEAMS = "outcomes_not_game_teams"
    OUTCOMES_NOT_MATCH_PLAYERS = "outcomes_not_match_players"
    NO_GAME_WINDOW = "no_game_window"


class TeamMatchStatus(StrEnum):
    """Outcome of resolving ONE free-text team string against a league's team table."""

    MATCHED = "matched"
    UNRESOLVED = "unresolved"  # names no team
    AMBIGUOUS = "ambiguous"  # names two or more teams


class RepairKind(StrEnum):
    """A deterministic repair ``join_real_times`` applied to ESPN's plays (one value per defect)."""

    DAY_LATE_TAIL = "day_late_tail"


class DayLateTailRefusal(StrEnum):
    """Why a game with a 23 h+ forward jump in ESPN's wallclock was NOT repaired (it stays
    refused by the validator's R1): the jump did not meet every condition of the one known defect.
    """

    SEVERAL_JUMPS = "several_jumps"
    SEAM_NOT_ONE_DAY = "seam_not_one_day"
    NO_UTC_MIDNIGHT_AT_SEAM = "no_utc_midnight_at_seam"
    REPAIRED_LIST_OUT_OF_ORDER = "repaired_list_out_of_order"
    REPAIRED_SPAN_TOO_LONG = "repaired_span_too_long"


class RealTimeQuality(StrEnum):
    """How a cached event's real time was established."""

    # EXACT: matched an ESPN play on (period, clock, class). BOUNDED_BY_NEXT: only an upper bound
    # that keeps the row from being shown early, not a measured time.
    EXACT = "exact"
    BOUNDED_BY_NEXT = "bounded_by_next"


# Reason on a PBP scoreboard event left out because its id is not a bounded run of ASCII digits.
INVALID_EVENT_ID_REASON = "ESPN scoreboard event id is not a bounded run of ASCII digits"
# Reason on a PBP scoreboard event left out because ESPN gave one side no team abbreviation.
PBP_EVENT_WITHOUT_ABBREVIATION_REASON = (
    "ESPN scoreboard event has no team abbreviation for a side (non-NBA preseason club)"
)


# A game's real-time join is refused (JOIN_TOO_WEAK) unless at least this share of its shot
# rows (made/missed FG and FT: the rows that carry score and tallies) matched an ESPN play on
# (period, clock, class).
NBA_REAL_TIME_JOIN_MIN_SHOT_MATCH_SHARE = 0.95

# A bounded (not exactly paired) row is never visible before the latest of the next this-many
# exact rows: ESPN lists a few plays out of PBP order by seconds, and a bound that read only the
# next exact row would still show the row early.
NBA_REAL_TIME_BOUND_LOOKAHEAD_ROWS = 3
# ... but only those within this long of the first of them (a stoppage is not an ordering error).
NBA_REAL_TIME_BOUND_LOOKAHEAD_SECONDS = 60

# ESPN day-late tail: on some nights ESPN dates every play after 00:00:00 UTC one day too late. A
# repair applies ONLY when ESPN's play list has exactly one forward jump of at least this long
# (23 h) ...
NBA_DAY_LATE_MIN_GAP_SECONDS = 23 * 3600
# ... and moving every play from the jump on back by exactly this long ...
NBA_DAY_LATE_SHIFT_SECONDS = 24 * 3600
# ... leaves a seam (first shifted play minus the play before it) inside this window (a stoppage
# of a few minutes fits, a missing half hour does not),
# straddling a UTC midnight, with the repaired list in order within the validator's inversion
# tolerance and inside one game's live span (the validator's NBA_LIVE_SPAN_MAX_SECONDS).
NBA_DAY_LATE_SEAM_MIN_SECONDS = -600
NBA_DAY_LATE_SEAM_MAX_SECONDS = 600
NBA_DAY_LATE_MAX_INVERSION_SECONDS = 600
NBA_DAY_LATE_MAX_SPAN_SECONDS = 300 * 60

# Cached-PBP storage layout: the one place writer and readers take it from.
NBA_PBP_KEY_PREFIX = "prediction_markets/nba_pbp"
NBA_PBP_UNAVAILABLE_SUFFIX = ".real_time_unavailable"
NBA_PBP_REMEDY = (
    "Re-cache with scripts/recache_nba_pbp_real_time.py (real ESPN event times); this fixes "
    "the synthesized-stamp defect."
)


# Subdirectories of the capture root (the tape keeps TAPE_DIRNAME so backtests can read it).
FORWARD_PBP_DIRNAME = "pbp_first_seen"
FORWARD_PRICES_DIRNAME = "prices"
FORWARD_STATUS_DIRNAME = "status"

# NBA game-id prefixes captured (regular season, playoffs, play-in; 001 = preseason is excluded).
FORWARD_GAME_ID_PREFIXES = ("002", "004", "005")


# Polling window: start this long before the ESPN tip-off, give up this long after it.
FORWARD_POLL_LEAD_SECONDS = 600
FORWARD_POLL_DEADLINE_AFTER_TIP_SECONDS = 5 * 3600

# Trade tape / price history cover [tip - 2h, tip + 4h) (as in the historical fetchers), so they
# are fetched once the game's window has closed.
FORWARD_FETCH_RETRY_SECONDS = 900

# A row whose first_seen is later than its ESPN wallclock by more than this was back-filled
# (collector started or resumed late), so its first_seen says nothing about publication lag.
FORWARD_LIVE_LAG_MAX_SECONDS = 120
# Two successful polls further apart than this leave rows whose first_seen is late by the gap.
FORWARD_MAX_POLL_GAP_SECONDS = 60

FORWARD_SCHEDULE_REFRESH_SECONDS = 600
FORWARD_SCHEDULE_RETRY_SECONDS = 60
# Timeout of a live ESPN poll (the historical client's 30 s would stall every other game).
FORWARD_POLL_TIMEOUT_SECONDS = 10
# Concurrent live ESPN polls (one per game; a full night is at most ~15 games).
FORWARD_POLL_WORKERS = 16
# A bug-driven (non-API) failure of the same worker task this many times in a row ends the process.
FORWARD_MAX_UNEXPECTED_REPEATS = 5
FORWARD_DEFAULT_POLL_INTERVAL_SECONDS = 5.0


class CaptureState(StrEnum):
    """Per-component capture outcome (PENDING = not yet due or still being polled)."""

    PENDING = "pending"
    CAPTURED = "captured"
    PARTIAL = "partial"
    MISSING = "missing"


# The `window` label of an exported game in resolved_games.csv (the audit's games file).
FORWARD_EXPORT_WINDOW = "forward"
FORWARD_EXPORT_MANIFEST = "export_manifest.json"
FORWARD_EXPORT_GAMES_FILE = "resolved_games.csv"
FORWARD_EXPORT_PRICES_FILE = "prices_forward.parquet"
# Relative to --out: the storage-backend root the bar producer reads the PBP and the season
# schedule from (RIVUS_STORAGE_LOCAL_ROOT=<out>/store) and the ESPN cache the audit reads
# (--espn-dir).
FORWARD_EXPORT_STORE_DIR = "store"
FORWARD_EXPORT_SCOREBOARD_DIR = "scoreboard"
FORWARD_EXPORT_SUMMARY_DIR = "summary"
FORWARD_EXPORT_GAMES_COLUMNS = ("game_id", "date", "home", "away", "window")
PBP_PARQUET_SUBPATH = "artifacts/" + NBA_PBP_KEY_PREFIX


class ExportRefusal(StrEnum):
    """Why a captured game was not exported (nothing is written for it)."""

    NOT_FINISHED = "not_finished"
    DUPLICATE_PLAY_ID = "duplicate_play_id"
    DATE_MISMATCH = "date_mismatch"
    PLAY_WITHOUT_WALLCLOCK = "play_without_wallclock"
    PLAY_WITHOUT_TEXT = "play_without_text"
    TEAM_SIDES_UNLEARNABLE = "team_sides_unlearnable"
    EVENT_ID_AMBIGUOUS = "event_id_ambiguous"
