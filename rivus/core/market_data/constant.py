"""Constants for the data package."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Final

from rivus.core.market_data.clients.constant import ASHARE_VENUE

# A-share instrument-id prefixes: one vendor family, one prefix.
ASHARE_INSTRUMENT_PREFIX: Final[str] = ASHARE_VENUE
ASHARE_INSTRUMENT_PREFIXES: Final[frozenset[str]] = frozenset({ASHARE_INSTRUMENT_PREFIX})


# Flat metadata keys of a paper/live sports gamestate event beside the sg_* values: the instant
# the poll first returned the play, and ESPN's own wallclock of the play (the lag is the
# difference).
SG_FIRST_SEEN_KEY: Final[str] = "sg_first_seen_utc"


# Cap on each venue JSON body field (``code``, ``msg``) a ``WarmupSeedError``
# message carries. Venue exceptions embed raw response bodies; the full cause stays
# chained for the operator log, the engine's terminal error gets at most this much
# of each field.
WARMUP_SEED_CAUSE_FIELD_MAX_CHARS: Final[int] = 120
# Bound on a raw venue field before ANY redactor runs (4x the shown cap): every
# regex then works on a small string, so an oversized or hostile body cannot turn
# redaction into a hang on the engine start path.
WARMUP_SEED_RAW_FIELD_MAX_CHARS: Final[int] = 4 * WARMUP_SEED_CAUSE_FIELD_MAX_CHARS
# Shortest credential-named env value ``WarmupSeedError`` redacts from cause text.
# Below this a value ("1", "us", "on") is configuration, and replacing it would
# shred the message; a 3-character credential is not redacted (best effort).
WARMUP_SEED_MIN_REDACTED_ENV_VALUE_LENGTH: Final[int] = 4
# Credential-named env values that are obviously configuration, never secrets; they
# are left in place so a message mentioning "prod" or "true" stays readable.
WARMUP_SEED_HARMLESS_ENV_VALUES: Final[frozenset[str]] = frozenset(
    {"true", "false", "none", "null", "http", "https", "prod", "production", "staging",
     "local", "localhost", "test", "dev", "enabled", "disabled"}
)  # fmt: skip
# A request-path segment at least this long and made only of token characters is
# treated as a credential-shaped id and replaced.
WARMUP_SEED_TOKEN_SEGMENT_MIN_CHARS: Final[int] = 24

# Top-volatility index declaration ``top_vol:<n>:<lookback_sessions>``.
TOP_VOLATILITY_INDEX_PREFIX: Final[str] = "top_vol"
# Largest n a worldview may declare. Bounds the held universe, not the candidate pool.
MAX_TOP_VOLATILITY_N: Final[int] = 50
# Fewer than two daily log returns have no sample standard deviation.
MIN_TOP_VOLATILITY_LOOKBACK_SESSIONS: Final[int] = 2
MAX_TOP_VOLATILITY_LOOKBACK_SESSIONS: Final[int] = 252
# The ranking reads daily bars only.
TOP_VOLATILITY_BAR_FREQUENCY: Final[str] = "1d"
# Calendar days read back per requested session when locating the lookback window:
# 2 per session plus a fixed margin always spans the holidays (NYSE closes ~10 days a year).
TOP_VOLATILITY_CALENDAR_DAYS_PER_SESSION: Final[int] = 2
TOP_VOLATILITY_CALENDAR_MARGIN_DAYS: Final[int] = 14

# Shared local bar hot cache other sessions read (rivus.env.validate's former
# RIVUS_BAR_CACHE_ROOT), relative to HOME. A run that sets SYNTHETIC_DATA_ENV to
# SYNTHETIC_DATA_ON may not resolve its bar cache to it, under it, or above it.
SHARED_BAR_CACHE_HOME_RELATIVE: Final[str] = "data/bar"
SYNTHETIC_DATA_ENV: Final[str] = "RIVUS_SYNTHETIC_DATA"
SYNTHETIC_DATA_ON: Final[str] = "1"
SYNTHETIC_DATA_OFF_VALUES: Final[frozenset[str]] = frozenset({"", "0"})

# Filesystem roots a process declares in its environment (read by ``rivus.core.market_data.paths``).
# The four sandbox roots are set by the trusted parent in ONLY the network-isolated child's env.
DATA_ROOT_ENV: Final[str] = "RIVUS_DATA_ROOT"
STORAGE_LOCAL_ROOT_ENV: Final[str] = "RIVUS_STORAGE_LOCAL_ROOT"
MODEL_CACHE_ROOT_ENV: Final[str] = "RIVUS_MODEL_CACHE_ROOT"
SIGNAL_CACHE_ROOT_ENV: Final[str] = "RIVUS_SIGNAL_CACHE_ROOT"
ALPHA_SOURCE_ROOT_ENV: Final[str] = "RIVUS_ALPHA_SOURCE_ROOT"

# Zone whose local midnight the legacy yfinance session-date stamping used.
ET_MIDNIGHT_ZONE: Final[str] = "America/New_York"

# First BASE-unit bar per instrument (bare symbol). Before it a month holds CONTRACT units (candle
# idx 5; that history is not rewritten); from it the loader stores BASE units (idx 6). The two
# differ by a factor of ctVal. The runtime unit guard (shards._assert_overlap_matches) decides any
# hole inside the cutover day. A symbol absent here is refused at request validation: add it only
# after checking its ctVal and stored units.
# Tokenized-equity SWAPs have ctVal=1, ctMult=1, vol == volCcy (no unit step).
# Later-listed USDT and tokenized-equity SWAPs have no contract-unit history: every shard holds OKX
# idx 6 (volCcy, base units), including coins with ctVal != 1.
# BASE_UNIT_FROM_INCEPTION_BAR precedes the earliest OKX listing among them (ALGO April 2020), so
# every stored and backfilled bar is read and written in base units.
FIRST_BASE_UNIT_BAR: Final[datetime] = datetime(2026, 8, 9, 8, tzinfo=timezone.utc)
BASE_UNIT_FROM_INCEPTION_BAR: Final[datetime] = datetime(2020, 1, 1, 0, tzinfo=timezone.utc)
BASE_UNIT_CUTOVER_BY_SYMBOL: Final[dict[str, datetime]] = {
    **{
        symbol: FIRST_BASE_UNIT_BAR
        for symbol in (
            "AAVE ADA ANTHROPIC ATOM AVAX BCH BNB BTC COMP DOGE DOT ETC ETH LINK LTC MSFT NVDA "
            "OPENAI PEPE POL SHIB SOL SPCX SUI TIA UNI XRP"
        ).split()
    },
    **{
        symbol: BASE_UNIT_FROM_INCEPTION_BAR
        for symbol in (
            "1INCH AGLD ALGO APE API3 APT ARB AXS BAND BAT BICO CELO CFX CHZ CRO CRV DYDX OP WIF "
            "AXIS BTW BYD CT DNA GIGADEV H100 JCT NIO QUANT STRN "
            "AAOI AMAT ARM AVGO BE BMNR CBRS COHR COST CRWD CRWV CSCO DELL DRAM GEV GLW GME HIMS "
            "IBM INFQ IWM LITE LLY MRVL NBIS NOK QCOM RKLB SHLD SOXL URNM USAR USO VRT WDC XLE "
            "AMDL ANDD ANUU BITO BWET CATERPILLAR DAMD EIDO EWZS HANMI KBLAMINATES KSTR KUAISHOU "
            "LENOVO LGELECTRONICS MEITUAN MSTU MURATA NAVER NVD OURA SSPC TENCENT VT WUXIBIO "
            "ABBV ACN ADI AGPU AMGN BAC BIDU BILI CEG CRML CVNA CYPH DIS DJT EQT FLEX GE GILD "
            "GS GTLB HUT IBIT IBKR ILMN INTU JD JPM KWEB LI MCD MDB MELI MP MPWR NKE NVO OKLO "
            "OXY PANW PDD PEP PFE RUM SECZ SMR SNPS SOFI SOXX TEAM TEM TLT TWST TXN UMC V VICR "
            "VST XLF XLV "
            "AAPL ADBE AEHR ALAB AMC AMD AMZN APLD APP ASML ASTS AXTI BB BOT BRKB BSP BX CGNX "
            "CIEN COIN CRCL CRDO CRM CSOPSAMSUNG2L CSOPSKHYNIX2L CXMT DDOG DKNG EWJ EWT EWY EWZ "
            "FLNC FLY FWDI GOOGL GPRO HOOD HPE HYUNDAI INTC INTW IONQ IREN ISRG JNJ JP225 KIOXIA "
            "KLAC KO KORU KR200 LRCX LUNR LYTE MARA META MINIMAX MOONSHOT MRK MRNA MSTR MU MUU "
            "MVLL NET NFLX NOW NVDL OKTA ON ONDS ORCL OSCR OUST PENG PLTR POET POPMART PURR PYPL "
            "QNT QQQ RAM RDDT RDW RIOT RIVN ROK SAMSUNG SHAZ SHEIN SHOP SIMO SKDD SKHY SKHYNIX "
            "SKUU SMCI SMH SNDK SNOW SNXX SOFTBANK SONY SOXS SPCH SPY SQQQ STRC TER TMF TQQQ TSEM "
            "TSLA TSLL TSM TTMI TTWO TWLO UNH UNITREE US100 US500 UVXY WEN WMT XBI XIAOMI XOM "
            "ZHIPU ZHONGJI ZM"
        ).split()
    },
}


# OKX tokenized-equity SWAPs whose underlying split: OKX leaves history unadjusted (ctVal stays 1).
# Each row is (first instant on the new share basis, new shares per old share). Read-time
# adjustment only. Instants are the first new-basis 1m swap candle; SPCX is OKX's announced
# pre-market rebase, which moved open positions by the same ratio.
PRICE_SPLITS_BY_SYMBOL: Final[dict[str, tuple[tuple[datetime, float], ...]]] = {
    "CRWD": ((datetime(2026, 7, 2, 0, 30, tzinfo=timezone.utc), 4.0),),
    "ANTHROPIC": ((datetime(2026, 6, 30, 8, 6, tzinfo=timezone.utc), 10.0),),
    "OPENAI": ((datetime(2026, 6, 30, 7, 0, tzinfo=timezone.utc), 10.0),),
    "KORU": ((datetime(2026, 7, 15, 4, 1, tzinfo=timezone.utc), 20.0),),
    "MUU": ((datetime(2026, 7, 15, 0, 31, tzinfo=timezone.utc), 20.0),),
    "KIOXIA": ((datetime(2026, 9, 28, 7, 26, tzinfo=timezone.utc), 3.0),),
    "SNDK": ((datetime(2026, 11, 20, 3, 8, tzinfo=timezone.utc), 8.0),),
    "CYPH": ((datetime(2026, 12, 11, 1, 49, tzinfo=timezone.utc), 0.1),),
    "SNXX": ((datetime(2026, 12, 8, 1, 56, tzinfo=timezone.utc), 0.125),),
    "SPCX": ((datetime(2026, 6, 2, 7, 10, tzinfo=timezone.utc), 12.52),),
}


# NBA gamestate sidecar sentinel marking a post-game resolved row (clock=0). Must NOT
# collide with any real NBA period: regulation is 1-4 and overtime is 5, 6, 7, ... so a
# real OT1 final-buzzer row is (period=5, clock=0). Using 99 keeps the synthetic
# settlement bar unambiguous -- a strategy's settlement exit then fires only on the true
# post-game resolution row, never at an overtime buzzer. Written by
# ``nba_game_tick_bar_producer``, read by strategies.
NBA_SETTLEMENT_PERIOD: Final[int] = 99


# OKX publishes only today's funding cap and caps changed over time: real settlements (SOL in
# the Nov 2022 crash, -6%) exceed it. A settlement is refused only above the larger of the two.
HISTORICAL_FUNDING_RATE_CEILING: Final = 0.10
# Parquet schema-metadata key holding the JSON ``FundingStamp`` of a funding file.
FUNDING_STAMP_METADATA_KEY: Final = b"rivus_funding_stamp"


class NbaPlayClass(str, Enum):
    """Scoring class of one PBP row as ``pbp_gamestate_parser.classify_play`` reads it."""

    FG_MADE_2 = "fg_made_2"
    FG_MADE_3 = "fg_made_3"
    FG_MISSED = "fg_missed"
    FT_MADE = "ft_made"
    FT_MISSED = "ft_missed"
    OTHER = ""


class NbaQualityPolicy(str, Enum):
    """What ``produce_bars`` does with a violated invariant (explicit at every caller).

    RAISE: nothing is written and ``NbaGameDataQualityError`` names the game and every
    violated invariant. Used by the batch script and the backtest ``NbaBarSource``.
    REPORT: the bars are still written and the violations come back on
    ``ProducedBars.violations`` for the caller to log (ERROR) and act on. Used by the live
    producer and the paper/live ``NbaBarSource``: halting a running engine on a feed glitch is
    worse than a logged, alertable violation.
    """

    RAISE = "raise"
    REPORT = "report"


class NbaBarDropReason(str, Enum):
    """Why a requested game produced no bars in a ``scripts/produce_nba_bars.py`` run."""

    NO_PRICES = "no_prices"
    SCHEDULED_WITHOUT_PRICES = "scheduled_without_prices"
    MISSING_PBP = "missing_pbp"
    MISSING_TRADE_TAPE = "missing_trade_tape"
    NO_BARS = "no_bars"
    DATA_QUALITY = "data_quality"
    REAL_TIME_UNAVAILABLE = "real_time_unavailable"
    # A row of rivus/adapters/polymarket/game_markets/nba_game_denylist.tsv names the game or
    # its ET date.
    DENYLISTED = "denylisted"
    # The price-file id is not ``nba-{away}-{home}-YYYY-MM-DD``, so it has no Eastern date.
    NOT_A_SLUG = "not_a_slug"
    # The game's Polymarket moneyline market has no usable fee schedule: bars
    # no venue_schedule run could price are not produced for it; the rest of the window is.
    NO_FEE_SCHEDULE = "no_fee_schedule"
    # The Gamma request for the game's market failed (429/5xx after retries): a transient outage,
    # not
    # a verdict about the market. Tolerated within the same drop threshold as every other drop.
    FEE_FETCH_ERROR = "fee_fetch_error"
    # A game id the caller named is not in the window's schedule: skipped, the other named games
    # run.
    NOT_IN_SCHEDULE = "not_in_schedule"
    # The bar key this run would write is already stored; it is never overwritten.
    ALREADY_STORED = "already_stored"


class NbaDenyKind(str, Enum):
    """What a denylist row denies: one game id, or every game on one ET date."""

    GAME = "GAME"
    DATE = "DATE"


# The NBA game denylist: one tab-separated file shipped beside the loader.
NBA_DENYLIST_FILENAME: Final[str] = "nba_game_denylist.tsv"
NBA_DENYLIST_COLUMNS: Final[tuple[str, ...]] = (
    "kind",
    "game_id",
    "et_date",
    "rule",
    "reason",
    "evidence",
)


# Score tolerance. The pbp_gamestate_parser honors a reported score decrease rather than
# masking it. A decrease is a transient glitch when the next row is back at or above the prior
# score ("recovered"); only UNRECOVERED decreases (the next row stays below the prior score) count
# against the tolerance, which is spent by real scoring-play corrections. A decrease that lands on
# (0, 0) after a reported score is never tolerated: no real game does it. The parser ignores the
# reported score of non-play rows (NBA_NON_LIVE_PLAY_EVENT_TYPES and
# NBA_INSTANT_REPLAY_DESCRIPTION_PREFIX below), which often carry a stale one.
NBA_MAX_UNRECOVERED_SCORE_DECREASES_PER_GAME: Final[int] = 1

# Inversion guard (a yes_price series that is 1 - p). When the game is decided
# (period >= 4, no tie) and the price loader holds a snapshot at least
# NBA_SETTLEMENT_CHECK_MIN_LAG_SECONDS after the final PBP event (so the market has resolved;
# a live game never has one), the LAST such snapshot, read on the home-winner side, must be at
# least NBA_MIN_WINNER_SIDE_SETTLEMENT_PRICE: a resolved winner sits near 1, an inverted series
# near 0. The first post-game snapshot is NOT usable: it can still be very low for the winner of a
# buzzer-beater.
NBA_SETTLEMENT_CHECK_MIN_LAG_SECONDS: Final[int] = 1800
NBA_MIN_WINNER_SIDE_SETTLEMENT_PRICE: Final[Decimal] = Decimal("0.9")

# Real-time invariants of ``nba_game_quality_validator``; a game outside a tolerance is refused
# with the invariant named.
# (ii) ESPN lists a few substitutions and free throws out of order. The bound is well above the
# ordinary inversion and well below a corrupt wallclock; an inversion only ever DELAYS an event
# (running maximum).
NBA_MAX_REAL_TIME_INVERSION_SECONDS: Final[int] = 600
# (iv) ESPN's period start/end real time vs the minute in the NBA's own period description
# ("End of 1st Period (7:39 PM EST)"; ET, read as an absolute instant on the game's ET date).
# The offset real - minute_start of the END row (an exactly matched ESPN "End Period" play) is
# normally within a minute, so a period shifted by 90 s or more leaves it. START rows are
# bounded to the period's first events and vary more, so their window is wide and only catches
# large shifts.
NBA_PERIOD_END_OFFSET_SECONDS_MIN: Final[int] = -80
NBA_PERIOD_END_OFFSET_SECONDS_MAX: Final[int] = 39
# The FINAL period's end row has no next period to time against, and ESPN may stamp it after the
# game ended. Timeouts and replays also leave live plays well before the NBA minute, so timing the
# final period from the last live play INSTEAD of the end row would falsely refuse sound games.
# The rule is therefore "or": a final end row later than the end-row window is
# also accepted when ALL of: it is at most NBA_FINAL_END_ROW_MAX_LATE_SECONDS late; its last live
# play is inside [NBA_FINAL_LAST_PLAY_OFFSET_SECONDS_MIN, NBA_PERIOD_END_OFFSET_SECONDS_MAX]; and
# the end row trails that last play by at least NBA_FINAL_END_ROW_MIN_GAP_AFTER_LAST_PLAY_SECONDS.
# The gap condition matters most: a shift moves the end row and the last play together, so the
# offset windows alone cannot tell a stamped-late end row from a shifted period; the gap is
# shift-invariant. It fails closed: a smaller gap is refused.
NBA_FINAL_END_ROW_MAX_LATE_SECONDS: Final[int] = 300
NBA_FINAL_LAST_PLAY_OFFSET_SECONDS_MIN: Final[int] = -30
NBA_FINAL_END_ROW_MIN_GAP_AFTER_LAST_PLAY_SECONDS: Final[int] = 200
NBA_PERIOD_START_OFFSET_SECONDS_MIN: Final[int] = -150
NBA_PERIOD_START_OFFSET_SECONDS_MAX: Final[int] = 300
# (v) Breaks between periods, timed from the LAST LIVE PLAY of a period to the FIRST LIVE PLAY of
# the next (both real times). The "End of Nth Period" row is not the start of the break: ESPN and
# the NBA text stamp it at the END of the break for some games, as they stamp substitutions made
# during the break (event type 8) and the "Instant Replay" row (event type 0). Timed from the end
# row, a normal halftime can read seconds long and the game would be falsely refused.
# Bounds are the ordinary range plus a margin (a break cannot be negative). They catch large
# systematic offsets and day shifts of a middle chunk. They CANNOT see a 2-minute shift (halftime
# alone varies by that much between sound games): the end-row window above does.
NBA_QUARTER_BREAK_SECONDS_MIN: Final[int] = 0
NBA_QUARTER_BREAK_SECONDS_MAX: Final[int] = 600
NBA_HALFTIME_BREAK_SECONDS_MIN: Final[int] = 600
NBA_HALFTIME_BREAK_SECONDS_MAX: Final[int] = 3600
# NBA EVENTMSGTYPE of the period start / end rows (the ONE owner of these codes).
NBA_PERIOD_START_EVENT_TYPE: Final[int] = 12
NBA_PERIOD_END_EVENT_TYPE: Final[int] = 13
NBA_PERIOD_BOUNDARY_EVENT_TYPES: Final[tuple[int, ...]] = (
    NBA_PERIOD_START_EVENT_TYPE,
    NBA_PERIOD_END_EVENT_TYPE,
)
NBA_SUBSTITUTION_EVENT_TYPE: Final[int] = 8
# PBP rows that are not live play for break timing: substitutions and the period boundary rows;
# plus rows whose description starts with the instant-replay prefix.
NBA_NON_LIVE_PLAY_EVENT_TYPES: Final[tuple[int, ...]] = (
    NBA_SUBSTITUTION_EVENT_TYPE,
    *NBA_PERIOD_BOUNDARY_EVENT_TYPES,
)
NBA_INSTANT_REPLAY_DESCRIPTION_PREFIX: Final[str] = "Instant Replay"
# (i) A period that played at least this share of its game-clock length must have taken at least
# this multiple of its elapsed game-clock time in real time. The synthesized stamp equals the
# game-clock time (ratio about 1.0); real periods run well above it. Shorter spans carry no
# signal.
NBA_PERIOD_MIN_ELAPSED_SHARE: Final[float] = 0.8
NBA_MIN_PERIOD_REAL_TO_GAME_CLOCK_RATIO: Final[float] = 1.15
# (iii) A live price series ends seconds-to-a-minute before the newest event; allowed slack.
NBA_REAL_TIME_PRICE_SPAN_SLACK_SECONDS: Final[int] = 600
# Regulation and overtime period lengths in game-clock seconds.
NBA_REGULATION_PERIOD_SECONDS: Final[int] = 720
NBA_OVERTIME_PERIOD_SECONDS: Final[int] = 300
NBA_FIRST_OVERTIME_PERIOD: Final[int] = 5

# Per-game audit rules (``nba_game_quality_validator``). All times are REAL times; the "Q3 span"
# is the first to the last live play of period 3.
NBA_Q3_PERIOD: Final[int] = 3
# EVENTMSGTYPE of live plays for the audit's tip-off / Q3 / end of game: shots, free throws,
# rebounds, turnovers, fouls, violations, jump balls (substitutions, timeouts and period rows
# excluded), minus rows whose description starts with the instant-replay prefix.
NBA_LIVE_PLAY_EVENT_TYPES: Final[tuple[int, ...]] = (1, 2, 3, 4, 5, 6, 7, 10)
# R1: a PBP event later than this after tip-off, or a live span longer than the second bound:
# day-late or hours-late tails.
NBA_PBP_TAIL_MAX_SECONDS: Final[int] = 5 * 3600
NBA_LIVE_SPAN_MAX_SECONDS: Final[int] = 300 * 60
# R2 / R2b: the price series must start before Q3 and end after Q3, and must start before
# tip-off.
# R3a: a price gap longer than this inside Q3 while the price is mid-range. R3b: a tape gap
# longer than this inside Q3 (mid-range price) AND long enough that the game's own trade rate
# (trades per minute over its live span) expects at least NBA_Q3_TAPE_GAP_MIN_EXPECTED_TRADES
# trades in it: without the rate clause a thin but sound market is refused.
NBA_Q3_PRICE_GAP_MAX_SECONDS: Final[int] = 180
NBA_Q3_TAPE_GAP_MAX_SECONDS: Final[int] = 600
NBA_Q3_TAPE_GAP_MIN_EXPECTED_TRADES: Final[int] = 40
# R3c: a price gap longer than this overlapping Q3 whose span holds no trade, or over which the
# price moved (counting the tick after it) by at least NBA_Q3_PRICE_GAP_MIN_MOVE.
NBA_Q3_PRICE_GAP_JUMP_TRIGGER_SECONDS: Final[int] = 150
NBA_Q3_PRICE_GAP_MIN_MOVE: Final[float] = 0.10
# "Mid-range" Q3 price (the price at Q3 start is in the open interval): a decided game's gaps are
# harmless.
NBA_MID_PRICE_LOW: Final[float] = 0.10
NBA_MID_PRICE_HIGH: Final[float] = 0.90
# R4: ticks later than the settle lag after the last live play that sit more than the drop
# below the winner-side reference price (median of the ticks within one minute before to the
# settle lag after the last play), or on a 0.5 plateau (half-width) while the reference is above
# the plateau floor. At least NBA_POST_GAME_JUNK_MIN_TICKS refuses the game. A final price below
# 0.9 on the winner's side is NOT re-checked here: ``SETTLEMENT_CONTRADICTS_OUTCOME`` already
# enforces it, gated on
# a snapshot at least NBA_SETTLEMENT_CHECK_MIN_LAG_SECONDS after the last play so a series that
# legitimately ends at the final buzzer (live, or a short synthetic one) is not judged unresolved.
NBA_POST_GAME_SETTLE_SECONDS: Final[int] = 120

# R7 orientation cross-check: read the YES (= home) price at the last live play plus
# NBA_POST_GAME_SETTLE_SECONDS. A price at or below this says "away wins", at or above
# 1 - this says "home wins"; either one against the opposite PBP winner refuses the game.
# 0.1 = 1 - NBA_MIN_WINNER_SIDE_SETTLEMENT_PRICE (the settlement check's own boundary), so the two
# rules cannot disagree about what a resolved price is. Unlike SETTLEMENT_CONTRADICTS_OUTCOME it
# needs no snapshot NBA_SETTLEMENT_CHECK_MIN_LAG_SECONDS after the last play and no period >= 4
# gate, and it names both the PBP winner and the price winner.
NBA_ORIENTATION_DECISIVE_LOSER_SIDE_PRICE: Final[float] = 0.1
NBA_POST_GAME_REFERENCE_LEAD_SECONDS: Final[int] = 60
NBA_POST_GAME_JUNK_DROP: Final[float] = 0.15
NBA_POST_GAME_PLATEAU_CENTER: Final[float] = 0.5
NBA_POST_GAME_PLATEAU_HALF_WIDTH: Final[float] = 0.06
NBA_POST_GAME_PLATEAU_MIN_REFERENCE: Final[float] = 0.85
NBA_POST_GAME_JUNK_MIN_TICKS: Final[int] = 3

# NBA bar ingestion (``run_nba_bar_ingest``, the NBA bar ensurer's library).
# Bar cadence of the ingest (``bar_frequency`` "15s"); it produces no other.
NBA_INGEST_FREQUENCY_SECONDS: Final[int] = 15
# Cap for each untrusted piece (game id, drop detail, tape failure reason) of an NBA bar-ingest log
# line.
NBA_DROP_LOG_MAX_CHARS: Final[int] = 400
# Cap for each Gamma-derived piece (slug, condition id, exception text) of a NO_FEE_SCHEDULE drop
# detail.
NBA_FEE_DETAIL_MAX_CHARS: Final[int] = 200
# Concurrent games for the trade-tape fetch. ONE: the Data API answered HTTP 429 until the client's
# bounded retries ran out on a real 10-game day at 3 workers and at 1 worker after 6 tapes, so the
# job fetches sequentially (slower, and a game whose retries still run out is a typed
# ``missing_trade_tape`` drop, not a crash). The cap is ``NBA_TRADE_FETCH_MAX_WORKERS``.
NBA_INGEST_TAPE_WORKERS: Final[int] = 1
# An NBA season runs October..June; a date from August on belongs to the season that starts that
# calendar year (the season string "2025-26" starts in 2025).
NBA_SEASON_START_MONTH: Final[int] = 8
# Game types that have Polymarket moneyline markets (``NbaGameType`` values the ingest accepts).
NBA_INGEST_GAME_TYPE_VALUES: Final[tuple[str, ...]] = ("regular", "playoff", "playin")

# PBP classification consistency. The parser reads made/missed
# free throws from the description text, made field goals from the event type; the same row also
# reports the running score. A made shot or free throw is exactly a row whose reported score
# CHANGED, so a text class that contradicts the score is a parser defect (the "Missi" bug: a made
# free throw by a player named Missi read as missed). The tolerance is therefore 0.
NBA_MAX_PBP_CLASS_SCORE_CONTRADICTIONS_PER_GAME: Final[int] = 0
NBA_SCORING_PLAY_CLASSES: Final[frozenset[NbaPlayClass]] = frozenset(
    {NbaPlayClass.FG_MADE_2, NbaPlayClass.FG_MADE_3, NbaPlayClass.FT_MADE}
)

# Schedule-driven NBA feed discovery. The selection of game types a run trades is the required
# session-level ``strategy_params`` key below; there is no default.
NBA_FEED_GAME_TYPES_PARAM: Final[str] = "nba_feed_game_types"
# The 30 NBA tricodes, and the exhibition-team abbreviations ESPN uses for the All-Star game
# (WORLD/STARS/STRIPES; CHK/KEN/CAN/SHQ, the Shaq/Kenny/Chuck/Candace
# draft-team format). An abbreviation outside both (after ``ESPN_TO_NBA_TRICODE``) raises.
NBA_TRICODES: Final[frozenset[str]] = frozenset(
    "ATL BOS BKN CHA CHI CLE DAL DEN DET GSW HOU IND LAC LAL MEM MIA MIL MIN NOP NYK OKC ORL "
    "PHI PHX POR SAC SAS TOR UTA WAS".split()
)
# The one placeholder instrument of a schedule-driven nba run: its games are found at runtime,
# so the price client owns this id until the first game is discovered.
NBA_SCHEDULE_DRIVEN_INSTRUMENT_ID: Final[str] = "polymarket_nba:schedule_driven"

# Skipped feed units listed in an engine's status.json ``data_feed_skips``; the ``count`` stays
# the true total, so a feed skipping every game cannot bloat the row the mirror rewrites.
ENGINE_FEED_SKIPS_MAX_UNITS: Final[int] = 50
# A ``data_feed_skips`` count above this is not a unit count (the child is not trusted).
ENGINE_FEED_SKIPS_MAX_COUNT: Final[int] = 1_000_000
# Each text field (kind, id, reason) of a mirrored skipped unit; status.json is child-authored.
ENGINE_FEED_SKIP_TEXT_MAX_CHARS: Final[int] = 200

# Skipped ESPN scoreboard units projected onto a result summary: rows kept (``skipped_unit_count``
# stays the true total) and the characters of an ESPN event id kept per row.
SKIPPED_UNITS_SUMMARY_MAX_ROWS: Final[int] = 50
SKIPPED_UNIT_ID_MAX_CHARS: Final[int] = 64
SKIPPED_UNIT_REASON_MAX_CHARS: Final[int] = 160
SKIPPED_UNIT_ET_DATE_MAX_CHARS: Final[int] = 64
# Fixed reasons of a skipped ESPN unit: the raw error text comes from a remote payload and stays in
# the log, never in the row a job status or MCP reader sees.
SCOREBOARD_EVENT_UNPARSEABLE_REASON: Final[str] = "scoreboard event unparseable"
SCOREBOARD_EVENT_NOT_PLAYED_REASON: Final[str] = "game not played (postponed or cancelled)"
SCOREBOARD_EVENT_OTHER_ET_DAY_REASON: Final[str] = (
    "tip-off falls on another ET day than the scoreboard"
)
SCOREBOARD_EVENT_UNMAPPED_TYPE_REASON: Final[str] = (
    "season or competition type not in the game type table"
)
SCOREBOARD_EVENT_NON_NBA_CLUB_REASON: Final[str] = "preseason game against a non-NBA club"
SCOREBOARD_DAY_UNAVAILABLE_REASON: Final[str] = "scoreboard day unavailable"
DUPLICATE_GAME_SLUG_REASON: Final[str] = "duplicate game slug"
# The 2026 All-Star teams (STARS / STRIPES / WORLD) do not fit the NBA slug grammar.
UNSLUGGABLE_GAME_TEAMS_REASON: Final[str] = "team codes do not form an NBA game slug"

# A basket window start is covered once a snapshot was FILED on or before it. N-PORT-P is
# public quarterly, ~60 days after the quarter ends, so the fetch reaches back one quarter plus the
# lag (plus slack) before the requested start to find that snapshot.
BASKET_ENSURE_LOOKBACK_DAYS: Final[int] = 200

# N-PORT-P has no public filing before 2019, so a start before this can never be covered
# and is refused without a fetch.
NPORT_FIRST_FILING_FLOOR: Final[date] = date(2019, 1, 1)

# Gamma lookup of an NBA game's event (nba_game_event_resolver). The event is found by its
# ``eventDate`` (the ET date, equal to the instrument id's date), never by guessing a slug date: a
# tip-off on an ET day ends between 12:00 ET of that day and 08:00 UTC of the next, which bounds
# the ``endDate`` window of the listing.
GAMMA_NBA_TAG_SLUG: Final[str] = "nba"
GAMMA_EVENTS_PAGE_LIMIT: Final[int] = 100
GAMMA_DAY_WINDOW_END_HOUR_UTC: Final[int] = 8
# Upper bound on a Gamma JSON-encoded outcomes string, checked before json.loads.
MAX_GAMMA_OUTCOMES_JSON_CHARS: Final[int] = 64 * 1024

# US series whose ticker another security holds now: series symbol -> (ticker to request, last
# day the company traded under it). Only a vendor that answers by the ticker of the day (Massive)
# can be asked; Tiingo answers a bare ticker with today's holder.
US_EQUITY_HISTORICAL_TICKERS: Final[dict[str, tuple[str, date]]] = {
    "ANSS-DELISTED": ("ANSS", date(2025, 7, 16)),
    "INFO-DELISTED": ("INFO", date(2022, 2, 28)),
    "NFX-DELISTED": ("NFX", date(2019, 2, 14)),
    "NYX-DELISTED": ("NYX", date(2013, 11, 12)),
}
