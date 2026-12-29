"""Hosts, URLs and bounds of the game-market public-API fetch layer."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Final

GAMMA_HOST: Final[str] = "gamma-api.polymarket.com"
GAMMA_BASE_URL: Final[str] = f"https://{GAMMA_HOST}"

# The only schemes a fetch may use (hosts: ``feed_constant.FETCH_ALLOWED_HOSTS``).
FETCH_ALLOWED_SCHEMES: Final[frozenset[str]] = frozenset({"https"})

# Tests that point a fetch at a local server (dynamic port) patch this to True.
FETCH_ALLOW_EXPLICIT_PORT: Final[bool] = False
# Abandoned (still blocked) fetch workers allowed process-wide before new fetches fail fast.
FETCH_MAX_LIVE_WORKERS: Final[int] = 4

# HTTP statuses that mean "retry later" rather than "wrong request": request timeout, too early,
# throttled, and every 5xx.
HTTP_TRANSIENT_CLIENT_STATUSES: Final[frozenset[int]] = frozenset({408, 425, 429})
HTTP_SERVER_ERROR_MIN: Final[int] = 500

FETCH_DEADLINE_SECONDS: Final[float] = 30.0
FETCH_HTTP_TIMEOUT_SECONDS: Final[float] = 10.0
# Batched 20-slug 2026 NFL Gamma /events payloads reach ~23 MiB (300-389 prop markets per game);
# 64 MiB keeps headroom for multi-prop batches while preserving a hard OOM cap.
FETCH_MAX_BODY_BYTES: Final[int] = 64 * 1024 * 1024
FETCH_CHUNK_BYTES: Final[int] = 64 * 1024

# Gamma lists a series' events newest-window first; ``include_markets=false`` keeps a few days of
# NFL events near 150 KB instead of 27 MB. 50 is Gamma's ceiling for an identity-encoded /events
# page: above it Gamma answers HTTP 406 ``gzip_required`` ("pages with limit above 50 are served
# compressed only") and the bounded fetch deliberately refuses compression. The page cap keeps the
# window capacity at 5000 events; more pages than this means the window is too wide.
GAMMA_EVENTS_PAGE_SIZE: Final[int] = 50
GAMMA_EVENTS_MAX_PAGES: Final[int] = 100
# Slugs per Gamma ``/events?slug=...&limit=...`` batch request; pairs with FETCH_MAX_BODY_BYTES
# (and batch bisection on ``body_size``) so prop-heavy leagues stay inside the cap.
GAMMA_EVENTS_SLUG_BATCH_SIZE: Final[int] = 20
# Stand-in id of a Gamma event with no slug: this prefix plus its position in the window's listing.
GAMMA_NO_SLUG_ID_PREFIX: Final[str] = "gamma-event-no-slug-"

# The ``prediction_universes`` asset class and instrument-id prefix of every league;
# the Polymarket event slug is the instrument key, so the id is ``polymarket_sports:<slug>``.
GAME_MARKET_ASSET_CLASS: Final[str] = "game_market"
GAME_MARKET_INSTRUMENT_PREFIX: Final[str] = "polymarket_sports:"
# The join's tier 2 reads the scoreboard day BEFORE a slug date and a Gamma ``endDate`` can fall the
# day after it, so the ESPN window is the requested slug-date range padded by one day each side.
VENUE_WINDOW_PAD_DAYS: Final[int] = 1
# Games per on-demand sports fetch batch: two NFL weeks. Not a limit on a resolve, which fetches
# batch after batch until ``SPORTS_ENSURE_DEADLINE_SECONDS``.
SPORTS_ENSURE_BATCH_GAMES: Final[int] = 32
# One ESPN request per day: a filter spans at most about one season plus playoffs, and its dates
# stay well inside ``date`` limits so the padded window cannot overflow.
GAME_MARKET_MAX_RANGE_DAYS: Final[int] = 400
GAME_MARKET_MIN_DAY: Final[date] = date(2000, 1, 1)
GAME_MARKET_MAX_DAY: Final[date] = date(2100, 1, 1)

# Gamma ``sportsMarketType`` of the game-winner market; q1_/first_half_/second_half_ variants and
# spreads/totals are different markets and must never be picked by substring or position.
GAMMA_MONEYLINE_MARKET_TYPE: Final[str] = "moneyline"
# A game market closes within hours of the final whistle (CHI-SEA: 3 h 25 min after kickoff); a
# ``closedTime`` further out than this is not a resolved game and would stretch the bar window.
GAME_MARKET_MAX_RESOLUTION_LAG: Final[timedelta] = timedelta(days=2)
# A slug date is the Eastern (WNBA) or UTC (NFL) game day, so the UTC kickoff date is at most a day
# off.
GAME_MARKET_MAX_SLUG_KICKOFF_DAYS: Final[int] = 1

# The resolve-time exclusions (``ExclusionReason`` names) the parent carries onto the config's
# ``excluded_nba_games`` (SO-13); the other reasons stay logged.
RESOLVE_TIME_EXCLUSION_REASON_NAMES = (
    "NO_BARS",
    "ESPN_DAY_UNAVAILABLE",
    "ESPN_CONFIG_ERROR",
    "AMBIGUOUS_SOURCE",
    "GAMMA_EVENT_NO_SLUG",
    "GAMMA_DUPLICATE_SLUG",
)

# Standing order 13: a run fails only when nothing usable remains. A usable-game share below this
# reference is a louder reported warning (never a failure) at every step that drops games.
LOW_GAME_COVERAGE_WARNING_FRACTION: Final[float] = 0.5
# Most dropped games a coverage listing or an empty-universe error names; the rest are counted.
COVERAGE_LISTING_MAX: Final[int] = 10
# Longest per-game reason a coverage listing or an exclusion row keeps (vendor text can be long).
COVERAGE_REASON_MAX_CHARS: Final[int] = 300
# Longest ``dropped_listing`` a job status accepts: the listing cap of reasons plus their ids.
COVERAGE_LISTING_MAX_CHARS: Final[int] = (
    COVERAGE_LISTING_MAX * (COVERAGE_REASON_MAX_CHARS + 400) + 64
)
# The reason bucket that folds every distinct reason past ``COVERAGE_LISTING_MAX`` in a status.
COVERAGE_OTHER_REASON: Final[str] = "OTHER"

# Live slate: a paper/live feed lists games dated from this many days before to
# this many days after today (UTC) and tracks one from ``kickoff - league.pre_game_window`` until
# its moneyline market closes. It never uses the filter's ``start_date``/``end_date``, which bound a
# backtest only.
LIVE_SLATE_LOOKBACK_DAYS: Final[int] = 1
LIVE_SLATE_LOOKAHEAD_DAYS: Final[int] = 1
# Seconds between slate refreshes (one Gamma/ESPN window fetch, then batched event reads).
LIVE_SLATE_REFRESH_SECONDS: Final[float] = 60.0
# Seconds before a future game (outside its pre-game window) is re-read from Gamma to catch a
# rescheduled kickoff; it is always re-read immediately once ``kickoff - pre_game_window`` arrives
# or ESPN reports a non-pre state.
LIVE_SLATE_FUTURE_RECHECK_SECONDS: Final[float] = 1800.0
# Upper bound on concurrent tracked-game trade-tape fetches per live poll sweep (matches the NBA
# feed's public Data API pacing).
LIVE_TRADE_FETCH_MAX_WORKERS: Final[int] = 4
# The feed's poll and the venue's trade-publication lag. A live game-market bucket stays open poll +
# lag past its end, or the trades the venue publishes late are rejected and the bar volume is a
# poll-phase-dependent fraction of the bucket volume (the same rule the NBA feed's hold follows).
LIVE_FEED_POLL_SECONDS: Final[int] = 15
LIVE_FEED_LAG_BUDGET_SECONDS: Final[int] = 15
# The data instrument a paper/live engine lists in place of games it discovers at runtime: the feed
# adds the real ``polymarket_sports:<slug>`` instruments mid-stream.
GAME_MARKET_SCHEDULE_DRIVEN_INSTRUMENT_ID: Final[str] = "polymarket_sports:schedule_driven"
