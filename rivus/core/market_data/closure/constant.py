"""Constants for the declared-object closure."""

from __future__ import annotations

from typing import Final

from rivus.core.prediction_markets.game_market.constant import (
    COVERAGE_REASON_MAX_CHARS,
    RESOLVE_TIME_EXCLUSION_REASON_NAMES,
)

# Durable-store prefix the NBA bar producer writes per-game bars and sidecars under.
NBA_OBJECT_SOURCE_PREFIX = "bar/"

# Suffix distinguishing the Q3 gamestate sidecar from the bar parquet of the same game.
NBA_GAMESTATE_SUFFIX = "_gamestate.parquet"
NBA_BARS_SUFFIX = ".parquet"

# Per-game bars of a sports game: same ``bar/`` prefix, the bare bar
# suffix.
SPORTS_BARS_SUFFIX = ".parquet"
# The registered ingestion source that writes the per-game sports bar objects, named in
# the loud error a missing object raises.
SPORTS_BARS_INGESTION_SOURCE = "sports-game-bars"

# Suffix of the staged play-row parquet of a sports game.
SPORTS_GAMESTATE_SUFFIX = "_sg_gamestate.parquet"

# Directory under the staging root holding one declaration marker per requirement.
CLOSURE_DECLARATION_DIR = "_closure_objects"
CLOSURE_DECLARATION_SUFFIX = ".declared"

# The child's staging root IS its bar cache root (RIVUS_BAR_CACHE_ROOT), so the
# bars and the sidecar come from one location.
CLOSURE_OBJECT_ROOT_ENV = "RIVUS_BAR_CACHE_ROOT"

# Read-only mode for staged objects.
STAGED_OBJECT_MODE = 0o444

# Bounded parallelism for downloading already-signed closure objects directly from Azure Blob.
# Sized <= azure-core RequestsTransport's default 10-connection pool.
CLOSURE_STAGE_MAX_WORKERS: Final = 8

# YYYYMMDD
DATE_TOKEN_LENGTH = 8

# Above this many files in one source the per-file hash is skipped (PARTIAL, named reason).
# Measured ~0.1 ms/file for small files (16k files / 320 MB: ~1.7 s on a loaded host), so
# this bounds the per-file overhead of the parent-side hash to roughly half a minute.
MAX_FILES_TO_HASH_PER_SOURCE = 250_000

# Above this many TOTAL bytes in one source the hash is skipped (PARTIAL, named reason).
# 8 GiB: hashing measured ~190 MB/s on a loaded host, so the cap bounds the parent-side
# staging-time work to ~45 s per source.
MAX_BYTES_TO_HASH_PER_SOURCE = 8 * 1024**3

# The only HTTP statuses on the market lookup that mean "the venue has no such market" (a drop).
# Every other status, and every non-HTTP error, means the venue could not be asked (an outage).
NBA_MARKET_ABSENT_HTTP_STATUSES = frozenset({404, 410})

# Per-game token lookup: bounded retry on the venue's shared policy (schedule, Retry-After,
# governor pacing) capped at this many attempts. Transient = requests ConnectionError / Timeout /
# ChunkedEncodingError, HTTP 408/425/429 and any 5xx; anything else is not retried.
NBA_VENUE_LOOKUP_ATTEMPTS = 3
NBA_VENUE_TRANSIENT_HTTP_STATUSES = frozenset({408, 425, 429})
# Constant (bucketable) exclusion reasons; attempts and the exception label go to the log only.
NBA_EXCLUSION_VENUE_UNREACHABLE = "venue unreachable after its retry budget"
NBA_EXCLUSION_RESOLUTION_UNREACHABLE = (
    "venue unreachable: the resolution fetch failed after its retry budget"
)
# This many games in a row unreachable after their retries means the venue is down: stop looking
# up and skip the rest. Those skips use a distinct "not attempted" reason. The streak
# alone does not fail the job. The job fails when fewer than NBA_VENUE_COVERAGE_MIN_SHARE of the
# games that were reachable or venue-unreachable are reachable.
NBA_VENUE_CONSECUTIVE_UNREACHABLE_LIMIT = 5
NBA_VENUE_COVERAGE_MIN_SHARE = 0.8

# Longest exclusion reason kept on the reproducibility stamp (venue error text can be long).
NBA_EXCLUSION_REASON_MAX_CHARS = COVERAGE_REASON_MAX_CHARS

# Standing order 13. The user never stated a skip fraction or a minimum size, so an
# instrument skip (game or not; closure bar loop, backtest executor, charged funding) fails
# the job only when nothing usable remains. For instruments, crossing more than
# SKIP_FRACTION_LIMIT skipped or fewer than MIN_REMAINING_UNITS remaining is one warning
# per stage (skip_limit_warning). Other units (positions, events) still fail on both.
SKIP_FRACTION_LIMIT = 0.20
MIN_REMAINING_UNITS = 5

# Longest skip reason kept on the result and listed in an error; instrument ids inside a reason
# are bounded to SKIPPED_UNIT_ID_MAX_CHARS (rivus.core.market_data.constant).
SKIP_REASON_MAX_CHARS = 160

# Standing order 13 (`SkipCause.INVALID_VENDOR_BARS`), and the one skip cause with its own cap.
# A fetched batch that breaks an OHLC invariant is refused unwritten at the fetch seam and that
# instrument is skipped for the job; the bytes are never filled, clamped or refetched from another
# vendor. Unlike a missing bar, such a row is evidence about the VENDOR, so a share of the
# universe skipped for this cause still fails the job. The allowance is the LARGER of
# INVALID_VENDOR_BARS_MAX_SKIP_FRACTION of the requested universe and INVALID_VENDOR_BARS_MIN_SKIPS
# instruments: 5% is crossed at once by a vendor-wide regression on any real universe, while the
# one-instrument floor keeps a single malformed row (HUBB, 1 of 388 = 0.26%) from failing a job on
# a small universe, where one skip is 10% of ten names and 33% of three.
INVALID_VENDOR_BARS_MAX_SKIP_FRACTION = 0.05
INVALID_VENDOR_BARS_MIN_SKIPS = 1

# Result-summary key listing the skipped instruments no vendor had bars for.
BARS_SKIPPED_NO_DATA_SUMMARY_KEY: Final = "bars_skipped_no_data"

# Most skipped instruments an UniverseTooPartialError message lists.
UNIVERSE_ERROR_MAX_LISTED = 10

# Standing order 13 (declared per-game closure objects): a game whose stored object is
# absent is skipped and listed; the job fails only when nothing usable remains. Reason of the
# exclusion row stamped on the result.
CLOSURE_OBJECT_SKIP_REASON = "NO_STORED_OBJECT"
# A game whose requirement matches TWO stored objects: skipped under its own reason, never as an
# absent object. The same name as ``ExclusionReason.AMBIGUOUS_SOURCE`` (the resolve-time verdict).
CLOSURE_OBJECT_AMBIGUOUS_REASON = "AMBIGUOUS_SOURCE"
# Standing order 13: an NBA bar/gamestate file whose convention marker is stale (it does not
# carry the current content marker). One game is skipped with this reason; the run continues.
BAR_CONVENTION_STALE_REASON = "bar_convention_stale"

# Closure-object ensure: after this many consecutive FETCH_FAILED requests in the per-request
# retry, the remaining requests are marked failed without calling the vendor (circuit open).
ENSURE_CONSECUTIVE_FETCH_FAILURE_LIMIT = 3

# Longest detail (the missing object keys) kept on an exclusion row / log / error per game.
CLOSURE_OBJECT_SKIP_DETAIL_MAX_CHARS = 800
# Standing order 13 (SO-13 row 20): reason of the exclusion row for an NBA game whose declared
# ``gs_*`` gamestate cannot be seeded from its staged sidecar.
GAMESTATE_SEED_SKIP_REASON = "GAMESTATE_SEED_FAILED"
# Reasons the parent records on ``excluded_nba_games`` BEFORE the venue-resolution step, which
# recomputes every other row: stage-time ``NO_STORED_OBJECT`` and ``GAMESTATE_SEED_FAILED`` and the
# game-market resolve-time ``NO_BARS`` / ``ESPN_DAY_UNAVAILABLE`` (names of ``ExclusionReason``).
PARENT_TYPED_EXCLUSION_REASONS = (
    CLOSURE_OBJECT_SKIP_REASON,
    GAMESTATE_SEED_SKIP_REASON,
    BAR_CONVENTION_STALE_REASON,
    *RESOLVE_TIME_EXCLUSION_REASON_NAMES,
)

# Set True on a result when the venue-resolution files the parent staged into scratch
# differ after the child exited (changed, added or deleted). Presence means tampered; never set
# False.
NBA_RESOLUTION_STORE_TAMPERED_KEY = "nba_resolution_store_tampered"
