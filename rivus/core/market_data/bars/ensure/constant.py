"""Constants of the ensure-bars step."""

from __future__ import annotations

from datetime import timedelta
from typing import Final

# Sidecar next to every data key the step stamps: ``<data key>.stamp.json``.
BAR_STAMP_SUFFIX: Final[str] = ".stamp.json"

# Stamped negative results live apart from the bar keys so no bar-key listing ever sees them.
EMPTY_SENTINEL_PREFIX: Final[str] = "bar/_ensure_empty/"

# A stored negative result is re-checked once it is this old, so a source that gains the data
# later is asked again (bounded retention for repeatedly-empty windows). Stamped into the sentinel.
EMPTY_SENTINEL_TTL: Final[timedelta] = timedelta(days=7)

# The NBA fetcher once refused every frequency but 15s and stored the refusal as an empty result;
# a marker with this detail says nothing about the source.
RETIRED_NBA_FREQUENCY_REFUSAL: Final[str] = "the NBA bar ingest produces 15s bars only, not "

# A bar window whose head the vendor could not supply (the series starts after the window) is
# recorded as proven empty for this long, then asked again.
HEAD_PROVEN_EMPTY_TTL: Final[timedelta] = timedelta(hours=24)

# A bar window whose tail the vendor could not supply (thin, suspended, halted, delisted, or
# temporarily late EOD tail past the newest durable bar) is recorded as proven empty for this long,
# then asked again. Strictly below stored_daily.RETRY (1h) so a slightly late EOD vendor publish at
# 01:00Z still retries on the first hourly engine tick and the 06:00Z bar_ingestion sweep, while
# deduplicating repeat prewarms in a burst (<= 7d cap enforced by migrations 320/341/344).
TAIL_PROVEN_EMPTY_TTL: Final[timedelta] = timedelta(minutes=30)

CLIENT_VENUE_NBA: Final[str] = "polymarket_nba"
CLIENT_VENUE_SPORTS: Final[str] = "polymarket_sports"
# polymarket: contract trade bars (every Polymarket bar family except NBA games and sports
# gamestate).
CLIENT_VENUE_TRADES: Final[str] = "polymarket_trades"
CLIENT_VENUE_SPORTS_BARS: Final[str] = "polymarket_sports_bars"
CLIENT_VENUE_NBA_GAMESTATE: Final[str] = "espn_nba_gamestate"

NBA_BARS_SOURCE: Final[str] = "nba-game-bars"
# One claim per (frequency, ISO week of game dates): about 50 games, inside the claim's TTL.
NBA_INGEST_CLAIM_PK: Final[str] = "nba-bar-ingest-lock"
NBA_INGEST_CLAIM_POLL_SECONDS: Final[float] = 5.0
SPORTS_BARS_SOURCE: Final[str] = "sports-game-bars"
SPORTS_GAMESTATE_SOURCE: Final[str] = "sports-game-gamestate"
# Bump when the ESPN summary parser changes what it can parse: negative sentinels written
# before are then ignored and the dropped games are retried. 1: untimed plays are skipped;
# 2: NBA plays parsed.
SPORTS_GAMESTATE_EMPTY_VERSION: Final[int] = 2

# One resolve's wall-clock budget for producing sports objects on demand. It is checked
# between games: a game reached after it is FETCH_FAILED("deadline"), games already written stay
# stored, and the next resolve resumes with the rest.
SPORTS_ENSURE_DEADLINE_SECONDS: Final[float] = 600.0


# The N-PORT basket client's request frequency (the basket is an ordinary ensure client).
NPORT_BASKET_FREQUENCY: Final[str] = "nport"
# One resolve's wall-clock budget for fetching a basket inline. It is checked before each filing
# document and each CUSIP chunk; expiry is FETCH_FAILED("deadline"), CUSIPs already resolved stay
# stored, and the next resolve resumes. Strictly below the edge's 100 s origin response limit
# (Cloudflare's default for a proxied request; Azure Container Apps' own ingress allows 240 s), so
# the caller gets the typed 503 instead of an edge 524. The bootstrap latency is UNMEASURED.
BASKET_ENSURE_DEADLINE_SECONDS: Final[float] = 90.0
UNSUPPORTED_REASON_NPORT_BASKET_ETF: Final[str] = (
    "only the ETFs in NPORT_BASKET_SCHEDULED_ETFS are fetched on demand"
)

# Stamps for bars that live as monthly feather shards (no single data key to sit beside).
ENSURED_STAMP_PREFIX: Final[str] = "bar/_ensured/"
# Retention: one ~200-byte stamp per distinct (client, instrument, frequency, window) ever ensured,
# and
# one sentinel per distinct empty request (EMPTY_SENTINEL_TTL only stops it being honoured; nothing
# deletes it). Growth is bounded by the number of distinct windows runs request, not by run count.
# ponytail: unpruned; add a lifecycle rule on ENSURED_STAMP_PREFIX / EMPTY_SENTINEL_PREFIX if the
# store's key count for these prefixes becomes a listing or cost problem.

# Longest vendor/exception text kept in a log field, skip reason or skipped-unit row.
VENDOR_TEXT_MAX_CHARS: Final[int] = 160

HTTP_TOO_MANY_REQUESTS: Final[int] = 429
HTTP_NOT_FOUND: Final[int] = 404
