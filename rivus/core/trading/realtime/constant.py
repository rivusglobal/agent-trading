"""Constants for the realtime package.

Holds bounded-retry configuration for ``RealtimeRunner.seed_history``'s
``REQUIRED``-disposition warmup fetches (see ``warmup_disposition``). This
retry is a separate mechanism from ``ContractWindowPhase``/
``WarmupDisposition`` classification: it addresses genuinely transient REST
failures (a non-Polymarket reference-leg outage, a flaky Polymarket Data API
response), never a fetch that succeeds but structurally returns no bars — a
``NASCENT`` contract's emptiness is arithmetically guaranteed and cannot be
fixed by retrying in-process, so this budget is exception-triggered only.

Also holds bounded-retry configuration for ``UnifiedRealtimeEngine``'s
gap-reconciliation fetches. ``RECONCILE_GAP_FETCH_*`` is a deliberately
separate budget from ``SEED_HISTORY_REQUIRED_FETCH_*``: the two cover
different failure surfaces and must stay independently tunable. Seed history
runs once at startup and retries transport exceptions only, because an empty
result there is arithmetically guaranteed. Gap reconciliation runs on every
reconnect against a fail-closed stream, and its dominant observed failure is
a *successful* fetch whose most recent complete bucket the venue's REST
history has not indexed yet — so it also retries a structurally valid but
incomplete response. Tuning one budget must never silently move the other.
"""

from __future__ import annotations

from typing import Final

# Maximum attempts (including the first) for a single REQUIRED-path
# ``fetcher.fetch_bars`` call before letting the transport exception
# propagate.
SEED_HISTORY_REQUIRED_FETCH_MAX_ATTEMPTS: Final[int] = 3
# Linear backoff base: sleep ``SEED_HISTORY_REQUIRED_FETCH_BACKOFF_SECONDS *
# attempt`` seconds between attempts (attempt 1 -> 1.0s, attempt 2 -> 2.0s;
# worst case adds 3.0s of startup latency across the 3-attempt budget). Fixed
# linear backoff, no jitter: this is a single-process, non-concurrent retry
# with no thundering-herd risk, and three attempts do not need an exponential
# curve.
SEED_HISTORY_REQUIRED_FETCH_BACKOFF_SECONDS: Final[float] = 1.0

# Total wall-clock budget for the tradable instruments of the Polymarket warmup branch; the clock
# starts after the reference instruments are seeded, so a slow healthy reference seed never uses
# it. One page's
# worst case is POLYMARKET_TRADES_MAX_ATTEMPTS (11) x POLYMARKET_TRADES_REQUEST_TIMEOUT_SECONDS
# (30s) = 330s of timeouts + 151.5s of backoff (0.5s doubling, capped at
# POLYMARKET_TRADES_RETRY_MAX_SECONDS = 30s, 10 sleeps) = 481.5s, so 600s admits one fully
# degraded unit plus margin but not a long run of them. The check runs BEFORE each tradable
# (instrument, frequency) unit and, once exceeded, the WHOLE instrument is skipped (bars already
# seeded for its other frequencies are dropped). A unit already in flight may finish: the
# worst-case startup is this budget plus one such unit (~8 min).
VENUE_WARMUP_DEADLINE_SECONDS: Final[float] = 600.0

# How many links of a ``WarmupSeedError``'s cause chain ``seed_history`` inspects
# when deciding whether the failure earns its single direct-fetch retry. Venue
# clients wrap transport faults (``RuntimeError(...) from exc``) one or two deep.
SEED_HISTORY_RETRY_CAUSE_CHAIN_MAX_DEPTH: Final[int] = 8

# Maximum attempts (including the first) for one fail-closed
# ``historical_fetcher.fetch_bars`` reconciliation window before the existing
# fail-closed path is taken. Retry-eligible outcomes are a transport
# exception AND a structurally valid response that still leaves a complete
# bucket unreconciled; a structurally invalid response is deterministic and
# is never retried.
RECONCILE_GAP_FETCH_MAX_ATTEMPTS: Final[int] = 3
# Linear backoff base: sleep ``RECONCILE_GAP_FETCH_BACKOFF_SECONDS * attempt``
# seconds between attempts (attempt 1 -> 1.0s, attempt 2 -> 2.0s; worst case
# adds 3.0s to a reconnect across the 3-attempt budget). Fixed linear backoff,
# no jitter: a single-process, non-concurrent retry with no thundering-herd
# risk. Three seconds is comfortably longer than the exchange-side indexing
# lag this budget exists for, and comfortably shorter
# than the reconnect watchdog it runs inside.
RECONCILE_GAP_FETCH_BACKOFF_SECONDS: Final[float] = 1.0

# How long past a direction contract's expiry the poller waits before its first
# venue fetch. Gamma posts a resolution roughly a minute after expiry; 5 minutes
# is comfortably past that, so the first fetch usually lands on a resolution
# that exists rather than on a market the venue has not settled yet.
VENUE_RESOLUTION_FETCH_DELAY_SECONDS: Final[int] = 300
# An ABSENT read is retried once the contract's age past expiry has grown by
# this factor (300s -> 600s -> 1200s -> 2400s), and every
# EVENT_RESOLUTION_ABSENT_RETRY_SECONDS once that step would reach
# DIRECTION_SETTLEMENT_STUCK_ALERT_SECONDS: a held position is never given up on.
VENUE_RESOLUTION_ABSENT_RETRY_BACKOFF_FACTOR: Final[int] = 2
# Timer cadence for the poller thread — deliberately distinct from the venue
# cadence above: the tick is a cheap in-memory scan plus one store read per
# pending contract, and only contracts whose next scheduled fetch is due ever
# reach the network. 60s bounds settlement latency to about a
# minute past the fetch delay without polling the venue any more often.
VENUE_RESOLUTION_POLL_INTERVAL_SECONDS: Final[int] = 60
# Cadence of the ``engine_heartbeat`` log line: low enough not to flood the tail, high enough
# that a quiet or stuck engine is visible within a minute.
ENGINE_HEARTBEAT_INTERVAL_SECONDS: Final[int] = 60
# Cadence of the ``engine_resource_usage`` log line (peak RSS, CPU seconds) used to right-size
# per-engine memory and CPU limits; five minutes is plenty for a high-water mark and a counter.
ENGINE_RESOURCE_USAGE_INTERVAL_SECONDS: Final[int] = 300
# ``sys.platform`` of macOS, where ``ru_maxrss`` is bytes rather than KiB.
MACOS_PLATFORM: Final[str] = "darwin"
RU_MAXRSS_LINUX_UNIT_BYTES: Final[int] = 1024
# Age past expiry at which a still-unsettled direction contract is a genuine
# operator problem rather than normal venue lag: one hour is ~12x the fetch
# delay, so anything past it has survived every growing retry above. Alerted
# at most once per contract per process — an unthrottled per-tick warning on one
# stuck contract produced 78,000+ log lines over two days in production.
DIRECTION_SETTLEMENT_STUCK_ALERT_SECONDS: Final[int] = 3600
# A generic Polymarket event resolves through UMA, whose challenge
# window alone is ~2h and a dispute takes days, so ABSENT past its endDate is
# normal for far longer than a direction contract. The poller re-fetches it at
# this fixed cadence and never stops.
EVENT_RESOLUTION_ABSENT_RETRY_SECONDS: Final[int] = 900
# Age past endDate at which a still-unresolved held event is alerted once:
# a day comfortably clears an undisputed UMA proposal, so past it the market is
# in dispute or never closed, and the operator should know the position is open.
EVENT_SETTLEMENT_STUCK_ALERT_SECONDS: Final[int] = 86400

# Marker for the removal of the realtime-only RiskManager: backtest, paper and live
# run one gate set. Logged once per engine launch and stamped on every engine
# meta built after it, so a pre-change live engine is never auto-relaunched.
RISK_MANAGER_RETIREMENT_POLICY_ID: Final[str] = "ADR-445"

# The NBA feed polls the venue tape and the venue publishes a trade seconds after it happened: its
# buckets stay open poll + lag budget past their end, or the late trades are rejected and the bar
# volume is a poll-phase-dependent fraction of the bucket volume. The
# poll is the fastest declared bar cadence, at most
# the default below (rivus.entry.workers.batch.crypto_market_data_clients._nba_feed_settings; an
# override may only
# be faster).
LIVE_NBA_INSTRUMENT_PREFIX: Final[str] = "polymarket_nba:"
LIVE_NBA_DEFAULT_POLL_SECONDS: Final[int] = 30
LIVE_NBA_FEED_LAG_BUDGET_SECONDS: Final[int] = 15

# SO-13: skipped-unit ids come from venue/follower data; bound them before they reach logs or
# status.json.
RUNTIME_SKIPPED_UNIT_ID_MAX_CHARS: Final[int] = 128

# A followed market with no book quote and no bar for this long, or an engine
# that evaluates the strategy this many times in a row with no intent while any followed market
# is unpriced, raises the (observational) unpriced-market alarm. User ruling.
UNPRICED_MARKET_STALL_SECONDS: Final[float] = 300.0
UNPRICED_ZERO_INTENT_TICKS: Final[int] = 10
# Appended to a market's status-unit id so a stall never overwrites that market's route-failure
# unit.
UNPRICED_UNIT_ID_SUFFIX: Final[str] = ":unpriced"
# Status-unit id of the zero-intent alarm (a market id is never this literal).
UNPRICED_ZERO_INTENT_UNIT_ID: Final[str] = "zero_intent_while_unpriced"


# CWD-relative state folder, <cwd>/data/state/<strategy_name>, of a live engine run by hand, without
# an engine id. A dispatched engine keeps its state per engine id (``live_state_dir``).
LIVE_STATE_DIR: Final[str] = "data/state"

# Trade-intent outbox routing identity. The single definition of
# both strings — every caller that stamps or detects outbox routing (deploy-time
# ``_ensure_deploy_variant``, the read-path ``get_trade_intents``, the static
# ``_execution_profile`` these outbox MCP tools advertise) must agree on the
# exact values or a strategy's routing could be set with one spelling and
# checked with another.
EXECUTION_OWNER_USER_AGENT: Final[str] = "user_agent"
SIGNAL_DELIVERY_MCP_PULL: Final[str] = "mcp_pull"
