"""Constants for the shared bar stream."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Final, Mapping

# Objects live under {prefix}/{stream slug}/{frequency}/...
SHARED_BAR_KEY_PREFIX: Final[str] = "shared_bars/v1"

# Bump when BarDataProducer's fold changes what a sealed bar contains; a consumer
# built for a different value refuses the stream rather than mix two folds.
BAR_FOLD_VERSION: Final[int] = 1
# A bar the vendor already sealed (no trade fold). Never equal to BAR_FOLD_VERSION.
VENDOR_FETCH_FOLD_VERSION: Final[int] = 2

# A watermark older than this is a dead producer. Six missed heartbeats.
HEARTBEAT_INTERVAL_SECONDS: Final[float] = 5.0
STALE_HEARTBEAT_SECONDS: Final[float] = 30.0
MAX_HEARTBEAT_FUTURE_SKEW_SECONDS: Final[float] = 5.0
# vwap is a float quotient; allow rounding error past the bar's high/low, nothing more.
VWAP_RANGE_RELATIVE_TOLERANCE: Final[float] = 1e-9
CONSUMER_POLL_INTERVAL_SECONDS: Final[float] = 1.0
# In-process rejoin after a stale heartbeat or producer takeover: bounded, then it fails loudly.
MAX_REJOIN_ATTEMPTS: Final[int] = 5
REJOIN_RETRY_SECONDS: Final[float] = 20.0
# Across outages: more rejoins than this inside the window end the engine with the last cause.
MAX_REJOINS_PER_WINDOW: Final[int] = 3
REJOIN_WINDOW_SECONDS: Final[float] = 3600.0
# The relay serves one resubscribe per child rejoin ATTEMPT, so its cap is the child's episode cap
# times the attempts of one episode: a lower cap ends the relay inside an episode the child allows.
MAX_RELAY_RESUBSCRIBES_PER_WINDOW: Final[int] = MAX_REJOINS_PER_WINDOW * MAX_REJOIN_ATTEMPTS

# Stamped as the provider on already-published bars: renaming it is a data change.
PRODUCER_PROVIDER_NAME: Final[str] = "shared_bar_store"

# Bar stream. Bar and retired entries of a stream share one subject
# ``bars.<feed>.<frequency>.<instrument>``; watermarks sit on their own root so no
# instrument name can collide with one: ``barwm.<feed>.<frequency>.<shard>``.
BAR_SUBJECT_ROOT: Final[str] = "bars"
WATERMARK_SUBJECT_ROOT: Final[str] = "barwm"
# Digest size of the stable shard hash (R12). 8 bytes keeps modulo bias negligible.
SHARD_HASH_DIGEST_BYTES: Final[int] = 8
CONNECT_WAIT_SECONDS: Final[float] = 1.0
CONNECT_DRAIN_ATTEMPTS: Final[int] = 5

# NATS connection (nats_connect.py). Reconnect is always bounded: nats-py reads -1
# as "forever", which would hide a dead broker behind an endless retry loop.
NATS_PLAINTEXT_URL_SCHEME: Final[str] = "nats://"
NATS_TLS_URL_SCHEME: Final[str] = "tls://"
NATS_DRAIN_TIMEOUT_SECONDS: Final[int] = 10
NATS_CLIENT_NAME: Final[str] = "rivus-shared-bars"
NATS_INBOX_ROOT: Final[str] = "_INBOX"
# 128 random bits per connection: a connection's reply subjects are not derivable from the user.
NATS_INBOX_TOKEN_BYTES: Final[int] = 16

MAX_STREAM_ENTRY_BYTES: Final[int] = 65_536
MAX_DECIMAL_ADJUSTED_EXPONENT: Final[int] = 30
MAX_DECIMAL_DIGITS: Final[int] = 40
MIN_ENTRY_YEAR: Final[int] = 2000
MAX_ENTRY_YEAR: Final[int] = 2200
# The earliest time a stream entry may carry: the "nothing sealed, never seen alive" stamp of a
# watermark that only claims its subject.
NO_WATERMARK_TIME: Final[datetime] = datetime(MIN_ENTRY_YEAR, 1, 1, tzinfo=timezone.utc)

# NATS subscriber (nats_bar_stream_subscriber.py).
NATS_FETCH_BATCH: Final[int] = 256
NATS_OPEN_TIMEOUT_SECONDS: Final[float] = 30.0
# Longest encoded subject token (an instrument id or feed); NATS caps a whole subject far higher.
MAX_SUBJECT_TOKEN_LENGTH: Final[int] = 256
NATS_RUN_SLACK_SECONDS: Final[float] = 5.0
# Longest a subscription waits for retained history to arrive after open (see NatsFeedReader).
NATS_CATCH_UP_SECONDS: Final[float] = 10.0
# A timed-out read whose slot says it delivered more than the reader received gets one more read of
# this length (a message in flight to the reader lands in it) before it is another reader's pull.
NATS_EXCLUSIVE_RECHECK_SECONDS: Final[float] = 0.25
# nats-py rejects a fetch timeout of zero or less; a zero wait polls for this long instead.
NATS_MIN_FETCH_SECONDS: Final[float] = 0.01

# The client accounts' secrets: logical ``rivus/{env}/nats_producer_<feed>`` (the loader
# maps it to ``rivus-<env>-nats-producer-<feed>``, one producer secret per feed) or
# ``nats_consumer``, or that mapped name itself. The server-side
# accounts (admin, route, system) are never a client's to read.
NATS_PASSWORD_SECRET_NAME_PATTERN: Final[str] = (
    r"rivus/(\{env\}|[a-z0-9]+)/nats_(producer(_[a-z0-9]+)+|consumer)"
    r"|rivus-[a-z0-9]+-nats-(producer(-[a-z0-9]+)+|consumer)"
)

# Secret custody: any secret name that, lower-cased with `/` and `_` read as `-`, contains this
# is a NATS credential (client password, TLS CA or key, server-side account). The secrets
# loader refuses it to every caller but the modules in NATS_SECRET_READER_MODULES.
NATS_SECRET_NAME_GUARD_PATTERN: Final[str] = r"nats-"
NATS_SECRET_READER_MODULES: Final[frozenset[str]] = frozenset(
    {
        "rivus.application.market_data.bar_stream.nats_connect",
        "rivus.application.market_data.bar_stream.nats_consumer_subscriber_factory",
        "rivus.application.market_data.bar_stream.nats_producer_connection",
    }
)

# Bar stream producer host (rivus.entry.workers.bar_producer): the feeds it may host, the
# frequencies it produces for each, and the secrets it reads. Each feed has its own producer account
# password; the producer CA has its own name because it lives apart from the consumers' copy.
BAR_PRODUCER_FEEDS: Final[tuple[str, ...]] = ("okx_perp",)
# Every instrument the host declares carries every one of these: TickBarProducer.add_instrument
# accepts only frequencies the shard already publishes a watermark for, and reconcile_universe
# refuses an engine's frequency outside the set, so the engine fails at launch rather than waiting
# the claim wait out. The set is what OKX paper engines request: the RivusConfig default (1m, 5m),
# the btc_eth_dispersion_pair family (15m) and the engine-launch default and the BTC/pyramid
# strategies' primary (1h).
BAR_FEED_PRODUCED_FREQUENCIES: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {"okx_perp": ("1m", "5m", "15m", "1h")}
)
NATS_PRODUCER_USER_TEMPLATE: Final[str] = "producer_{feed}"
NATS_PRODUCER_PASSWORD_SECRET_TEMPLATE: Final[str] = "rivus/{env}/nats_producer_{feed}"
NATS_PRODUCER_TLS_CA_SECRET_TEMPLATE: Final[str] = "rivus-{env}-nats-tls-ca-producer"
# The producer's ONE database login: heartbeat write and desired-universe read, kept apart from the
# admin DSN.
BAR_PRODUCER_DSN_SECRET: Final[str] = "rivus/{env}/bar_heartbeat_dsn"
# Bounded like the consumer (the connect deadline is 6 * 1 * 7 = 42 s for the single node).
NATS_PRODUCER_CONNECT_TIMEOUT_SECONDS: Final[int] = 5
NATS_PRODUCER_MAX_RECONNECT_ATTEMPTS: Final[int] = 5
NATS_PRODUCER_RECONNECT_WAIT_SECONDS: Final[int] = 2

# NATS publisher (nats_bar_stream_publisher.py).
NATS_PUBLISH_TIMEOUT_SECONDS: Final[float] = 10.0
NATS_EXPECTED_LAST_SUBJECT_SEQUENCE_HEADER: Final[str] = "Nats-Expected-Last-Subject-Sequence"
# JetStream err_code for "wrong last sequence": the subject moved past the writer's token.
NATS_ERR_WRONG_LAST_SEQUENCE: Final[int] = 10071
NATS_DIRECT_GET_SUFFIX: Final[str] = "DIRECT.GET"
NATS_HEADER_SUBJECT: Final[str] = "Nats-Subject"
NATS_HEADER_SEQUENCE: Final[str] = "Nats-Sequence"
NATS_STATUS_HEADER: Final[str] = "Status"
NATS_STATUS_NOT_FOUND: Final[str] = "404"
# The payload does not carry the position (the broker supplies it); ``StreamEntry`` only needs a
# positive placeholder to be built for encoding.
UNASSIGNED_STREAM_SEQ: Final[int] = 1
# The broker's text for err_code 10071 names the subject's actual last sequence.
NATS_WRONG_LAST_SEQUENCE_PATTERN: Final[str] = r"wrong last sequence: (\d+)"

# Bar stream consumer endpoint. Consumers send no password (the server's ``no_auth_user`` is the
# read-only consumer account); the address and CA are the deployment's own.
NATS_STREAM_NAME_PREFIX: Final[str] = "BARS_"
# The prefix under which the CONS account sees the BARS JetStream API (infra README).
NATS_CONSUMER_API_PREFIX: Final[str] = "JS.BARS.API"
# A JetStream API prefix is dot-separated literal tokens: no wildcard, blank token or whitespace.
NATS_API_PREFIX_PATTERN: Final[str] = r"\$?[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*"
# Bounded like the producer: the connect deadline is (attempts + 1) * servers * (timeout + wait),
# 6 * 1 * 7 = 42 s for the single node, so a dead broker fails the launch within a minute.
NATS_CONSUMER_CONNECT_TIMEOUT_SECONDS: Final[int] = 5
NATS_CONSUMER_MAX_RECONNECT_ATTEMPTS: Final[int] = 5
NATS_CONSUMER_RECONNECT_WAIT_SECONDS: Final[int] = 2

# Parent-staged socketpair (bar_stream_frame_codec.py). The sandboxed child inherits ONE
# already-connected unix stream socket end; its number is the only thing in the child env. A fd
# number is not a credential: it names nothing another process can open.
BAR_STREAM_FD_ENV: Final[str] = "RIVUS_BAR_STREAM_FD"
# One cap for both directions: a request or a status table lists thousands of streams at ~100
# bytes each; an entry frame is MAX_STREAM_ENTRY_BYTES plus its subject and position.
BAR_STREAM_MAX_FRAME_BYTES: Final[int] = 4_194_304
BAR_STREAM_ENTRY_SEQ_BYTES: Final[int] = 8
BAR_STREAM_ENTRY_SUBJECT_LENGTH_BYTES: Final[int] = 2
# Most entries one ``next_entries`` call hands back, so a flooded pipe cannot starve the engine
# loop.
BAR_STREAM_MAX_ENTRIES_PER_READ: Final[int] = 256

# Hostile-peer bounds (security review of slice 2): the parent reads the child's REQUEST with the
# same helpers. A whole frame must arrive within the deadline of its first byte (a drip of one
# byte per receive timeout cannot hold the reader), a write that the peer does not drain fails,
# and a request is bounded in streams and token length before anything is subscribed.
BAR_STREAM_FRAME_DEADLINE_SECONDS: Final[float] = 10.0
BAR_STREAM_WRITE_TIMEOUT_SECONDS: Final[float] = 10.0
BAR_STREAM_MAX_REQUEST_STREAMS: Final[int] = 20_000
# The parent's failure text is shown to the untrusted child, so it is short by construction.
BAR_STREAM_MAX_FAILURE_CHARS: Final[int] = 256
# Descriptors 0-2 are stdio, never the pipe.
BAR_STREAM_MIN_FD: Final[int] = 3
BAR_STREAM_MAX_FD_DIGITS: Final[int] = 9

# The parent relay (bar_stream_relay.py). The consumer endpoint is the production
# broker's, so the relay serves only a process whose RIVUS_ENV is exactly this.
BAR_STREAM_RELAY_ENVIRONMENT: Final[str] = "prod"
# The relay is built before the child is spawned, and the child sends its REQUEST only after its
# cold start: interpreter and imports, config, strategy build and the history seed that fixes the
# join point (BarStreamDataClient.connect). This is that whole budget, not a liveness probe: a child
# that dies earlier closes its end and the relay sees EOF at once.
BAR_STREAM_RELAY_REQUEST_WAIT_SECONDS: Final[float] = 600.0
# One subscription read per loop turn. Held under NATS_RUN_SLACK_SECONDS so a quiet turn still
# checks the child's pipe promptly; while history is in flight the subscription itself waits its
# own catch-up bound (NATS_CATCH_UP_SECONDS per feed), the same bound the child sizes its wait from.
BAR_STREAM_RELAY_POLL_SECONDS: Final[float] = 0.5
BAR_STREAM_RELAY_CLOSE_JOIN_SECONDS: Final[float] = 15.0
# Replay window (hardening of slice 3): the oldest start the relay passes on from a child. It is the
# stream's configured max age (7 days; a test pins it to the deployment's setting), since the
# broker holds nothing older. A start before it is clamped to it; a start after the parent's clock
# plus this skew cannot be a bar start and is refused.
BAR_STREAM_REPLAY_RETENTION: Final[timedelta] = timedelta(days=7)
BAR_STREAM_REPLAY_FUTURE_SKEW: Final[timedelta] = timedelta(seconds=5)
# Error text from a child-influenced failure is cut to this before it reaches the parent's log.
BAR_STREAM_RELAY_LOG_ERROR_CHARS: Final[int] = 200
# The name prefix of the admin-created durable pull slots (nats_streams.sh).
NATS_CONSUMER_NAME_PREFIX: Final[str] = "bars-c-"
# Durable pull slots the admin creates per stream: bars-c-0 .. bars-c-<N-1> (nats_streams.sh;
# Terraform nats_bar_log_consumer_slots has the same default, a test pins both).
NATS_CONSUMER_SLOTS: Final[int] = 16

# The broker is a single node; the deployment's endpoint lists exactly this many servers.
NATS_CONSUMER_SERVER_COUNT: Final[int] = 1

# How long the child waits for the parent's STATUSES after sending its REQUEST.
# The parent connects first (bounded like the producer, see above) and then opens the
# subscription, so the child's wait covers both worst cases plus the relay slack; a slower broker
# makes the parent's FAILURE frame arrive first or, at the very latest, the child fail loudly.
NATS_CONSUMER_CONNECT_DEADLINE_SECONDS: Final[int] = (
    (NATS_CONSUMER_MAX_RECONNECT_ATTEMPTS + 1)
    * NATS_CONSUMER_SERVER_COUNT
    * (NATS_CONSUMER_CONNECT_TIMEOUT_SECONDS + NATS_CONSUMER_RECONNECT_WAIT_SECONDS)
)
# The parent (ClaimWaitingSubscriber) waits this long for the producer to beat and claim
# the engine's streams, re-checking every poll. The last check starts at most at the deadline and
# is itself one broker open, so the parent's worst case after connecting is the deadline plus
# NATS_OPEN_TIMEOUT_SECONDS; the child's wait below adds this on top of the connect bound.
BAR_STREAM_CLAIM_WAIT_SECONDS: Final[float] = 60.0
BAR_STREAM_CLAIM_POLL_SECONDS: Final[float] = 5.0
# Each check first reads the universe record, the engine's exclusions and (until joined) its feed's
# heartbeat: three fresh Postgres connections, each bounded by its 5 s connect timeout. The last
# check pays this before its open.
BAR_STREAM_CLAIM_ADMISSION_READ_SECONDS: Final[float] = 15.0
BAR_STREAM_OPEN_WAIT_SECONDS: Final[float] = (
    NATS_CONSUMER_CONNECT_DEADLINE_SECONDS
    + BAR_STREAM_CLAIM_WAIT_SECONDS
    + BAR_STREAM_CLAIM_ADMISSION_READ_SECONDS
    + NATS_OPEN_TIMEOUT_SECONDS
    + NATS_RUN_SLACK_SECONDS
)

# Longest silence a ConnectionFeedHealth may be configured to tolerate: beyond it
# the "alive" claim outlives any plausible venue heartbeat, so the configuration is refused.
MAX_CONNECTION_SILENCE_SECONDS: Final[float] = 300.0
# The receive thread stamps a frame after the producer thread took its ``now``: a frame this far
# ahead of ``now`` is that race, not a skewed clock, and still proves the connection lives.
FRAME_CLOCK_RACE_SECONDS: Final[float] = 1.0
