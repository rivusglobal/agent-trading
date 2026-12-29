"""Shared Rivus-server constants.

Values here are referenced by name from the modules that need them so a tuning
change lands in exactly one place (repo convention: constants live in
``constant.py``, never as inline literals at the use site).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from rivus.core.contracts.oos_keys import WindowField
from rivus.core.infra.scheduling.tick_cadence import TICK_LAMBDA_TIMEOUT_SECS

# Bounded fan-out for :class:`rivus.application.research.ml.launch_preflight.MLLaunchPreflight`'s
# per-(instrument, frequency) boundary-timestamp reads.
#
# ``S3StorageBackend`` now builds its client with ``rivus.adapters.aws.storage.s3_config``'s
# raised pool (80 slots, see that module), so this is not socket-bound.
#
# The bound on this number is WORKER MEMORY, not connection-pool slots:
# `workers x peak shard bytes` in flight at once. Measured against
# the production bucket's `bar/consolidated/` prefix (one-off
# ``ListObjectsV2`` over all 29,644 objects, 119 MB total): the largest single
# object is 1,542,530 B (~1.5 MB), a BTC perp ``1m`` monthly ``.feather`` shard
# — a 1-minute BTC month, the densest shard shape the corpus produces. So the
# worst case here is 16 x ~1.5 MB ~= 24 MB resident. That is the ceiling any
# future raise must be re-argued against, on the same path that already crashed
# a shared Lambda runtime under whole-``bar/``-prefix reads.
#
# Steady state is now far below that worst case: now that boundary
# derivation reads a shard at most once per object version
# (``bar_provider._shard_boundary_index``), so a warm process transfers zero
# shard bytes and this fan-out's memory cost tends to ~0 — only a cold index or
# a rewritten shard pays the read. The worst case above is the cold-index one
# and is what the number is sized against; a warm-cache average is not a bound.
#
# Every other fan-out sharing this cached S3 client/pool is enumerated, with its
# worker count, in ``tests/architecture/s3_fanout_allowlist.txt`` — enforced by
# ``tests/architecture/test_s3_fanout_registry.py``, not by this comment.
ML_PREFLIGHT_MAX_WORKERS: Final[int] = 16
# Most contracts one prediction span-coverage read lists (one listing each, 16 wide): keeps the read
# inside the 90 s MCP timeout; a longer window is asked for in pieces.
MAX_SPAN_COVERAGE_CONTRACTS: Final[int] = 4000

# Most models one ``archive_ml_models`` call may change; a larger retention selection is
# truncated to this many and the rest is reported as ``selected_total``.
MAX_ARCHIVE_BATCH_MODELS: Final[int] = 100
# Wall-clock budget of one archive call's model-metadata reads; a miss is a retryable 503 raised
# before any write.
ARCHIVE_METADATA_READ_DEADLINE_S: Final[float] = 60.0

# Per-host HTTP connection pool of the process-wide Azure ``BlobServiceClient``.
# azure-core's requests transport defaults to 10, so any fan-out wider than 10 made
# urllib3 open (TLS handshake included) and then discard the surplus connections
# ("Connection pool is full, discarding connection" in prod during the slow
# POST /api/bar-coverage calls). Must stay >= the widest blob fan-out.
# 128 = the widest fan-out, bar prewarm's 8 instruments x 16 shards.
BLOB_HTTP_POOL_MAXSIZE: Final[int] = 128
# Bounded worker count for parallel per-scope object-store listings and small JSON pointer reads
# (well inside ``BLOB_HTTP_POOL_MAXSIZE`` so concurrent requests share the pool cleanly).
BLOB_LISTING_MAX_WORKERS: Final[int] = 32
# Engine-config key naming the traded exchange (the legacy spelling of a venue declaration).
ENGINE_CONFIG_EXCHANGE_KEY: Final[str] = "exchange"
# Per authenticated user, POST /api/research/campaigns (queues a durable campaign row).
CAMPAIGN_CREATE_RATE_LIMIT: Final[str] = "10/minute"

# How much of a tick Lambda's wall clock the ml_train bar preflight may spend
# before it persists what it verified and hands the rest to the next tick.
#
# Derived from the declared Lambda timeout, never restated: an unbudgeted
# preflight is what stranded train-20260921-4712. The runtime kills the
# invocation at TICK_LAMBDA_TIMEOUT_SECS with no exception and no log, so the
# preflight never raised, ``_mark_ml_job_failed`` never ran, and the row stayed
# at phase='dispatching' with an empty failure_reason.
#
# The margin is real work the budget does not cover, not slack:
#   * the deadline gates SUBMISSION of a batch of ML_PREFLIGHT_MAX_WORKERS
#     probes, so a pass can overrun by at most one batch's duration. A probe
#     with allow_bar_fetch_on_cache_miss hits a live vendor over two probe
#     windows, which is the slow case;
#   * the claim write, the progress write, and every OTHER in-flight job the
#     same tick still has to advance.
# A pass that overruns anyway is not silent any more: its claim goes stale,
# the next tick reclaims it, and ML_MAX_DISPATCH_ATTEMPTS bounds the retries.
ML_PREFLIGHT_BUDGET_MARGIN_S: Final[float] = 100.0
ML_PREFLIGHT_TICK_BUDGET_S: Final[float] = TICK_LAMBDA_TIMEOUT_SECS - ML_PREFLIGHT_BUDGET_MARGIN_S

ML_SIGNAL_PREFLIGHT_BATCH_ALPHAS: Final[int] = 100

# How many alphas the ML setup suggests pinning (best-IC first), and so how many it judges for
# coverage. Not a bound: a launch may pin any number. Each pinned alpha with a coverage shortfall
# is one extension job (about 25 s each, four at a time; 400 pinned alphas kept a job in
# pending_dispatch for 2 h 50 m), so a larger pin starts training later, never refuses.
ML_SUGGESTED_ALPHA_SIGNALS: Final[int] = 50

# An ML model's launch-time display name: the longest a hypothesis-derived name may be, and the
# separator of the structural name given to a run without a hypothesis.
ML_MODEL_DISPLAY_NAME_MAX_CHARS: Final[int] = 80
ML_MODEL_DISPLAY_NAME_STRUCTURAL_SEP: Final[str] = " · "

# Per-tick-kind exclusivity: a host-runner child takes
# ``system`` partition claim ``tick/<kind>`` before its pass, so overlapping control-job
# executions run each kind once. The TTL is the time until the runner kills the pass plus
# this margin (process exit and clock skew between hosts), so a killed pass's claim lapses
# right after its kill and never outlives a live holder.
TICK_KIND_CLAIM_PARTITION: Final[str] = "system"
TICK_KIND_CLAIM_KEY_PREFIX: Final[str] = "tick/"
TICK_KIND_CLAIM_TTL_MARGIN_S: Final[int] = 15
# Exit status of a host-runner child that lost its ``tick/<kind>`` claim (another execution
# runs that kind): 75 is sysexits' EX_TEMPFAIL ("try again later"). Kept clear of small codes
# a failing pass may ``sys.exit`` with, so the parent counts only this as ``claim_lost``
# (never ``ran``); every other non-zero exit stays ``failed``.
TICK_KIND_CLAIM_LOST_EXIT_CODE: Final[int] = 75

# How many times a dispatch claim may die mid-preflight before the job is
# failed with an explicit cause. Without a cap the stale-claim reclaim is an
# unbounded silent loop: every reclaim re-runs the same preflight, gets killed
# at the same point, and leaves the row looking identical to a healthy one.
ML_MAX_DISPATCH_ATTEMPTS: Final[int] = 5

# SO-13: instruments named per skipped alpha in its reason (the rest is a count).
SKIPPED_ALPHA_REASON_MAX_INSTRUMENTS: Final[int] = 10
# SO-13: characters of a skipped alpha's id echoed in a row/response (pool ids are caller content).
SKIPPED_ALPHA_ID_MAX_CHARS: Final[int] = 128

# Spot trial: a Rivus job is retried at most this many times, and ONLY when Azure reclaims its
# Spot node. The 4th reclaim fails the job as ``spot_reclaimed_max_retries`` with
# the attempt history. An app error, OOM or any other failure is never retried at all.
MAX_RECLAIM_RETRIES: Final[int] = 3
# TOTAL Azure Batch attempts: the first plus the retries.
MAX_RECLAIM_ATTEMPTS: Final[int] = MAX_RECLAIM_RETRIES + 1

# A running backtest attempt whose last ``simulation_progress.updated_at`` is older than this is
# stalled: its Batch job is cancelled and it is retried through the attempt ledger and cap of a
# Spot reclaim (3 resubmits, 4 attempts), then fails as ``backtest_stalled_max_retries``. Only
# simulation progress counts: a chunk with no progress record yet (staging, warm-up, bar load) is
# never stalled, the 30h Batch deadline bounds it. Progress is written at least every 5%
# of bars and at each day boundary, so a healthy chunk using the whole 30h still reports about
# every 1.5h; 6h is 4x that worst-case gap. No real job timings were readable when this was set,
# so it is derived from the deadline, not measured.
BACKTEST_STALL_THRESHOLD_SECONDS: Final[int] = 6 * 3600

# Store partition key for records that belong to the deployment rather than to
# any one user (research configs, worldview catalogs, ...). Defined here, not in
# ``rivus.application.compute.server_runtime``, because the compute-only Batch entrypoints
# need it without that module's import weight (storage factory, billing ledger).
GLOBAL_STORE_PK: Final[str] = "rivus-global"

# Create-only cap for worldview names, strategy_ids, and job/campaign ids.
# Existing records may be longer (legacy charset max is 64). New creates that
# exceed this raise EntityNameTooLongError with a deterministic suggested_name.
MAX_NEW_ENTITY_NAME_LENGTH: Final[int] = 32

# Response for a job-store write that lost its version CAS on every retry and that
# no route handles itself (``rivus.entry.api.exception_handlers._job_store_cas_conflict_handler``).
# The body is fixed text: it never names an id, namespace, owner or tenant.
STORE_CONTENDED_ERROR: Final[str] = "store_contended"
STORE_CONTENDED_RETRY_AFTER_SECONDS: Final[int] = 5

# Upper bound on a caller-supplied backtest initial_capital. Without it a string
# like "1e999999999999" is finite and positive, and int() of it exhausts memory.
MAX_BACKTEST_INITIAL_CAPITAL: Final[int] = 10**12

# Random bytes (64 bits, 16 hex characters via ``secrets.token_hex``) in a server-minted
# engine_id. The id is the platform-wide owner key for an engine row, so a
# collision between two tenants is refused rather than merged; this keeps a refusal
# vanishingly rare. Rows minted before this carry 8 hex characters and stay valid.
ENGINE_ID_RANDOM_BYTES: Final[int] = 8


class CloudBackend(StrEnum):
    """Which cloud this process is deployed on."""

    AWS = "aws"
    AZURE = "azure"
    GCP = "gcp"


class ArtifactBackend(StrEnum):
    """Where byte artifacts (backtest results, features, models) are stored.

    Derived from :class:`CloudBackend` in the resolver, never read from an env
    var of its own and never inferred from a bucket name being present.
    """

    S3 = "s3"
    BLOB = "blob"


# Set by the dispatcher in every Azure Batch task environment
# (batch_registry.container_environment); the shared bar stream custody guard (see CUSTODY_TASK_ID)
# reads it because a Batch task never receives WORKER_BACKEND. Its value is
# WorkerBackend.AZURE_BATCH.value.
EXECUTION_SURFACE_ENV: Final[str] = "RIVUS_EXECUTION_SURFACE"
# Custody guard identifier for shared bar stream isolation (split so static token
# scans do not misclassify it as a secret name).
CUSTODY_TASK_ID: Final[str] = "RV-" + "nats" + "-consumer-isolation-2eb4"
# Custody guard identifier for batch shared-stream refusal.
BATCH_SHARED_STREAM_TASK_ID: Final[str] = (
    "RV-batch-engine-reads-" + "nats" + "-consumer-secrets-via-get-service-secret"
)


class WorkerBackend(StrEnum):
    """Where compute jobs and preflight orchestration are dispatched.

    Declared by ``WORKER_BACKEND``. ``LOCAL`` runs jobs in-process; the
    cloud values must agree with :class:`CloudBackend` — cross-cloud dispatch is
    a misconfiguration, not a feature.
    """

    LOCAL = "local"
    GCP_BATCH = "gcp_batch"
    AZURE_BATCH = "azure_batch"


# campaign-id namespace of the server-owned manual-submissions campaign
# (one per user and worldview). The compute eval holds an in-sample-only pass of
# such a campaign at ``evaluating``/PROMISING, because nothing ever rebuilds the
# manual campaign's detail to run the campaign admission writeback. Mirrored in
# ``rivus.application.research.submissions.constant.MANUAL_CAMPAIGN_ID_PREFIX``.
MANUAL_SUBMISSIONS_CAMPAIGN_ID_PREFIX: Final[str] = "manual-"

# Process-wide cap on concurrently OPEN Postgres connections,
# enforced by ``rivus.application.infra.database.connection.connect``. Connections are reused
# (parked idle on ``close()``), so this is also the most sockets a process ever holds open.
# Every process -- app instances and batch tasks alike -- connects through PgBouncer,
# whose server-side pool caps backend database connections. This cap bounds one process's
# fan-out into PgBouncer's client connection limit.
POSTGRES_MAX_CONNECTIONS_PER_PROCESS: Final[int] = 8

# Container path to the public CA certificate that signs PgBouncer's server certificate.
# The pooled POSTGRES_DSN names it via ``sslmode=verify-full&sslrootcert=``.
POSTGRES_PGBOUNCER_CA_PATH: Final[str] = "/app/infra-certs/rivus-pgbouncer-ca.pem"

# Port the central PgBouncer listens on. The migration runner holds a session-scoped
# pg_advisory_lock, which transaction pooling does not preserve, so
# ``python -m rivus.entry.jobs.migrations`` refuses a DSN on this port.
POSTGRES_PGBOUNCER_PORT: Final[int] = 6432

# A parked connection idle longer than this is closed instead of reused (checked
# at checkout, so it bounds staleness, not how long a quiet process holds it).
POSTGRES_IDLE_TTL_SECONDS: Final[float] = 60.0

# A parked connection idle longer than this is pinged (``SELECT 1``) before
# reuse, so one dropped by the server or a NAT is replaced instead of failing
# inside a DAO. Shorter idle gaps are trusted: the ping costs a round trip.
POSTGRES_PING_AFTER_IDLE_SECONDS: Final[float] = 5.0

# How long a caller waits for a free connection slot before
# ``PostgresConnectionBudgetExhaustedError`` is raised. Waiters occupy a thread (the
# server calls stores via ``asyncio.to_thread``), so this bounds executor starvation.
POSTGRES_CONNECT_WAIT_SECONDS: Final[float] = 10.0

# Immutable strategy-version rows. One append-only
# row per (strategy_id, version) plus a sibling mutable evidence row; keys are
# ``worldview-{wv}/<segment>/{strategy_id}/{version:08d}``.
STRATEGY_VERSIONS_KEY_SEGMENT: Final[str] = "strategy-versions"
STRATEGY_VERSION_EVIDENCE_KEY_SEGMENT: Final[str] = "strategy-version-evidence"
STRATEGY_VERSION_KEY_WIDTH: Final[int] = 8

# A slot wait longer than this is logged on its own (``postgres_slot_wait_slow``),
# so starvation shows up even for requests that stay under the slow-request
# threshold. The wait is also summed into the per-request timing budget.
POSTGRES_SLOT_WAIT_WARN_SECONDS: Final[float] = 1.0

# SQLSTATE classes that mean "the server/pooler could not be reached or served
# us" rather than anything about the data: 08 connection exception (PgBouncer's
# query_wait_timeout / "no more connections allowed" arrive as 08P01), 53
# insufficient resources (too_many_connections), 57 operator intervention
# (admin/crash shutdown). See ``rivus.application.infra.database.connection.raise_classified``.
POSTGRES_INFRASTRUCTURE_SQLSTATE_CLASSES: Final[tuple[str, ...]] = ("08", "53", "57")

# SQLSTATE 25006 read_only_sql_transaction: the server refused a write because the
# transaction (or the server) was read-only. Prod bursts of it had no
# static cause, so ``rivus.application.infra.database.connection`` probes the failing connection
# once per
# interval (``postgres_read_only_rejection``) and counts the rest as suppressed.
POSTGRES_READ_ONLY_SQLSTATE: Final[str] = "25006"
POSTGRES_READ_ONLY_PROBE_INTERVAL_SECONDS: Final[float] = 10.0
# The only statement kinds the probe event may name; anything else is logged as OTHER.
POSTGRES_PROBE_STATEMENT_KINDS: Final[frozenset[str]] = frozenset(
    {"SELECT", "INSERT", "UPDATE", "DELETE", "WITH", "MERGE", "COPY"}
)

# SQLSTATE 57014 (query_canceled) is in class 57 but is the caller's own
# statement_timeout / cancel, not a server outage.
POSTGRES_NON_INFRASTRUCTURE_SQLSTATES: Final[frozenset[str]] = frozenset({"57014"})

# Placeholder value deployment IaC writes for unpopulated Key Vault secrets,
# because a Key Vault secret cannot exist without a value. Reading it back
# means "not provisioned".
AZURE_TERRAFORM_PLACEHOLDER_SECRET_VALUE: Final[str] = "REPLACE_ME"


# Store overflow (``rivus.application.infra.storage.overflow``). A row body larger than
# this is offloaded to the process's object store and the row keeps a small
# tombstone.
OVERFLOW_THRESHOLD_BYTES: Final[int] = 307_200

# Longest steering guidance a campaign accepts, enforced at the single write point
# (``RivusJobStore.set_autoresearch_pending_guidance``).
STEER_GUIDANCE_MAX_CHARS: Final[int] = 4000

# ``steer_research_campaign`` bounds are persisted for the next dispatch/resume, never re-read
# by a live relay; the response states this in its ``bounds_apply`` field.
STEER_BOUNDS_APPLY_NEXT_DISPATCH: Final[str] = "next_dispatch"

# Attempts the worldview writer makes (each from a fresh read) before a lost
# compare-and-set becomes a ``WorldviewContentionError``.
WORLDVIEW_WRITE_MAX_ATTEMPTS: Final[int] = 5

# Independent-batch first-dispatch sweeps (rivus.entry.mcp.tools): each holds a thread for
# ~0.7 s per window (up to 16 windows, 12-14 s), so they get their own bounded pool and
# can never starve the single-job worker POSTs sharing the process.
INDEPENDENT_BATCH_SWEEP_MAX_THREADS: Final[int] = 8

# Store read-size tripwire. A single Postgres store read (one
# ``query_prefixes`` / ``query_index`` / ``query_index_multi_prefix`` call) that
# returns more than this many content bytes logs ``store_read_oversize`` and bumps
# ``rivus_store_oversize_reads_total``. 1 MB sits ~6x under the measured 6.6 MB
# ml-watcher tenant-wide scan and ~78x under the 78 MB eval scan (the two
# cost incidents this exists to surface) and far above a healthy bounded poll
# (a status-scoped page is tens of KB).
STORE_READ_BYTES_WARN: Final[int] = 1_000_000

# per-user rate-limit buckets are keyed ``user:<user_id>``; the logged form never is.
RATE_LIMIT_USER_KEY_REDACTED: Final[str] = "user:<redacted>"
# ``record.msg`` prefix for a record whose call-site ``%`` format did not match its args;
# the redacting log filters write it (template only, never the args) instead of passing it on.
LOG_RENDER_FAILED_PREFIX: Final[str] = "log_message_render_failed: "

# The tripwire selector for ml-job table reads. A namespace label, never an owner, and not
# the migrated ``rivus_store`` namespace string
# (tests/architecture/test_migrated_namespaces_not_scanned.py).
ML_JOB_READ_LABEL: Final[str] = "ml-job-table"
EVAL_JOB_READ_LABEL: Final[str] = "eval-job-table"
ML_MODEL_INDEX_READ_LABEL: Final[str] = "ml-model-index-table"
# Most unjudged rows (live, liveness timestamp the database cannot parse) one owner's eval
# live-slot count ships to Python; one more refuses the admission (fail closed, no truncation).
# Protects the bytes shipped per admission: a bounded-cost choice, not a derived limit. The
# minimal unjudged row is 113 bytes of JSON (see the bytes test in
# tests/rivus/test_eval_live_slot_count_parity_postgres.py), so 100 rows is ~11 KB; real rows
# are larger. About 70 of the 100 are consumed by the existing parity corpus.
MAX_UNJUDGED_SLOT_ROWS: Final[int] = 100

# Campaign-detail backstop sweep: a running campaign with a non-terminal eval row not
# written for this long is enqueued for a settling rebuild, which reconciles the eval row with its
# worker's durable record. Heals a worker that died without writing its eval row in at most
# this + CAMPAIGN_DETAIL_BACKSTOP_INTERVAL_SECONDS (900) + the 15 s debounce = ~25 min, against ~35
# min through the campaigns sweep (1800 s per-campaign gate on a 5 min tick). It is not an eval
# runtime bound: an eval writes its row at start and at end only and may run up to 12.5 h
# (ACTIVE_DEADLINE_SECONDS["compute_ic"]), so a healthy long eval is flagged on every sweep. That
# costs one idempotent rebuild per sweep (a worker-record point read per non-terminal eval, no
# write while the worker is not terminal), never a failure. Below the sweep interval so a row is
# not flagged before one full window; above the 300 s queue lease so a campaign the consumer is
# working on is not re-flagged. Raise it to trade heal time for fewer rebuilds.
CAMPAIGN_DETAIL_BACKSTOP_STALLED_EVAL_SECONDS: Final[int] = 600

# Content-JSON key (Postgres coordination-claim rows) holding the per-call attempt
# token; only a retry of the SAME try_claim call may re-win a live lease.
CLAIM_ATTEMPT_TOKEN_KEY: Final[str] = "_attempt_token"

# Content-JSON key holding the per-call write token of Postgres
# ``conditional_write_with_attrs``; lets a lost-ack settle read tell THIS call's
# landed write from another writer's identical content. Stripped on read.
WRITE_TOKEN_KEY: Final[str] = "_write_token"

# Azure block-blob conditional writes: a payload above the single-Put size
# (64 MiB) is uploaded as staged blocks plus ONE conditional commit. Azure rejects
# Put Block / Put Block List (InvalidBlobOrBlock) when the blob already holds
# committed or uncommitted blocks whose ids differ in length, which a leftover
# aborted upload from another writer (a different SDK) leaves behind. New block
# ids therefore copy the existing ids' length (BLOB_BLOCK_ID_DIGITS for a blob with no
# blocks yet) and are <per-attempt random token><zero-padded index>, so concurrent writers
# never share an uncommitted block id.
BLOB_SINGLE_PUT_MAX_BYTES: Final[int] = 64 * 1024 * 1024
BLOB_STAGED_BLOCK_BYTES: Final[int] = 8 * 1024 * 1024
BLOB_FULL_READ_MAX_ATTEMPTS: Final[int] = 4
BLOB_BLOCK_ID_DIGITS: Final[int] = 48
BLOB_BLOCK_ID_TOKEN_LENGTH: Final[int] = 32
BLOB_BLOCK_ID_MIN_LENGTH: Final[int] = 40

# Tombstone marker keys: the row content is exactly ``{<marker>: "<scheme>://
# <container>/<key>"}``. Only ``rivus.application.infra.storage.overflow.ref.OverflowRef``
# parses or formats them (tests/architecture/test_overflow_single_owner.py).
S3_REF_KEY: Final[str] = "_s3_ref"
BLOB_REF_KEY: Final[str] = "_blob_ref"

# Key namespace of every overflow object: ``<prefix><pk>/<sk>/sha256-<hex>``.
# Unchanged from the historical ``s3_prefix`` default, so older
# tombstones name keys under the same prefix.
OVERFLOW_KEY_PREFIX: Final[str] = "db/"

# Instruments per ``prewarm_bar_cache`` call in the shared bar-prewarm driver. ``prewarm_bar_cache``
# has no per-instrument isolation -- the first instrument-scoped data fault aborts the whole call
# -- so batching bounds one bad symbol's blast radius. NOT a throttle: venue pacing stays with the
# ``JobRequestGovernor``.
BAR_PREWARM_BATCH_SIZE: Final[int] = 15

# Read-through bar budget: concurrency and deadline bounds, never request counts
# (venue pacing stays with the per-venue token bucket). Initial values, to be tuned from
# S7 evidence (ML backfill of 400 alphas took 2h50m; one-alpha extend ~14 min).
BAR_READ_THROUGH_MAX_IN_FLIGHT: Final[int] = 8
BAR_READ_THROUGH_PER_USER_IN_FLIGHT: Final[int] = 4
BAR_READ_THROUGH_BATCH_SIZE: Final[int] = 50
BAR_READ_THROUGH_TICK_SECONDS: Final[float] = 240.0
# Floor on one stage tick's remaining time: a pass is always given enough to complete a fetch, so a
# job entering with a spent deadline still makes progress instead of claiming and releasing forever.
# The watcher turns a job away once the shared tick deadline has passed, so at most the one job that
# enters just before it overruns, by at most this floor (inside ML_PREFLIGHT_BUDGET_MARGIN_S).
BAR_READ_THROUGH_MIN_TICK_SECONDS: Final[float] = 30.0
# A launch is refused above this many instruments (a universe is sized at ~1000).
BAR_READ_THROUGH_MAX_INSTRUMENTS: Final[int] = 1000
# Failed fetches one instrument gets, on separate ticks, before the job fails naming it. Separate
# from ML_MAX_DISPATCH_ATTEMPTS (a killed pass) and the stall cap (a pass that verified nothing
# new).
BAR_FETCH_MAX_ATTEMPTS: Final[int] = 3

# ``ts_present`` backfill: signal rows stamped per UPDATE statement (one transaction each,
# so a failed run keeps the batches it already committed), and the value ``--confirm`` must carry
# for ``--apply`` to write. Applying against prod needs the user's explicit go.
TS_PRESENT_BACKFILL_BATCH_SIZE: Final[int] = 500
TS_PRESENT_BACKFILL_CONFIRMATION: Final[str] = "stamp-ts-present-true-only"

# POST to the compute worker's ``/jobs``: the same bound (and rationale) as Product's
# ``_WORKER_DISPATCH_TIMEOUT_SECONDS`` default -- the compute Lambda's own timeout is 60s, so a
# real timeout here is attributable to that side.
COMPUTE_WORKER_DISPATCH_TIMEOUT_SECONDS: Final[float] = 75.0
ENV_COMPUTE_WORKER_URL: Final[str] = "COMPUTE_WORKER_URL"

# The in-process worldview bar backfill (the bar-ingestion rollback driver): its scheduled-row id
# and enable flag live here, neutral, so the new job can refuse to coexist with it without
# importing the migration-debt module that owns the driver.
WORLDVIEW_BAR_BACKFILL_JOB_ID: Final[str] = "worldview-oos-bar-backfill"
#: Trailing days the scheduled bar backfill keeps fresh (forward-only, no head obligation).
WORLDVIEW_BAR_BACKFILL_TAIL_DAYS: Final[int] = 30
ENV_WORLDVIEW_BAR_BACKFILL_ENABLED: Final[str] = "RIVUS_WORLDVIEW_BAR_BACKFILL_ENABLED"


class OverflowRefScheme(StrEnum):
    """URL scheme of an overflow tombstone; one per object store."""

    S3 = "s3"
    AZBLOB = "azblob"


# Random bytes in the per-dispatch token that makes every Azure Batch job id unique.
AZURE_DISPATCH_TOKEN_BYTES: Final[int] = 4
# The reaper terminates an active rivus-* job with no active/running task only once
# it is this old (a younger one may be mid-dispatch: job created, task not yet). 10 min:
# at the observed 7 jobs/min burst a 2 h floor could hold >800 completed jobs against the
# 100 quota; 10 min + one 5-min tick holds ~100 at the extreme peak.
AZURE_BATCH_REAPER_RETENTION_SECS: Final[int] = 10 * 60
AZURE_BATCH_REAPER_MAX_TERMINATIONS_PER_CALL: Final[int] = 50
# Sent as the terminate body. It must be non-empty: azure-batch 15.x drops the
# content-type for a falsy options model yet still serializes that header, raising
# ValueError before any request is sent (so a bare terminate never reached Azure).
AZURE_BATCH_REAPER_TERMINATION_REASON: Final[str] = "RivusReaper"
# The account's activeJobAndJobScheduleQuota. The data plane does not expose it,
# so it is mirrored here; 'batch_job_quota_high' is logged at >= WARN_PERCENT of it.
AZURE_BATCH_ACTIVE_JOB_QUOTA: Final[int] = 100
AZURE_BATCH_QUOTA_WARN_PERCENT: Final[int] = 70
# Every Azure Batch job a dispatch creates is named with this prefix, and carries the
# rivus job id under this metadata name; the registry writes both, the reaper reads both.
AZURE_BATCH_JOB_ID_PREFIX: Final[str] = "rivus-"
AZURE_BATCH_META_RIVUS_JOB_ID: Final[str] = "rivus_job_id"
# Billing guard (azure_batch_billing_guard): an active task is a finding once it outlives
# its job type's ACTIVE_DEADLINE_SECONDS by this margin (Batch enforces the deadline itself,
# so a task past it means enforcement or our bookkeeping failed and the node keeps billing).
AZURE_BILLING_GUARD_DEADLINE_MARGIN_SECONDS: Final[int] = 3600
# A HALTED engine legitimately keeps its task for exits/cancels, but a node held
# this long by a halt nobody resolved is billing for nothing.
AZURE_BILLING_GUARD_HALTED_ENGINE_MAX_SECONDS: Final[int] = 86400
# A given (finding kind, rivus job id) raises the operator alert
# (``azure_batch_billing_guard_alert``) at most once per this interval; the durable
# claim survives the fresh process each cleanup tick runs in. A hazard still
# present after the interval re-notifies. Key prefix of that claim in the worker store:
AZURE_BILLING_GUARD_RENOTIFY_SECONDS: Final[int] = 6 * 3600
AZURE_BILLING_GUARD_ALERT_CLAIM_PREFIX: Final[str] = "azure-billing-guard-alert/"
# Pool health (azure_pool_health): an UNUSABLE node (e.g. MountConfigurationError) is rebooted at
# most this many times, one per cooldown (autoscale refuses node removal, so a reboot is the only
# in-place repair). If it is still unusable this long after it was first seen, a task queued on its
# pool is failed loudly with the node's error instead of waiting forever. Key prefix of the
# per-node repair record in the worker store:
AZURE_POOL_NODE_MAX_REBOOTS: Final[int] = 3
AZURE_POOL_NODE_REBOOT_COOLDOWN_SECONDS: Final[int] = 600
AZURE_POOL_NODE_RECOVERY_DEADLINE_SECONDS: Final[int] = 2400
AZURE_POOL_NODE_REPAIR_KEY_PREFIX: Final[str] = "azure-pool-node-repair/"
# A repair record untouched this long (no tick saw the node unusable) is a finished episode.
AZURE_POOL_NODE_REPAIR_STALE_SECONDS: Final[int] = 1800
# The repair record is compare-and-swapped; a conflicting write is re-read and re-applied at most
# this many times before the attempt is skipped (no reboot) and an error is logged.
AZURE_POOL_NODE_REPAIR_CAS_MAX_ATTEMPTS: Final[int] = 5
# Transport errors that never reached Azure (DNS, refused) from the reboot call do not spend
# the reboot budget above, so a short outage cannot fail queued engines. They back off
# exponentially from this base up to the reboot cooldown; after this many CONSECUTIVE failures
# (about
# 2.5 h of outage at the 10 min cap) an operator alert is logged, and the node keeps being probed
# once per cooldown; the pool is never declared unrecoverable because of transport errors.
AZURE_POOL_NODE_REBOOT_TRANSPORT_BACKOFF_BASE_SECONDS: Final[int] = 60
AZURE_POOL_NODE_REBOOT_TRANSPORT_MAX_FAILURES: Final[int] = 20
# Engine-meta keys written by the pool health tick while an engine's Batch task is queued (state
# ``active``, no node yet): when the wait began and, when its pool has an unusable node, that
# node's error. Both are cleared (None) once the task has a node.
ENGINE_BATCH_WAITING_SINCE_FIELD: Final[str] = "batch_waiting_since"
ENGINE_BATCH_WAIT_ERROR_FIELD: Final[str] = "batch_wait_error"
# Engine-meta key of the capacity-wait snapshot
# (``rivus.application.compute.batch.capacity_wait.BatchCapacityWait``):
# written while the engine's queued Batch task waits only because its pool is at its node cap.
ENGINE_BATCH_CAPACITY_WAIT_FIELD: Final[str] = "batch_capacity_wait"
# The alarm ``azure_pool_node_alert_capacity_wait`` fires at queue time and again once the wait is
# this old (each once per AZURE_BILLING_GUARD_RENOTIFY_SECONDS per engine). The name contains
# ``azure_pool_node_alert``, which the ``azure-pool-node-events`` log-alert rule already matches. A
# pool-full wait has no other end: a node only frees when a running engine stops.
AZURE_POOL_CAPACITY_WAIT_ALERT_SECONDS: Final[int] = 900
# Past this the wait is bounded no longer silently: the alarm escalates to CRITICAL
# (``azure_pool_node_alert_capacity_wait_escalated``). Nothing is stopped automatically.
AZURE_POOL_CAPACITY_WAIT_ESCALATE_SECONDS: Final[int] = 3600
# The tick rewrites an unchanged snapshot only this often, and the takeover watchdog trusts a
# snapshot for at most the FRESH window (a stale one, e.g. from a missed tick, never suppresses a
# takeover). FRESH must stay above REFRESH plus a few missed 60 s ticks.
AZURE_POOL_CAPACITY_WAIT_REFRESH_SECONDS: Final[int] = 300
AZURE_POOL_CAPACITY_WAIT_FRESH_SECONDS: Final[int] = 900
# A backtest whose Batch task has sat ``active`` with no node this long is flagged
# ``queue_wait_exceeded`` on ``get_backtest_job`` (a read-side signal only: nothing is
# terminalized).
BACKTEST_QUEUE_WAIT_EXCEEDED_SECONDS: Final[int] = 1800
# A relay poller gives up on a RUNNING backtest whose progress fields have not changed for this
# long. A queued job never times out: it waits for a node.
BACKTEST_RUNNING_STALL_ABORT_SECONDS: Final[int] = 7200
# Per-pool pending-task aggregate (account-wide list_jobs + list_nodes) is cached this long, so
# polling get_backtest_job never issues a Batch listing per call.
BACKTEST_POOL_PENDING_CACHE_TTL_SECONDS: Final[float] = 30.0
# Queue depth is shown to tenants exactly up to EXACT_MAX, then as "<EXACT_MAX+1>-<MID_MAX>", then
# "<MID_MAX>+": the pool count spans every tenant, so no exact cross-tenant figure is exposed.
BACKTEST_QUEUE_DEPTH_EXACT_MAX: Final[int] = 5
BACKTEST_QUEUE_DEPTH_MID_MAX: Final[int] = 10
# Client-side connect/read bound on every Azure Batch call the queue view makes, so a slow Batch
# endpoint degrades one poll to UNKNOWN instead of stalling it.
BACKTEST_QUEUE_BATCH_CALL_TIMEOUT_SECONDS: Final[int] = 5
# Azure Batch task states the queue view classifies on.
BATCH_TASK_STATE_ACTIVE: Final[str] = "active"
BATCH_TASK_STATES_ON_NODE: Final[frozenset[str]] = frozenset({"preparing", "running"})
# HTTP statuses from create_task that say "not accepted, nothing was created" so the
# just-created shell job may be deleted. Any other failure (5xx, transport) is ambiguous: the
# task may exist and be running. So are three 4xx: 408 (timeout), 429 (throttled; the reaper is
# the backstop), and 409 (azure-core retries a POST on 500/503/504, so a lost-response 5xx plus a
# retry can answer 409 TaskExists for a task Azure ACCEPTED on the first attempt).
AZURE_BATCH_DEFINITE_REJECTION_MIN_STATUS: Final[int] = 400
AZURE_BATCH_DEFINITE_REJECTION_MAX_STATUS: Final[int] = 499
AZURE_BATCH_AMBIGUOUS_4XX_STATUSES: Final[frozenset[int]] = frozenset({408, 409, 429})
# Azure error code of the 409 terminate_job returns for a job that already completed.
AZURE_BATCH_JOB_COMPLETED_ERROR_CODE: Final[str] = "JobCompleted"

# Batch bind-mounts its node root into every container; a task's working
# directory is <root>/workitems/<job>/job-1/<task>/wd. The root depends on the VM
# size family, so it is a property of the pool tier, never one global value
#: /mnt/batch/tasks on sizes with a local temp disk (ds_v5), but
# /opt/batch/data/tasks on diskless sizes (as_v6/as_v7). Keys are the families
# the batch pool VM size validation admits; ``rivus.application.compute.batch.pools.``
# ``batch_pool_node_roots`` refuses to boot on any other size.
AZURE_BATCH_VM_SIZE_PATTERN: Final[str] = r"Standard_D[0-9]+(ds_v5|as_v6|as_v7)"
AZURE_BATCH_NODE_ROOT_BY_VM_FAMILY: Final[Mapping[str, str]] = MappingProxyType(
    {
        "ds_v5": "/mnt/batch/tasks",
        "as_v6": "/opt/batch/data/tasks",
        "as_v7": "/opt/batch/data/tasks",
    }
)
# Subdirectories of the node root the sandbox posture overmounts with an empty
# tmpfs. The parent-side verifier refuses any OTHER entry under the node root.
AZURE_BATCH_NODE_ROOT_MASKS: Final[tuple[str, ...]] = (
    "applications",
    "fsmounts",
    "shared",
    "startup",
    "volatile",
    "workitems",
)

# The shared NFS data share. Batch mounts it on the HOST at
# <node root>/fsmounts/data for each tier configured with the data share;
# STANDARD tasks bind it at the container RIVUS_DATA_ROOT. The env var tells
# the dispatcher whether the host mount exists: required, "true" or "false", no default.
AZURE_BATCH_DATA_SHARE_NODE_ROOT_SUBPATH: Final[str] = "fsmounts/data"
AZURE_BATCH_DATA_SHARE_CONTAINER_PATH: Final[str] = "/data"
AZURE_BATCH_DATA_SHARE_MOUNTED_ENV: Final[str] = "RIVUS_BATCH_DATA_SHARE_MOUNTED"
# The dispatcher writes the CapEff a co-hosted task must hold (hex): CAP_SYS_ADMIN plus
# CAP_SETFCAP for a job type that unshares, zero otherwise; the task launcher reads it back and
# verifies.
AZURE_COHOSTED_CAP_EFF_ENV: Final[str] = "RIVUS_BATCH_COHOSTED_CAP_EFF"
CAP_SYS_ADMIN_MASK: Final[int] = 1 << 21
CAP_SETFCAP_MASK: Final[int] = 1 << 31
AZURE_SANDBOX_TMPFS_FLAGS: Final[str] = "rw,nosuid,nodev,noexec"
# uid of the container's ``rivus`` runtime user.
AZURE_SANDBOX_UID: Final[int] = 1000
AZURE_SANDBOX_TMP_SIZE: Final[str] = "512m"
AZURE_SANDBOX_HOME_SIZE: Final[str] = "64m"
AZURE_SANDBOX_MASK_SIZE: Final[str] = "1m"
# Docker mounts a --tmpfs root-owned with mode 770 by default, which uid 1000
# cannot traverse, and the task wd is bind-mounted UNDER the workitems mask.
# Root-owned 755 lets the sandbox uid traverse and list but never write.
AZURE_SANDBOX_MASK_MODE: Final[int] = 0o755
# Batch keeps a finished task's directory (incl. its bar cache) for days by
# default; a sandbox task's is dropped after this many hours.
AZURE_SANDBOX_TASK_RETENTION_HOURS: Final[int] = 6
# Separates owner user ids in a trusted-tenant allowlist setting.
TRUSTED_TENANT_ALLOWLIST_SEPARATOR: Final[str] = ","
# Comma-separated owner user ids whose user-submitted paper/live ENGINE may start on
# Azure. Unset or empty = nobody. Populated explicitly via deployment configuration.
# ml_train has no owner allowlist.
RIVUS_TRUSTED_ENGINE_TENANTS_ENV: Final[str] = "RIVUS_TRUSTED_ENGINE_TENANTS"
# Job type the engine tenancy gate reports in its refusal.
ENGINE_JOB_TYPE: Final[str] = "engine"
# Engine-row meta key (top level, written only by build_engine_job_meta) recording the
# EngineExecutionSite a launch was admitted for. Never a config key.
ENGINE_EXECUTION_SITE_META_KEY: Final[str] = "execution_site"
# Engine-row meta key (top level, written only by build_engine_job_meta) recording
# the gate policy a launch ran under: a marker naming the removal of the risk manager.
# A LIVE row without it predates that change, so takeover refuses to
# relaunch it ungated and pages the owner instead. Never a config key.
ENGINE_RISK_POLICY_META_KEY: Final[str] = "risk_policy"
# Engine-row meta key (top level). The trusted parent writes it once, after a
# FIRST launch has passed every parent gate (the field gate and the
# explicit-spec gate), whether or not the engine declares an external
# field. Its presence is what makes a later boot of the row a RESTART, which
# those gates never refuse. A relaunch that rebuilds the row
# (build_engine_job_meta) drops it, so a deliberate user start is a first
# launch again. Never a config key.
ENGINE_FIELD_GATE_PASSED_AT_META_KEY: Final[str] = "field_gate_passed_at"
# Never an allowlist entry: it must not read as "any owner".
TRUSTED_TENANT_WILDCARD: Final[str] = "*"
# Response header the worker sets to its DispatchRefusalReason value on a refusal it
# decided itself; dispatch callers mirror this header name for compatibility.
DISPATCH_REFUSAL_REASON_HEADER: Final[str] = "X-Rivus-Dispatch-Refusal-Reason"
# Engine watchdog: a takeover error that repeats every ~30s tick for the same
# engine logs ERROR on its first occurrence and again every this many consecutive
# ones (~30 min), the held-ERROR policy -- one ERROR per tick per engine is
# costly per-tick log spam. The scan summary still counts every failure (``takeovers_failed``).
TAKEOVER_FAILURE_LOG_EVERY: Final[int] = 60
# Engine watchdog: a scan with any raised takeover logs its summary at WARNING
# naming at most this many failed engine_ids (``takeovers_failed`` stays the
# exact total), so the line stays bounded however many engines fail at once.
WATCHDOG_SCAN_FAILED_IDS_LOG_CAP: Final[int] = 20
# The owner is paged about a NEW adapter halt (a later
# ``adapter_halted_since``) only when it engaged at least this long after the
# last paged one; halts inside the window collapse into that page. Bounds a
# halt/lift/halt loop on a flaky venue to one email per window per engine,
# while a genuinely later halt still pages. Compared on the halts' own
# ``since`` stamps (recorded in the durable dedup record), not on scan time.
ADAPTER_HALT_REPAGE_MIN_INTERVAL_SECONDS: Final[int] = 900
# A blocked-protective-exit page lists at most this many newly blocked
# instruments; the rest are summarised as a count (the email detail is capped at
# its source, as ``send_engine_alert_email`` expects).
PROTECTIVE_EXIT_ALERT_MAX_LISTED: Final[int] = 20
# An engine whose owner-alert pass raises this many scans in a row is
# escalated to CRITICAL (and marked on its row): a persistently unscannable row
# means that engine's owner gets no page at all.
ALERT_SCAN_ENGINE_FAILURE_ESCALATE_TICKS: Final[int] = 3

# Set by ``AzureBatchRegistry.create`` on engine tasks to the exact string it passes
# as ``container_settings.image_name``; read by the engine container at boot.
ENGINE_IMAGE_ENV: Final[str] = "RIVUS_ENGINE_IMAGE"
# Durable engine-meta key holding the closed-shape ``name:tag`` of that image.
ENGINE_IMAGE_META_KEY: Final[str] = "engine_image"
# The only recordable image shape: the last path segment as ``name:tag``.
ENGINE_IMAGE_NAME_TAG_PATTERN: Final[str] = (
    r"[a-z0-9][a-z0-9._-]{0,127}:[A-Za-z0-9_][A-Za-z0-9._-]{0,127}"
)

# The restart route must finish under the edge proxy's read timeout (Cloudflare
# Free: about 100 s). Worst case = one worker cancel call + the death-wait + one
# last status read that started just before the death-wait deadline:
# 15 + 50 + 15 = 80 s <= RESTART_ROUTE_BUDGET_SECS < 100.
RESTART_WORKER_CALL_TIMEOUT_SECS: Final[float] = 15.0
RESTART_TERMINAL_CONFIRM_TIMEOUT_SECS: Final[float] = 50.0
RESTART_TERMINAL_POLL_INTERVAL_SECS: Final[float] = 2.0
RESTART_ROUTE_BUDGET_SECS: Final[float] = 85.0
# A restart request recorded on the row less than this long ago refuses a new one
# (RESTART_IN_PROGRESS). 120 s >= the watchdog interval (30 s) + the lease TTL (90 s):
# by then the relaunch the previous request handed to the watchdog has been
# dispatched past the takeover's 409 window or has failed.
RESTART_COOLDOWN_SECS: Final[int] = 120
# The ``error`` a restart's interrupted write records; fixed text.
RESTART_INTERRUPTED_ERROR: Final[str] = "restart requested by the owner"
# ``engine_restart_outcome`` values that are not a refusal code.
RESTART_OUTCOME_REQUESTED: Final[str] = "restart_requested"
RESTART_OUTCOME_ERROR: Final[str] = "error"

# Wall-clock deadline for ONE model-initiated tool call (action
# runtime), so a hung call returns an error envelope instead of "running..." forever.
# A tool absent from the derivation in ``rivus.agents.runtime.tools.action_contract`` gets this
# default; a tool whose callee chain can outlast ``default - margin`` gets
# ``callee worst case + TOOL_CALL_DEADLINE_MARGIN_S``, derived at call time from the
# callees' own (env-overridable) timeout constants -- never a literal here.
TOOL_CALL_DEADLINE_S: Final[float] = 60.0
# A stored non-terminal turn is presumed to have lost its worker once its newest event is
# older than the longest tool deadline plus this allowance for model time between events.
ORPHAN_TURN_MODEL_SILENCE_S: Final[float] = 120.0
# How long the cancel of a stalled turn waits for its backend interrupt (which takes the session's
# send lock) before giving up, so a wedged backend cannot hold the session lock forever.
TURN_STALL_INTERRUPT_TIMEOUT_S: Final[float] = 30.0
# How long a turn waits for its terminal event and row to reach the store before releasing the
# session lock; the write keeps running on its own.
TURN_TERMINAL_PERSIST_BOUND_S: Final[float] = 30.0
# The pause between re-reads of a turn's stored log after another worker ended the turn and the
# log could not be read: the turn stays unresolved until the store answers.
TURN_CONFLICT_LOG_REREAD_INTERVAL_S: Final[float] = 2.0
TOOL_CALL_DEADLINE_MARGIN_S: Final[float] = 30.0
# Unbounded in-process work a tool does BEFORE its HTTP call (one source version
# persisted per proposal, universe/catalog reads, worldview catalog validation).
# Counted once per stage in the sizing (``integration/tool_deadlines.py``).
TOOL_PREWORK_ALLOWANCE_S: Final[float] = 30.0
# ``research_symbol_enrichment`` fetches ~9 vendors one after another and several
# adapters (gnews, finnhub, fred, reddit, twitter, yfinance ``.info``) set no timeout, so
# this is a CAP, not a callee bound: past it the call is abandoned (and its thread is
# held by the bounded tool executor below until the vendor client gives up).
TOOL_ENRICHMENT_WORST_S: Final[float] = 90.0
# Model-exposed sync tools (Claude SDK bridge + Google ADK, all through
# ``action_runtime.invoke_model_action_text``) run on a dedicated bounded thread pool,
# not asyncio's shared default one: a deadline miss abandons a thread that cannot be
# cancelled, and a burst of hung calls must not starve every other coroutine's
# ``to_thread``. When a cap is hit the call is refused with a "tool executor saturated"
# envelope (nothing was started, so it is safe to retry). NOT covered, on purpose: the
# DAG relay (``product_client``), so chat saturation can never starve campaigns, and the
# CLI backend's local stdio server (local-dev only, no deadline either).
TOOL_EXECUTOR_MAX_WORKERS: Final[int] = 32
# One user (many sessions) may hold at most this many of the slots, so a tenant whose
# tools hang cannot starve every other tenant.
TOOL_EXECUTOR_PER_USER_MAX: Final[int] = 8
# Hang-prone tools (vendor clients without timeouts) get a small dedicated cap so one
# tool cannot consume the whole pool.
TOOL_EXECUTOR_PER_TOOL_MAX: Final[Mapping[str, int]] = MappingProxyType(
    {"research_symbol_enrichment": 4}
)
# ... and one user may hold at most this many slots OF such a tool, so a single tenant
# cannot take all of its slots (4) and disable it for everyone.
TOOL_EXECUTOR_PER_USER_PER_TOOL_MAX: Final[Mapping[str, int]] = MappingProxyType(
    {"research_symbol_enrichment": 2}
)
# User-visible advice in the "tool executor saturated" refusal (nothing was started).
TOOL_EXECUTOR_SATURATED_ADVICE: Final[str] = "Earlier calls are still running; retry in a minute."
# Default HTTP callee timeouts mirrored for deadline sizing.
PRODUCT_DEFAULT_HTTP_TIMEOUT_S: Final[float] = 30.0
PRODUCT_ML_POST_TIMEOUT_S: Final[float] = 120.0
PRODUCT_ML_DIAGNOSTICS_GET_TIMEOUT_S: Final[float] = 60.0
# Extra GET retry budget (fast-fail window + backoff + a second connect phase),
# mirrored from ``tools_base.GET_RETRY_EXTRA_S`` for deadline sizing.
PRODUCT_GET_RETRY_EXTRA_S: Final[float] = 16.0
# ``wait_for_job`` (rivus/entry/mcp/research/tools_research.py) is a bounded in-turn poll. Its
# deadline must cover the wait cap PLUS the slowest single status read it can
# start just before the cap, or the tool deadline abandons a read the tool is
# still waiting on (leaking an executor slot). Every term is a product constant
# so ``tool_deadlines.tool_callee_worst_case_s`` derives the deadline instead of
# a hand-picked value drifting out of sync.
JOB_STATUS_READ_TIMEOUT_S: Final[float] = 30.0
JOB_STATUS_READ_WORST_S: Final[float] = JOB_STATUS_READ_TIMEOUT_S + PRODUCT_GET_RETRY_EXTRA_S
# The default the model's 20 s promise in the persona refers to, and the hard cap
# the tool enforces (it holds a model-tool executor thread while it sleeps; kept
# under a typical 60 s MCP client read timeout, so a caller loops for longer waits).
JOB_WATCH_DEFAULT_WAIT_S: Final[int] = 20
JOB_WATCH_WAIT_CAP_S: Final[int] = 60
JOB_WATCH_WORST_S: Final[float] = JOB_WATCH_WAIT_CAP_S + JOB_STATUS_READ_WORST_S
# The chat stream watchdog fires this long AFTER the runner deadline, so the
# runner's own error envelope normally arrives first and the watchdog only covers
# a tool_call whose result chunk never comes at all.
TOOL_WATCHDOG_GRACE_S: Final[float] = 5.0

# Model-exposed actions whose side effects may complete AFTER a deadline miss (the
# worker thread cannot be cancelled). Their miss message says "outcome unknown,
# verify before retrying" and is NOT retryable; read-only actions keep "retry".
# What a model should check after a write tool's deadline miss when it is not "the
# matching get_/list_ tool" (``worldview`` has list/get actions of its own).
TOOL_VERIFY_HINTS: Final[Mapping[str, str]] = MappingProxyType(
    {"worldview": "the worldview tool's list or get action"}
)
# Hosted MCP tools the in-app chat agent never gets, whatever persona or skill text
# mentions (stored formula libraries are retired from chat; the MCP tools stay).
CHAT_EXCLUDED_ACTIONS: Final[frozenset[str]] = frozenset(
    {"get_classical_alpha", "start_classical_alpha_campaign"}
)
# Every tool is guarded against a model re-issuing an identical call that already got the
# identical answer (agent.repeated_read_guard) EXCEPT these status reads, which are polled
# on purpose while work runs and legitimately return the same answer several times.
TOOL_REPEAT_EXEMPT_STATUS_READS: Final[frozenset[str]] = frozenset(
    {
        "data_adapters_status",
        "get_backtest_job",
        "get_engine_trades",
        "get_ml_job",
        "get_portfolio_status",
        "get_research_campaign",
        "get_strategy_status",
        "poll_compute_job",
        "show_mining_progress",
        "show_training_progress",
        "wait_for_job",
    }
)
TOOL_READ_ONLY_ACTIONS: Final[frozenset[str]] = frozenset(
    {
        "agent_memory_list",
        "check_signal_coverage",
        "data_adapters_status",
        "emit_rich_block",
        "get_agent_startup_guide",
        "get_alpha_pool_entry",
        "get_alpha_pool_summary",
        "get_alpha_preset",
        "get_backtest_artifacts",
        "get_backtest_job",
        "get_broker_orders",
        "get_broker_portfolio",
        "get_broker_quotes",
        "get_company_analysis",
        "get_engine_trades",
        "get_field_observations",
        "get_guide",
        "get_macro_events",
        "get_market_snapshot",
        "get_ml_diagnostics",
        "get_ml_job",
        "get_ml_model",
        "get_ml_training_setup",
        "get_portfolio_status",
        "get_research_campaign",
        "get_research_results",
        "get_strategy",
        "get_strategy_status",
        "get_user_code",
        "get_user_question_answer",
        "instrument_catalog",
        "list_active_engines",
        "list_broker_accounts",
        "list_ml_jobs",
        "list_ml_models",
        "list_news",
        "list_research_campaigns",
        "list_strategies",
        "list_user_alphas",
        "list_user_files",
        "navigate_user",
        "poll_compute_job",
        "preview_tradingview_idea",
        "read_user_file",
        "research_symbol_enrichment",
        "show_mining_progress",
        "show_training_progress",
        "validate_formula_alpha",
        "wait_for_job",
        "web_fetch",
    }
)

# ``_RESPONSE_CACHE`` eviction (rivus.application.infra.errors.server_utils). Stale-while-revalidate
# readers serve an expired entry, so an entry is only dropped once it has been
# expired longer than this grace; the cap is the hard bound on entry count.
RESPONSE_CACHE_MAX_STALE_S: Final[float] = 900.0
# Alpha-pool readers serve an expired entry for up to this long while rebuilding
# (matching ``pool_assembly._ALPHA_POOL_STALE_SERVE_SECONDS``, 3600). Eviction grace
# must be at least that.
ALPHA_POOL_STALE_SERVE_GRACE_S: Final[float] = 3600.0
# Per key-family override of the grace above, keyed by key prefix (longest match
# wins; unmapped keys use RESPONSE_CACHE_MAX_STALE_S). Families mirror
# ``rivus.application.infra.instrumentation.constant.RESPONSE_CACHE_KEY_FAMILIES``
# (prefixes must not overlap). Classes: default 900 = must be fresh; alpha-pool = bounded SWR
# (serves <= ALPHA_POOL_STALE_SERVE_GRACE_S stale); longer =
# serve-stale-indefinitely-while-rebuilding readers (dashboard snapshot + hidden ids, ML readiness
# scan only; the ML model index is plain read-through, so an expired entry is rebuilt, never
# served), where a swept entry would turn a normal user gap into a cold multi-minute build.
_FRESH = RESPONSE_CACHE_MAX_STALE_S
RESPONSE_CACHE_MAX_STALE_BY_FAMILY: Final[tuple[tuple[str, float], ...]] = (
    ("activity_backtest_jobs:", _FRESH),
    ("alpha_pool:", ALPHA_POOL_STALE_SERVE_GRACE_S),
    ("alpha_pool_all", _FRESH),
    ("alphas:", _FRESH),
    ("auth:registry:", _FRESH),
    ("autoresearch_meta:", _FRESH),
    ("backtests:", _FRESH),
    ("campaign_detail:", _FRESH),
    ("campaign_resume_inputs:", 600.0),
    ("campaign_trace_events:", _FRESH),
    ("dashboard:", 86400.0),
    ("deploy_templates:", _FRESH),
    ("explainability_all:", _FRESH),
    ("jobs_list", _FRESH),
    ("ml_jobs:", _FRESH),
    ("ml_models:", _FRESH),
    ("ml_models_summary:", _FRESH),
    ("ml_training_readiness:", 86400.0),
    ("pool_cache_", _FRESH),
    ("research_alphas", _FRESH),
    ("research_campaigns_durable:", _FRESH),
    ("result_index_jobs_by_id:", _FRESH),
    ("signal_keys:", _FRESH),
    ("strategy_campaign_detail:", _FRESH),
    ("timeseries", _FRESH),
)
RESPONSE_CACHE_MAX_ENTRIES: Final[int] = 512
# Minimum seconds between expiry sweeps (the cap check runs on every insert).
RESPONSE_CACHE_SWEEP_INTERVAL_S: Final[float] = 60.0

# Field names on a campaign record (inclusive ISO days), mirroring
# ``rivus.application.research.campaigns.research.window`` for shared callers.
CAMPAIGN_IS_WINDOW_FIELDS: Final[tuple[str, ...]] = (
    WindowField.IS_START.value,
    WindowField.IS_END.value,
)
CAMPAIGN_OOS_WINDOW_FIELDS: Final[tuple[str, ...]] = (
    WindowField.OOS_START.value,
    WindowField.OOS_END.value,
)
#: Bounds on a campaign window day, at launch and on every read of a stored window. A
#: day at ``date.max`` has no exclusive API end (it overflows), and no market history
#: predates the first.
MIN_WINDOW_YEAR: Final[int] = 1900
MAX_WINDOW_YEAR: Final[int] = 2199
# Campaign-record field naming the ``rivus.application.research.window_mode.ResearchWindowMode``.
# Absent on a record means DECLARED: every record written before this field existed
# was launched under a validator that required all four dates.
RESEARCH_WINDOW_MODE_FIELD: Final[str] = "research_window_mode"
# Campaign-meta key: a FULL RANGE strategy campaign's full-sample span, a
# ``[start, end]`` pair of inclusive ISO days, written once by ``complete_spec`` from
# the declared signals' persisted coverage (never from the worldview).
FULL_RANGE_SPAN_META_KEY: Final[str] = "full_range_span"
# Evidence block naming a not-validated ``rivus.application.research.validation.ResearchValidation``
# verdict: ``full_sample_unvalidated`` (FULL_RANGE candidate),
# ``oos_passed_survivorship_biased`` (a passing OOS on a survivorship-biased universe; older rows
# may also carry ``oos_contaminated`` / ``oos_unverifiable``).
# A LIVE promotion of a version carrying it is refused
# (``live_research_validation_refusal``); paper stays allowed.
# It never coexists with ``_performance_gates`` on one evidence row.
RESEARCH_VALIDATION_EVIDENCE_KEY: Final[str] = "_research_validation"
# Alpha-pool row field naming the ``ResearchValidation`` label of a campaign-decided row
# (a no-OOS campaign's accepted alpha is ``full_sample_unvalidated``).
RESEARCH_VALIDATION_ROW_FIELD: Final[str] = "research_validation"
# Eval job ids: random hex of this length (a 32-bit space), redrawn on a taken id at
# most this many times before the dispatch refuses (``fresh_eval_job_id``).
EVAL_JOB_ID_HEX_CHARS: Final[int] = 8
EVAL_JOB_ID_MAX_ATTEMPTS: Final[int] = 5

# Construction playbook (``authoring_guidance="construction_v2"``,
# ``rivus.agents.research.strategy.authoring_guidance.PLAYBOOK``). Bump the version on any
# change to the entry set or wording; campaigns record it on their meta under
# PLAYBOOK_META_KEY so a result can be tied to the text its author was shown.
PLAYBOOK_VERSION: Final[str] = "construction_v2.0"
PLAYBOOK_META_KEY: Final[str] = "construction_playbook_version"
# Campaign meta key for signals accepted as warm-up-limited under the launch opt-in
# ``allow_history_limited_signals``: the typed warmup result per signal.
SIGNAL_WARMUP_ACCEPTED_META_KEY: Final[str] = "signal_warmup_accepted"
# Upper bound on one construction lesson's text in the knowledge store: ten of
# them (the digest's per-category record cap) plus framing must fit the
# 6,000-char KNOWLEDGE_DIGEST_BUDGET_CHARS without truncation.
CONSTRUCTION_LESSON_MAX_CHARS: Final[int] = 400

# Score-only alpha signal extension: the compute worker's internal route (never proxied
# by the Rivus server, so no tenant request can name it), the agent worker's read timeout for
# one extension (a deep-history bar prewarm + a bounded replay of the frozen family), and the
# prefix of the job id the sandboxed replay runs under.
SIGNAL_EXTENSION_ROUTE_PATH: Final[str] = "/signal-extension/run"
SIGNAL_EXTENSION_TIMEOUT_SECONDS: Final[float] = 3600.0
SIGNAL_EXTENSION_JOB_ID_PREFIX: Final[str] = "sigext_"

# One-click alpha repair: the compute worker's internal dispatcher of the ``alpha_repair``
# Batch job. Called only by the Rivus server (internal token); never a tenant-facing route.
ALPHA_REPAIR_ROUTE_PATH: Final[str] = "/alpha-repair/run"

# Stored field series reads: the field parquets live on the data share, which only the compute
# worker mounts, so the server's field-presence and field-observations reads go through this
# internal route (internal token; never a tenant-facing route).
FIELD_READ_ROUTE_PATH: Final[str] = "/fields/read"
FIELD_READ_TIMEOUT_SECONDS: Final[float] = 60.0
FIELD_READ_MAX_FIELDS: Final[int] = 20
# One step of a worker's wait for a field fetch (compute worker, internal token only).
FIELD_FETCH_STEP_ROUTE_PATH: Final[str] = "/fields/fetch-step"
FIELD_FETCH_STEP_MAX_FIELDS: Final[int] = 200
FIELD_FETCH_STEP_MAX_INSTRUMENTS: Final[int] = 1000
# One look per job in this long; a task polls once a minute.
FIELD_FETCH_STEP_MIN_INTERVAL_SECONDS: Final[float] = 30.0
# shortcut: the whole stored series is read (the canonical copy is copied whole today), no
# paging; revisit when a single field x instrument answer outgrows one response.
FIELD_READ_SERIES_START: Final[date] = date(1970, 1, 1)
FIELD_READ_RETRYABLE_STATUS: Final[frozenset[int]] = frozenset({429, 503})
FIELD_READ_ATTEMPTS: Final[int] = 3
FIELD_READ_BACKOFF_SECONDS: Final[float] = 2.0

# A deleted chat leaves a tombstone so other devices drop their cached copy. Per user, a
# tombstone is evicted once it is older than the age bound, and the oldest go first past the count
# bound. A device offline longer than the age bound keeps its stale copy (the same limit a browser
# cache already has).
CHAT_TOMBSTONE_MAX_COUNT: Final[int] = 500
CHAT_TOMBSTONE_MAX_AGE_MS: Final[int] = 90 * 24 * 60 * 60 * 1000

# Tool calls a saved chat turn keeps: the most recent N, matching MAX_TRACE_ITEMS in the chat UI's
# chatFrames.js, which drops older ones on load anyway.
CHAT_SAVED_TRACE_MAX_ITEMS: Final[int] = 200

# Alphas one ``POST /api/signal-coverage`` request judges, at most: each costs a stored-score read,
# so a page keeps one request short. A pool of any size is judged by paging (the Rivus UI, the
# check_signal_coverage MCP tool, a preset blending a large accepted pool); it is a page size, never
# a limit on how many alphas a pool may hold.
SIGNAL_COVERAGE_PAGE_SIZE: Final[int] = 200

# Most alpha ids one request may name (after de-duplication). The pool is unbounded by design; one
# request's own list is not, so a body cannot make the server resolve an arbitrary number of ids.
SIGNAL_COVERAGE_MAX_PINNED_IDS: Final[int] = 5000

# Decimals a /correlations row's correlation is rounded to.
CORRELATION_DECIMALS: Final[int] = 6

# Signal parquets a coverage pass reads at once. The pass was one sequential storage GET per alpha,
# the p95 tail of POST /api/signal-coverage; reading this many
# ahead keeps the memory bound at this many frames while overlapping the round trips.
SIGNAL_COVERAGE_READ_WORKERS: Final[int] = 8
# Rows (summed over the artifacts read at once) a coverage pass holds in flight. Each view keeps
# its artifact's whole row index (8 B/row) and its reader transiently holds about as much again
# (measured, Linux aarch64: ~16 B/row), against the 512 MiB RLIMIT_DATA child of which ~190 MiB
# is the interpreter, its libraries and the consumer. 8 Mi rows is ~128 MiB, so 8 artifacts of
# 131072-row groups still read together while 1,048,576-row groups read four at a time.
# Ceiling of ONE artifact (it cannot be split, so the budget does not bound it; measured at the
# default 1 Mi-row groups, Linux aarch64): 14 Mi rows passes at 502 MiB VmData, 16 Mi rows fails
# the child cap with the typed memory_limit, because the final tz-aware DatetimeIndex copies the
# 8 B/row epoch array once more. A single signal artifact above ~14 Mi rows needs a different
# reader, not a larger budget.
SIGNAL_COVERAGE_ROW_BUDGET: Final[int] = 8 << 20
# Parquet footer bytes (summed over the artifacts read at once). A decoded footer costs ~7x its
# size: a 35 MiB footer (one row group per bar, 209 columns) takes ~260 MiB of the 512 MiB child.
SIGNAL_COVERAGE_FOOTER_BUDGET_BYTES: Final[int] = 4 << 20

# Bulk of a campaign launch envelope (start_research_campaign / classical) that the chat UI's
# campaign card does not need; on a wide-universe worldview it alone pushes the result past the
# tool-payload truncation limit. brief_token is the model's confirm handle, never shown to the
# user, and the browser has no use for it.
CHAT_LAUNCH_ENVELOPE_BULK_KEYS: Final[tuple[str, ...]] = (
    "worldview_launch_context",
    "worldview_time_axis",
    "agent_guidance",
    "brief",
    "brief_token",
    "questions",
    "next_actions",
)

# ``Access-Control-Max-Age`` on CORS preflights. Starlette's default is 600 s; a cold UI load
# pays one OPTIONS round trip per distinct cross-origin call before the call itself. Chromium
# clamps the value to 7200 s and Firefox to 86400 s (WebKit's cap is unverified), so 7200 is
# what Chromium honours in full. Only successful preflights are cached: a de-listed origin can
# keep issuing non-simple requests from a cached preflight for up to this long (accepted, low).
# The MCP path keeps its own 600 s (``McpCorsMiddleware`` / ``MCP_CORS_MAX_AGE``) on purpose.
CORS_PREFLIGHT_MAX_AGE_SECONDS: Final[int] = 7200

# Per-route read budgets (``rivus/application/infra/instrumentation/route_read_budget.json``). False
# is
# REPORT-ONLY: ``tests/rivus/test_route_read_budget_postgres.py`` (opt-in, seeded Postgres;
# run by ``make test-postgres-e2e``) prints over-budget, silent and unlisted routes. Flip to
# True to make those findings fail it; do that only once the listed routes are under their
# rows and every route has one. Only ``t_db_queries`` is measured there: the blob counters
# are 0 (in-memory overflow store), so the blob limits are not enforced by that test.
ROUTE_READ_BUDGET_ENFORCING: Final[bool] = False
ROUTE_READ_BUDGET_FILENAME: Final[str] = "route_read_budget.json"
ROUTE_READ_BUDGET_HTTP_METHODS: Final[frozenset[str]] = frozenset(
    {"GET", "POST", "PUT", "PATCH", "DELETE"}
)
ROUTE_READ_BUDGET_LIMIT_FIELDS: Final[tuple[str, ...]] = (
    "max_db_queries",
    "max_blob_gets",
    "max_blob_meta_calls",
    "max_blob_bytes",
)

# Concurrent equity-curve assemblies; further requests queue. Measured (tracemalloc,
# so Python/numpy allocations only) on a 1.5M-bar (4-year 1-minute) timeline: ~63 MB peak with
# or without ranged reads, i.e. ~42 B per bar; the earlier ~12 MB figure only held for ~300k
# bars. Worst case per process is this cap x that peak (4 x 63 MB here). N uvicorn workers
# multiply the ceiling by N.
EQUITY_CURVE_ASSEMBLY_WORKERS: Final[int] = 4
# Daily curves kept per process (a few thousand points, ~100 KB each); oldest evicted first.
EQUITY_CURVE_CACHE_ENTRIES: Final[int] = 256
# Points the equity-curve route serves; a longer curve is thinned evenly (first and last kept).
EQUITY_CURVE_MAX_POINTS: Final[int] = 5000

# Chat message identity: the key a transcript entry carries, and the prefix that marks
# an id derived at read time for a message stored before ids existed.
CHAT_MESSAGE_ID_KEY: Final[str] = "message_id"
LEGACY_CHAT_MESSAGE_ID_PREFIX: Final[str] = "legacy-"
# An assistant message of a turn that read web content (web_taint): a restore taints from it.
CHAT_WEB_READ_KEY: Final[str] = "web_read"

# Reserved partition the compute worker reads once at boot to warm the per-user store path
# (process-memoised one-time costs only: schema check, overflow client, driver import). The
# connection dial after POSTGRES_IDLE_TTL_SECONDS is not removed. Never holds data.
COMPUTE_DISPATCH_WARMUP_USER_ID: Final[str] = "rivus-compute-dispatch-warmup"
COMPUTE_DISPATCH_WARMUP_KEY: Final[str] = "warmup/absent"

# A ``rivus_users.content`` blob longer than this many characters is unreadable and unwritable by
# the app, judged by ``length(content)`` in SQL before any bracket/window work and by
# ``len(content)`` in Python. The largest legitimate record is far smaller: ``user_profile`` is
# capped at 8192 bytes and ``style_preference`` at 1024, and even JSON-escaping every profile byte
# to a
# 6-character ``\u00XX`` leaves a record under 60 KB, so 256 KiB leaves more than 4x headroom. Only
# a raw-SQL poisoner reaches it: the readability predicate's cost and memory grow with the bracket
# count (a ~3 MB shallow blob cost ~5.8 s and ~1.9 GB backend RSS per reader call).
MAX_USER_RECORD_CHARS: Final[int] = 262144

# The size limit the app applies to the DUMPED form of a record, on read and on write alike (one
# shared predicate in ``user_record_blob``): at most ``MAX_USER_RECORD_CHARS -
# REWRITE_HEADROOM_CHARS`` characters of what ``dump_blob`` writes (indented, ASCII-escaped: a CJK
# character becomes 6 characters). A row that dumps larger is unreadable, and a write that would
# dump larger is refused, so no write can leave a readable row unreadable. The headroom keeps the
# SQL cap (judged on the stored text, before any parse) above the limit, so SQL never refuses a row
# Python would accept.
REWRITE_HEADROOM_CHARS: Final[int] = 1024

# Unreadable-account 409 handler: route template logged when no route matched, and the ERROR-log
# throttle (one line per exception type x route template per window; cap on tracked keys).
UNMATCHED_ROUTE_TEMPLATE: Final[str] = "unmatched"
UNREADABLE_LOG_WINDOW_SECONDS: Final[float] = 60.0
UNREADABLE_LOG_MAX_KEYS: Final[int] = 256

# Chat title policy (rivus/agents/runtime/sessions/title_policy.py): derived-title length, the
# first-exchange
# substance test, and the exchange windows handed to the AI title call.
CHAT_TITLE_DERIVED_MAX_CHARS: Final[int] = 60
CHAT_TITLE_MIN_SUBSTANTIVE_CHARS: Final[int] = 3
CHAT_TITLE_FIRST_WINDOW: Final[int] = 2
CHAT_TITLE_RETITLE_AFTER_EXCHANGES: Final[int] = 3
CHAT_TITLE_GREETING_WORDS: Final[frozenset[str]] = frozenset(
    {
        "hi", "hello", "hey", "yo", "sup", "hiya", "howdy", "what", "whats", "up", "good",
        "morning", "afternoon", "evening", "thanks", "thank", "you", "ok", "okay", "test",
        "testing", "there", "how", "are", "is", "going", "it", "u",
    }
)  # fmt: skip

# Unresolved-position rows one batch child may report
# (rivus/application/backtesting/windows/batch_aggregate.py): at
# most one row per instrument, so this bounds the instrument universe; checked before any row is
# parsed.
MAX_CHILD_UNRESOLVED_POSITION_ROWS: Final[int] = 10_000

# SO-13: one malformed ML job row is skipped from GET /api/ml/jobs
# (rivus.application.research.ml.jobs_list_isolation).
ML_JOB_SKIP_KIND: Final[str] = "ml_job"
ML_JOBS_ROWS_SKIPPED_EVENT: Final[str] = "ml_jobs_rows_skipped"

# Seconds a caller waits before re-asking a backtest list read that hit a cold durable
# scope.
BACKTEST_HISTORY_RETRY_AFTER_S: Final[int] = 2

# strategy_action pause/stop reply: the action was applied but the run-state needs the backtest
# history.
# Intentional boundary sentinel, deliberately not a StrategyRunState member.
RUN_STATE_HISTORY_LOADING: Final[str] = "loading"


# optimize_portfolio MCP tool request caps. The solve runs synchronously in the
# server process, so the instrument cap stays at 40.
OPTIMIZE_PORTFOLIO_MAX_INSTRUMENTS: Final[int] = 40
OPTIMIZE_PORTFOLIO_MAX_RETURN_VALUES: Final[int] = 250_000
OPTIMIZE_PORTFOLIO_MIN_OBSERVATIONS_PER_INSTRUMENT: Final[int] = 2
OPTIMIZE_PORTFOLIO_MAX_CONSTRAINTS: Final[int] = 5
OPTIMIZE_PORTFOLIO_MAX_INSTRUMENT_LENGTH: Final[int] = 32
OPTIMIZE_PORTFOLIO_MAX_LAMBDA_RISK: Final[float] = 1.0e6
OPTIMIZE_PORTFOLIO_MAX_KAPPA_IMPACT: Final[float] = 1.0
OPTIMIZE_PORTFOLIO_MAX_USD: Final[float] = 1.0e9
OPTIMIZE_PORTFOLIO_MAX_ABS_RETURN: Final[float] = 1.0e3
# Solves allowed at once per server process; the next caller gets a retryable busy error.
OPTIMIZE_PORTFOLIO_MAX_CONCURRENT_SOLVES: Final[int] = 2

# Fixed public bodies of the job/Batch route failures whose bodies must not echo the exception text
# (ARNs, account ids, store DSNs, worker URLs). The redacted detail goes to the server log
# under the response's correlation id (``rivus.application.infra.api.server_error``).
JOB_STOP_FAILED_MESSAGE: Final[str] = (
    "The job could not be confirmed stopped; it may still be running."
)
BATCH_SUBMIT_OUTCOME_UNKNOWN_MESSAGE: Final[str] = (
    "submit_outcome_unknown: the Batch submission outcome could not be confirmed."
)

# A terminal engine stays readable (a run record kept running instead of written once):
# the run-record mirror keeps one bounded activity record per engine run beside the engine row
# (``rivus.application.trading.engines.activity``). Its serialized size (``json.dumps(...,
# indent=2)``, the store's
# body) is bounded by ``ENGINE_ACTIVITY_MAX_BYTES``, far below the 307,200-byte inline limit a
# Batch-scope store enforces (a write over it raises), whatever the child publishes: fill text
# is printable ASCII only, and the oldest fills, then signal lines, then log lines are dropped
# until the record fits. Typical size is about 60 KB (200 fills x ~150 B, 12 KB log, 15 KB signals).
ENGINE_ACTIVITY_MAX_BYTES: Final[int] = 200_000
ENGINE_FILL_LEDGER_LIMIT: Final[int] = 200
ENGINE_LOG_TAIL_LINES: Final[int] = 100
ENGINE_LOG_TAIL_MAX_CHARS: Final[int] = 12_000
# How long get_engine_logs waits on the trading worker's Batch stdout read.
ENGINE_LOG_READ_TIMEOUT_SECONDS: Final[float] = 5.0
ENGINE_SIGNAL_LINES_LIMIT: Final[int] = 50
# First persisted signal line when older lines were dropped (written by the capture's char cap and
# by ``EngineActivity.bounded``); it is not JSON, so signal parsing skips it.
ENGINE_SIGNAL_LINES_TRUNCATED_MARKER: Final[str] = "[...truncated]"
ENGINE_SIGNAL_LINES_MAX_CHARS: Final[int] = 15_000
# A signal line longer than this loses its ``diagnostics`` (the one unbounded field) before it is
# kept, so an oversize evaluation is still a signal, never a silent drop.
ENGINE_SIGNAL_LINE_MAX_CHARS: Final[int] = 3_000
# A running engine's log tail and signal lines change on almost every bar, so the mirror flushes
# them at most this often; the final tick at stop always flushes. A SIGKILL loses at most this
# window of output.
ENGINE_OUTPUT_MIRROR_MIN_INTERVAL_SECS: Final[int] = 90

# CIKs confirmed via the N-PORT filer verification spike (live
# EDGAR query). SPY and DIA are UITs that file NPORT-P as a single
# unclassified registrant (no seriesId/seriesName); QQQ and IWM are '40-Act
# open-end funds with a seriesId. See docs/data/catalog.md for the full
# per-ETF coverage table with example accession numbers.
ETF_CIK_BY_INSTRUMENT_ID: Final[dict[str, str]] = {
    "us_equity:SPY": "0000884394",
    "us_equity:QQQ": "0001067839",
    "us_equity:IWM": "0001100663",
    "us_equity:DIA": "0001041130",
}

# CSI 300 / CSI 500 universe indices: keyed by the tracking ETF's instrument id, constituents
# from the monthly membership seed (not SEC filings, so no CIK).
CSI_INDEX_ETF_INSTRUMENT_IDS: Final[tuple[str, ...]] = (
    "ashare_equity:510300.SH",
    "ashare_equity:510500.SH",
)

# The S&P 500 universe index is declared by SPY's id. Its membership is the fja05680 index list,
# stored (and ensured) under its own basket id so SPY's N-PORT holdings stay untouched.
SP500_INDEX_ID: Final = "us_equity:SPY"
SP500_MEMBERSHIP_STORE_ID: Final = "index:SP500"
