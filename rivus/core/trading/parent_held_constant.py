"""Constants for parent-held capabilities."""

from __future__ import annotations

import re
from datetime import timedelta
from decimal import Decimal
from types import MappingProxyType
from typing import Final, Mapping

from rivus.core.contracts.execution_mode import ExecutionMode
from rivus.core.trading.brokers.constant import CONFIRM_RECONCILE_INTERVAL_SECONDS
from rivus.core.trading.confirmations.constant import CONFIRM_SETTLEMENT_HEARTBEAT_TTL_INTERVALS
from rivus.core.trading.types import CapabilityName

#: The capability each mode cannot launch without, or ``None`` when it needs none. TOTAL over
#: every ``ExecutionMode`` (a test enforces it), so a new mode must be classified here and
#: never defaults to launchable.
CONFIRM_PROPOSAL_PORT_CAPABILITY: Final[CapabilityName] = CapabilityName("confirm_proposal_port")

MODE_REQUIRED_CAPABILITY: Final[Mapping[ExecutionMode, CapabilityName | None]] = MappingProxyType(
    {
        ExecutionMode.BACKTEST: None,
        ExecutionMode.PAPER: None,
        ExecutionMode.LIVE: None,
        ExecutionMode.CONFIRM: CONFIRM_PROPOSAL_PORT_CAPABILITY,
    }
)

#: Env var names a grant may never carry: the child holds no store or vault credential.
FORBIDDEN_CHILD_ENV_MARKERS: Final[tuple[str, ...]] = ("POSTGRES", "KEY_VAULT", "KEYVAULT", "DSN")

#: A grant's env name must be an opaque owner, token, inherited-fd, or verified public funder
#: address variable, and its value a short plain token: an allowlist, so any secret or
#: credential-shaped name is refused automatically.
GRANT_ENV_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?:RIVUS_[A-Z0-9_]+_(?:OWNER|TOKEN|FD)|POLY_FUNDER_ADDRESS)"
)
GRANT_ENV_VALUE_PATTERN: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9._-]{1,128}")

#: Set by the credentialed parent of a confirm-mode engine child to the number of the inherited
#: descriptor that is its end of the proposal-port link. The value is an fd number,
#: never a credential: the parent holds the DSN and the store login.
CONFIRM_PROPOSAL_PORT_FD_ENV: Final[str] = "RIVUS_CONFIRM_PROPOSAL_PORT_TOKEN"

#: Logical secret whose mere presence tells the API server's preflight that the role is
#: provisioned. The API server never reads the DSN itself; the worker that spawns the engine does.
CONFIRM_PROPOSAL_PORT_PROVISIONED_SECRET: Final[str] = (
    "rivus/{env}/confirm_proposal_port_provisioned"
)

#: What the marker must hold: ``confirm-port:<40-hex Private commit>``, written by the promote-prod
#: ``confirm-port`` stage after its checks. The stage revokes a marker by overwriting it with
#: ``revoked`` (Key Vault purge protection makes delete-then-recreate impossible for 30 days), so
#: any other text, including a stale hand-written one, is refused. The preflight checks the form,
#: not that the commit is the deployed one (the stage rewrites it on every successful run).
CONFIRM_PROPOSAL_PORT_MARKER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"confirm-port:[0-9a-f]{40}"
)

#: Logical secret holding the DSN of the dedicated proposal-port database role. The user
#: provisions it; while it does not exist the capability is unavailable and confirm is refused.
CONFIRM_PROPOSAL_PORT_DSN_SECRET: Final[str] = "rivus/{env}/confirm_proposal_port_dsn"

#: One proposal-port frame (a JSON request or reply) may not be larger than this.
PROPOSAL_PORT_FRAME_MAX_BYTES: Final[int] = 1 << 20

#: How long the child waits for the parent's reply before the call counts as an outage and the
#: link is poisoned. Longer than the store's own read deadline (30s), so a slow-but-answering
#: store is not mistaken for a dead link.
PROPOSAL_PORT_CALL_TIMEOUT_S: Final[float] = 45.0

#: The dispatch's engine identifier (== job id); the parent forwards it to the child's env.
ENGINE_ID_VARIABLE: Final[str] = "RIVUS_ENGINE_ID"

#: Parent-side backstops on one engine's proposal link. Fixed on purpose: they bound what a
#: child can ask the store for and do not replace the per-user caps of confirm-mode proposals.
#: Per link: call rate, revisions, drift. The pending-count and notional caps below are PER USER,
#: counted across every link and enforced atomically in the store's insert.
PORT_MAX_PENDING_PROPOSALS: Final[int] = 20
PORT_MAX_PENDING_NOTIONAL: Final[Decimal] = Decimal("100000")
PORT_MAX_CALLS_PER_WINDOW: Final[int] = 600
PORT_CALL_WINDOW: Final[timedelta] = timedelta(seconds=60)
#: Revisions per proposal. User price edits and engine re-quotes share this count.
PORT_MAX_REPRICE_REVISIONS: Final[int] = 20
#: Largest total engine-initiated move of a proposal's limit price from the price this link first
#: saw for it (the stored price, not the child's claim). Each engine reprice returns the proposal
#: to PENDING, so the user re-approves it. This is a plain fraction; the market-based bound is the
#: engine caller's job.
PORT_MAX_CUMULATIVE_REPRICE_DRIFT: Final[Decimal] = Decimal("0.10")

#: The lowest descriptor a grant may pass: 0, 1 and 2 are the child's own stdin, stdout and stderr.
MIN_PASSED_FD: Final[int] = 3

#: Proposals one user's engines may create through one worker process per window, across links.
PORT_MAX_USER_CREATES_PER_WINDOW: Final[int] = 60
PORT_USER_CREATE_WINDOW: Final[timedelta] = timedelta(minutes=1)

#: The frame that only opens (and checks) a job's proposal link on the plane; the Batch parent
#: sends it before the child spawns so a refusal happens before any child exists.
PORT_OPEN_OP: Final[str] = "open"

#: ``CONNECTION LIMIT`` of the ``rivus_confirm_port`` role (migration 092, checksum-pinned and so
#: never edited; a test reads the migration and pins this to it). Every plane replica opens its
#: connections as this one role: replicas x concurrent calls must stay <= this limit, or Postgres
#: refuses another tenant's call. PORT_PLANE_REPLICAS is the most trading-worker replicas that can
#: run (``container_apps_max_replicas``, a test pins it); more concurrency per replica, or more
#: replicas, needs a new migration raising the limit first.
PORT_ROLE_CONNECTION_LIMIT: Final[int] = 5
PORT_PLANE_REPLICAS: Final[int] = 5
#: Proposal calls one plane replica runs at once, and how many more may wait for a slot.
PORT_PLANE_MAX_CONCURRENT_CALLS: Final[int] = PORT_ROLE_CONNECTION_LIMIT // PORT_PLANE_REPLICAS
PORT_PLANE_MAX_QUEUED_CALLS: Final[int] = 16
#: Frames one job may have in flight or queued at the gate: one tenant cannot fill the shared
#: slot and queue and starve every other tenant's proposals.
PORT_PLANE_MAX_INFLIGHT_PER_JOB: Final[int] = 1
#: Frames one user's jobs may have in flight or queued together: a quarter of the queue, so one
#: user with many confirm jobs cannot fill it (a fleet of distinct users still can: the global
#: bound stays).
PORT_PLANE_MAX_INFLIGHT_PER_USER: Final[int] = PORT_PLANE_MAX_QUEUED_CALLS // 4
#: A link older than this is re-validated (marker and heartbeat re-read) before its next frame, so
#: a revoked marker or a dead sweeper stops an open link within the heartbeat's own window.
PORT_LINK_RECHECK_SECONDS: Final[int] = (
    CONFIRM_RECONCILE_INTERVAL_SECONDS * CONFIRM_SETTLEMENT_HEARTBEAT_TTL_INTERVALS
)

#: The only columns of confirm_proposals the proposal-port role may UPDATE (the role doc's GRANT
#: list); the login check refuses UPDATE on any other column.
PORT_ROLE_UPDATABLE_COLUMNS: Final[tuple[str, ...]] = (
    "status",
    "limit_price",
    "order_hash",
    "revision",
    "updated_at",
    "proposed_limit_price",
)

#: The schema of confirm_proposals and its ledger. The login check names both tables with it:
#: an unqualified name would follow the login's own search_path.
PORT_TABLE_SCHEMA: Final[str] = "public"
