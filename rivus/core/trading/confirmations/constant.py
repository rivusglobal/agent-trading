"""Constants of the confirm-mode proposal store."""

from decimal import Decimal

from rivus.core.trading.confirmations.errors import (
    OrderHashMismatchError,
    ProposalConflictError,
    ProposalTransitionError,
)
from rivus.core.trading.confirmations.types import ProposalStatus

ORDER_HASH_VERSION = "v2"
ACTOR_SETTING = "rivus.confirm_actor"
REASON_SETTING = "rivus.confirm_reason"

# MAX_QUANTITY, MAX_LIMIT_PRICE, MAX_DECIMAL_PLACES and ID_PATTERN are repeated in migration 085
# (CHECKs and triggers); ``test_trade_proposal_store`` asserts the two agree.
MAX_QUANTITY = Decimal("1000000000")
MAX_LIMIT_PRICE = Decimal("100000000")
MAX_DECIMAL_PLACES = 8
# Printable ASCII only: the hash is computed in Python and in SQL, and JSON-quoting agrees
# byte-for-byte between them only for characters that need no \u escape.
ID_PATTERN = r"[ -~]{1,255}"

# A user edit of the limit price may deviate at most this fraction from the bot's PROPOSED price
# (``confirm_proposals.proposed_limit_price``, immutable), inclusive. Owned here, not in SQL.
CONFIRM_MAX_PRICE_EDIT_DEVIATION = Decimal("0.05")

PENDING_LIST_LIMIT = 200
# One reconciler pass looks at no more SUBMITTED proposals than this (oldest first).
STUCK_SUBMISSION_LIMIT = 200
# One page of the cross-user scan of open (PENDING, APPROVED, SUBMITTED) proposals.
OPEN_PROPOSAL_SCAN_LIMIT = 200
# Non-terminal statuses, as ProposalLifecycle's graph has it (every other status has no exit).
OPEN_STATUSES = frozenset(
    {ProposalStatus.PENDING, ProposalStatus.APPROVED, ProposalStatus.SUBMITTED}
)
# Statuses from which a proposal has not been sent: the engine may still supersede or reprice it.
UNSENT_STATUSES = frozenset({ProposalStatus.PENDING, ProposalStatus.APPROVED})
# What a write loses to another writer: the caller re-reads and decides again.
PROPOSAL_LOST_RACE_ERRORS = (ProposalConflictError, ProposalTransitionError, OrderHashMismatchError)

# The settlement sweeper's liveness row (the sweeper is the only settler of SUBMITTED proposals).
# A confirm launch needs a row younger than this many reconcile intervals (the TTL
# is a multiple of the writer's cadence, never a restated number).
CONFIRM_SETTLEMENT_HEARTBEAT_KEY = "heartbeat"
CONFIRM_SETTLEMENT_HEARTBEAT_TTL_INTERVALS = 3
# How far ahead of the reader's clock a heartbeat may be stamped (worker/server clock skew); a
# row further in the future is refused, never read as fresh.
CONFIRM_SETTLEMENT_HEARTBEAT_SKEW_SECONDS = 5

REASON_USER_APPROVED = "USER_APPROVED"
REASON_USER_REJECTED = "USER_REJECTED"
REASON_PRICE_EDIT = "PRICE_EDIT"
REASON_ENGINE_SENT = "ENGINE_SENT"

#: Parent task environment: the per-job port token, and the trading worker's https origin.
CONFIRM_PORT_JOB_SECRET_ENV = "RIVUS_CONFIRM_PORT_JOB_SECRET"
CONFIRM_PORT_PLANE_URL_ENV = "RIVUS_CONFIRM_PORT_PLANE_URL"

#: Engine job row fields: the token's hash and the dispatch attempt it is bound to.
CONFIRM_PORT_TOKEN_HASH_FIELD = "confirm_port_token_hash"
CONFIRM_PORT_ATTEMPT_FIELD = "confirm_port_attempt"

CONFIRM_PORT_PLANE_PREFIX = "/internal/confirm"
CONFIRM_PORT_PLANE_PATH = f"{CONFIRM_PORT_PLANE_PREFIX}/proposal"

#: Bytes of randomness in a token (``secrets.token_urlsafe``).
CONFIRM_PORT_TOKEN_BYTES = 32
#: Largest request body the worker reads, and the largest the parent sends.
CONFIRM_PORT_BODY_MAX_BYTES = 70_000
#: Seconds the parent waits for the worker's answer to one frame.
CONFIRM_PORT_REQUEST_TIMEOUT_S = 15.0

#: Authentication reads of the job row that may run at once. Only a request that holds one of these
#: places reads the store; the rest are refused with the ordinary ``confirm_port_refused`` BEFORE
#: any read, so a flood of unauthenticated requests cannot exhaust store reads or threads.
CONFIRM_PORT_PREAUTH_MAX_CONCURRENT = 8
#: Characters of a caller-supplied job id a log line may carry.
CONFIRM_PORT_LOG_ID_CHARS = 16
