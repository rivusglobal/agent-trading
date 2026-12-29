"""Constants for the broker integrations (trading authorization, confirm path)."""

# One record per (user, venue) in the owner's own partition: consent, pause and
# the hard caps the order path enforces.
TRADING_AUTHORIZATION_KEY_PREFIX = "trading-authorization/"

TRADING_AUTHORIZATION_PROVIDER = "trading_authorization"

# Closing reasons the broker confirm reconciler writes when the broker's own record ends a sent
# order (the same ledger codes the engine adapter uses for the venue outcomes it observes).
CONFIRM_REASON_VENUE_FILLED = "VENUE_FILLED"

CONFIRM_REASON_VENUE_PARTIALLY_FILLED = "VENUE_PARTIALLY_FILLED"

CONFIRM_REASON_VENUE_ORDER_ENDED = "VENUE_ORDER_ENDED"

# The heartbeat's reference interval: its TTL is a multiple of this, and the broker's confirm
# sweeper (the heartbeat's only writer) passes on its own confirm-pass interval.
CONFIRM_RECONCILE_INTERVAL_SECONDS = 60

# A pass whose every row came back UNREACHABLE (a systematic bug or outage) is alerted on the
# first such pass and every this-many-th consecutive one after it.
CONFIRM_RECONCILE_ALL_UNREACHABLE_LOG_EVERY = 30

# The proposal's closing reasons the broker confirm path writes.
CONFIRM_REASON_NO_VENUE_ORDER_FOUND = "NO_VENUE_ORDER_FOUND"

CONFIRM_REASON_ENGINE_STOPPED = "ENGINE_STOPPED"

CONFIRM_REASON_LEGACY_EXPIRED = "LEGACY_EXPIRED"

# The owner's Human Approval consent is not current (withdrawn, or the documents changed): an unsent
# proposal is retired with this reason and never sent.
CONFIRM_REASON_CONSENT_REQUIRED = "CONSENT_REQUIRED"

CONFIRM_REASON_TIME_IN_FORCE_MISMATCH = "TIME_IN_FORCE_MISMATCH"

CONFIRM_REASON_SEND_UNSUPPORTED_ORDER = "SEND_UNSUPPORTED_ORDER"
