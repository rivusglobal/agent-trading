"""Constants of the Robinhood broker integration (confirm submitter, reconciler, preview shape)."""

from decimal import Decimal

# Robinhood's get_equity_quotes accepts at most this many symbols per call.
VENUE_MAX_QUOTE_SYMBOLS = 20

# Seconds between passes: each pass retires, sends what is approved and reconciles what is sent.
VENUE_CONFIRM_PASS_INTERVAL_SECONDS = 10

# A SUBMITTED order whose send never showed in Robinhood's listing is FAILED only after this long
# (the listing can lag acceptance); until then it is looked for again every pass.
VENUE_CONFIRM_NO_ORDER_WINDOW_SECONDS = 300

# Robinhood's clock and the database's are not the same clock: a listed order counts as the send
# when it was created at most this long before the send was recorded (and any time after).
VENUE_CONFIRM_CLOCK_SKEW_SECONDS = 120

# A row the reconciler alerted on (ambiguous, undated, unproven, not listed, bind refused) is left
# alone this long, which is also its alert rate: only an operator can resolve it.
VENUE_CONFIRM_ALERT_BACKOFF_SECONDS = 600

# Robinhood's spellings of a time in force -> ProposalTimeInForce names. A preview that names none
# of these proves nothing, so nothing is sent.
ROBINHOOD_TIME_IN_FORCE_WIRE = {"gtc": "GTC", "gfd": "DAY", "day": "DAY"}

ROBINHOOD_PREVIEW_TIME_IN_FORCE_KEY = "time_in_force"

# The shape recorder (``RobinhoodPreviewShape``) names a field only when its key is on the known
# list below; any other key is reported as ``<key>`` (a map keyed by an account number, or an
# identifier field, must never appear). It reports a VALUE only for a key named in the
# time-in-force list, and only when the value is a short token. Exact names, no substring match.
ROBINHOOD_PREVIEW_TIME_IN_FORCE_FIELD_NAMES = frozenset(
    {"time_in_force", "timeInForce", "tif", "duration", "order_duration", "expiration_type"}
)

VENUE_PREVIEW_KNOWN_FIELD_NAMES = ROBINHOOD_PREVIEW_TIME_IN_FORCE_FIELD_NAMES | frozenset(
    {
        "account",
        "buying_power",
        "code",
        "collateral",
        "commission",
        "cost",
        "data",
        "error",
        "estimated_cost",
        "estimated_fees",
        "estimated_price",
        "estimated_proceeds",
        "fees",
        "limit_price",
        "message",
        "order",
        "order_type",
        "preview",
        "price",
        "quantity",
        "result",
        "side",
        "status",
        "success",
        "symbol",
        "total",
        "type",
        "warning",
        "warnings",
    }
)

VENUE_PREVIEW_TOKEN_PATTERN = r"[A-Za-z0-9_ -]{1,24}"

VENUE_PREVIEW_SHAPE_MAX_DEPTH = 8

# The preview diagnostic refuses a limit price nearer the ask than this fraction: a buy must be at
# most (1 - this) x ask, a sell at least (1 + this) x ask.
VENUE_PREVIEW_MIN_DISTANCE_FROM_ASK = Decimal("0.5")

# The fields of a listed order that state how much of it executed.
VENUE_FILLED_QUANTITY_KEYS = ("cumulative_quantity", "processed_quantity")

# A quoted price whose decimal exponent exceeds this is out of range, not a price.
VENUE_QUOTE_MAX_EXPONENT = 30

# Server free text carried into an error message or log: capped so it cannot leak sensitive data.
VENUE_TEXT_MAX_CHARS = 200
