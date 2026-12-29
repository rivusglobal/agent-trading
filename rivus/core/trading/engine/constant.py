"""Named constants for the v3 engine package."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

# Engine portfolio snapshots are recorded at most once per this interval
# (``TradingEngine._should_snapshot``); ``sharpe_annualization`` derives the
# snapshot cadence from it, so both read this one value.
SNAPSHOT_MIN_INTERVAL = timedelta(hours=1)
# After a miss, the realtime settlement sweep re-reads the venue
# resolution store for a held generic event at most this often. Matches the
# venue-resolution poller's tick (realtime/constant.py
# VENUE_RESOLUTION_POLL_INTERVAL_SECONDS), the only paper/live writer, so a
# resolution is still picked up within about one poller cadence of being stored.
# Kept here rather than imported from realtime/: the engine does not depend on
# the realtime package.
EVENT_RESOLUTION_STORE_RECHECK = timedelta(seconds=60)
# A realtime engine re-reads a found venue resolution from the store after this long, so
# a record the poller later corrects is not shadowed for the life of the process. A
# backtest store is static during a run and never expires its cache.
FOUND_RESOLUTION_CACHE_TTL = timedelta(minutes=10)
# Days (24/7 venues) or sessions (calendar-bound venues) per year used to
# annualize the engine Sharpe.
TRADING_DAYS_PER_YEAR = 252

# Perp funding. The prefixes whose funding the
# backtest charges, and those it refuses rather than charges zero, are venue descriptor data.
# Tenant-visible reasons an instrument was skipped for lack of faithful funding (fixed text: the
# underlying exception names server paths).
FUNDING_SKIP_REASON_NO_HISTORY = "no stored funding history"
FUNDING_SKIP_REASON_UNUSABLE = "stored funding unusable (non-OKX source or window not covered)"

# A protective exit the engine could not get to the venue logs ERROR
# ``protective_exit_not_submitted`` on its first blocked bar and again every this
# many consecutive blocked bars: immediate on the first, then a bounded reminder
# (one ERROR per bar per instrument is costly log spam). The run-record field carries the live
# count every bar.
PROTECTIVE_EXIT_NOT_SUBMITTED_REPEAT_BARS = 3
# ``live_order_state_unknown_held`` logs ERROR on the first hold of an
# unresolved order and again every this many consecutive holds (per-bar spam guard).
UNKNOWN_ORDER_HELD_LOG_EVERY = 60
# An ``AdapterHalt`` reason is flattened and capped to this many chars
# (same bound as ``order_rejection_log``'s summary): it is persisted on the
# durable engine row, rendered on every engine row and emailed to the owner.
ADAPTER_HALT_REASON_MAX_CHARS = 200
# A running engine's ``field_health`` summary is flattened and
# capped to this many chars (it is persisted on the durable engine row). The
# declared fields are re-verified against their files at most this often (the
# reconnect-time ``reload_static`` hook verifies unconditionally); a daily
# cadence needs no tighter, and each check is one parquet read per declared cell.
FIELD_HEALTH_MAX_CHARS = 200
FIELD_HEALTH_CHECK_INTERVAL_SECONDS = 3600
# Non-fresh cells named in the summary before it says "+N more".
FIELD_HEALTH_LISTED_FINDINGS = 3
# The LiveAdapter reconcile pass. An "absent at the venue" lookup or a
# terminal zero-fill read counts only once the order has been unreconciled this
# long (in its current role: halted, or confirmed cancelled), and only
# ADAPTER_RECONCILE_CONFIRMATIONS consecutive counted reads, at least
# ADAPTER_RECONCILE_CONFIRM_SPACING_SECONDS apart, clear it. 120 s is 12x the
# Polymarket CLOB per-call cap (VENUE_CLOB_CALL_TOTAL_SECONDS) and 8 bars of
# the 15 s rolling contracts: a post or cancel still in flight has landed or
# failed by then. It is a judgement, not a measured bound.
ADAPTER_RECONCILE_MIN_ORDER_AGE_SECONDS = 120.0

ADAPTER_RECONCILE_CONFIRMATIONS = 2
ADAPTER_RECONCILE_CONFIRM_SPACING_SECONDS = 15.0
# A read with no evidence (failed, still live, disagreeing) backs that order off:
# 15 s doubling to 300 s, so a stuck order is not re-read every bar.
ADAPTER_RECONCILE_BACKOFF_INITIAL_SECONDS = 15.0
ADAPTER_RECONCILE_BACKOFF_MAX_SECONDS = 300.0
ADAPTER_RECONCILE_BACKOFF_MAX_EXPONENT = 5
# Per pass: at most this many orders read, and no new venue read is started once
# this much time has passed (a started read is bounded by its own venue cap).
ADAPTER_RECONCILE_MAX_ORDERS_PER_PASS = 2
ADAPTER_RECONCILE_PASS_BUDGET_SECONDS = 20.0

# Max instruments named per field in a field-readiness error / log line. The full
# finding list stays on the exception; the text is bounded because it is written
# into the engine row on a refused start (item overflow limit) and into logs.
FIELD_READINESS_MAX_LISTED_INSTRUMENTS = 5

# Signal.reason on the engine-owned MARKET buy queued by TOP_UP_AND_SELL.
# Entry-retraction paths (pipeline CANCEL / flat-target MARKET hook)
# must leave this order alone — it is part of the exit disposition, not a
# strategy entry the strategy asked to retract.
SUB_MINIMUM_TOP_UP_REASON = "sub_minimum_top_up"

# A spec-less prediction-market mark close is waived of its fee only
# when the close price is within this distance of the payout 0 or 1. Real NBA
# per-game settlement bars close within 0.001 of 0/1 (V4b: 234 at 1.0, 60 at
# float noise <= 0.001; none in between), so 0.005 keeps a 5x margin over the
# observed noise while a contract still trading at 0.97 or 0.99 pays its fee.
# Deliberately NOT the 0.05 D2 warning tolerance, which flags data gaps.
BINARY_PAYOUT_PRICE_TOLERANCE = Decimal("0.005")


# Reference position size for the limit_retreat execution policy when max_position_usd
# is unset. Not a cap: an unset max_position_usd enforces nothing.
DEFAULT_RETREAT_REFERENCE_USD = 1000.0

# Default pre-trade limits applied to every run that does not set its own: gross exposure
# at most 1x decision-time equity, cash never below zero (fully collateralized), and NO
# per-instrument fraction-of-equity cap. A run needing more must say so explicitly.
DEFAULT_MAX_GROSS_LEVERAGE = Decimal("1")
DEFAULT_CASH_FLOOR = Decimal("0")

# Pre-trade admission (PreTradeLimits). An order clipped to nothing is suppressed
# with the first reason; an order the venue minimum pushes back over its room is
# refused with the second.
LIMIT_CLIPPED_TO_ZERO_REASON = "limit_clipped_to_zero"
# ``allow_short=False`` dropped the short part of a sell: all of it, or the part past a close.
LONG_ONLY_SHORT_NOT_SENT_REASON = "long_only_short_not_sent"
LIMIT_EXCEEDED_AFTER_VENUE_ROUNDING_REASON = "limit_exceeded_after_venue_rounding"
PRE_TRADE_LIMIT_CLAMP_CODE = "CLAMP_PRE_TRADE_LIMIT"
# Clipped quantities round DOWN to this quantum so a clip never exceeds its room.
ADMISSION_QUANTITY_QUANTUM = Decimal("1e-18")
# Precision of the clip arithmetic: wide enough that quantizing to the quantum
# cannot overflow for any realistic quantity/price ratio.
ADMISSION_PRECISION = 80
# A requested increase within this of its room is not a clip (Decimal division noise).
ADMISSION_NOTIONAL_TOLERANCE = Decimal("1e-12")
IN_FLIGHT_ORDER_UNPRICED_REASON = "in_flight_order_unpriced"
IN_FLIGHT_ORDER_UNPRICED_DETAIL_MAX_CHARS = 120
ALREADY_AT_TARGET_REASON = "already_at_target"
QUANTITY_TOO_SMALL_REASON = "quantity_too_small"
BINARY_PRICE_OUT_OF_RANGE_REASON = "binary_price_out_of_range"
# D2 r4 (N1): reject reason, WARNING event and status kind of a share-exact (copied) exit
# below the venue minimum; never widened into unrelated shares, retried every tick.
COPIED_EXIT_BELOW_VENUE_MIN_REASON = "copied_exit_below_venue_min"
BPS_PER_UNIT = Decimal("10000")

# Standing order 13. A skipped item's reason is published on the engine status, so it
# is flattened to one line and capped (venue exception text is untrusted).
SKIPPED_ITEM_REASON_MAX_CHARS = 300
SKIPPED_ITEM_ID_MAX_CHARS = 200
# A skip that still holds exposure after this many resolution-store recheck windows
# (one hour at the current 60 s recheck) is escalated on the unmanaged-position alert.
UNMANAGED_ALERT_ESCALATION_RECHECKS = 60
# Pending order ids listed on one unmanaged-position alert (the count stays exact).
UNMANAGED_ALERT_MAX_ORDER_IDS = 20
SKIPPED_ENTRY_BLOCKED_REASON = "instrument_skipped_entry_blocked"
# An engine-sized A-share buy smaller than one 100-share lot, rounded to zero.
A_SHARE_BELOW_ONE_LOT_REASON = "a_share_below_one_lot"
# An order on a whole-share equity venue sized below one whole share.
TOO_SMALL_FOR_ONE_SHARE_REASON = "too_small_for_one_share"
# The settlement sweep keeps its loud stop only when this many open positions or more
# are ALL quarantined: that is a systemic store fault, not one corrupt record.
SETTLEMENT_SYSTEMIC_MIN_POSITIONS = 2

# Backtest fill modelling (thin-bar fills). An undeclared ``max_participation_rate`` is the
# participation bound on every exchange: at most the whole bar. Caps are declared per run.
DEFAULT_BACKTEST_PARTICIPATION_RATE = Decimal("1")
# Fill-timeout horizon (seconds) a live adapter waits and a LIVE_FILL_TIMEOUT MARKET order may
# stay unfilled before its remainder is released (enforced via both ttl_bars and event-time
# expires_at). One value for RivusConfig, EngineConfig and every simulated path that forwards
# the run's setting.
DEFAULT_FILL_TIMEOUT_SECONDS = 5.0
# Minimum volume (shares) for a flat (open == high == low == close) fill bar to be fillable on
# a Polymarket backtest: a thin flat bar is a price carried, not discovered. Persisted bars
# carry no trade count, so volume is the criterion. A MODELLING NUMBER the director must
# confirm, like the rate above.
THIN_FLAT_BAR_MIN_VOLUME = Decimal("20")

# A sealing hold keeps a bucket open past its end; the live NBA hold is poll + lag budget (45s at
# most today). Anything beyond this is a unit mistake (ms passed as s), not a feed lag.
MAX_SEALING_DELAY_SECONDS = 600

# A proposal never expires, so this is its staleness guard: a pending quote, or an approved limit
# at send time, further than this fraction from the bar close goes back to PENDING at the
# refreshed price (a new order hash), so the user re-approves what will actually be sent.
CONFIRM_PRICE_DRIFT_TOLERANCE = Decimal("0.005")
CONFIRM_REASON_NEW_ORDER = "ENGINE_PROPOSED"
CONFIRM_REASON_REQUEST_MOVED = "ENGINE_REQUEST_MOVED"
CONFIRM_REASON_PRICE_DRIFT = "PRICE_DRIFT"
# The port refused a re-quote (revision or cumulative drift cap): the proposal is retired.
CONFIRM_REASON_REPRICE_REFUSED = "REPRICE_REFUSED"
CONFIRM_REASON_REQUEST_CHANGED = "REQUEST_CHANGED"
CONFIRM_REASON_ORDER_CANCELLED = "ORDER_CANCELLED"
CONFIRM_REASON_RESTART = "ENGINE_RESTART"
# The one send of an APPROVED proposal was refused before the parent moved it to SUBMITTED.
CONFIRM_REASON_SEND_REFUSED = "SEND_REFUSED"
CONFIRM_REASON_VENUE_ORDER_ENDED = "VENUE_ORDER_ENDED"
CONFIRM_REASON_TIME_IN_FORCE_CHANGED = "TIME_IN_FORCE_CHANGED"
CONFIRM_REASON_ORDER_KIND_UNSUPPORTED = "ORDER_KIND_UNSUPPORTED"
# Bars between repeat ERROR logs for a SUBMITTED order whose ambiguous submission stays unresolved.
CONFIRM_UNRESOLVED_HOLD_LOG_EVERY = 30
# held-position marks an engine publishes in status.json ``engine_marks``. ``held_count``
# stays the true total; the child is not trusted, so the parent clamps with the same bounds.
ENGINE_MARKS_MAX_POSITIONS = 500
ENGINE_MARKS_MAX_COUNT = 1_000_000
ENGINE_MARK_TEXT_MAX_CHARS = 200

# The one run-end ``strategy_field_coverage_skips`` warning lists at most this many
# (instrument, field, reason) rows; the rest are counted in ``omitted_count``.
STRATEGY_FIELD_COVERAGE_LOG_MAX_ENTRIES = 50

# The run-level tally tracks at most this many distinct (instrument, field, reason) keys so a
# strategy asking for rotating novel ids cannot grow it without bound on a long paper/live
# run; sightings of keys past the cap are counted into the warning's ``omitted_count``.
STRATEGY_FIELD_COVERAGE_MAX_TRACKED_KEYS = 10_000

# Synthetic engine order id of a protective stop (``<prefix><instrument id>``): never queued by
# this version; in a saved paper book it marks a decided exit.
PROTECTIVE_STOP_ORDER_ID_PREFIX = "protective-exit-stop:"
LOSS_LIMIT_ORDER_ID_PREFIX = "loss-limit:"

# Halt reasons the owner's email explains in its own words.
RECOVERED_ORDER_UNRESOLVED_REASON = "recovered in-flight order unresolved"
RECOVERED_ORDER_FILLED_REASON = "recovered order filled before the restart"
TWAP_EXITS_ONLY_REASON = "twap orders are not supported live, exits only"

# Shown to the owner (status row, bot page, email). No numbers: alerting pages once per
# distinct "<instrument>: <reason>", and the refused weight moves every step.
OVERSIZED_INTENT_REASON = (
    "order not placed: its size is above 100% of account equity. Lower the order size "
    "or add capital. That step placed nothing new or larger; exits and reductions still run"
)
# Suppression reason of a signal held back because its step had such a refusal.
HELD_BACK_REASON = "oversized_step_new_risk_held_back"
# Suppression reason of a new entry while a restarted live bot lost its loss-limit record.
LOSS_RECORD_LOST_CLOSE_ONLY_REASON = "loss_limit_record_lost_close_only"

# A buy cut to the cash there is: the size step it rounds down to, and the smallest value worth
# an order (leftover cents after another fill are not a position).
CUT_BUY_STEP = Decimal("0.00000001")
MIN_CUT_BUY_NOTIONAL = Decimal("1")
