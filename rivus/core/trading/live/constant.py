"""Named constants for the v3 live package."""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from typing import get_args

from rivus.core.contracts.portfolio import TradeFillType

# A declined order is logged the first time its reason is declined for the
# instrument, then at most once per this many declines of the instrument (any
# reason), carrying the exact consecutive count (``DeclineLogThrottle``,
# Flapping reasons cannot log once per decline). A venue outage declines every bar on
# every instrument; one log line per decline would be costly per-bar log spam. Same cadence as
# ``VENUE_CLOB_READ_FAILED_LOG_EVERY``.
# ``protective_exit_not_submitted`` is the alert input and
# keeps its own cadence; it is not throttled here.
DECLINE_LOG_EVERY = 100
# Instruments whose decline count is kept at once; the least recently declined
# is evicted past this, so rolling instruments cannot grow the counters without bound.
DECLINE_LOG_MAX_INSTRUMENTS = 256
# The protective-close throttle's own table (``ExecutionEngine._close_decline_log``):
# a close's first decline always logs, so a table smaller than the number of held
# instruments would log every close decline of a large book. Entries are ~100 B,
# so 4096 costs well under 1 MB; above 4096 held instruments declining closes in
# rotation, every such decline logs again.
CLOSE_DECLINE_LOG_MAX_INSTRUMENTS = 4096

# Place-order settle (``place_settlement.settle_place``): listing reads after an unclear answer,
# spaced because a venue listing can lag acceptance by about a second.
PLACE_SETTLE_READS = 2
PLACE_SETTLE_PAUSE_SECONDS = 1.0
# A settle runs under the engine's state lock, so its reads and pauses end within this long;
# past it the order is held, never declined.
PLACE_SETTLE_DEADLINE_SECONDS = 30.0

# ``LiveAdapter``'s fill/status poll cadence for every venue unless its wiring
# overrides it. The class constant of the same value predates this module entry;
# ``RealtimeRuntimeComponents.live()`` needs a named default that is not a
# private class attribute.
LIVE_ADAPTER_POLL_INTERVAL_SECONDS = 0.1

# PendingOrderQueue checkpoint schema (entries-only addendum).
# The writer stays on version 2 (encoded Signals carry ``entries_only``), so an image rollback or
# a mixed fleet never meets a file it cannot read. Version 2 files without ``entries_only`` are
# upgraded on read. Version 3 has content identical to version 2, so it is read but never written.
PENDING_ORDERS_CHECKPOINT_WRITE_VERSION = 2
PENDING_ORDERS_CHECKPOINT_READ_VERSIONS = frozenset({2, 3})
# Optional key: order_id -> "is a closing order" for orders that partly filled
# and keep resting. Written only when non-empty (a DROP run never has any), read as
# optional, so an empty-history file is byte-identical to today's. NOT rollback-safe once
# non-empty: an image that predates the key checks the exact field set before the version
# and refuses the file loudly ("checkpoint fields do not match schema"). Bumping the write
# version would not change that refusal, so the version stays 2. Before rolling back past this
# change, delete only this key from the file (an older image never reads it; only REST runs
# write it). Never clear the whole file: that orphans live resting orders.
PENDING_ORDERS_PARTIAL_HISTORY_KEY = "partial_history"
# Optional key: the ids of queued orders that were closing orders when queued. Written only when
# non-empty, so a file without a closing order is byte-identical to today's. An image that
# predates the key refuses a file that has one: before rolling back past this change, delete
# only this key from the file. Never clear the whole file: that orphans live resting orders.
# Orders restored from a file without the key are not marked closing, so an exit pending
# across the restart that deploys this change is not capped.
PENDING_ORDERS_CLOSING_KEY = "closing_order_ids"
PENDING_ORDERS_CHECKPOINT_REMEDY = (
    "Remedy: start an image that reads this version, or set schema_version to "
    f"{PENDING_ORDERS_CHECKPOINT_WRITE_VERSION} in the file ONLY if its content "
    "matches that shape (a version-3 file from a 0f831ff83b-era image does). "
    "Never delete a non-empty pending-order file: that orphans its pending "
    "orders and their venue submissions (WORKSTREAM F5/F6)."
)

# Strategy runtime state file persisted by ``StateManager`` (schedule/counters/memory).
STRATEGY_STATE_FILE_NAME = "strategy_state.json"
STRATEGY_STATE_SCHEMA_VERSION = 1

# What one corrupt ``trades.wal`` line can raise while ``StateManager`` replays it
# (parse + ``deserialize_trade``); such a line is skipped, counted toward
# ``max_wal_corruption_ratio`` and logged by class (standing order 13). Anything
# else propagates. ``JSONDecodeError``: not JSON; ``UnicodeDecodeError`` (a
# ``ValueError``): not UTF-8; ``KeyError``: a required field missing;
# ``ValueError``: a bad isoformat timestamp; ``TypeError``: the payload is a
# list/int/str/null, or a field has the wrong type (``Decimal(None)``,
# ``fromisoformat(123)``); ``InvalidOperation`` (an ``ArithmeticError``, not a
# ``ValueError``): a non-numeric Decimal string. A Decimal field that is a JSON
# bool/int/float is a ``TypeError`` and a non-finite one (``NaN``/``Infinity``) a
# ``ValueError`` (``_wal_decimal``). ``RecursionError`` (a ``RuntimeError``): a line nested
# deeper than the interpreter limit, which ``json.loads`` cannot parse. ``AttributeError`` is
# not listed: ``data[...]`` runs before any ``data.get``, so a non-dict payload is a TypeError.
WAL_LINE_CORRUPTION_ERRORS: tuple[type[Exception], ...] = (
    json.JSONDecodeError,
    KeyError,
    ValueError,
    TypeError,
    InvalidOperation,
    RecursionError,
)

# What a pending-order or in-flight-order file can raise while parsing: the same set as a WAL
# line (not JSON, missing key, wrong type, non-numeric/non-finite/over-magnitude Decimal, nested
# past the interpreter limit). One tuple, so the two readers cannot drift apart. A file that
# raises one of these is disk corruption and fails startup as ``StateCorruptionError``.
SNAPSHOT_CORRUPTION_ERRORS: tuple[type[Exception], ...] = WAL_LINE_CORRUPTION_ERRORS

# Magnitude bound on a Decimal read back from ``trades.wal``. A finite ``"1E999999999"`` is a
# valid Decimal that overflows or hangs (``int()``, ``format``) whatever consumes the recovered
# book, so a field whose adjusted exponent is past this bound is a corrupt line, skipped and
# counted like any other. The same bound guards the snapshot and both writers.
WAL_DECIMAL_MAX_ABS_ADJUSTED_EXPONENT = 100

# Digit-count bound on a persisted Decimal, so a 100k-digit value cannot make a reader or a
# consumer do unbounded work. Generous on purpose: a Decimal built from a float
# (``Decimal(0.1)``, 55 digits; at most ~770 for the exponents allowed above) is something the
# writer emits, and dropping that fill on restart would lose a real trade.
WAL_DECIMAL_MAX_DIGITS = 1000

# The order paths a WAL line's ``fill_type`` may name: the contract's own ``TradeFillType``
# Literal, read from it (never re-listed) so the writer's vocabulary and the replay's cannot drift.
TRADE_FILL_TYPES: tuple[str, ...] = get_args(TradeFillType)

# ``Trade.reason`` is a short exit/entry label that strategy code sets (user code) and the
# WAL now persists. The WRITER caps it at this many characters so one strategy cannot inflate
# ``trades.wal``, every checkpoint rewrite and the replay's memory; the reader never caps, because
# rejecting a long reason on replay would drop a real fill as corrupt.
WAL_TRADE_REASON_MAX_CHARS = 1000

# Kalshi live adapter. Instruments are ``kalshi:<ticker>``; the production API host is
# the one the engine egress allowlist declares for ``EngineVenue.KALSHI``.
KALSHI_INSTRUMENT_PREFIX = "kalshi:"
KALSHI_PRODUCTION_URL = "https://api.elections.kalshi.com/trade-api/v2"
# Integer cents exist only at the Kalshi wire; everything inside is Decimal dollars.
KALSHI_CENTS_PER_DOLLAR = Decimal("100")
# Stays under Kalshi's basic-tier read limit (20/s), mirroring the prediction adapter's 18/s.
KALSHI_MIN_REQUEST_INTERVAL_SECONDS = 1 / 18
# A paged listing that has not ended after this many pages raises rather than reading as complete.
KALSHI_MAX_PAGES = 100
# One Kalshi price tick: prices are exact multiples of one cent inside [0.01, 0.99].
KALSHI_TICK = Decimal("0.01")
# Wait between the two listing reads that resolve a create whose outcome is unknown.
KALSHI_SETTLE_SECONDS = 1.0
# 4xx statuses that do NOT prove a place-order was refused (request timeout, conflict, too early,
# rate limit, client closed request), on every venue: they resolve like a transport failure.
UNCLEAR_CLIENT_STATUSES = frozenset({408, 409, 425, 429, 499})
# Prefix of the 0600 PEM temp file the secrets loader writes
# (rivus/application/infra/secret_providers/secrets_loader.py).
KALSHI_KEY_FILE_PREFIX = "rivus_kalshi_"
# NOT an order-size cap (the user ruled "no caps"): the adapter has no per-order
# contract or notional ceiling. This only keeps a quantity that cannot be a contract count (it fits
# no 64-bit wire integer) away from ``int()``: a Decimal such as 1E+500000 is finite and whole, and
# ``int()`` on it would build a half-million-digit integer.
KALSHI_MAX_QUANTITY = 10**18
