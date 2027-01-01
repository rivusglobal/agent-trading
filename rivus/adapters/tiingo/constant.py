"""Tiingo ingestion constants."""

from __future__ import annotations

from datetime import date, datetime, timezone

from rivus.core.market_data.fields.ingestion.constant import (
    BOOK_VALUE_PS,
    CFO_PS,
    DIV_TTM_PS,
    ROE,
    SALES_PS,
)

# Unified with the existing Tiingo bar adapter / bar_fetch_source_factory, which
# already resolve the single Tiingo account key from TIINGO_KEY. One account,
# one key — no second Tiingo credential (WS-C follow-on).
TIINGO_TOKEN_ENV = "TIINGO_KEY"

# Substring of Tiingo's HTTP 400 body when the account's plan does not entitle
# fundamentals for the requested ticker (verbatim:
# "Free and Power plans are limited to the DOW 30. ..."). Only this exact
# rejection is treated as a per-instrument cannot-serve fact; any other 400
# stays a fail-loud error.
TIINGO_PLAN_TICKER_LIMIT_MARKER = "plans are limited to the DOW 30"

# UNAVAILABLE rows stamped before this date are re-measured after the Tiingo entitlement change,
# and the entitlement canary counts every stamp at or after it as a post-entitlement attempt. It
# is one day past the last stamp the unscoped `tiingo` daily wrote without the entitlement; the
# actual purchase date is unverified.
TIINGO_PLAN_UPGRADE_DATE = date(2026, 10, 13)

# QUARTERLY-cadence Tiingo sources: the seed lookback must comfortably reach a net-new
# instrument's most recent filed quarter even across a reporting gap; the daily window
# ceiling only needs to be wide enough to catch one quarter's filing lag.
TIINGO_SEED_LOOKBACK_DAYS = 400

TIINGO_DAILY_MAX_WINDOW_DAYS = 120

# Fixed first date of the ``tiingo`` and ``tiingo_statements`` fundamentals history.
# A rolling lookback from today is the wrong shape: field_writer appends only strictly
# newer observations, so a seed that starts at today-400d permanently forecloses older
# history. One Tiingo fundamentals GET costs the same for any window, so the floor is
# free. Used as ``IngestionSource.seed_start`` (mutually exclusive with
# ``seed_lookback_days``).
TIINGO_HISTORY_FLOOR = date(2020, 1, 1)

# Request budget of the scheduled `tiingo` fundamentals source. The two plan
# caps are operator-stated and may change: edit them here and every
# derived number follows. The fundamentals entitlement on the prod key is UNVERIFIED.
# The key is shared with bars, ticks, other environments and other sessions, so field
# ingestion takes at most 20% of each cap. Each number is a one-line change.
TIINGO_PLAN_HOURLY_CAP = 10_000

TIINGO_PLAN_DAILY_CAP = 100_000

TIINGO_FIELD_SHARE_OF_CAP = 0.2

TIINGO_FIELD_HOURLY_CEILING = int(TIINGO_PLAN_HOURLY_CAP * TIINGO_FIELD_SHARE_OF_CAP)  # 2,000

TIINGO_FIELD_DAILY_CEILING = int(TIINGO_PLAN_DAILY_CAP * TIINGO_FIELD_SHARE_OF_CAP)  # 20,000

# The day-1 canary: entitlement of the add-on on the prod key is unverified.
TIINGO_CANARY_REQUESTS = 40

# Requests one daily run may spend on seeding + refresh (the backfill's per-day size).
TIINGO_DAILY_REQUESTS = 2500

# A scoped name is refreshed once every N days (stateless rotation by date). At 1 the
# steady state is one request per seeded scoped name per day.
TIINGO_REFRESH_EVERY_DAYS = 1

# A scoped series reaching before this date proves the add-on delivers 2020 history
# (a shallow 400-day seed from before the hold never does): the canary has passed.
TIINGO_CANARY_PROOF_BEFORE = date(2021, 1, 1)

# The free tier serves only the DOW 30 (TIINGO_PLAN_TICKER_LIMIT_MARKER), so a Dow name
# that returns data proves nothing about the add-on: the canary skips these names and
# ignores them as proof, and needs this many other names with deep history. The set is
# a Dow snapshot and may drift by a name or two; the minimum covers that.
TIINGO_CANARY_PROOF_MIN_NAMES = 3

TIINGO_FREE_TIER_DOW30: frozenset[str] = frozenset(
    "AAPL AMGN AMZN AXP BA CAT CRM CSCO CVX DIS GS HD HON IBM JNJ JPM KO MCD MMM MRK "
    "MSFT NKE NVDA PG SHW TRV UNH V VZ WMT".split()
)

# Tiingo statement dataCode (the vendor's own field code) for each field name.
# ROE/BOOK_VALUE_PS/SALES_PS map 1:1 to a real Tiingo overview dataCode.
# CFO_PS/DIV_TTM_PS have no per-share vendor dataCode — they are computed from
# raw statement values, so these strings are honest descriptions of the
# computation (metadata for FieldClientAvailability.fetch_field_id), not a
# programmatic lookup key.
TIINGO_FETCH_FIELD_ID: dict[str, str] = {
    ROE: "roe",
    BOOK_VALUE_PS: "bvps",
    CFO_PS: "ncfo/sharesBasic",
    SALES_PS: "rps",
    DIV_TTM_PS: "sum(payDiv,trailing4q)/sharesBasic",
}

TIINGO_EOD_PRICES_URL_TEMPLATE = "https://api.tiingo.com/tiingo/daily/{symbol}/prices"
# Lists announced ex-dates ahead of the daily row. A beta endpoint: paid plans switch it on in
# the account profile.
TIINGO_SPLITS_URL_TEMPLATE = "https://api.tiingo.com/tiingo/corporate-actions/{symbol}/splits"

# The ``tiingo_bars`` ingestion job: stored 1h and 1d bars of the US names marked at 1h.
CLIENT_TIINGO_BARS = "tiingo_bars"
TIINGO_BAR_FREQUENCIES: tuple[str, ...] = ("1h", "1d")
# The first day Tiingo IEX serves intraday rows.
TIINGO_IEX_HISTORY_START = datetime(2016, 12, 12, tzinfo=timezone.utc)
# The planner's seed window; the job itself always completes the whole history.
TIINGO_BARS_PLAN_WINDOW_DAYS = 30
