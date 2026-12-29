"""Constants for the research-only point-in-time A-share ingestion pilot."""

from __future__ import annotations

from typing import Final

ROOT_ENV: Final = "RIVUS_ASHARE_PIT_ROOT"
LICENSE: Final = "research_only"  # no redistribution; every stored row carries it

THROTTLE_MIN_INTERVAL_S: Final = 1.0
THROTTLE_JITTER_S: Final = 0.4
THROTTLE_RETRIES: Final = 3
THROTTLE_CALL_TIMEOUT_S: Final = 60.0  # hard per-call cap: akshare has no socket timeout
THROTTLE_BACKOFF_BASE_S: Final = 2.0

ALL_KEY: Final = "_all"  # chunk key / file stem of a market-wide table

# dataset -> actual vendor recorded in every row's ``source`` column.
DATASET_SOURCE: Final = {
    "listing_sh": "sse",
    "delist_sh": "sse",
    "listing_sz": "szse",
    "delist_sz": "szse",
    "names_sz": "szse",
    "names_sh": "sse",
    "suspensions": "eastmoney",
    "raw_price": "sina",
    "hfq_factor": "sina",
    "qfq_xcheck": "tencent",
    "valuation": "eastmoney",
    # datacenter RPT_SHAREBONUS_DET (fiscal period + implementation notice)
    "dividends": "eastmoney",
    "eps": "eastmoney",
}
# Append-only datasets: a re-ingest that changes a value adds a vintage row instead of overwriting.
VINTAGED: Final = frozenset({"eps", "dividends"})
# Identity of one vendor fact inside a vintaged dataset (the value columns may change).
VINTAGE_KEYS: Final = {
    "eps": ("report_date", "notice_date"),
    "dividends": ("report_date", "notice_date", "ex_date"),
}
MARKET_WIDE: Final = frozenset(
    {"listing_sh", "listing_sz", "delist_sh", "delist_sz", "names_sz", "suspensions"}
)
# Per-symbol sets whose ``date`` column must be an XSHG session inside [start, end].
DAILY: Final = frozenset({"raw_price", "qfq_xcheck", "valuation"})
PIT_QUALITY: Final = {"names_sz": "good", "names_sh": "weak"}  # SH name history is undated
DEFAULT_DATASETS: Final = tuple(DATASET_SOURCE)

SKIP_EMPTY: Final = "empty"
SKIP_VENDOR_ERROR: Final = "vendor_error"
SKIP_UNSUPPORTED: Final = "unsupported_exchange"
SKIP_SCHEMA: Final = "schema"
SKIP_TIMEOUT: Final = "timeout"
SKIP_NO_DELISTED_HISTORY: Final = "vendor_no_delisted_history"  # EM datacenter omits delisted names
# EM datacenter reports without delisted names.
EM_NO_DELISTED: Final = frozenset({"eps", "dividends"})

EXCHANGE_PREFIX: Final = {"SH": "sh", "SZ": "sz"}

# Reader reasons (``Result.reason``) explaining a missing value.
R_NOT_LISTED: Final = "not_listed"
R_STALE_PRICE: Final = "stale_price"
R_NO_PRICE: Final = "no_price"
R_NOT_ANNOUNCED: Final = "not_announced_yet"
R_MISSING_NOTICE: Final = "missing_notice"
R_AFTER_CALENDAR: Final = "announce_after_calendar"
R_SH_UNDATED: Final = "sh_name_history_undated"
R_NO_LISTING_ROW: Final = "no_listing_row"
R_NO_RECENT_DISTRIBUTION: Final = "no_recent_distribution"
R_LEGACY_SCHEMA: Final = "legacy_schema"  # pre-EM (Sina) dividend layout: re-ingest
R_NO_FACTOR: Final = "no_factor_before_anchor"
R_BAD_REPORT_DATE: Final = "bad_report_date"  # non-ISO vendor report_date: skipped loudly
R_EMPTY: Final = SKIP_EMPTY
R_NO_DELISTED_HISTORY: Final = SKIP_NO_DELISTED_HISTORY

STALE_PRICE_SESSIONS: Final = 10  # last bar older than this many sessions before t => stale
PQ_FIRST_NOTICE: Final = "first_notice_value_may_be_restated"
PQ_AS_ANNOUNCED: Final = "as_announced"
PQ_RESTATED: Final = "restated_vintage"

STATUS_OK: Final = "ok"
STATUS_NOT_INGESTED: Final = "not_ingested"  # no data and no skip recorded yet
