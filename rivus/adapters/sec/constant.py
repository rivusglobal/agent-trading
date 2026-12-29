"""SEC EDGAR ingestion constants."""

from __future__ import annotations

from datetime import date

from rivus.core.market_data.fields.ingestion.constant import (
    XBRL_BOOK_VALUE_PS,
    XBRL_CFO_PS,
    XBRL_NEW_SERIES_SUFFIX,
    XBRL_ROE,
    XBRL_SALES_PS,
    XBRL_SHARES_OUTSTANDING,
)

# Base directories of SEC's 13F bulk ZIPs, tried IN ORDER; only an HTTP 404 advances to the next
# . SEC serves newer windows from
# ``datastandardsinnovation``; older windows are still served under ``structureddata``.
SEC_13F_ZIP_BASE_DIRECTORIES: tuple[str, ...] = (
    "https://www.sec.gov/files/datastandardsinnovation/data/form-13f-data-sets",
    "https://www.sec.gov/files/structureddata/data/form-13f-data-sets",
)

HTTP_NOT_FOUND = 404

# Bare ticker -> last 13F quarter-end before it stopped trading (its Form 25-NSE). Some filers
# keep reporting the dead CUSIP, so a later quarter would sum to a fraction of real ownership.
# A ticker that changes CUSIP instead gets a second crosswalk row, never an entry here.
SEC_13F_DELISTED_LAST_QUARTER_END: dict[str, date] = {
    "AES": date(2026, 9, 30),
    "AVB": date(2026, 6, 30),
    "CTRA": date(2026, 3, 31),
    "EA": date(2026, 6, 30),
    "HOLX": date(2026, 3, 31),
    "KVUE": date(2026, 9, 30),
    "TECH": date(2026, 9, 30),
    "WBD": date(2026, 9, 30),
}

# Days of EDGAR daily indexes the new method's job reads again before its own newest day.
XBRL_NEW_INDEX_OVERLAP_DAYS = 5
XBRL_NEW_STATE_DIRNAME = "sec_xbrl_new"
XBRL_NEW_INDEX_STATE_FILE = "_index.json"

XBRL_FUNDAMENTAL_FIELD_NAMES: tuple[str, ...] = (
    XBRL_ROE,
    XBRL_BOOK_VALUE_PS,
    XBRL_CFO_PS,
    XBRL_SALES_PS,
    XBRL_SHARES_OUTSTANDING,
)

# Provenance strings recording what each field is derived from, used as ``fetch_field_id`` on
# the FieldClientAvailability rows. They name the methodology: a stored series whose row names
# another is not appended to (see ``xbrl_job``), so change them whenever the values change.
_SHARES_BASIS = "us-gaap:WeightedAverageNumberOfSharesOutstandingBasic+filing-ops-dim"
_PER_SHARE = f"/{_SHARES_BASIS}"
_STATED = "consolidated,first-filed,filing-fallback,accepted-at:"
_TTM = f"{_STATED}ttm-10k-basis:"
XBRL_FETCH_FIELD_ID: dict[str, str] = {
    XBRL_ROE: f"{_TTM}us-gaap:NetIncomeLoss|ProfitLoss/us-gaap:StockholdersEquity:period-nci",
    XBRL_BOOK_VALUE_PS: f"{_STATED}us-gaap:StockholdersEquity{_PER_SHARE}",
    XBRL_CFO_PS: f"{_TTM}us-gaap:NetCashProvidedByUsedInOperatingActivities{_PER_SHARE}",
    XBRL_SALES_PS: (
        f"{_TTM}net-of-excise:per-tag:us-gaap:Revenues|RevenueFromContractWithCustomer{_PER_SHARE}"
    ),
    XBRL_SHARES_OUTSTANDING: f"{_STATED}{_SHARES_BASIS}",
}

# The next method's series, built and kept current by its own job under their own storage names.
XBRL_NEW_SERIES: dict[str, str] = {
    name: f"{name}{XBRL_NEW_SERIES_SUFFIX}" for name in (XBRL_ROE, XBRL_CFO_PS, XBRL_SALES_PS)
}
_TTM_NEW = f"{_STATED}ttm-10k-quarters+restated-year:"
XBRL_NEW_FETCH_FIELD_ID: dict[str, str] = {
    XBRL_ROE: (
        f"{_TTM_NEW}us-gaap:NetIncomeLoss|ProfitLoss/us-gaap:StockholdersEquity:period-nci:v2"
    ),
    XBRL_CFO_PS: (f"{_TTM_NEW}us-gaap:NetCashProvidedByUsedInOperatingActivities{_PER_SHARE}:v2"),
    XBRL_SALES_PS: (
        f"{_TTM_NEW}net-of-excise:per-tag:us-gaap:Revenues|RevenueFromContractWithCustomer"
        f"|RegulatedAndUnregulated{_PER_SHARE}:v2"
    ),
}
# Version marker folded into ``xbrl_new_build.CompanyState.method`` so companies built before
# single-fetch 17-field fundamentals persistence become due once to write ``sec_fundamentals/``.
XBRL_FUNDAMENTALS_METHOD_ID = "sec_fundamentals:v2"

SEC_EARNINGS_8K_FILING_ORDINAL = "sec_earnings_8k_filing_ordinal"

SEC_STATEMENT_FILING_ORDINAL = "sec_statement_filing_ordinal"

SEC_FILING_DATE_FIELD_NAMES: tuple[str, ...] = (
    SEC_EARNINGS_8K_FILING_ORDINAL,
    SEC_STATEMENT_FILING_ORDINAL,
)

# Provenance strings recording the submissions-endpoint selection each field is
# derived from, used as ``fetch_field_id`` metadata on the
# FieldClientAvailability rows (the same documentation-string convention as
# TIINGO_FETCH_FIELD_ID / XBRL_FETCH_FIELD_ID — honest descriptions of the
# selection, not programmatic lookup keys).
SEC_FILINGS_FETCH_FIELD_ID: dict[str, str] = {
    SEC_EARNINGS_8K_FILING_ORDINAL: (
        "submissions.filings[form=8-K, items contains 2.02].filingDate"
    ),
    SEC_STATEMENT_FILING_ORDINAL: "submissions.filings[form in (10-Q,10-K)].filingDate",
}

SEC_8K_ITEM_MASK = "sec_8k_item_mask"

SEC_8K_ACCESSION_FILER = "sec_8k_accession_filer"

SEC_8K_ACCESSION_SEQUENCE = "sec_8k_accession_sequence"

SEC_8K_FIELD_NAMES: tuple[str, ...] = (
    SEC_8K_ITEM_MASK,
    SEC_8K_ACCESSION_FILER,
    SEC_8K_ACCESSION_SEQUENCE,
)

# Bit position -> 8-K item code (the Form 8-K numbering in force since 2004-08). Stored values
# depend on the positions: only ever append.
SEC_8K_ITEM_CODES: tuple[str, ...] = (
    "1.01", "1.02", "1.03", "1.04", "1.05",
    "2.01", "2.02", "2.03", "2.04", "2.05", "2.06",
    "3.01", "3.02", "3.03",
    "4.01", "4.02",
    "5.01", "5.02", "5.03", "5.04", "5.05", "5.06", "5.07", "5.08",
    "6.01", "6.02", "6.03", "6.04", "6.05", "6.06",
    "7.01",
    "8.01",
    "9.01",
)  # fmt: skip

SIC_SECTOR = "sic_sector"

SIC_INDUSTRY = "sic_industry"

SIC_SUBINDUSTRY = "sic_subindustry"

SEC_SIC_FIELD_NAMES: tuple[str, ...] = (
    SIC_SECTOR,
    SIC_INDUSTRY,
    SIC_SUBINDUSTRY,
)

# Provenance strings for FieldClientAvailability rows. Values are sourced point-in-time from
# each periodic filing's .hdr.sgml header (<ASSIGNED-SIC>); these identifiers stay at their
# original values until stored series are rebuilt in place.
SEC_SIC_FETCH_FIELD_ID: dict[str, str] = {
    SIC_SECTOR: "submissions.sic // 100 (2-digit SIC major group, stamped on periodic filings)",
    SIC_INDUSTRY: "submissions.sic // 10 (3-digit SIC industry group, stamped on periodic filings)",
    SIC_SUBINDUSTRY: "submissions.sic (4-digit SIC code, stamped on periodic filings)",
}

SEC_FORM4_NET_INSIDER_NOTIONAL = "sec_form4_net_insider_notional"

SEC_FORM4_INSIDER_BUYER_COUNT = "sec_form4_insider_buyer_count"

SEC_FORM4_INSIDER_SELLER_COUNT = "sec_form4_insider_seller_count"

SEC_FORM4_OFFICER_NOTIONAL_SHARE = "sec_form4_officer_notional_share"

SEC_FORM4_FIELD_NAMES: tuple[str, ...] = (
    SEC_FORM4_NET_INSIDER_NOTIONAL,
    SEC_FORM4_INSIDER_BUYER_COUNT,
    SEC_FORM4_INSIDER_SELLER_COUNT,
    SEC_FORM4_OFFICER_NOTIONAL_SHARE,
)

# Provenance strings (the same documentation-string convention as
# TIINGO_FETCH_FIELD_ID / SEC_FILINGS_FETCH_FIELD_ID above -- honest
# descriptions of the derivation, not programmatic lookup keys), used as
# ``fetch_field_id`` metadata on the FieldClientAvailability rows.
SEC_FORM4_FETCH_FIELD_ID: dict[str, str] = {
    SEC_FORM4_NET_INSIDER_NOTIONAL: (
        "sum(nonDerivativeTransaction[transactionCode in (P,S)]."
        "shares*pricePerShare, signed +buy/-sell, grouped by filingDate)"
    ),
    SEC_FORM4_INSIDER_BUYER_COUNT: (
        "count(distinct reportingOwnerCik where transactionCode=P, grouped by filingDate)"
    ),
    SEC_FORM4_INSIDER_SELLER_COUNT: (
        "count(distinct reportingOwnerCik where transactionCode=S, grouped by filingDate)"
    ),
    SEC_FORM4_OFFICER_NOTIONAL_SHARE: (
        "sum(|notional| where reportingOwnerRelationship.isOfficer) / "
        "sum(|notional|), grouped by filingDate"
    ),
}

SEC_13F_INSTITUTIONAL_SHARES_HELD = "sec_13f_institutional_shares_held"

SEC_13F_INSTITUTIONAL_HOLDER_COUNT = "sec_13f_institutional_holder_count"

SEC_13F_FIELD_NAMES: tuple[str, ...] = (
    SEC_13F_INSTITUTIONAL_SHARES_HELD,
    SEC_13F_INSTITUTIONAL_HOLDER_COUNT,
)

# Provenance string (not a programmatic lookup key) naming the raw INFOTABLE.tsv
# column and stock-only (SH, no PUTCALL) methodology each 13F field is sourced
# from, used as ``fetch_field_id`` metadata on FieldClientAvailability rows.
SEC_13F_SHARES_FETCH_FIELD_ID = "SSHPRNAMT:stock_only_v2"

SEC_MDNA_TONE_SCORE = "sec_mdna_tone_score"

SEC_MDNA_TEXT_LENGTH = "sec_mdna_text_length"

SEC_MDNA_FIELD_NAMES: tuple[str, ...] = (
    SEC_MDNA_TONE_SCORE,
    SEC_MDNA_TEXT_LENGTH,
)

SEC_MDNA_FETCH_FIELD_ID: dict[str, str] = {
    SEC_MDNA_TONE_SCORE: "vader_tone_score(mdna_text)",
    SEC_MDNA_TEXT_LENGTH: "len(mdna_text)",
}

# Bounded retry of transient faults at the SEC EDGAR HTTP boundary: a connection
# error, a timeout, or HTTP 429/502/503/504. Every other status (401/403/404 ...) is a real
# answer and is never retried. Total attempts per request, delays base * 2**(n-1) capped at the
# max, and a server retry hint honoured as a lower bound but capped.
SEC_HTTP_MAX_ATTEMPTS = 3

SEC_HTTP_RETRY_BASE_DELAY_SECONDS: float = 1.0

SEC_HTTP_RETRY_MAX_DELAY_SECONDS: float = 8.0

SEC_HTTP_RETRY_AFTER_CAP_SECONDS: float = 30.0

SEC_HTTP_RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})

# Most-recently-used SEC submissions documents (main and overflow pages, each, keyed by URL) one
# `HttpSecXbrlClient` holds. One Form 4 / MD&A entry reads its
# CIK's main document plus the overflow pages in its window once per quarter; this bound keeps
# that set for the entry (and a few recent CIKs across SEC sources) without holding every CIK of
# a run. The cache lives as long as the client, i.e. one run.
SEC_SUBMISSIONS_CACHE_MAX_DOCUMENTS = 32

# SEC's published fair-access ceiling (per source IP). The run's one SEC limiter spaces
# request STARTS by 1 / this, whatever the number of threads.
SEC_MAX_REQUESTS_PER_SECOND = 10.0
# The coordination-store partition of the pace every process shares (``SharedSecPace``).
SEC_PACE_PARTITION = "sec-edgar-pace"
SEC_PACE_CONTENTION_WARN_SECONDS = 10.0
SEC_PACE_MAX_WAIT_SECONDS = 60.0

# EVENT-cadence sources (no start-gate age bound, EVENT_FIELD_MAX_AGE_DAYS is None): insider
# filings are frequent, FINRA publishes twice a month, the 13F bulk set once a quarter.
REFRESH_SWEEP_FORM4_DAYS = 7

REFRESH_SWEEP_SEC_13F_DAYS = 30

# EDGAR's Archives host is S3-backed: a key that does not exist (a federal holiday's index)
# answers HTTP 403 with an S3 XML error body, not 404. That exact shape is "no index".
SEC_ARCHIVES_MISSING_KEY_STATUS = 403

SEC_ARCHIVES_MISSING_KEY_BODY_MARKER = "<Code>AccessDenied</Code>"

# Response-body prefix carried by an unexpected-HTTP-status error (no secrets in a body).
HTTP_ERROR_BODY_PREFIX_CHARS = 200

# How far back a SEC daily repair window may reach (sec_form4, sec_filings): a hole opened up
# to ~800 days ago can be re-fetched. The number comes from the architect design (about 2.2
# years, a 120-day clamp plus the ~400-day seed lookback with headroom), not from a measured
# hole-age distribution or a request-volume run.
SEC_REPAIR_MAX_WINDOW_DAYS: int = 800

# Both clients bucket a period by filingDate, so a quarter is final once EDGAR's
# submissions feed has caught up after quarter end.
SEC_PERIOD_FINALITY_LAG_DAYS: int = 2

# How long a table fetched while its quarter is still open is served from cache. It only
# has to outlast peer coalescing: DueSelector already enforces the refresh cadence upstream.
OPEN_PERIOD_CACHE_TTL_SECONDS: int = 3600

# Platform epoch. A cached artifact with no fetched_at stamp (written before
# this rule) is trusted only when its quarter was already final before this date.
PLATFORM_EPOCH: date = date(2026, 8, 5)

# Arrow schema-metadata key carrying the UTC ISO timestamp a period table was fetched at.
SEC_FETCHED_AT_METADATA_KEY: bytes = b"fetched_at"

# Durable read-only per-instrument / per-field outcome records for the SEC XBRL job.
# Stored beside canonical ``fields/`` under
# ``<store_root.parent>/diagnostics/sec_xbrl/<YYYY-MM-DD>/`` so they live on the shared
# NFS mount in Azure Batch and survive container teardown.
SEC_XBRL_OUTCOMES_DIRNAME: str = "diagnostics"
SEC_XBRL_OUTCOMES_SUBDIR: str = "sec_xbrl"
SEC_XBRL_OUTCOME_SCHEMA_VERSION: int = 1
SEC_XBRL_OUTCOME_MAX_REASON_CHARS: int = 256
SEC_XBRL_OUTCOME_RETENTION_DAYS: int = 30
SEC_XBRL_OUTCOME_FILE_MODE: int = 0o444
