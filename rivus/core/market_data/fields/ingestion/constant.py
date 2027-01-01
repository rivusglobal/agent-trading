"""Ingestion-wide constants: the shared client identifiers, run limits and refresh policies.

Constants owned by a single vendor live in ``rivus/adapters/<vendor>/constant.py``. Shared
options-IV field names are defined once in ``rivus/core/market_data/fields/constant.py`` and
imported from there. Client
identifiers (the ``client`` column on
:class:`~rivus.core.market_data.catalog.field_client_availability.FieldClientAvailability`)
that the generic ingestion sets reference are constants here too.
"""

from __future__ import annotations

from datetime import date, time
from types import MappingProxyType
from typing import Final, Mapping

from rivus.core.market_data.fetch.errors import VenueQuotaExhaustedError, VenueRateLimitError
from rivus.core.market_data.fields.field.errors import (
    FieldSeriesDivergedError,
    FieldSeriesWriteContentionError,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily

NOT_A_UNIT_SKIP_ERRORS: tuple[type[Exception], ...] = (
    VenueQuotaExhaustedError,
    VenueRateLimitError,
    FieldSeriesWriteContentionError,
    FieldSeriesDivergedError,
)

# End-of-day America/New_York instant for date-only US filing/publish stamps:
# 23:59 ET converts to 04:59Z next day (EST) / 03:59Z next day (EDT), strictly after
# NYSE regular/after-hours close and daily bar end (D+1 00:00Z).
FILING_TIME_ET: Final = time(23, 59)


# ---------------------------------------------------------------------------
# Client identifiers (the availability ``client`` column).
# ---------------------------------------------------------------------------
CLIENT_TIINGO = "tiingo"
# Tiingo statement fields: a separate, MANUAL_ONLY source on the same Tiingo
# account/credential/rate bucket (Venue.FIELD_INGESTION), so the scheduled `tiingo`
# source never writes them. Its availability rows carry this client key.
CLIENT_TIINGO_STATEMENTS = "tiingo_statements"
# China A-share quarterly statements from Sina, stamped at the company announcement date.
CLIENT_ASHARE_STATEMENTS = "ashare_statements"
# China A-share non-OHLCV fields from Tushare Pro (token-gated via TUSHARE_TOKEN).
CLIENT_TUSHARE_DAILY_BASIC = "tushare_daily_basic"
CLIENT_TUSHARE_MARGIN_DETAIL = "tushare_margin_detail"
CLIENT_TUSHARE_STOCK_BASIC = "tushare_stock_basic"
CLIENT_TUSHARE_HK_HOLD = "tushare_hk_hold"
CLIENT_ETF_PREMIUM = "etf_premium_derived"
CLIENT_SHARES_OUTSTANDING = "polygon_ticker_details"
# SEC EDGAR XBRL companyfacts is the availability ``client`` stamped on the four
# xbrl_* fundamentals fields. A DISTINCT source from Tiingo/Polygon's identically
# named ratios (a naming decision): SEC and a data vendor compute these on
# different methodologies and restatement timing, so the SEC series lives under
# ``xbrl_``-prefixed names and must not be blended with the vendor ``roe`` series.
CLIENT_SEC_XBRL = "sec_xbrl"
# SEC EDGAR's submissions endpoint is the availability ``client`` stamped on the
# two sec_*_filing_ordinal fields. Deliberately NOT a reuse of CLIENT_SEC_XBRL:
# the availability row's ``client`` names the serving endpoint, and labelling
# submissions-sourced data ``sec_xbrl`` would mislead an operator reading the
# catalog into thinking it came from companyfacts. No preference-rank
# interaction arises — no other client serves these two field names.
CLIENT_SEC_SUBMISSIONS = "sec_submissions"
# SEC EDGAR's submissions endpoint top-level ``sic`` field stamped on periodic filings
# for numeric SIC hierarchy fields (sic_sector, sic_industry, sic_subindustry). Distinct
# from CLIENT_SEC_SUBMISSIONS so filing-date ordinals and SIC classifications stay independent.
CLIENT_SEC_SIC = "sec_sic"
# The same submissions endpoint, serving every 8-K's item codes and accession number.
CLIENT_SEC_8K_ITEMS = "sec_8k_items"
# The Polygon Stock Financials API (``/vX/reference/financials``) serves the
# EQ-009 per-share fundamentals for the full universe (the Tiingo job is the
# alternative). This is the availability ``client`` stamped on the
# five fundamentals fields when the Polygon job fills them.
CLIENT_POLYGON_FUNDAMENTALS = "polygon_financials"
# Clients that append to the same series files, so a repair that re-fetches a series drops
# the rows of every one of them. One family each (``index_ingestion_sources``).
SHARED_SERIES_CLIENTS: tuple[frozenset[str], ...] = (
    frozenset({CLIENT_TIINGO, CLIENT_TIINGO_STATEMENTS, CLIENT_POLYGON_FUNDAMENTALS}),
)
# Crosswalk provenance value written for a CUSIP resolved via Polygon reference.
CROSSWALK_PROVENANCE_POLYGON = "polygon"
CROSSWALK_PROVENANCE_OPENFIGI = "openfigi"
# SEC N-PORT-P ETF baskets published to the cold store: no fields, no availability rows.
CLIENT_NPORT_BASKET = "nport_basket"
# `PeriodFetchSource` clients (raw-document tiered cache, not the
# float-only field registry). CLIENT_SEC_MDNA is a distinct availability
# client from CLIENT_SEC_XBRL/CLIENT_SEC_SUBMISSIONS above -- it names the
# filing-full-text/MD&A endpoint, sharing only the underlying throttled EDGAR
# HTTP client (`SharedClientPool`/`ClientKey.SEC_EDGAR`), not the endpoint.
CLIENT_SEC_MDNA = "sec_mdna"
# SEC Form 4 (insider transaction) filings, same EDGAR submissions +
# Archives endpoints as CLIENT_SEC_MDNA -- a DISTINCT availability client
# because it names the Form-4-specific numeric derivation, not the raw
# fetch/cache endpoint (which is shared). Unlike CLIENT_SEC_MDNA/
# CLIENT_FMP_TRANSCRIPT/CLIENT_INTRINIO_SENTIMENT above, this one HAS a
# registered IngestionSource owner from day one (sec_form4_source.SOURCE) --
# it is intentionally excluded from the `PeriodFetchSource` ownership allowlist in
# tests/v3/data/test_period_fetch_source_ownership.py.
CLIENT_SEC_FORM4 = "sec_form4"
# FINRA's public consolidatedShortInterest Query API (bi-monthly settlement
# short interest, api.finra.org -- no auth). A DISTINCT client from any future
# Reg SHO DAILY short-SALE-VOLUME source: both are FINRA-published, but this
# one is a bi-monthly settlement POSITION and a daily-volume field would be a
# different cadence entirely -- keep them on separate CLIENT_* constants so the
# two can never be silently blended under one availability client.
CLIENT_FINRA_SHORT_INTEREST = "finra_short_interest"
# SEC's quarterly bulk Form 13F dataset (institutional ownership), served from
# a SEPARATE static-file host (www.sec.gov/files/structureddata/...) from the
# EDGAR API/Archives hosts CLIENT_SEC_XBRL/CLIENT_SEC_SUBMISSIONS/
# CLIENT_SEC_FORM4 use -- a whole-market, once-per-window bulk fetch (same
# fetch shape as CLIENT_FINRA_SHORT_INTEREST), never a PeriodFetchSource.
CLIENT_SEC_13F = "sec_13f"

# Hours of one scheduled run a paced source may spend (the job deadline is 6h).
FIELD_INGESTION_PACED_RUN_HOURS = 5
# Index scope of the scheduled `tiingo` source: S&P 500 ever-members over this window
# (membership exists only from RENAMES_AUDITED_FROM, a known limit).
TIINGO_SCOPE_ETF_INSTRUMENT_ID = "us_equity:SPY"
TIINGO_SCOPE_START = date(2023, 1, 1)
# Polygon (Massive) API key — one held credential serving both the CUSIP->ticker
# crosswalk enrichment and the shares_outstanding field. Absent => the real HTTP
# client fails loudly (no silent fallback).
POLYGON_API_KEY_ENV = "POLYGON_KEY"
# Re-measure UNAVAILABLE rows stamped before the Polygon key was provisioned.
POLYGON_ONBOARDING_REMEASURE_AFTER = date(2026, 12, 14)
# Tushare Pro API token for A-share non-OHLCV fields. Absent => HttpTushareClient fails loudly
# when invoked directly; scheduled runs treat Tushare sources as NOT_ENTITLED via
# CREDENTIAL_OPTIONAL_CLIENTS.
TUSHARE_TOKEN_ENV = "TUSHARE_TOKEN"
# SEC EDGAR needs no API key (public API), but its fair-access policy REQUIRES a
# real declared contact User-Agent (a company/name + admin email). This is NOT a
# credential — it is a required request header — so it has its own env var and its
# own error (SecUserAgentNotConfiguredError), not CredentialsNotConfiguredError.
# The real client reads a contact string from here and FAILS LOUD if unset or if
# it still looks like a placeholder; a fallback default would violate SEC policy
# silently, which the charter forbids.
SEC_XBRL_USER_AGENT_ENV = "SEC_XBRL_USER_AGENT"
BLS_USER_AGENT_ENV = "BLS_USER_AGENT"


# The strategy param naming the wallets whose positions snapshots an engine produces: a list of
# canonical lowercase addresses (a wallet is data). Not ``required_fields``: those names
# are resolved as stored series by prewarm, readiness and the load plan, and a snapshot is not one.
WALLET_POSITIONS_PARAM = "positions_wallets"
# Longest ``positions_wallets`` list a strategy may declare: a bound on what the launch API
# exposes (each wallet is a Data API reader), NOT a cap on the markets a wallet holds.
WALLET_POSITIONS_MAX_DECLARED_WALLETS = 20
# A backtest stages each followed wallet's folded positions history as one
# JSON file ``<run-private field root>/<this dir>/<wallet>.json``, read by the child. The schema
# tag is checked on read: a file of another layout raises, it is never reinterpreted.
WALLET_POSITIONS_HISTORY_DIRNAME = "wallet_positions"
WALLET_POSITIONS_HISTORY_SCHEMA = "wallet-positions-history-v1"

# Errors a discovery fetch or Gamma resolve may raise, counted not propagated: transport
# (RuntimeError incl. retries exhausted, OSError), the Data API's typed payload/reject errors
# and row-parse errors (ValueError, KeyError, decimal.InvalidOperation is an ArithmeticError).
WALLET_FLOW_DISCOVERY_FETCH_ERRORS: tuple[type[Exception], ...] = (
    RuntimeError,
    OSError,
    ValueError,
    KeyError,
    ArithmeticError,
)
# Lease TTL: shorter than MAX_CONSECUTIVE_FAILURES 1m bars, so a crashed holder's
# lease lapses before its restarted successor (which skips while it waits) gives up.
FIELD_PRODUCER_LEASE_TTL_SECONDS = 180
FIELD_PRODUCER_LEASE_PK = "field-producer-lease"
FIELD_PRODUCER_LEASE_KEY_PREFIX = "field-producer/"
# Directory (under rivus-database/) holding each paper engine's wallet-positions activation
# file ``wallet_positions_<wallet>.activation.<engine id>.json``.
FIELD_PRODUCER_WATERMARK_DIRNAME = "field_producers"
ACTIVATION_SUFFIX = ".activation"

# Per-share fundamentals field names shared by the Tiingo and Polygon fundamentals sources.
ROE = "roe"
BOOK_VALUE_PS = "book_value_ps"
CFO_PS = "cfo_ps"
SALES_PS = "sales_ps"
DIV_TTM_PS = "div_ttm_ps"

TIINGO_FUNDAMENTAL_FIELD_NAMES: tuple[str, ...] = (
    ROE,
    BOOK_VALUE_PS,
    CFO_PS,
    SALES_PS,
    DIV_TTM_PS,
)


# SEC XBRL share-basis fields: stored as filed, split-adjusted on read. Per-share dollar
# fields divide by ``split_factor``; share-count fields multiply by ``split_factor`` so
# ``$close * field("xbrl_shares_outstanding")`` reproduces point-in-time market cap.
XBRL_ROE = "xbrl_roe"
XBRL_BOOK_VALUE_PS = "xbrl_book_value_ps"
XBRL_CFO_PS = "xbrl_cfo_ps"
XBRL_SALES_PS = "xbrl_sales_ps"
XBRL_SHARES_OUTSTANDING = "xbrl_shares_outstanding"
# Series of the next SEC XBRL method, built beside the ones in use.
XBRL_NEW_SERIES_SUFFIX = "_m2"
# Public field name -> active storage series name (parquet dir, availability row, ledger key)
# served to readers. Public names and split-adjustment keys stay keyed on public names.
# Rollback: empty this map and restore xbrl_source.SOURCE.current_fetch_field_ids.
FIELD_READ_STORAGE_NAMES: Mapping[str, str] = MappingProxyType(
    {
        XBRL_ROE: f"{XBRL_ROE}{XBRL_NEW_SERIES_SUFFIX}",
        XBRL_CFO_PS: f"{XBRL_CFO_PS}{XBRL_NEW_SERIES_SUFFIX}",
        XBRL_SALES_PS: f"{XBRL_SALES_PS}{XBRL_NEW_SERIES_SUFFIX}",
    }
)
FIELD_PUBLIC_NAMES_BY_STORAGE: Mapping[str, str] = MappingProxyType(
    {storage: public for public, storage in FIELD_READ_STORAGE_NAMES.items()}
)


def read_storage_field_name(field_name: str) -> str:
    """Return the storage series name (folder, catalog row, ledger key) for ``field_name``."""
    return (
        FIELD_READ_STORAGE_NAMES[field_name]
        if field_name in FIELD_READ_STORAGE_NAMES
        else field_name
    )


def public_field_name(field_name: str) -> str:
    """Return the public field name for ``field_name`` (identity when not storage-aliased)."""
    return (
        FIELD_PUBLIC_NAMES_BY_STORAGE[field_name]
        if field_name in FIELD_PUBLIC_NAMES_BY_STORAGE
        else field_name
    )


# The ``mode`` of the field-ingestion job that builds them (``xbrl_new_build``).
FIELD_INGESTION_XBRL_NEW_JOB_MODE = "xbrl_new"
SHORT_INTEREST_SHARES = "short_interest_shares"
SEC_13F_INSTITUTIONAL_SHARES_HELD = "sec_13f_institutional_shares_held"
SPLIT_MULTIPLIED_FIELD_NAMES: frozenset[str] = frozenset(
    {
        XBRL_SHARES_OUTSTANDING,
        SHORT_INTEREST_SHARES,
        SEC_13F_INSTITUTIONAL_SHARES_HELD,
    }
)
SPLIT_ADJUSTED_FIELD_NAMES: frozenset[str] = frozenset(
    {
        XBRL_BOOK_VALUE_PS,
        XBRL_CFO_PS,
        XBRL_SALES_PS,
        XBRL_SHARES_OUTSTANDING,
        SHORT_INTEREST_SHARES,
        SEC_13F_INSTITUTIONAL_SHARES_HELD,
        DIV_TTM_PS,
    }
)


ETF_PREMIUM = "etf_premium"


SHARES_OUTSTANDING = "shares_outstanding"


# Batch catalog I/O. The production catalog is a Postgres in another
# region (~60 ms per round trip), so a per-entry read/write of every field row made the DB
# ~55% of a 3h40m SEC run. ``run_ingestion_plan`` prefetches and upserts the catalog rows of
# this many entries per round trip (job payload key ``db_batch_size`` overrides it), and
# flushes a partly-filled batch once its oldest entry has waited this long, because a slow
# source (SEC Form 4, ~12 s per entry) would otherwise sit ~20 min on an unflushed batch.
FIELD_INGESTION_DB_BATCH_SIZE = 100
FIELD_INGESTION_FLUSH_INTERVAL_SECONDS = 30.0
# One entry per round trip is the pre-batching behaviour, byte for byte: no buffer is built.
FIELD_INGESTION_UNBATCHED_DB_BATCH_SIZE = 1

# Entry lifecycle. How many plan entries ``run_ingestion_plan`` keeps in
# flight (job payload key ``entry_width``). One is serial; the run is the same code at any
# width, only the dispatcher differs. Above one, every planned source must be listed below
# (audited: its shared clients are locked, it reads only its own catalog rows and writes only
# its own series files) and the run must batch catalog I/O (``db_batch_size`` > 1).
FIELD_INGESTION_SERIAL_ENTRY_WIDTH = 1
# Under requests.Session's default connection pool (10), so no width discards connections.
FIELD_INGESTION_MAX_ENTRY_WIDTH = 8
FIELD_INGESTION_CONCURRENT_CLIENTS: frozenset[str] = frozenset(
    {
        CLIENT_SEC_XBRL,
        CLIENT_SEC_SUBMISSIONS,
        CLIENT_SEC_SIC,
        CLIENT_SEC_8K_ITEMS,
        CLIENT_SEC_MDNA,
        CLIENT_SEC_FORM4,
        CLIENT_SEC_13F,
        CLIENT_ASHARE_STATEMENTS,
        CLIENT_FINRA_SHORT_INTEREST,
        CLIENT_POLYGON_FUNDAMENTALS,
        CLIENT_TUSHARE_DAILY_BASIC,
        CLIENT_TUSHARE_MARGIN_DETAIL,
        CLIENT_TUSHARE_STOCK_BASIC,
        CLIENT_TUSHARE_HK_HOLD,
    }
)

# ``run_ingestion_plan`` emits one ``field_ingestion_progress`` line per this
# many plan entries, so a multi-hour run is visibly alive in the job log.
PROGRESS_LOG_EVERY_ENTRIES = 100

# The exception classes ``run_ingestion_plan`` isolates to the entry that raised
# them (that source is marked FAILED; its later entries and every other source
# still run; the job still exits non-zero). They cover what a vendor source raises
# at its I/O boundary: HTTP/connection faults (``VenueHTTPError`` and every
# ``requests`` exception are ``OSError``s), venue and credential errors
# (``TransientVenueError``, ``CredentialsNotConfiguredError`` are ``RuntimeError``s)
# and malformed payloads (``ValueError``, ``KeyError``/``IndexError``). They are
# broader than the vendor boundary: an own-code ``KeyError`` or
# ``NotImplementedError`` is isolated too (still FAILED, still exit non-zero).
# ``TypeError``, ``AttributeError``, ``NameError`` and ``AssertionError`` are not
# isolated and abort the whole run.
SOURCE_ISOLATED_ERRORS: tuple[type[Exception], ...] = (
    RuntimeError,
    OSError,
    ValueError,
    LookupError,
)

# A source whose last this-many entries all FAILED stops for the rest of the run (it is
# still FAILED and the job still exits non-zero). A revoked key or missing credential
# fails every entry; without this the run would call the vendor once per planned entry
# (thousands) and log as many errors.
MAX_CONSECUTIVE_SOURCE_FAILURES = 5
# Diverged series are per-series damage and do not count toward the streak above; this many in
# a row (a wrong or unmounted data root, not damaged series) still stops the source.
MAX_CONSECUTIVE_DIVERGED_FAILURES = 50

# Sources whose vendor is not provisioned yet (the Polygon secret is a placeholder). When
# such a source's declared credential is absent at run start it is recorded ONCE as
# NOT_ENTITLED, excluded from the plan, and never run per entry; the job still exits 0.
# Sources NOT listed keep failing loud on a missing credential.
CREDENTIAL_OPTIONAL_CLIENTS: frozenset[str] = frozenset(
    {
        CLIENT_POLYGON_FUNDAMENTALS,
        CLIENT_SHARES_OUTSTANDING,
        CLIENT_NPORT_BASKET,
        CLIENT_TUSHARE_DAILY_BASIC,
        CLIENT_TUSHARE_MARGIN_DETAIL,
        CLIENT_TUSHARE_STOCK_BASIC,
        CLIENT_TUSHARE_HK_HOLD,
    }
)

# Per-source failure tolerance. One transient fault among thousands of entries
# must not fail the whole run and page. A source whose FAILED entries are at most this share
# of its attempted entries (completed + cannot-serve + failed + throttled; never the skipped
# or unserved ones) ends DEGRADED (exit 0); above it, FAILED. The comparison is
# ``failed / attempted <= ratio``, so a source exactly at the tolerance passes.
FIELD_INGESTION_FAILURE_TOLERANCE_RATIO: float = 0.01
# Below this many attempted entries the ratio is meaningless (1 failure in 5 entries is 20 %,
# 1 in 99 is already above 1 %), so ANY failure still FAILS the source.
FIELD_INGESTION_TOLERANCE_MIN_ATTEMPTED = 100

# Standing order 13: a failing source or instrument is skipped loudly (counted, logged, listed in
# the run summary as a skipped unit); the run does not fail for it. The run fails only when a
# source FAILED and NO entry of any source was served (IngestionRunResult.nothing_usable); a
# partial run exits 0 and is recorded RunState.PARTIAL.
# Skipped units listed individually in the run summary; the rest are counted, not stored.
FIELD_INGESTION_SKIPPED_UNITS_MAX: int = 200
# Instrument ids listed per skipped unit in the record; the exact count is kept beside them.
SKIPPED_UNIT_MAX_LISTED_INSTRUMENTS: int = 10
# A failed entry's step Counter carries its error class under this key prefix (one count key per
# class), so it reaches the run loop through the same channel as every other disposition.
FAILED_ERROR_TYPE_KEY_PREFIX = "failed_type:"


# The 13F bulk-ZIP history floor (2019q2..2023q4 calendar-quarter ZIPs, the 01jan2024-29feb2024
# transition window, and the post-2024 rolling 3-month windows).
SEC_13F_HISTORY_FLOOR = date(2019, 1, 1)

# ---------------------------------------------------------------------------
# Refresh policies: the longest an instrument goes unchecked, per source.
# ---------------------------------------------------------------------------
# Every run (the original daily behaviour): the derived/daily sources. `tiingo` uses
# TIINGO_REFRESH_EVERY_DAYS, the Tiingo entitlement rotation, so its scoped pass is unchanged.
REFRESH_SWEEP_EVERY_RUN_DAYS = 1
# Quarterly-fundamental sources. The SEC-read ones are triggered by EDGAR's daily filing
# index; tiingo and polygon_fundamentals are vendor-lagged, so no trigger is
# declared for them and this sweep is their only detector of a new filing. Either way it
# must leave room under the QUARTERLY start-gate bound: sweep + QUARTERLY natural
# gap <= that bound (tested).
REFRESH_SWEEP_QUARTERLY_DAYS = 14

# ---------------------------------------------------------------------------
# Publication calendar: the dates a vendor publishes something new, as data.
# ---------------------------------------------------------------------------
# Generated years, inclusive. A calendar that ends is a calendar that stops triggering
# (the safety sweep then covers), so the end is declared here, far enough to outlive the
# job and cheap enough (24 dates a year) to scan per instrument.
PUBLICATION_CALENDAR_FIRST_YEAR = 2024
PUBLICATION_CALENDAR_LAST_YEAR = 2040
# EDGAR's daily index of day D is written after D's dissemination closes (evening US
# Eastern), so a 06:00 UTC run (02:00 Eastern) cannot rely on D-1. The feed asks only for
# days at least this many days before the run date; a filing newer than that is seen on a
# later run (PR F2).
SEC_DAILY_INDEX_PUBLICATION_LAG_DAYS = 2
# FINRA disseminates the short-interest report this many NYSE sessions after settlement.
FINRA_DISSEMINATION_LAG_BUSINESS_DAYS = 7
# HKEX publishes quarterly Stock Connect northbound holdings on the 5th Northbound trading day
# after quarter-end; equals the Tushare hk_hold job's own publication lag.
HK_HOLD_QUARTERLY_PUBLICATION_LAG_NORTHBOUND_DAYS = 5

# ---------------------------------------------------------------------------
# Field prewarm completed-check stamp
# ---------------------------------------------------------------------------
# A prewarm dispatch that returns normally proves a series complete only up to
# ``today - lag``: a vendor publishes a day's data some days after the day, so a fetch
# today cannot prove the last few days empty. No source declares its own publication
# lag, so the bound is per family. SEC: EDGAR's daily index of day D is reliable only
# from D+2 (``SEC_DAILY_INDEX_PUBLICATION_LAG_DAYS``). FUNDAMENTALS_VENDORS: the widest
# is FINRA's 7 business days after settlement, about 10 calendar days with a weekend;
# Tiingo / Polygon fundamentals lag filings by days too. MARKET_DERIVED: exchange feeds
# and bar-derived fields close the day they describe, so one day.
FIELD_PREWARM_PUBLICATION_LAG_DAYS: Mapping[IngestionFamily, int] = {
    IngestionFamily.SEC: SEC_DAILY_INDEX_PUBLICATION_LAG_DAYS,
    IngestionFamily.FUNDAMENTALS_VENDORS: 10,
    IngestionFamily.MARKET_DERIVED: 1,
}
# The daily run starts 06:00 UTC, before a US-day publication: a publication is visible to
# a run this many days after its date, so a check ON the date has not seen it.
PUBLICATION_VISIBLE_AFTER_DAYS = 1
# A 13F bulk dataset covers the filings received over this many months from the
# quarter-end month; SEC publishes the bulk ZIP up to ~2 weeks after that window closes.
SEC_13F_WINDOW_MONTHS = 3
SEC_13F_PUBLICATION_LAG_DAYS = 15

# ---------------------------------------------------------------------------
# Run budget
# ---------------------------------------------------------------------------
# Seconds before the Batch deadline (``ACTIVE_DEADLINE_SECONDS["field_ingestion"]``) at
# which the run stops taking new entries, so it ends cleanly instead of being SIGTERMed.
# The deadline is checked at an entry boundary, so the margin must cover everything that
# can follow the last check: one entry (the worst measured shape is a rate-limit retry
# ladder of 220 s plus a fetch of a few seconds), the other pass's plan resolution and
# the job-store status write. 900 s is 15 minutes, about 4x the worst single entry; it
# costs 4% of the 21,600 s deadline. ASSUMPTION, not a measurement: revisit when a
# truncated run's `field_ingestion_run_truncated` elapsed_s shows the real tail.
FIELD_INGESTION_STOP_MARGIN_SECONDS: float = 900.0

# How many days past its ``safety_sweep_days`` an instrument may wait unserved before the
# run fails with ``IngestionStarvationError``. One day, because the start-gate
# bounds leave one day (QUARTERLY: sweep 14 + natural gap 120 = 134 <= 135; DAILY:
# 3 + 1 <= 5): a missed run is tolerated, a second one pages.
FIELD_INGESTION_STARVATION_SLACK_DAYS: int = 1

# ---------------------------------------------------------------------------
# Durable run summary + heartbeat
# ---------------------------------------------------------------------------

# A killed Batch task's stdout vanishes with its node, so the run writes its counters to the
# job record this often: a run killed at any point leaves evidence at most this old.
FIELD_INGESTION_HEARTBEAT_INTERVAL_SECONDS: float = 900.0

# Job-meta key holding the run summary (the job record is one store item rewritten on every
# update; the summary is bounded so it can never push the item toward the store's size limit).
FIELD_INGESTION_RUN_SUMMARY_META_KEY = "run_summary"

# ``field_ingestion`` job-meta ``mode`` of a single registered-source run (no ``family``, no
# ``coverage``): the MCP ``run_ingestion_source`` path. Not an ``IngestionMode``: it plans no
# daily/backfill pass, it runs one explicit source over one explicit window.
FIELD_INGESTION_SOURCE_JOB_MODE = "source"
# ``mode`` of a job that repairs lost series and fetches older history for named fields and
# instruments (``rivus.application.market_data.fields.prewarm.ensure_series_history``).
FIELD_INGESTION_ENSURE_JOB_MODE = "ensure"
# ``mode`` of a tenant-isolated BYO-key fetch job writing only to a user's private field root.
FIELD_INGESTION_ENSURE_PRIVATE_JOB_MODE = "ensure_private"
# Most instruments one ensure job may name: a large equity universe, inside the job deadline.
FIELD_INGESTION_ENSURE_MAX_INSTRUMENTS: int = 1000

# Longest inclusive window one ``run_ingestion_source`` call may ask for. The job inherits the
# 21,600 s ``field_ingestion`` deadline and the NBA sources fetch one game at a time, so a
# month is the largest span that reliably finishes; a season backfill is several calls.
FIELD_INGESTION_SOURCE_MAX_WINDOW_DAYS: int = 31

# Most instruments one ``run_ingestion_source`` call may name: a manual source plans one entry
# per instrument, so the list bounds the work the window cap alone does not.
FIELD_INGESTION_SOURCE_MAX_INSTRUMENTS: int = 100

# Longest instrument id (a game slug or a wallet address is well under this).
FIELD_INGESTION_SOURCE_MAX_INSTRUMENT_LENGTH: int = 64

# Serialized-JSON byte bound of the summary. Per-source detail is dropped (non-OK sources
# kept first, then by client name) until it fits, and `sources_truncated` says so.
FIELD_INGESTION_RUN_SUMMARY_MAX_BYTES: int = 16_384

# Longest error message kept per recorded failure, and most failures kept.
FIELD_INGESTION_RUN_SUMMARY_MAX_ERROR_CHARS: int = 500
FIELD_INGESTION_RUN_SUMMARY_MAX_FAILURES: int = 10


# ---------------------------------------------------------------------------
# N-PORT basket publishing.
# ---------------------------------------------------------------------------
# The ETFs the daily ``nport_basket`` cron publishes (a subset of ETF_CIK_BY_INSTRUMENT_ID).
NPORT_BASKET_SCHEDULED_ETFS: tuple[str, ...] = ("us_equity:SPY",)
# CUSIPs sent to Polygon between crosswalk-overlay writes.
NPORT_CUSIP_RESOLVE_CHUNK_SIZE = 50

OPENFIGI_JOBS_PER_REQUEST = 10


# Artifact-store prefix of the field series a sandboxed alpha eval downloads (eval_field_stage.py).
EVAL_FIELD_STAGE_PREFIX = "alpha_eval_field_stage"

# Perp funding files a sandboxed backtest downloads (perp_funding_stage.py), under the eval stage
# prefix so its 7-day expiry rule covers them.
PERP_FUNDING_STAGE_PREFIX = f"{EVAL_FIELD_STAGE_PREFIX}/perp_funding"

# Wed/Fri/Sat 21:30Z post-injury-report live capture slot for NFL injury ingestion.
NFL_INJURY_CAPTURE_WEEKDAYS_UTC: tuple[int, ...] = (2, 4, 5)
NFL_INJURY_CAPTURE_HOUR_UTC: int = 21
NFL_INJURY_CAPTURE_MINUTE_UTC: int = 30
NFL_INJURY_CAPTURE_GRACE_MINUTES: int = 5

# The scheduler's second daily window: intraday sources and the next SEC XBRL method.
INTRADAY_INGESTION_HOUR_UTC = 18
