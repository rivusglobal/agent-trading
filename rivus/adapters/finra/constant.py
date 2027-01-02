"""FINRA ingestion constants."""

from __future__ import annotations

from datetime import date

from rivus.core.market_data.fields.ingestion.constant import SHORT_INTEREST_SHARES

__all__ = [
    "FINRA_HTTP_MAX_ATTEMPTS",
    "FINRA_HTTP_RETRYABLE_STATUSES",
    "FINRA_HTTP_RETRY_AFTER_CAP_SECONDS",
    "FINRA_HTTP_RETRY_BASE_DELAY_SECONDS",
    "FINRA_HTTP_RETRY_MAX_DELAY_SECONDS",
    "FINRA_SHORT_INTEREST_FETCH_FIELD_ID",
    "FINRA_SHORT_INTEREST_HISTORY_FLOOR",
    "REFRESH_SWEEP_FINRA_DAYS",
    "SHORT_INTEREST_SHARES",
]

# FINRA's consolidatedShortInterest Query API serves listed US equities from the
# 2017-12-29 settlement date; earlier settlement probes return HTTP 204.
FINRA_SHORT_INTEREST_HISTORY_FLOOR = date(2017, 12, 29)

# Documentation string (not a programmatic lookup key -- same convention as
# TIINGO_FETCH_FIELD_ID / SEC_FILINGS_FETCH_FIELD_ID) naming the raw FINRA
# response column this field is sourced from, used as ``fetch_field_id``
# metadata on the FieldClientAvailability row.
FINRA_SHORT_INTEREST_FETCH_FIELD_ID = "currentShortPositionQuantity"

# FINRA and 13F are triggered by their publication calendar (P2), so the sweep only has
# to catch a wrong calendar date: under the shortest publication gap (11 days FINRA, ~91 days 13F).
REFRESH_SWEEP_FINRA_DAYS = 10

# Bounded retry of transient faults at the FINRA Query API HTTP boundary: a connection
# error, a timeout, or HTTP 429/500/502/503/504. Every other non-200/204 status fails at once.
FINRA_HTTP_MAX_ATTEMPTS = 3
FINRA_HTTP_RETRY_BASE_DELAY_SECONDS: float = 1.0
FINRA_HTTP_RETRY_MAX_DELAY_SECONDS: float = 8.0
FINRA_HTTP_RETRY_AFTER_CAP_SECONDS: float = 30.0
FINRA_HTTP_RETRYABLE_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
