"""OpenFIGI ingestion constants."""

from __future__ import annotations

# OpenFIGI (the keyless CUSIP fallback behind Polygon): 10 jobs per request and 25 requests per
# minute without a key, so one request at most every 2.5 s.
OPENFIGI_MAPPING_URL = "https://api.openfigi.com/v3/mapping"

OPENFIGI_MIN_REQUEST_INTERVAL_SECONDS = 2.5

OPENFIGI_HTTP_TIMEOUT_SECONDS = 30.0

OPENFIGI_API_KEY_ENV = "OPENFIGI_API_KEY"

# OpenFIGI accepts up to 100 mapping jobs per request when X-OPENFIGI-APIKEY is provided
# (10 jobs per request keyless; see OPENFIGI_JOBS_PER_REQUEST).
OPENFIGI_API_KEY_JOBS_PER_REQUEST = 100

# Listings OpenFIGI classifies as these are index-constituent equities. REITs are NOT "Common Stock"
# to OpenFIGI, so asking for "Common Stock" alone silently drops every REIT (SPG, PLD, O, ...).
OPENFIGI_EQUITY_SECURITY_TYPES = frozenset({"Common Stock", "REIT"})

# N-PORT holdings without a CUSIP are keyed by their 12-character ISIN (nport_edgar_client).
ISIN_KEY_LENGTH = 12
