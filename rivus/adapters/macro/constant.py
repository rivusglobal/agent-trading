"""Constants of the ``macro_release`` source."""

from __future__ import annotations

from datetime import date, time
from typing import Final
from zoneinfo import ZoneInfo

CLIENT_MACRO_RELEASE: Final[str] = "macro_release"
CLIENT_MACRO_RELEASE_BLS: Final[str] = "macro_release_bls"
MACRO_RELEASE_CLI_NAME: Final[str] = "macro-release"
MACRO_RELEASE_BLS_CLI_NAME: Final[str] = "macro-release-bls"
ET: Final[ZoneInfo] = ZoneInfo("America/New_York")
FOMC_STATEMENT_TIME_ET: Final[time] = time(14, 0)

HTTP_USER_AGENT: Final[str] = "rivus-research/1.0"
HTTP_TIMEOUT_SECONDS: Final[float] = 60.0
HTTP_PAUSE_SECONDS: Final[float] = 0.2

BEA_ROOT_URL: Final[str] = "https://www.bea.gov"
BEA_ARCHIVE_URL: Final[str] = (
    "https://www.bea.gov/news/archive?field_related_product_target_id={product}&page={page}"
)
BEA_GDP_PRODUCT_ID: Final[int] = 451
BEA_PERSONAL_INCOME_PRODUCT_ID: Final[int] = 476
# 20 releases per page; a walk past this means the listing no longer ends or orders by date.
BEA_MAX_ARCHIVE_PAGES: Final[int] = 40

CENSUS_RELEASE_DATES_URL: Final[str] = (
    "https://www.census.gov/retail/marts/www/MARTSreleasedates.xlsx"
)
CENSUS_ADVANCE_TABLE_URL: Final[str] = (
    "https://www2.census.gov/retail/releases/historical/marts/rs{yymm}.{extension}"
)
CENSUS_CALENDAR_SHEET: Final[str] = "Sheet"
CENSUS_TABLE_SHEET: Final[str] = "Table 1"
CENSUS_FIRST_XLSX_YEAR: Final[int] = 2022
CENSUS_RELEASE_TIME_ET: Final[time] = time(8, 30)

# BLS refuses bots that name no contact (https://www.bls.gov/bls/blsterms.htm). Each operator
# names their own (BLS_USER_AGENT); on a 403 stop rather than try another identity.
BLS_PAUSE_SECONDS: Final[float] = 2.0
# Request ceilings of one run: the daily update (3 archives plus 13 releases each)
# and one history pass from 2016 (about 430).
BLS_DAILY_MAX_REQUESTS: Final[int] = 42
BLS_HISTORY_MAX_REQUESTS: Final[int] = 440
BLS_ARCHIVE_URL: Final[str] = "https://www.bls.gov/bls/news-release/{release}.htm"
BLS_ROOT_URL: Final[str] = "https://www.bls.gov"

# Oldest release year the publisher readers were checked against.
MACRO_HISTORY_FIRST_YEAR: Final[int] = 2014
MACRO_BACKFILL_START: Final[date] = date(2016, 1, 1)
MACRO_SEED_LOOKBACK_DAYS: Final[int] = 7
MACRO_DAILY_MAX_WINDOW_DAYS: Final[int] = 7
SURPRISE_TREND_WINDOW: Final[int] = 12
SURPRISE_MIN_PRIOR: Final[int] = 6

MACRO_CPI_INSTRUMENT: Final[str] = "macro_cpi"
MACRO_PPI_INSTRUMENT: Final[str] = "macro_ppi"
MACRO_NFP_INSTRUMENT: Final[str] = "macro_nfp"
MACRO_GDP_INSTRUMENT: Final[str] = "macro_gdp"
MACRO_PCE_INSTRUMENT: Final[str] = "macro_pce"
MACRO_RETAIL_INSTRUMENT: Final[str] = "macro_retail_sales"
MACRO_FOMC_INSTRUMENT: Final[str] = "macro_fomc"
MACRO_SERIES_OWNED_SCOPE: Final[tuple[str, ...]] = (
    MACRO_GDP_INSTRUMENT,
    MACRO_PCE_INSTRUMENT,
    MACRO_RETAIL_INSTRUMENT,
)
MACRO_OWNED_SCOPE: Final[tuple[str, ...]] = (
    *MACRO_SERIES_OWNED_SCOPE,
    MACRO_FOMC_INSTRUMENT,
)
# A separate source: its runs alone request bls.gov, under a request cap.
MACRO_BLS_SCOPE: Final[tuple[str, ...]] = (
    MACRO_CPI_INSTRUMENT,
    MACRO_PPI_INSTRUMENT,
    MACRO_NFP_INSTRUMENT,
)

MACRO_ACTUAL: Final[str] = "macro_actual"
MACRO_REF_PERIOD: Final[str] = "macro_ref_period"
MACRO_SURPRISE_Z: Final[str] = "macro_surprise_z"
MACRO_IS_UNSCHEDULED: Final[str] = "macro_is_unscheduled"
MACRO_SERIES_FIELD_NAMES: Final[tuple[str, ...]] = (
    MACRO_ACTUAL,
    MACRO_REF_PERIOD,
    MACRO_SURPRISE_Z,
)
MACRO_FOMC_FIELD_NAMES: Final[tuple[str, ...]] = (MACRO_IS_UNSCHEDULED,)
MACRO_RELEASE_FIELD_NAMES: Final[tuple[str, ...]] = (
    *MACRO_SERIES_FIELD_NAMES,
    *MACRO_FOMC_FIELD_NAMES,
)
