"""Polygon ingestion constants."""

from __future__ import annotations

from rivus.core.market_data.fields.ingestion.constant import (
    BOOK_VALUE_PS,
    CFO_PS,
    DIV_TTM_PS,
    ROE,
    SALES_PS,
)

# Polygon (Massive) reference API serves BOTH the CUSIP->ticker crosswalk
# enrichment and the fund-wide shares-outstanding field. One vendor, one held
# credential. CLIENT_POLYGON_REFERENCE is used only by the crosswalk enrichment
# path (no availability rows); CLIENT_SHARES_OUTSTANDING is the availability
# ``client`` stamped on the shares_outstanding field.
CLIENT_POLYGON_REFERENCE = "polygon_reference"

# Polygon financials provenance strings for each field name (the vendor
# statement/section + share-count basis used to derive the value), used as
# ``fetch_field_id`` metadata on the FieldClientAvailability rows. The Polygon
# job derives per-share fields from the SAME filing row's ``basic_average_shares``
# (matching the Tiingo job's ``sharesBasic`` basis, so a field's values are
# comparable regardless of which client filled them). ``div_ttm_ps`` comes from
# the ``/v3/reference/dividends`` endpoint (per-share ``cash_amount`` summed over
# the trailing 12 months by ``ex_dividend_date``).
POLYGON_FUNDAMENTAL_FETCH_FIELD_ID: dict[str, str] = {
    ROE: (
        "income_statements.consolidated_net_income_loss/"
        "balance_sheets.total_equity_attributable_to_parent"
    ),
    BOOK_VALUE_PS: (
        "balance_sheets.total_equity_attributable_to_parent/"
        "income_statements.basic_shares_outstanding"
    ),
    CFO_PS: (
        "cash_flow_statements.net_cash_from_operating_activities/"
        "income_statements.basic_shares_outstanding"
    ),
    SALES_PS: "income_statements.revenue/income_statements.basic_shares_outstanding",
    DIV_TTM_PS: "sum(dividends.cash_amount, ttm by ex_dividend_date, exit+split_v2)",
}

# shares_outstanding is DAILY against a 5-day start-gate bound: 3 days leaves room for a
# missed run (the owner's call).
REFRESH_SWEEP_SHARES_OUTSTANDING_DAYS = 3

POLYGON_API_BASE_URL = "https://api.polygon.io"

# Polygon/Massive Starter/Free tier rolling quota: 5 requests per 60s window (+1s safety margin).
POLYGON_MAX_REQUESTS_PER_WINDOW = 5
POLYGON_RATE_LIMIT_WINDOW_SECONDS = 61.0
HTTP_STATUS_FORBIDDEN = 403
HTTP_STATUS_NOT_FOUND = 404
