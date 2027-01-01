"""``IngestionSource`` manifests and ``FieldDefinition`` builders for Tushare Pro A-share feeds."""

from __future__ import annotations

from rivus.adapters.tushare.constant import (
    ASHARE_CSRC_SECTOR,
    ASHARE_FLOAT_MARKET_CAP,
    ASHARE_FLOAT_SHARES,
    ASHARE_INDUSTRY_CODE,
    ASHARE_MARGIN_BALANCE,
    ASHARE_MARGIN_BUY,
    ASHARE_NORTHBOUND_HOLD_RATIO,
    ASHARE_NORTHBOUND_HOLD_SHARES,
    ASHARE_PB,
    ASHARE_PE_TTM,
    ASHARE_SHORT_BALANCE,
    ASHARE_SHORT_VOLUME,
    ASHARE_TURNOVER_RATE_F,
    DAILY_BASIC_FIELD_NAMES,
    HK_HOLD_FIELD_NAMES,
    MARGIN_DETAIL_FIELD_NAMES,
    STOCK_BASIC_FIELD_NAMES,
    TUSHARE_DAILY_MAX_WINDOW_DAYS,
    TUSHARE_SEED_LOOKBACK_DAYS,
    TUSHARE_STOCK_BASIC_DAILY_MAX_WINDOW_DAYS,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.catalog.schema import AccessScope, AssetClass
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_TUSHARE_DAILY_BASIC,
    CLIENT_TUSHARE_HK_HOLD,
    CLIENT_TUSHARE_MARGIN_DETAIL,
    CLIENT_TUSHARE_STOCK_BASIC,
    REFRESH_SWEEP_EVERY_RUN_DAYS,
    REFRESH_SWEEP_QUARTERLY_DAYS,
    TUSHARE_TOKEN_ENV,
)
from rivus.core.market_data.fields.ingestion.publication_calendar import PublicationCalendar
from rivus.core.market_data.fields.ingestion.request_types import RequestKey
from rivus.core.market_data.fields.ingestion.source_manifest import (
    CatalogCoverage,
    ClientKey,
    IngestionShape,
    IngestionSource,
    SchedulePolicy,
    VendorCredential,
)
from rivus.core.market_data.fields.ingestion.types import IngestionFamily, RefreshPolicy
from rivus.core.market_data.fields.types import AlignmentPolicy

_TUSHARE_CREDENTIAL = (
    VendorCredential(
        env_var=TUSHARE_TOKEN_ENV,
        secret_group="rivus/{env}/tushare",
        secret_json_field="api_key",
    ),
)

_DAILY_BASIC_DESCRIPTIONS: dict[str, str] = {
    ASHARE_FLOAT_MARKET_CAP: (
        "A-share circulating (float) market capitalization in CNY (converted from Tushare "
        "daily_basic.circ_mv in 万元 * 10,000). Stamped post-close at trade_date 08:00 UTC "
        "(16:00 CST) for zero look-ahead."
    ),
    ASHARE_FLOAT_SHARES: (
        "A-share circulating (float) share count in shares (converted from Tushare "
        "daily_basic.float_share in 万股 * 10,000). Stamped post-close at trade_date 08:00 UTC "
        "(16:00 CST) for zero look-ahead."
    ),
    ASHARE_TURNOVER_RATE_F: (
        "A-share free-float daily turnover ratio as a decimal fraction (converted from Tushare "
        "daily_basic.turnover_rate_f percent / 100). Stamped post-close at trade_date 08:00 UTC "
        "(16:00 CST) for zero look-ahead."
    ),
    ASHARE_PE_TTM: (
        "A-share trailing-twelve-month price-to-earnings ratio (unitless multiple from Tushare "
        "daily_basic.pe_ttm; explicit NaN observation emitted on loss-making trading days so "
        "FFILL never carries stale positive multiples). Stamped post-close at trade_date "
        "08:00 UTC (16:00 CST) for zero look-ahead."
    ),
    ASHARE_PB: (
        "A-share price-to-book ratio (unitless multiple from Tushare daily_basic.pb; explicit "
        "NaN observation emitted on negative-equity trading days so FFILL never carries stale "
        "positive multiples). Stamped post-close at trade_date 08:00 UTC (16:00 CST) for zero "
        "look-ahead."
    ),
}

_MARGIN_DETAIL_DESCRIPTIONS: dict[str, str] = {
    ASHARE_MARGIN_BALANCE: (
        "A-share security-level margin financing balance in CNY (Tushare margin_detail.rzye). "
        "Stamped at T+1 XSHG pre-open 00:30 UTC (08:30 CST) when SSE/SZSE publish prior-day "
        "margin detail."
    ),
    ASHARE_MARGIN_BUY: (
        "A-share security-level daily margin purchase amount in CNY (Tushare margin_detail.rzmre). "
        "Stamped at T+1 XSHG pre-open 00:30 UTC (08:30 CST)."
    ),
    ASHARE_SHORT_BALANCE: (
        "A-share security-level securities lending (short) balance in CNY (Tushare "
        "margin_detail.rqye). Stamped at T+1 XSHG pre-open 00:30 UTC (08:30 CST)."
    ),
    ASHARE_SHORT_VOLUME: (
        "A-share security-level securities lending (short) balance volume in shares (Tushare "
        "margin_detail.rqyl). Stamped at T+1 XSHG pre-open 00:30 UTC (08:30 CST)."
    ),
}

_STOCK_BASIC_DESCRIPTIONS: dict[str, str] = {
    ASHARE_CSRC_SECTOR: (
        "Numeric CSRC major sector code (1..19 corresponding to CSRC A-S categories) mapped from "
        "Tushare stock_basic.industry for cross-sectional IndNeutralize grouping. Quarterly FFILL "
        "field stamped across [max(list_date, start), min(delist_date, end)] at 08:00 UTC "
        "(stock_basic carries current classification; no pre-IPO rows emitted)."
    ),
    ASHARE_INDUSTRY_CODE: (
        "Numeric deterministic A-share industry code (sector * 100 + sub-index; 900000..999999 for "
        "unmapped labels) derived from Tushare stock_basic.industry for cross-sectional "
        "IndNeutralize grouping. Quarterly FFILL field stamped across [max(list_date, start), "
        "min(delist_date, end)] at 08:00 UTC."
    ),
}

_HK_HOLD_DESCRIPTIONS: dict[str, str] = {
    ASHARE_NORTHBOUND_HOLD_RATIO: (
        "Stock Connect northbound holding ratio as a decimal fraction of listed A-shares "
        "(converted from Tushare hk_hold.ratio percent / 100; SH/SZ northbound only). EVENT "
        "cadence / FFILL: daily before 2024-08-19 (stamped T+1 XSHG pre-open 00:30 UTC / "
        "08:30 CST) and quarterly from 2024-08-19 onward (stamped at the 5th Northbound "
        "XSHG & XHKG trading day post-close 08:00 UTC / 16:00 CST) for zero look-ahead."
    ),
    ASHARE_NORTHBOUND_HOLD_SHARES: (
        "Stock Connect northbound holding volume in shares (Tushare hk_hold.vol; SH/SZ northbound "
        "only). EVENT cadence / FFILL: daily before 2024-08-19 (stamped T+1 XSHG pre-open "
        "00:30 UTC / 08:30 CST) and quarterly from 2024-08-19 onward (stamped at the 5th "
        "Northbound XSHG & XHKG trading day post-close 08:00 UTC / 16:00 CST) for zero "
        "look-ahead."
    ),
}


def daily_basic_field_definitions() -> list[FieldDefinition]:
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.DAILY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_DAILY_BASIC_DESCRIPTIONS[name],
            access_scope=AccessScope.INTERNAL_RESEARCH,
        )
        for name in DAILY_BASIC_FIELD_NAMES
    ]


def margin_detail_field_definitions() -> list[FieldDefinition]:
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.DAILY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_MARGIN_DETAIL_DESCRIPTIONS[name],
            access_scope=AccessScope.INTERNAL_RESEARCH,
        )
        for name in MARGIN_DETAIL_FIELD_NAMES
    ]


def stock_basic_field_definitions() -> list[FieldDefinition]:
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.QUARTERLY,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_STOCK_BASIC_DESCRIPTIONS[name],
            access_scope=AccessScope.INTERNAL_RESEARCH,
        )
        for name in STOCK_BASIC_FIELD_NAMES
    ]


def hk_hold_field_definitions() -> list[FieldDefinition]:
    return [
        FieldDefinition(
            name=name,
            cadence=FieldCadence.EVENT,
            alignment_policy=AlignmentPolicy.FFILL,
            carry=UNBOUNDED_CARRY,
            description=_HK_HOLD_DESCRIPTIONS[name],
            access_scope=AccessScope.INTERNAL_RESEARCH,
        )
        for name in HK_HOLD_FIELD_NAMES
    ]


DAILY_BASIC_SOURCE = IngestionSource(
    client=CLIENT_TUSHARE_DAILY_BASIC,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.FUNDAMENTALS_VENDORS,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.A_SHARE}), listed_only=False),
    field_definitions=tuple(daily_basic_field_definitions()),
    credentials=_TUSHARE_CREDENTIAL,
    shared_client=ClientKey.TUSHARE,
    seed_lookback_days=TUSHARE_SEED_LOOKBACK_DAYS,
    daily_max_window_days=TUSHARE_DAILY_MAX_WINDOW_DAYS,
    dry_run_backfill=True,
    cli_name="tushare-daily-basic",
    access_scope=AccessScope.INTERNAL_RESEARCH,
    description=(
        "Tushare Pro daily_basic A-share float market cap, float shares, free-float turnover, "
        "PE TTM, and PB (daily-maintained and dry-run/execute backfill; TUSHARE_TOKEN optional)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.DAILY,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)

MARGIN_DETAIL_SOURCE = IngestionSource(
    client=CLIENT_TUSHARE_MARGIN_DETAIL,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.FUNDAMENTALS_VENDORS,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.A_SHARE}), listed_only=False),
    field_definitions=tuple(margin_detail_field_definitions()),
    credentials=_TUSHARE_CREDENTIAL,
    shared_client=ClientKey.TUSHARE,
    seed_lookback_days=TUSHARE_SEED_LOOKBACK_DAYS,
    daily_max_window_days=TUSHARE_DAILY_MAX_WINDOW_DAYS,
    dry_run_backfill=True,
    cli_name="tushare-margin-detail",
    access_scope=AccessScope.INTERNAL_RESEARCH,
    description=(
        "Tushare Pro margin_detail A-share security-level margin balance, margin buy, short "
        "balance, and short volume stamped at T+1 pre-open 00:30 UTC (daily-maintained and "
        "dry-run/execute backfill; TUSHARE_TOKEN optional)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.DAILY,
        safety_sweep_days=REFRESH_SWEEP_EVERY_RUN_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)

STOCK_BASIC_SOURCE = IngestionSource(
    client=CLIENT_TUSHARE_STOCK_BASIC,
    shape=IngestionShape.WINDOW,
    whole_market_download=True,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.FUNDAMENTALS_VENDORS,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.A_SHARE}), listed_only=False),
    field_definitions=tuple(stock_basic_field_definitions()),
    credentials=_TUSHARE_CREDENTIAL,
    shared_client=ClientKey.TUSHARE,
    seed_lookback_days=TUSHARE_SEED_LOOKBACK_DAYS,
    daily_max_window_days=TUSHARE_STOCK_BASIC_DAILY_MAX_WINDOW_DAYS,
    dry_run_backfill=True,
    cli_name="tushare-stock-basic",
    access_scope=AccessScope.INTERNAL_RESEARCH,
    description=(
        "Tushare Pro stock_basic A-share numeric CSRC sector and industry classification codes "
        "(daily-maintained and dry-run/execute backfill; TUSHARE_TOKEN optional)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.QUARTERLY,
        safety_sweep_days=REFRESH_SWEEP_QUARTERLY_DAYS,
        publication_dates=(),
        filing_forms=frozenset(),
    ),
)

HK_HOLD_SOURCE = IngestionSource(
    client=CLIENT_TUSHARE_HK_HOLD,
    shape=IngestionShape.WINDOW,
    schedule=SchedulePolicy.BACKFILL_AND_DAILY,
    family=IngestionFamily.FUNDAMENTALS_VENDORS,
    request_key=RequestKey.CATALOG_INSTRUMENT,
    coverage=CatalogCoverage(asset_classes=frozenset({AssetClass.A_SHARE}), listed_only=False),
    field_definitions=tuple(hk_hold_field_definitions()),
    credentials=_TUSHARE_CREDENTIAL,
    shared_client=ClientKey.TUSHARE,
    seed_lookback_days=TUSHARE_SEED_LOOKBACK_DAYS,
    daily_max_window_days=TUSHARE_DAILY_MAX_WINDOW_DAYS,
    dry_run_backfill=True,
    cli_name="tushare-hk-hold",
    access_scope=AccessScope.INTERNAL_RESEARCH,
    description=(
        "Tushare Pro hk_hold Stock Connect northbound holding ratio and share volume "
        "(daily pre-2024-08-19 stamped T+1 pre-open 00:30 UTC; quarterly from 2024-08-19 "
        "stamped 5th Northbound XSHG & XHKG trading day post-close 08:00 UTC)."
    ),
    refresh=RefreshPolicy(
        cadence=FieldCadence.EVENT,
        safety_sweep_days=REFRESH_SWEEP_QUARTERLY_DAYS,
        publication_dates=PublicationCalendar.hk_hold_quarterly(),
        filing_forms=frozenset(),
    ),
)
