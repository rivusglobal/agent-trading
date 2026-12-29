"""The open ingestion sources ``compose_local`` installs (explicit list, no discovery)."""

from __future__ import annotations

from typing import Mapping

from rivus.adapters.deribit.dvol_source import SOURCE as DERIBIT_DVOL_SOURCE
from rivus.adapters.deribit.options_source import SOURCE as DERIBIT_OPTIONS_SOURCE
from rivus.adapters.espn.core_odds_source import SOURCE as ESPN_CORE_ODDS_SOURCE
from rivus.adapters.espn.nba_pbp_features_source import (
    SOURCE as ESPN_NBA_PBP_FEATURES_SOURCE,
)
from rivus.adapters.espn.nba_plus_minus_source import SOURCE as ESPN_NBA_PLUS_MINUS_SOURCE
from rivus.adapters.espn.nba_schedule_fatigue_source import (
    SOURCE as ESPN_NBA_SCHEDULE_FATIGUE_SOURCE,
)
from rivus.adapters.espn.nfl_pbp_features_source import (
    SOURCE as ESPN_NFL_PBP_FEATURES_SOURCE,
)
from rivus.adapters.espn.nfl_schedule_fatigue_source import (
    SOURCE as ESPN_NFL_SCHEDULE_FATIGUE_SOURCE,
)
from rivus.adapters.espn.tennis_gamestate_source import SOURCE as ESPN_TENNIS_GAMESTATE_SOURCE
from rivus.adapters.espn.tennis_prematch_source import SOURCE as ESPN_TENNIS_PREMATCH_SOURCE
from rivus.adapters.finra.source import SOURCE as FINRA_SHORT_INTEREST_SOURCE
from rivus.adapters.fmp.source import SOURCE as FMP_TRANSCRIPT_SOURCE
from rivus.adapters.gate.bars_source import SOURCE as GATE_BARS_SOURCE
from rivus.adapters.hyperliquid.bars_source import SOURCE as HYPERLIQUID_BARS_SOURCE
from rivus.adapters.intrinio.source import SOURCE as INTRINIO_SENTIMENT_SOURCE
from rivus.adapters.kalshi.market_data.cbb_odds_source import SOURCE as KALSHI_CBB_ODDS_SOURCE
from rivus.adapters.kalshi.market_data.nba_odds_source import SOURCE as KALSHI_NBA_ODDS_SOURCE
from rivus.adapters.kalshi.market_data.nfl_odds_source import SOURCE as KALSHI_NFL_ODDS_SOURCE
from rivus.adapters.kalshi.market_data.nhl_odds_source import SOURCE as KALSHI_NHL_ODDS_SOURCE
from rivus.adapters.kalshi.market_data.tennis_odds_source import (
    SOURCE as KALSHI_TENNIS_ODDS_SOURCE,
)
from rivus.adapters.lighter.bars_source import SOURCE as LIGHTER_BARS_SOURCE
from rivus.adapters.macro.source import BLS_SOURCE as MACRO_RELEASE_BLS_SOURCE
from rivus.adapters.macro.source import SOURCE as MACRO_RELEASE_SOURCE
from rivus.adapters.nflverse.injuries_source import SOURCE as NFLVERSE_INJURIES_SOURCE
from rivus.adapters.okx.market_data.bar_columns_source import SOURCE as OKX_BAR_COLUMNS_SOURCE
from rivus.adapters.okx.market_data.bars_source import SOURCE as OKX_BARS_SOURCE
from rivus.adapters.okx.market_data.derivatives_source import SOURCE as OKX_DERIVATIVES_SOURCE
from rivus.adapters.okx.market_data.index_price_source import SOURCE as OKX_INDEX_PRICE_SOURCE
from rivus.adapters.open_meteo.nfl_forecast_source import SOURCE as OPEN_METEO_NFL_FORECAST_SOURCE
from rivus.adapters.orats.source import SOURCE as ORATS_SOURCE
from rivus.adapters.polygon.fundamentals_source import SOURCE as POLYGON_FUNDAMENTALS_SOURCE
from rivus.adapters.polygon.outstanding_source import SOURCE as SHARES_OUTSTANDING_SOURCE
from rivus.adapters.polymarket.nba_game_bars_source import SOURCE as NBA_GAME_BARS_SOURCE
from rivus.adapters.polymarket.sports_game_bars_source import SOURCE as SPORTS_GAME_BARS_SOURCE
from rivus.adapters.polymarket.sports_line_bars_source import SOURCE as SPORTS_LINE_BARS_SOURCE
from rivus.adapters.sec.eight_k_source import SOURCE as SEC_8K_ITEMS_SOURCE
from rivus.adapters.sec.filings_source import SOURCE as SEC_FILINGS_SOURCE
from rivus.adapters.sec.form4_source import SOURCE as SEC_FORM4_SOURCE
from rivus.adapters.sec.mdna_source import SOURCE as SEC_MDNA_SOURCE
from rivus.adapters.sec.nport_basket_source import SOURCE as NPORT_BASKET_SOURCE
from rivus.adapters.sec.sec_13f_source import SOURCE as SEC_13F_SOURCE
from rivus.adapters.sec.sic_source import SOURCE as SEC_SIC_SOURCE
from rivus.adapters.sec.xbrl_source import SOURCE as SEC_XBRL_SOURCE
from rivus.adapters.tencent.statements_job import SOURCE as ASHARE_STATEMENTS_SOURCE
from rivus.adapters.tiingo.bars_source import SOURCE as TIINGO_BARS_SOURCE
from rivus.adapters.tiingo.source import SOURCE as TIINGO_SOURCE
from rivus.adapters.tiingo.statements_source import SOURCE as TIINGO_STATEMENTS_SOURCE
from rivus.adapters.tushare.sources import (
    DAILY_BASIC_SOURCE as TUSHARE_DAILY_BASIC_SOURCE,
)
from rivus.adapters.tushare.sources import (
    HK_HOLD_SOURCE as TUSHARE_HK_HOLD_SOURCE,
)
from rivus.adapters.tushare.sources import (
    MARGIN_DETAIL_SOURCE as TUSHARE_MARGIN_DETAIL_SOURCE,
)
from rivus.adapters.tushare.sources import (
    STOCK_BASIC_SOURCE as TUSHARE_STOCK_BASIC_SOURCE,
)
from rivus.adapters.walletexplorer.source import SOURCE as WALLETEXPLORER_NETFLOW_SOURCE
from rivus.core.market_data.fields.ingestion.etf_premium_source import SOURCE as ETF_PREMIUM_SOURCE
from rivus.core.market_data.fields.ingestion.source_manifest import IngestionSource
from rivus.core.market_data.fields.ingestion.source_registry import index_ingestion_sources

LOCAL_INGESTION_SOURCES: Mapping[str, IngestionSource] = index_ingestion_sources(
    (
        DERIBIT_DVOL_SOURCE,
        DERIBIT_OPTIONS_SOURCE,
        ESPN_CORE_ODDS_SOURCE,
        MACRO_RELEASE_SOURCE,
        MACRO_RELEASE_BLS_SOURCE,
        ESPN_NBA_PBP_FEATURES_SOURCE,
        ESPN_NBA_PLUS_MINUS_SOURCE,
        ESPN_NBA_SCHEDULE_FATIGUE_SOURCE,
        ESPN_NFL_PBP_FEATURES_SOURCE,
        ESPN_NFL_SCHEDULE_FATIGUE_SOURCE,
        ESPN_TENNIS_GAMESTATE_SOURCE,
        ESPN_TENNIS_PREMATCH_SOURCE,
        NFLVERSE_INJURIES_SOURCE,
        OPEN_METEO_NFL_FORECAST_SOURCE,
        KALSHI_CBB_ODDS_SOURCE,
        KALSHI_NBA_ODDS_SOURCE,
        KALSHI_NFL_ODDS_SOURCE,
        KALSHI_NHL_ODDS_SOURCE,
        KALSHI_TENNIS_ODDS_SOURCE,
        SPORTS_GAME_BARS_SOURCE,
        SPORTS_LINE_BARS_SOURCE,
        NBA_GAME_BARS_SOURCE,
        NPORT_BASKET_SOURCE,
        OKX_BAR_COLUMNS_SOURCE,
        OKX_BARS_SOURCE,
        HYPERLIQUID_BARS_SOURCE,
        GATE_BARS_SOURCE,
        LIGHTER_BARS_SOURCE,
        OKX_DERIVATIVES_SOURCE,
        OKX_INDEX_PRICE_SOURCE,
        ORATS_SOURCE,
        TIINGO_SOURCE,
        TIINGO_BARS_SOURCE,
        TIINGO_STATEMENTS_SOURCE,
        ASHARE_STATEMENTS_SOURCE,
        TUSHARE_DAILY_BASIC_SOURCE,
        TUSHARE_MARGIN_DETAIL_SOURCE,
        TUSHARE_STOCK_BASIC_SOURCE,
        TUSHARE_HK_HOLD_SOURCE,
        SEC_XBRL_SOURCE,
        SEC_FILINGS_SOURCE,
        SEC_8K_ITEMS_SOURCE,
        SEC_SIC_SOURCE,
        SEC_FORM4_SOURCE,
        POLYGON_FUNDAMENTALS_SOURCE,
        SHARES_OUTSTANDING_SOURCE,
        ETF_PREMIUM_SOURCE,
        FINRA_SHORT_INTEREST_SOURCE,
        SEC_13F_SOURCE,
        SEC_MDNA_SOURCE,
        FMP_TRANSCRIPT_SOURCE,
        INTRINIO_SENTIMENT_SOURCE,
        WALLETEXPLORER_NETFLOW_SOURCE,
    )
)
