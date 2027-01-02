"""The US equity bar sources, in live-backfill order, installed by ``compose``."""

from __future__ import annotations

from typing import Final

from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    MASSIVE_EQUITY,
    POLYGON_EQUITY,
    TIINGO_IEX,
    TWELVE_DATA_EQUITY,
    YFINANCE_EQUITY,
    CredentialGate,
    USEquityBarFetchSource,
    USEquityBarSourceDeclaration,
)
from rivus.core.market_data.catalog.canonical import DataClient

ALPACA_EQUITY: Final[USEquityBarFetchSource] = USEquityBarFetchSource("alpaca_equity")
DATABENTO_EQUITY: Final[USEquityBarFetchSource] = USEquityBarFetchSource("databento_equity")

# The catalog data clients of these two sources (stored client ids, not the fetch-source ids).
ALPACA_DATA_CLIENT: Final[DataClient] = DataClient("alpaca")
DATABENTO_DATA_CLIENT: Final[DataClient] = DataClient("databento_equity")

# Polygon and Massive have secret groups ops chose not to provision; Databento DBEQ.BASIC serves
# intraday/microstructure data only (daily bars are unadjusted venue-subset closes and excluded
# from the split-adjusted daily-bar contract).
US_EQUITY_BAR_SOURCES: Final[tuple[USEquityBarSourceDeclaration, ...]] = (
    USEquityBarSourceDeclaration(TIINGO_IEX, CredentialGate.GATED),
    USEquityBarSourceDeclaration(TWELVE_DATA_EQUITY, CredentialGate.GATED),
    USEquityBarSourceDeclaration(ALPACA_EQUITY, CredentialGate.GATED),
    USEquityBarSourceDeclaration(POLYGON_EQUITY, CredentialGate.UNGATED),
    USEquityBarSourceDeclaration(MASSIVE_EQUITY, CredentialGate.UNGATED),
    USEquityBarSourceDeclaration(YFINANCE_EQUITY, CredentialGate.UNIMPLEMENTED),
    USEquityBarSourceDeclaration(
        DATABENTO_EQUITY,
        CredentialGate.UNIMPLEMENTED,
        unsupported_frequencies=frozenset({"1d"}),
    ),
)
