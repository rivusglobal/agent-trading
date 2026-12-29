"""Hooks for constructing venue market-data clients (library → app invert).

The app installs the venue, sports and game-market constructors once at process start; the library
never imports those modules.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Optional

from rivus.core.market_data.client import MarketDataClient

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.market_data.bars.fetch_source import BarFetchSource
    from rivus.core.market_data.bars.sources.us_equity_bar_source import (
        USEquityBarFetchSource,
        USEquityBarSourceCredentials,
    )

VenueMarketDataFactory = Callable[[str, Optional[Callable[[], None]]], MarketDataClient]
GameMarketClientFactory = Callable[["RivusConfig"], MarketDataClient]
NbaMultiplexClientFactory = Callable[
    ["RivusConfig", Optional[Callable[[], None]]], MarketDataClient
]
NbaPrefixClientFactory = Callable[
    [str, "RivusConfig", Optional[Callable[[], None]]], MarketDataClient
]
UsEquityCredentialsFetcher = Callable[[], Any]
UsEquityPrefixClientFactory = Callable[[str, "RivusConfig"], MarketDataClient]
UsEquityPrefixesFetcher = Callable[[], frozenset[str]]
# prefix -> BarFetchSource for the native crypto venues (and A-share) historical bar routes.
CryptoBarSourcesFactory = Callable[[Sequence[str], str, Mapping[str, str] | None], dict[str, Any]]
AshareBarSourcesFactory = Callable[[], dict[str, Any]]
# credentials -> concrete US-equity vendor sources keyed by fetch source.
UsEquityBarSourceMapFactory = Callable[
    ["USEquityBarSourceCredentials"], dict["USEquityBarFetchSource", "BarFetchSource"]
]

_factory: VenueMarketDataFactory | None = None
_game_market_factory: GameMarketClientFactory | None = None
_nba_multiplex_factory: NbaMultiplexClientFactory | None = None
_nba_prefix_factory: NbaPrefixClientFactory | None = None
_us_equity_credentials: UsEquityCredentialsFetcher | None = None
_us_equity_prefix_factory: UsEquityPrefixClientFactory | None = None
_us_equity_prefixes: UsEquityPrefixesFetcher | None = None
_crypto_bar_sources: CryptoBarSourcesFactory | None = None
_ashare_bar_sources: AshareBarSourcesFactory | None = None
_us_equity_bar_source_map: UsEquityBarSourceMapFactory | None = None


def set_venue_market_data_factory(factory: VenueMarketDataFactory) -> None:
    """Install the app-side constructor used by :func:`create_venue_market_data_client`."""
    global _factory
    _factory = factory


def set_game_market_client_factory(factory: GameMarketClientFactory) -> None:
    """Install the prediction venue's game-market price-client constructor."""
    global _game_market_factory
    _game_market_factory = factory


def set_nba_multiplex_client_factory(factory: NbaMultiplexClientFactory) -> None:
    """Install the schedule-driven NBA multiplex constructor."""
    global _nba_multiplex_factory
    _nba_multiplex_factory = factory


def set_nba_prefix_client_factory(factory: NbaPrefixClientFactory) -> None:
    """Install the per-prefix NBA sub-client constructor."""
    global _nba_prefix_factory
    _nba_prefix_factory = factory


def set_us_equity_credentials_fetcher(fetcher: UsEquityCredentialsFetcher) -> None:
    """Install the US-equity bar-source credential loader (app/platform)."""
    global _us_equity_credentials
    _us_equity_credentials = fetcher


def set_us_equity_prefix_client_factory(factory: UsEquityPrefixClientFactory) -> None:
    """Install the per-prefix US-equity polling client constructor."""
    global _us_equity_prefix_factory
    _us_equity_prefix_factory = factory


def set_us_equity_prefixes_fetcher(fetcher: UsEquityPrefixesFetcher) -> None:
    """Install the frozenset of US-equity instrument-id prefixes."""
    global _us_equity_prefixes
    _us_equity_prefixes = fetcher


def set_crypto_bar_sources_factory(factory: CryptoBarSourcesFactory) -> None:
    """Install the native crypto venues' historical bar-source constructors."""
    global _crypto_bar_sources
    _crypto_bar_sources = factory


def set_ashare_bar_sources_factory(factory: AshareBarSourcesFactory) -> None:
    """Install A-share historical bar-source constructors."""
    global _ashare_bar_sources
    _ashare_bar_sources = factory


def set_us_equity_bar_source_map_factory(factory: UsEquityBarSourceMapFactory) -> None:
    """Install the US-equity vendor bar-source map builder."""
    global _us_equity_bar_source_map
    _us_equity_bar_source_map = factory


def clear_venue_market_data_factory() -> None:
    """Drop all installed constructors (tests)."""
    global _factory, _game_market_factory, _nba_multiplex_factory
    global _nba_prefix_factory, _us_equity_credentials
    global _us_equity_prefix_factory, _us_equity_prefixes
    global _crypto_bar_sources, _ashare_bar_sources, _us_equity_bar_source_map
    _factory = None
    _game_market_factory = None
    _nba_multiplex_factory = None
    _nba_prefix_factory = None
    _us_equity_credentials = None
    _us_equity_prefix_factory = None
    _us_equity_prefixes = None
    _crypto_bar_sources = None
    _ashare_bar_sources = None
    _us_equity_bar_source_map = None


def require_venue_market_data_factory() -> VenueMarketDataFactory:
    """Return the installed crypto-venue constructor, or raise if unwired."""
    if _factory is None:
        raise RuntimeError(
            "venue market-data factory is not installed; "
            "the program's start-up code must install it"
        )
    return _factory


def require_game_market_client_factory() -> GameMarketClientFactory:
    """Return the installed game-market constructor, or raise if unwired."""
    if _game_market_factory is None:
        raise RuntimeError(
            "game-market client factory is not installed; "
            "the program's start-up code must install it"
        )
    return _game_market_factory


def require_nba_multiplex_client_factory() -> NbaMultiplexClientFactory:
    """Return the installed NBA multiplex constructor, or raise if unwired."""
    if _nba_multiplex_factory is None:
        raise RuntimeError(
            "NBA multiplex client factory is not installed; "
            "the program's start-up code must install it"
        )
    return _nba_multiplex_factory


def require_nba_prefix_client_factory() -> NbaPrefixClientFactory:
    """Return the installed NBA prefix constructor, or raise if unwired."""
    if _nba_prefix_factory is None:
        raise RuntimeError(
            "NBA prefix client factory is not installed; "
            "the program's start-up code must install it"
        )
    return _nba_prefix_factory


def require_us_equity_credentials_fetcher() -> UsEquityCredentialsFetcher:
    """Return the installed US-equity credential loader, or raise if unwired."""
    if _us_equity_credentials is None:
        raise RuntimeError(
            "US-equity credentials fetcher is not installed; "
            "the program's start-up code must install it"
        )
    return _us_equity_credentials


def require_us_equity_prefix_client_factory() -> UsEquityPrefixClientFactory:
    """Return the installed US-equity prefix client constructor, or raise if unwired."""
    if _us_equity_prefix_factory is None:
        raise RuntimeError(
            "US-equity prefix client factory is not installed; "
            "the program's start-up code must install it"
        )
    return _us_equity_prefix_factory


def require_us_equity_prefixes() -> frozenset[str]:
    """Return installed US-equity instrument-id prefixes, or raise if unwired."""
    if _us_equity_prefixes is None:
        raise RuntimeError(
            "US-equity prefixes fetcher is not installed; "
            "the program's start-up code must install it"
        )
    return _us_equity_prefixes()


def require_crypto_bar_sources_factory() -> CryptoBarSourcesFactory:
    """Return the installed crypto bar-source map builder, or raise if unwired."""
    if _crypto_bar_sources is None:
        raise RuntimeError(
            "crypto bar-sources factory is not installed; "
            "the program's start-up code must install it"
        )
    return _crypto_bar_sources


def require_ashare_bar_sources_factory() -> AshareBarSourcesFactory:
    """Return the installed A-share bar-source map builder, or raise if unwired."""
    if _ashare_bar_sources is None:
        raise RuntimeError(
            "A-share bar-sources factory is not installed; "
            "the program's start-up code must install it"
        )
    return _ashare_bar_sources


def require_us_equity_bar_source_map_factory() -> UsEquityBarSourceMapFactory:
    """Return the installed US-equity vendor bar-source map builder, or raise if unwired."""
    if _us_equity_bar_source_map is None:
        raise RuntimeError(
            "US-equity bar-source map factory is not installed; "
            "the program's start-up code must install it"
        )
    return _us_equity_bar_source_map
