"""``SOURCE`` manifest and ``FieldDefinition`` builders for Kalshi NFL 1m odds & snapshots."""

from __future__ import annotations

from rivus.adapters.kalshi.market_data.constant import (
    CLIENT_KALSHI_NFL_ODDS,
    KALSHI_NFL_DAILY_MAX_WINDOW_DAYS,
    KALSHI_NFL_ODDS_CLI_NAME,
    KALSHI_NFL_OWNED_SCOPE,
    KALSHI_NFL_SEED_LOOKBACK_DAYS,
)
from rivus.adapters.kalshi.market_data.sports_odds_source import (
    KalshiSportsSourceConfig,
    build_kalshi_sports_source,
    kalshi_sports_odds_field_definitions,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition


def kalshi_nfl_odds_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the shared five 1m BAR and three pre-kickoff EVENT :class:`FieldDefinition`s."""
    return kalshi_sports_odds_field_definitions()


SOURCE = build_kalshi_sports_source(
    KalshiSportsSourceConfig(
        client=CLIENT_KALSHI_NFL_ODDS,
        cli_name=KALSHI_NFL_ODDS_CLI_NAME,
        owned_scope=KALSHI_NFL_OWNED_SCOPE,
        seed_lookback_days=KALSHI_NFL_SEED_LOOKBACK_DAYS,
        daily_max_window_days=KALSHI_NFL_DAILY_MAX_WINDOW_DAYS,
        description=(
            "Zero-spend, unauthenticated Kalshi KXNFLGAME (+ championship series KXSB/"
            "KXNFLAFCCHAMP/KXNFLNFCCHAMP/KXAFC/KXNFC) 1-minute home-team YES candlesticks and "
            "strict-PIT pre-kickoff sharp snapshots (T-30m, T-10m, T-2m) keyed on "
            "polymarket_sports:nfl-<slug>."
        ),
    )
)
