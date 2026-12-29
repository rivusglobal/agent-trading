"""``SOURCE`` manifest and ``FieldDefinition`` builders for Kalshi NBA 1m odds & snapshots."""

from __future__ import annotations

from rivus.adapters.kalshi.market_data.constant import (
    CLIENT_KALSHI_NBA_ODDS,
    KALSHI_NBA_DAILY_MAX_WINDOW_DAYS,
    KALSHI_NBA_ODDS_CLI_NAME,
    KALSHI_NBA_OWNED_SCOPE,
    KALSHI_NBA_SEED_LOOKBACK_DAYS,
)
from rivus.adapters.kalshi.market_data.sports_odds_source import (
    KalshiSportsSourceConfig,
    build_kalshi_sports_source,
    kalshi_sports_odds_field_definitions,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition


def kalshi_nba_odds_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the shared five 1m BAR and three pre-tipoff EVENT :class:`FieldDefinition`s."""
    return kalshi_sports_odds_field_definitions()


SOURCE = build_kalshi_sports_source(
    KalshiSportsSourceConfig(
        client=CLIENT_KALSHI_NBA_ODDS,
        cli_name=KALSHI_NBA_ODDS_CLI_NAME,
        owned_scope=KALSHI_NBA_OWNED_SCOPE,
        seed_lookback_days=KALSHI_NBA_SEED_LOOKBACK_DAYS,
        daily_max_window_days=KALSHI_NBA_DAILY_MAX_WINDOW_DAYS,
        description=(
            "Zero-spend, unauthenticated Kalshi KXNBAGAME (+ NBA Cup series KXNBACUP) 1-minute "
            "home-team YES candlesticks and strict-PIT pre-tipoff sharp snapshots (T-30m, T-10m, "
            "T-2m) keyed on polymarket_sports:nba-<slug>."
        ),
    )
)
