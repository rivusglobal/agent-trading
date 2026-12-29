"""``SOURCE`` manifest and ``FieldDefinition`` builders for Kalshi Tennis 1m odds & snapshots."""

from __future__ import annotations

from rivus.adapters.kalshi.market_data.constant import (
    CLIENT_KALSHI_TENNIS_ODDS,
    KALSHI_TENNIS_DAILY_MAX_WINDOW_DAYS,
    KALSHI_TENNIS_ODDS_CLI_NAME,
    KALSHI_TENNIS_OWNED_SCOPE,
    KALSHI_TENNIS_SEED_LOOKBACK_DAYS,
)
from rivus.adapters.kalshi.market_data.sports_odds_source import (
    KalshiSportsSourceConfig,
    build_kalshi_sports_source,
    kalshi_sports_odds_field_definitions,
)
from rivus.core.market_data.catalog.field_definition import FieldDefinition


def kalshi_tennis_odds_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return the shared five 1m BAR and three pre-match EVENT :class:`FieldDefinition`s."""
    return kalshi_sports_odds_field_definitions()


SOURCE = build_kalshi_sports_source(
    KalshiSportsSourceConfig(
        client=CLIENT_KALSHI_TENNIS_ODDS,
        cli_name=KALSHI_TENNIS_ODDS_CLI_NAME,
        owned_scope=KALSHI_TENNIS_OWNED_SCOPE,
        seed_lookback_days=KALSHI_TENNIS_SEED_LOOKBACK_DAYS,
        daily_max_window_days=KALSHI_TENNIS_DAILY_MAX_WINDOW_DAYS,
        description=(
            "Zero-spend, unauthenticated Kalshi Tennis singles (KXATPMATCH, KXWTAMATCH, "
            "KXATPCHALLENGERMATCH, KXWTACHALLENGERMATCH) 1-minute home-player YES candlesticks "
            "and strict-PIT pre-match sharp snapshots (T-30m, T-10m, T-2m) keyed on "
            "polymarket_sports:(atp|wta)-<slug>."
        ),
    )
)
