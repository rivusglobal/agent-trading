"""Polymarket game-bar ingestion constants."""

from __future__ import annotations

# League-neutral sports game-market per-game bars: bar store, no fields, no
# availability rows. Both run on the MARKET_DERIVED daily schedule with a 7-day rolling window.
CLIENT_SPORTS_GAME_BARS = "sports_game_bars"
CLIENT_SPORTS_LINE_BARS = "sports_line_bars"
SPORTS_LINE_BARS_DAILY_MAX_WINDOW_DAYS = 7
GAME_BARS_DAILY_MAX_WINDOW_DAYS = 7
# A pending game this close to the window's end was played since the last run or two.
GAME_BARS_RECENT_GAME_DAYS = 2

# NBA per-game bars + game-state sidecars over a date window (bar store, no fields).
CLIENT_NBA_GAME_BARS = "nba_game_bars"

# Causal PIT smart-wallet trade attribution, daily leaderboard, and FieldStore flow signals.
CLIENT_POLYMARKET_SMART_MONEY = "polymarket_smart_money"
POLYMARKET_SMART_MONEY_FETCH_FIELD_ID = "polymarket_smart_money_v1"

# Causal PIT domain-specialist smart-wallet leaderboards and FieldStore flow signals (Phase-2).
CLIENT_POLYMARKET_SMART_MONEY_DOMAIN = "polymarket_smart_money_domain"
POLYMARKET_SMART_MONEY_DOMAIN_FETCH_FIELD_ID = "polymarket_smart_money_domain_v2"
