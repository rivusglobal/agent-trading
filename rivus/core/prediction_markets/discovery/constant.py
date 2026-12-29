"""Constants of the prediction-universe filter kinds and of the Polymarket Gamma API."""

from __future__ import annotations

from urllib.parse import urlparse

from rivus.core.prediction_markets.game_market.constant import GAME_MARKET_ASSET_CLASS

# Storage key prefix of per-game game-market bar files
# (bar/polymarket_sports_<slug>_<freq>_<YYYYMMDD>_<YYYYMMDD>.parquet).
SPORTS_GAME_BAR_KEY_PREFIX = "bar/polymarket_sports_"

# ``asset_class`` of an NBA rolling-universe filter.
NBA_ASSET_CLASS = "nba"

# Prediction-universe asset classes whose stored per-game bars give a bar extent.
BAR_EXTENT_ASSET_CLASSES = (NBA_ASSET_CLASS, GAME_MARKET_ASSET_CLASS)

# ``asset_class`` of a semantic-event filter, and its legacy alias.
DESCRIBED_EVENTS_ASSET_CLASS = "described_events"
AI_EVENTS_ASSET_CLASS = "ai_events"
SEMANTIC_EVENT_ASSET_CLASSES = frozenset({DESCRIBED_EVENTS_ASSET_CLASS, AI_EVENTS_ASSET_CLASS})

# ``asset_class`` of the original crypto filter shape (also what a filter without one means).
VENUE_CRYPTO_ASSET_CLASS = "polymarket_crypto"

# Placeholder instrument of a prediction universe that resolved to no contracts.
EMPTY_PREDICTION_UNIVERSE_INSTRUMENT_ID = "polymarket:empty_universe"

GAMMA_API_URL = "https://gamma-api.polymarket.com"
# Host the captured fee schedules come from; a run prices fees from it or from nothing.
GAMMA_API_HOST = urlparse(GAMMA_API_URL).netloc
