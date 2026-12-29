"""Binance endpoints; the engine egress allowlist reads them without importing the client."""

from typing import Final

BINANCE_WEBSOCKET_URL: Final[str] = "wss://stream.binance.com:9443/stream"
BINANCE_REST_BASE_URL: Final[str] = "https://api.binance.com"
BINANCE_FUTURES_REST_BASE_URL: Final[str] = "https://fapi.binance.com"
