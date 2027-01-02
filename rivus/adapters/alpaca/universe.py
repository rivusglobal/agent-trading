"""The full active tradable US equity universe from the Alpaca assets API."""

from __future__ import annotations

import logging
import os

import requests

from rivus.adapters.alpaca.trading.gateway_port import require_unmanaged_alpaca_direct_signing

logger = logging.getLogger(__name__)

_ALPACA_ASSETS_URL = "https://paper-api.alpaca.markets/v2/assets"
_ALPACA_TIMEOUT_SECONDS = 30


def load_alpaca_us_equity_symbols() -> tuple[str, ...]:
    """Fetch the full active tradable US equity universe from Alpaca (~5000+).

    Raises RuntimeError when ALPACA_KEY/ALPACA_SECRET are not configured —
    callers must not silently substitute a smaller universe.
    """
    require_unmanaged_alpaca_direct_signing("load_alpaca_us_equity_symbols")
    key = os.environ.get("ALPACA_KEY", "").strip()
    secret = os.environ.get("ALPACA_SECRET", "").strip()
    if not key or not secret:
        raise RuntimeError(
            "Full US equity universe requires ALPACA_KEY and ALPACA_SECRET; "
            "set the env vars or pass --symbols-file instead."
        )
    response = requests.get(
        _ALPACA_ASSETS_URL,
        headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret},
        params={"status": "active", "asset_class": "us_equity"},
        timeout=_ALPACA_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    assets = response.json()
    symbols = tuple(
        sorted(
            str(asset["symbol"])
            for asset in assets
            if asset["tradable"] is True and "/" not in str(asset["symbol"])
        )
    )
    logger.info("alpaca_universe_loaded", extra={"symbol_count": len(symbols)})
    if not symbols:
        raise RuntimeError("Alpaca assets API returned zero tradable US equities")
    return symbols
