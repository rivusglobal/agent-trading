"""Trading session onboarding: load env files and summarize credential availability.

Call :func:`prepare_trading_session` once at process entry; callers then gate features without
reading secret values.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import environ

from rivus.adapters.local.process.env import load_env


@dataclass(frozen=True)
class TradingCredentialSnapshot:
    """Which credential sets are present after :func:`prepare_trading_session`."""

    okx_live: bool
    coinbase_live: bool
    robinhood_crypto_api: bool
    polymarket_trading: bool
    kalshi: bool


def prepare_trading_session() -> TradingCredentialSnapshot:
    """Load ``~/.env`` and project ``.env``, then return credential availability."""
    load_env()

    okx = bool(
        environ.get("OKX_API_KEY")
        and environ.get("OKX_SECRET_KEY")
        and environ.get("OKX_PASSPHRASE")
    )
    coinbase = bool(environ.get("COINBASE_API_KEY") and environ.get("COINBASE_API_SECRET"))
    # Robinhood official crypto API uses generic names; both must be set.
    rh_crypto = bool(environ.get("API_KEY") and environ.get("PRIVATE_KEY"))
    poly = bool(environ.get("POLY_PRIVATE_KEY"))
    kalshi = bool(environ.get("KALSHI_API_KEY") and environ.get("KALSHI_PRIVATE_KEY_PATH"))

    return TradingCredentialSnapshot(
        okx_live=okx,
        coinbase_live=coinbase,
        robinhood_crypto_api=rh_crypto,
        polymarket_trading=poly,
        kalshi=kalshi,
    )
