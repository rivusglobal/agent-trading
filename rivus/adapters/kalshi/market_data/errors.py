"""Errors of ``rivus.adapters.kalshi.market_data``."""

from __future__ import annotations


class KalshiMarketDataFetchError(OSError):
    """Transport, status, redirect, encoding, size, deadline, or JSON error from Kalshi REST."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class KalshiMarketDataParseError(ValueError):
    """Malformed, out-of-range, wrong-type, or inconsistent Kalshi market-data payload."""


class KalshiOrientationError(ValueError):
    """Home/away contract orientation mismatch or failed ``home_mid + away_mid ~ 1.0`` check."""
