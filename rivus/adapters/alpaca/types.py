"""Small shared types of ``rivus.adapters.alpaca``."""

from __future__ import annotations

from enum import StrEnum

from rivus.adapters.alpaca.constant import ALPACA_LIVE_TRADING_URL, ALPACA_PAPER_TRADING_URL


class AlpacaEnv(StrEnum):
    """Which Alpaca account an adapter trades: paper (play money) or live.

    The env fixes the trading host, and each env's token lives in its own OAuth record, so a
    paper engine and a live engine cannot share either.
    """

    PAPER = "paper"
    LIVE = "live"

    @property
    def trading_url(self) -> str:
        if self == AlpacaEnv.PAPER:
            return ALPACA_PAPER_TRADING_URL
        return ALPACA_LIVE_TRADING_URL
