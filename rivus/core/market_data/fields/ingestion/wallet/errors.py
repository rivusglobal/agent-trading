"""Errors of ``rivus.core.market_data.fields.ingestion.wallet``."""

from __future__ import annotations


class WalletPositionsGapError(ValueError):
    """The wallet's fills do not explain a position: a SELL larger than the held leg (the
    holding came from before the history start, a transfer, a merge or a redeem the trade
    feed does not carry), or a read before the history start. Never filled in with a guess."""
