"""Small value types and enums of ``rivus.core.trading.engine.mark``."""

from __future__ import annotations

from enum import StrEnum


class MarkCloseKind(StrEnum):
    """Fee-relevant classification of a mark close with no stored venue resolution.

    ``LIQUIDATION``: the position would really be sold at the mark, so the
    standard ``fees_bps`` fee applies (crypto, equities, and a prediction-market
    contract still trading at an intermediate price).

    ``BINARY_PAYOUT``: a prediction-market instrument
    with NO entry in the engine's contract-spec registry whose last price is within
    ``BINARY_PAYOUT_PRICE_TOLERANCE`` of 0 or 1. The engine holds no venue
    resolution for it (per-game NBA instruments register no spec), so price
    convergence to the payout is its only evidence of resolution; the close is
    then a redemption, which is fee-free. An instrument
    registered in the registry (event, direction, threshold, ath) that reaches the
    mark path is an unresolved market and is always a ``LIQUIDATION``.
    """

    LIQUIDATION = "liquidation"
    BINARY_PAYOUT = "binary_payout"


class MarkSource(StrEnum):
    """``STORED_BAR``: the last stored bar close. ``BOOK_MID``: the live book mid of a quote-only
    market. ``UNPRICED``: neither exists, the position keeps its previous mark."""

    STORED_BAR = "STORED_BAR"
    BOOK_MID = "BOOK_MID"
    UNPRICED = "UNPRICED"
