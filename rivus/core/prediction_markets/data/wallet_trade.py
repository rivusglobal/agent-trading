"""One validated ``/activity?type=TRADE`` row for a prediction-venue wallet."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from rivus.core.prediction_markets.data.venue_side import VenueSide


@dataclass(frozen=True)
class WalletTrade:
    """A wallet's fill, in the terms of the token it traded (``asset``).

    ``price``/``size`` are the exact API values in that token's terms; the
    YES-instrument view is derived only through ``TokenPrice``.
    ``outcome`` is the venue's label ("Yes"/"No"/team name) and is informational:
    which side of the contract ``asset`` is gets decided against the spec's token
    ids, never from this string.
    """

    timestamp: datetime
    condition_id: str
    asset: str
    outcome: str
    side: VenueSide
    price: Decimal
    size: Decimal
    transaction_hash: str
