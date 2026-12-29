"""One validated ``/positions`` row for a prediction-venue wallet."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class WalletPosition:
    """A wallet's holding of ONE token (``asset``) of a market, in that token's shares.

    ``redeemable`` is the Data API's flag for a resolved market whose winning
    tokens can be redeemed; a redeemed holding disappears from ``/positions``
    entirely. Which side of the contract ``asset`` is gets decided against the
    spec's token ids, never from the venue's outcome label.
    """

    condition_id: str
    asset: str
    size: Decimal
    redeemable: bool
