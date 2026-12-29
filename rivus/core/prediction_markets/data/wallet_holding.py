"""One validated Data API ``/positions`` row with its entry price and last-event time."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True)
class WalletHolding:
    """A wallet's holding of ONE token (``asset``) of a market, as the Data API reports it.

    ``avg_price`` is the API's own average entry price of this token, in THAT token's terms
    (a NO holding's ``avg_price`` is a NO price). ``last_event_at`` is the API's
    ``last_event_at`` for the row. ``redeemable`` flags a resolved market whose winning
    tokens can be redeemed. Which side of the contract ``asset`` is gets decided against
    the spec's token ids, never from the venue's outcome label.
    """

    condition_id: str
    asset: str
    size: Decimal
    avg_price: Decimal
    last_event_at: datetime
    redeemable: bool
