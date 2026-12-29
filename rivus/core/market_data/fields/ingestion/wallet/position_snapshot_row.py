"""One followed instrument of a wallet-positions snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True)
class WalletPositionSnapshotRow:
    """The wallet's current state in ONE market, in YES-instrument terms.

    ``net_yes_shares``: YES shares positive, NO shares negative (decided by token id).
    ``avg_entry_price``: the Data API's own average entry price of the net-dominant token
    (the larger leg; the YES leg on a tie), converted to YES terms. ``last_event_ts``: the
    latest Data API ``last_event_at`` over the market's rows. It is the last EVENT, not
    necessarily the last trade: a redeem, merge or trim may move it. ``redeemable``: any row
    of the market is.
    """

    instrument_id: str
    net_yes_shares: Decimal
    last_event_ts: datetime
    avg_entry_price: Decimal
    redeemable: bool
