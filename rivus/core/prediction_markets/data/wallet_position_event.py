"""One validated ``/activity`` SPLIT / MERGE / CONVERSION row for a prediction-venue wallet."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from rivus.core.prediction_markets.data.wallet_position_event_type import WalletPositionEventType
from rivus.core.prediction_markets.data.wallet_token_delta import WalletTokenDelta


@dataclass(frozen=True)
class WalletPositionEvent:
    """A holdings change that is not a fill. ``size`` is shares of each leg; ``price`` is the
    row's own value (0.5 for a SPLIT, 0 for a MERGE or CONVERSION; recorded in
    the venue data-API activity fixture).
    The row carries no token id, so the legs of a SPLIT / MERGE are the market's own YES and NO
    and those of a CONVERSION come from its transaction: ``token_deltas`` are the wallet's real net
    token moves there, read from the Polygon receipt (empty on every other row). ``usdc_size`` is
    the row's collateral value (the collateral a CONVERSION paid out)"""

    timestamp: datetime
    condition_id: str
    event_type: WalletPositionEventType
    size: Decimal
    price: Decimal
    usdc_size: Decimal
    transaction_hash: str
    token_deltas: tuple[WalletTokenDelta, ...] = ()
