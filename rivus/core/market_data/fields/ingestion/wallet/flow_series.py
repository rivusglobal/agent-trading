"""The 1m bar grid and publish stamp of a wallet's fills, and their token prices."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.fields.ingestion.wallet.flow_identity import (
    VENUE_WALLET_FLOW_GRID,
    VENUE_WALLET_FLOW_PUBLISH_DELAY_SECONDS,
)
from rivus.core.prediction_markets.contracts.prediction_contract import ContractSide
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.data.wallet_trade import WalletTrade
from rivus.core.trading.engine.token_price import TokenPrice

logger = logging.getLogger(__name__)

WALLET_FLOW_BAR = FREQUENCY_DELTAS[Frequency(VENUE_WALLET_FLOW_GRID)]
WALLET_FLOW_BAR_SECONDS = int(WALLET_FLOW_BAR.total_seconds())
WALLET_FLOW_PUBLISH_DELAY = timedelta(seconds=VENUE_WALLET_FLOW_PUBLISH_DELAY_SECONDS)


def wallet_fill_token_price(trade: WalletTrade, spec: PredictionContractSpec) -> TokenPrice:
    """The fill's price tagged with the token it traded (decided by token id; raises on a third)."""
    if trade.asset == spec.yes_token_id:
        return TokenPrice(ContractSide.YES, trade.price)
    if trade.asset == spec.no_token_id:
        return TokenPrice(ContractSide.NO, trade.price)
    raise ValueError(
        f"Prediction-venue fill {trade.transaction_hash} in condition {trade.condition_id} traded "
        f"token {trade.asset}, which is neither the YES nor the NO token of {spec.instrument_id}"
    )


def wallet_flow_bar_close(timestamp: datetime) -> datetime:
    """Close of the ``VENUE_WALLET_FLOW_GRID`` bar a fill at ``timestamp`` belongs to."""
    bars_elapsed = int(timestamp.timestamp()) // WALLET_FLOW_BAR_SECONDS + 1
    return datetime.fromtimestamp(bars_elapsed * WALLET_FLOW_BAR_SECONDS, tz=timezone.utc)


def wallet_flow_visible_at(timestamp: datetime) -> datetime:
    """The instant a fill at ``timestamp`` becomes visible to a reader: its bar close plus the
    Data API settlement lag (the stamp of the stored flow observation)."""
    return wallet_flow_bar_close(timestamp) + WALLET_FLOW_PUBLISH_DELAY


def require_window_before_today(end: date, today: date) -> None:
    """Raise unless the window's last UTC day is complete: the Data API is still indexing today."""
    if end >= today:
        raise ValueError(
            f"Window end {end.isoformat()} is not before today {today.isoformat()}: the "
            "Data API is still indexing those fills, refusing to store partial bars."
        )
