"""The public taker-trade tape of one game-market moneyline, and one trade as a TRADE event."""

from __future__ import annotations

import asyncio
import hashlib
from datetime import datetime, timezone
from typing import Any

from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.adapters.polymarket.market_data.trade_types import PolymarketTrade
from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.prediction_markets.data.constant import TAKER_BUY
from rivus.core.prediction_markets.game_market.types import LiveGame

GAME_MARKET_PRICE_PROVIDER = "polymarket_game_market_price"


def fetch_game_trades(game: LiveGame, start_ts: int, end_ts: int) -> list[PolymarketTrade]:
    """Every public taker trade of both of the game's tokens in ``[start_ts, end_ts)``.

    Prices are YES-equivalent (a NO print becomes ``1 - price``) with the venue's real size, the
    same source as the backtest bars.
    """

    async def _load() -> list[PolymarketTrade]:
        client = PolymarketDataClient()
        await client.connect()
        try:
            return await client.get_trades_combined(
                condition_id=game.tokens.condition_id,
                yes_token_id=game.tokens.yes_token_id,
                no_token_id=game.tokens.no_token_id,
                start_ts=start_ts,
                end_ts=end_ts,
            )
        finally:
            await client.disconnect()

    return asyncio.run(_load())


def game_trade_event(game: LiveGame, trade: PolymarketTrade, sequence: int) -> MarketEvent:
    """One real public taker trade as a TRADE event on ``game.instrument_id``."""
    payload: dict[str, Any] = {
        "price": float(trade.price),
        "size": float(trade.size),
        "side": "buy" if trade.side == TAKER_BUY else "sell",
        # ``stable_identity`` is ~280 chars; the shared print screen refuses payload text over 256,
        # so the id carries a digest of it.
        "trade_id": (
            f"{game.instrument_id}:{hashlib.sha256(trade.stable_identity.encode()).hexdigest()[:16]}"
        ),
    }
    return MarketEvent(
        event_id=MarketEvent.compute_event_id(
            game.instrument_id, trade.timestamp, EventType.TRADE, payload
        ),
        instrument_id=game.instrument_id,
        event_type=EventType.TRADE,
        payload=payload,
        timestamp=trade.timestamp,
        sequence=sequence,
        provider=GAME_MARKET_PRICE_PROVIDER,
        arrival_timestamp=datetime.now(timezone.utc),
        metadata={},
    )
