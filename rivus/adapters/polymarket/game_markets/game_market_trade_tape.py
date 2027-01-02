"""The public taker-trade tape of one game-market moneyline, and one trade as a TRADE event."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.adapters.polymarket.market_data.trade_types import PolymarketTrade
from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.market_data.http_pool import run_coroutine_sync
from rivus.core.prediction_markets.data.constant import TAKER_BUY
from rivus.core.prediction_markets.game_market.types import LiveGame

GAME_MARKET_PRICE_PROVIDER = "polymarket_game_market_price"


@dataclass(frozen=True)
class MarketTokenIds:
    """Resolved venue token identifiers for a binary market."""

    condition_id: str | None
    yes_token_id: str | None
    no_token_id: str | None
    label: str = "market"


def fetch_token_trades(
    tokens: MarketTokenIds,
    start_ts: int,
    end_ts: int,
    *,
    client: PolymarketDataClient | None = None,
    client_factory: Callable[[], PolymarketDataClient] | None = None,
) -> list[PolymarketTrade]:
    """Every public taker trade of both tokens in ``[start_ts, end_ts)``.

    Prices are YES-equivalent (a NO print becomes ``1 - price``) with the venue's real size, the
    same source as the backtest bars. When ``client`` is supplied, the caller owns its session
    lifecycle so live polling reuses connected sessions instead of opening and closing one per
    game.
    """
    condition_id, yes_token_id, no_token_id = (
        tokens.condition_id,
        tokens.yes_token_id,
        tokens.no_token_id,
    )
    if (
        not condition_id
        or not condition_id.strip()
        or not yes_token_id
        or not yes_token_id.strip()
        or not no_token_id
        or not no_token_id.strip()
    ):
        raise ValueError(f"{tokens.label} has no resolved tokens to read trades for")

    if client is not None:
        return run_coroutine_sync(
            client.get_trades_combined(
                condition_id=condition_id,
                yes_token_id=yes_token_id,
                no_token_id=no_token_id,
                start_ts=start_ts,
                end_ts=end_ts,
            )
        )

    async def _load() -> list[PolymarketTrade]:
        active = PolymarketDataClient() if client_factory is None else client_factory()
        await active.connect()
        try:
            return await active.get_trades_combined(
                condition_id=condition_id,
                yes_token_id=yes_token_id,
                no_token_id=no_token_id,
                start_ts=start_ts,
                end_ts=end_ts,
            )
        finally:
            await active.disconnect()

    return asyncio.run(_load())


def fetch_game_trades(
    game: LiveGame,
    start_ts: int,
    end_ts: int,
    client: PolymarketDataClient | None = None,
) -> list[PolymarketTrade]:
    """Every public taker trade of both of the game's tokens in ``[start_ts, end_ts)``.

    Prices are YES-equivalent (a NO print becomes ``1 - price``) with the venue's real size, the
    same source as the backtest bars. When ``client`` is supplied, the caller owns its session
    lifecycle so live polling reuses connected sessions instead of opening and closing one per
    game.
    """
    return fetch_token_trades(
        MarketTokenIds(
            condition_id=game.tokens.condition_id,
            yes_token_id=game.tokens.yes_token_id,
            no_token_id=game.tokens.no_token_id,
            label=f"game {game.instrument_id}",
        ),
        start_ts,
        end_ts,
        client=client,
    )


def token_trade_event(
    instrument_id: str,
    trade: PolymarketTrade,
    sequence: int,
    *,
    provider: str = GAME_MARKET_PRICE_PROVIDER,
) -> MarketEvent:
    """One real public taker trade as a TRADE event on ``instrument_id``."""
    payload: dict[str, Any] = {
        "price": float(trade.price),
        "size": float(trade.size),
        "side": "buy" if trade.side == TAKER_BUY else "sell",
        # ``stable_identity`` is ~280 chars; the shared print screen refuses payload text over 256,
        # so the id carries a digest of it.
        "trade_id": (
            f"{instrument_id}:{hashlib.sha256(trade.stable_identity.encode()).hexdigest()[:16]}"
        ),
    }
    return MarketEvent(
        event_id=MarketEvent.compute_event_id(
            instrument_id, trade.timestamp, EventType.TRADE, payload
        ),
        instrument_id=instrument_id,
        event_type=EventType.TRADE,
        payload=payload,
        timestamp=trade.timestamp,
        sequence=sequence,
        provider=provider,
        arrival_timestamp=datetime.now(timezone.utc),
        metadata={},
    )


def game_trade_event(
    game: LiveGame,
    trade: PolymarketTrade,
    sequence: int,
    *,
    provider: str = GAME_MARKET_PRICE_PROVIDER,
) -> MarketEvent:
    """One real public taker trade as a TRADE event on ``game.instrument_id``."""
    return token_trade_event(game.instrument_id, trade, sequence, provider=provider)
