"""The injectable edges of the live game-market feed; production uses the defaults."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from rivus.adapters.polymarket.game_markets.bounded_json_get import bounded_json_get
from rivus.adapters.polymarket.game_markets.game_market_trade_tape import fetch_game_trades
from rivus.adapters.polymarket.market_data.trade_types import PolymarketTrade
from rivus.core.prediction_markets.game_market.json_get import JsonGet, JsonGetPairs

TapeFetcher = Callable[..., list[PolymarketTrade]]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class GameMarketFeedSeams:
    get_json: JsonGet = bounded_json_get
    fetch_tape: TapeFetcher = fetch_game_trades
    now: Callable[[], datetime] = _utc_now
    sleep: Callable[[float], None] = time.sleep
    get_json_pairs: JsonGetPairs | None = None


DEFAULT_GAME_MARKET_FEED_SEAMS = GameMarketFeedSeams()
