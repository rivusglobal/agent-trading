"""Small value types and enums of the game-market feed state."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.types import LiveGame


@dataclass
class GameMarketFeedState:
    """A tracked game, how to re-read its moneyline, the trades already emitted for it, and its
    failed-read streak.

    ``stale_after`` (venue-only leagues) retires the game that long after its kickoff even if
    its market never closed; ``None`` tracks until the market closes.

    ``emitted_trades`` maps a trade's ``stable_identity`` to its timestamp and is pruned to the
    live look-back window so it cannot grow without bound. ``tape_failures`` counts consecutive
    failed tape reads: a feed that keeps failing must not look idle. ``parse_event`` optionally
    parses a pre-fetched Gamma event row so batched slate refreshes avoid per-game HTTP fetches.
    """

    reread: Callable[[JsonGet], LiveGame]
    game: LiveGame
    emitted_trades: dict[str, datetime] = field(default_factory=dict)
    tape_failures: int = 0
    stale_after: timedelta | None = None
    parse_event: Callable[[Mapping[str, JsonValue]], LiveGame] | None = None
