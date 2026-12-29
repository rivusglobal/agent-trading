"""Errors of ``rivus.adapters.polymarket.game_markets``."""

from __future__ import annotations

from typing import Sequence

from rivus.adapters.espn.market_data.constant import NbaRealTimeUnavailableReason
from rivus.core.prediction_markets.data.constant import NBA_PBP_REMEDY


class NbaPbpCacheSchemaError(Exception):
    """The cached PBP of ``game_id`` does not have the current schema (no real event times)."""

    def __init__(self, game_id: str, key: str, found: Sequence[str]) -> None:
        self.game_id = game_id
        self.key = key
        super().__init__(
            f"Cached PBP {key} (game {game_id}) has columns {list(found)}: it predates the real "
            "event time columns and may carry the synthesized game-clock stamp "
            f"(wall_clock_utc), which is refused. {NBA_PBP_REMEDY}"
        )


class NbaPbpLiveShapeError(Exception):
    """The PBP file of ``game_id`` holds LIVE ESPN rows, not the cached feed."""

    def __init__(self, game_id: str, key: str, sources: Sequence[str]) -> None:
        self.game_id = game_id
        self.key = key
        super().__init__(
            f"Cached PBP {key} (game {game_id}) has real_time_source {sorted(set(sources))}: "
            "it was written by the live producer (running score on every play, late-edited plays "
            "out of order), so it is not a study input. Delete the key "
            f"{key} and re-cache the game through the espn_nba_gamestate ensurer "
            "(ESPN-only, finished games; docs/data/nba_forward_capture.md)."
        )


class NbaPbpRefusedError(RuntimeError):
    """Raised for one game whose ESPN summary is refused (export refusal or a wallclock gap)."""

    def __init__(self, slug: str, reason: str) -> None:
        self.slug = slug
        self.reason = reason
        super().__init__(f"ESPN summary for {slug} {reason}")


class NbaRealTimeUnavailableError(Exception):
    """Raised for a game whose play-by-play has no real event times, naming the typed reason."""

    def __init__(self, game_id: str, reason: NbaRealTimeUnavailableReason, detail: str) -> None:
        self.game_id = game_id
        self.reason = reason
        self.detail = detail
        super().__init__(
            f"NBA game {game_id}: real event times unavailable ({reason.value}): {detail}. "
            f"The synthesized game-clock stamp is never substituted. {NBA_PBP_REMEDY}"
        )
