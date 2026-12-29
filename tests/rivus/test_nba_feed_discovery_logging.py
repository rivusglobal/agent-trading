"""NBA game discovery logs its answer when it changes, not on every feed poll.

A live engine rediscovers today's games on every poll; logging the same ``game_ids`` each time
buried its decision lines in stdout (2026-12-03).
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from rivus.adapters.polymarket.game_markets import nba_feed_helpers
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameType

_GAME = {"gameId": "0022600001", "gameType": "regular", "gameDateEst": "2026-12-03"}
_GAME_2 = {"gameId": "0022600002", "gameType": "regular", "gameDateEst": "2026-12-03"}


def test_an_unchanged_answer_is_logged_once_and_a_new_answer_again(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    scoreboard: list[dict[str, Any]] = []
    monkeypatch.setattr(nba_feed_helpers, "_LAST_LOGGED_DISCOVERY", {})
    monkeypatch.setattr(nba_feed_helpers, "_today_et_date", lambda: "2026-12-03")
    monkeypatch.setattr(nba_feed_helpers, "_espn_scoreboard_games", lambda d: list(scoreboard))
    caplog.set_level(logging.INFO, logger=nba_feed_helpers.logger.name)

    def poll(games: list[dict[str, Any]]) -> list[dict[str, Any]]:
        scoreboard[:] = games
        return nba_feed_helpers._discover_today_games((NbaGameType.REGULAR,))

    answers = [poll([]), poll([]), poll([_GAME]), poll([_GAME]), poll([_GAME, _GAME_2])]

    assert answers == [[], [], [_GAME], [_GAME], [_GAME, _GAME_2]]
    assert [r.getMessage() for r in caplog.records] == [
        "nba_feed_no_games_today",
        "nba_feed_games_discovered",
        "nba_feed_games_discovered",
    ]
    assert caplog.records[-1].game_ids == ["0022600001", "0022600002"]
