"""League-neutral live ESPN ``sg_*`` gamestate feed for rolling ``game_market`` universes.

Polls ESPN's public per-game summary endpoint (``site.api.espn.com``) for active games reported by
``PolymarketGameMarketPriceClient.tracked_games()``, starting 5 minutes before kickoff and
stopping per game once ESPN reports the game completed (``sg_ended=1.0``). Emits one
``EventType.QUOTE`` per new play with ``metadata=row_field_values(row)`` stamped monotonically
identical to :func:`seed_sports_game`.
"""

from __future__ import annotations

import collections.abc
import itertools
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from rivus.adapters.espn.nfl_summary_fetch import fetch_espn_nfl_summary
from rivus.adapters.espn.nfl_summary_parser import (
    EspnPlayRow,
    EspnSummaryInvalidError,
    espn_game_state,
    parse_nfl_summary,
    row_field_values,
    summary_has_plays,
)
from rivus.adapters.espn.types import EspnSummary
from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.market_data.bars.ensure.vendor_text import transport_label
from rivus.core.market_data.client import Bar, MarketDataClient
from rivus.core.market_data.http_pool import MapOutcome, map_ordered_bounded
from rivus.core.market_data.strictly_increasing_stamp import strictly_increasing_stamp
from rivus.core.prediction_markets.game_market.constant import (
    LIVE_FEED_POLL_SECONDS,
    LIVE_TRADE_FETCH_MAX_WORKERS,
)
from rivus.core.prediction_markets.game_market.gamestate_fields import SPORTS_GAMESTATE_FIELD_NAMES
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.live_aux_fields import TrackedLiveGame

logger = logging.getLogger(__name__)

_PRE_KICKOFF_POLL_LEAD = timedelta(minutes=5)
_MAX_CONSECUTIVE_FAILURES = 5
_PROVIDER = "espn_sports_gamestate"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


SummaryFetcher = Callable[[LeagueSpec, str], EspnSummary]


@dataclass(frozen=True)
class SportsGamestateLiveSeams:
    """Injectable boundaries for deterministic tests; production uses defaults."""

    fetch_summary: SummaryFetcher = fetch_espn_nfl_summary
    now: Callable[[], datetime] = _utc_now
    sleep: Callable[[float], None] = time.sleep


DEFAULT_SPORTS_GAMESTATE_LIVE_SEAMS = SportsGamestateLiveSeams()


@dataclass
class _GamestateGameState:
    last_sequence: int = -1
    last_emitted_ts: datetime | None = None
    ended: bool = False
    failure_streak: int = 0


@dataclass(frozen=True)
class _GamestatePollTarget:
    game: TrackedLiveGame
    league: LeagueSpec
    event_id: str
    state: _GamestateGameState


class EspnSportsGamestateClient(MarketDataClient):
    """Perpetual, league-neutral live ESPN play-by-play ``sg_*`` feed."""

    def __init__(
        self,
        tracked_games: Callable[[], Sequence[TrackedLiveGame]],
        poll_interval_s: float = LIVE_FEED_POLL_SECONDS,
        seams: SportsGamestateLiveSeams = DEFAULT_SPORTS_GAMESTATE_LIVE_SEAMS,
    ) -> None:
        self._tracked_games = tracked_games
        self._poll_interval_s = poll_interval_s
        self._fetch_summary = seams.fetch_summary
        self._now = seams.now
        self._sleep = seams.sleep
        self._states: dict[str, _GamestateGameState] = {}
        self._sequence = itertools.count(1)
        self._connected = False

    @property
    def aux_field_names(self) -> frozenset[str]:
        """Flat ``sg_*`` gamestate metadata keys emitted by this feed."""
        return frozenset(SPORTS_GAMESTATE_FIELD_NAMES)

    def connect(self, instruments: list[str], **kwargs: object) -> None:
        del instruments, kwargs
        self._connected = True
        logger.info("espn_sports_gamestate_client_connected")

    def stream_events(self) -> collections.abc.Iterator[MarketEvent]:
        while self._connected:
            yield from self.poll_once()
            if self._poll_interval_s > 0:
                self._sleep(self._poll_interval_s)

    def poll_once(self) -> list[MarketEvent]:
        """Run one poll cycle across currently tracked ESPN-joined games."""
        now = self._now()
        games = tuple(self._tracked_games())
        active_ids = {game.instrument_id for game in games}
        for stale_id in [key for key in self._states if key not in active_ids]:
            del self._states[stale_id]

        targets: list[_GamestatePollTarget] = []
        for game in games:
            if not isinstance(game.league, LeagueSpec) or game.provider_event_id is None:
                continue
            if now < game.kickoff_utc - _PRE_KICKOFF_POLL_LEAD:
                continue
            state = self._states.setdefault(game.instrument_id, _GamestateGameState())
            if state.ended:
                continue
            targets.append(
                _GamestatePollTarget(
                    game=game,
                    league=game.league,
                    event_id=game.provider_event_id,
                    state=state,
                )
            )

        if not targets:
            return []

        fetched = map_ordered_bounded(
            targets,
            lambda target: self._fetch_summary(target.league, target.event_id),
            LIVE_TRADE_FETCH_MAX_WORKERS,
            catch=(OSError, ValueError, EspnSummaryInvalidError),
        )
        events: list[MarketEvent] = []
        for target, outcome in fetched:
            events.extend(self._handle_fetched_summary(target, outcome, now))
        return events

    def _handle_fetched_summary(
        self,
        target: _GamestatePollTarget,
        outcome: MapOutcome[EspnSummary],
        now: datetime,
    ) -> list[MarketEvent]:
        game, league, event_id, state = target.game, target.league, target.event_id, target.state
        if outcome.error is not None:
            self._note_failure(game.instrument_id, league.code, event_id, state, outcome.error)
            return []
        summary = outcome.value
        if summary is None:
            return []
        try:
            if not summary_has_plays(summary, league.parser_key):
                if espn_game_state(summary) != "post" and state.last_sequence < 0:
                    state.failure_streak = 0
                    return []
            rows = parse_nfl_summary(summary, league.parser_key)
        except (OSError, ValueError, EspnSummaryInvalidError) as exc:
            self._note_failure(game.instrument_id, league.code, event_id, state, exc)
            return []

        if state.failure_streak > 0:
            logger.info(
                "espn_sports_gamestate_fetch_recovered",
                extra={
                    "instrument": game.instrument_id,
                    "league": league.code,
                    "espn_event_id": event_id,
                    "failed_polls": state.failure_streak,
                },
            )
            state.failure_streak = 0

        emitted: list[MarketEvent] = []
        for row in rows:
            if row.sequence <= state.last_sequence:
                continue
            emitted.append(self._emit_play_row(game.instrument_id, row, state, now))

        # ESPN flips header status.type.completed to True without adding a new play sequence;
        # emit the finalized last row once so sg_ended=1.0 (and shootout final scores) land.
        if not state.ended and rows[-1].ended:
            emitted.append(self._emit_play_row(game.instrument_id, rows[-1], state, now))
        return emitted

    def _emit_play_row(
        self,
        instrument_id: str,
        row: EspnPlayRow,
        state: _GamestateGameState,
        now: datetime,
    ) -> MarketEvent:
        raw_ts = row.wallclock if row.wallclock <= now else now
        event_ts = strictly_increasing_stamp(raw_ts, state.last_emitted_ts)
        arrival_ts = now if now >= event_ts else event_ts
        payload: dict[str, Any] = {}
        metadata: dict[str, Any] = row_field_values(row)
        event = MarketEvent(
            event_id=MarketEvent.compute_event_id(
                instrument_id, event_ts, EventType.QUOTE, payload
            ),
            instrument_id=instrument_id,
            event_type=EventType.QUOTE,
            payload=payload,
            timestamp=event_ts,
            sequence=next(self._sequence),
            provider=_PROVIDER,
            arrival_timestamp=arrival_ts,
            metadata=metadata,
        )
        state.last_sequence = row.sequence
        state.last_emitted_ts = event_ts
        if row.ended:
            state.ended = True
        return event

    @staticmethod
    def _note_failure(
        instrument_id: str,
        league_code: str,
        event_id: str,
        state: _GamestateGameState,
        exc: Exception,
    ) -> None:
        state.failure_streak += 1
        extra = {
            "instrument": instrument_id,
            "league": league_code,
            "espn_event_id": event_id,
            "error": transport_label(exc),
            "consecutive_failures": state.failure_streak,
        }
        if state.failure_streak >= _MAX_CONSECUTIVE_FAILURES:
            logger.error("espn_sports_gamestate_fetch_failing", extra=extra)
        else:
            logger.warning("espn_sports_gamestate_fetch_failed", extra=extra)

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[Bar]:
        del instrument_id, start, end, frequency
        raise NotImplementedError(
            "EspnSportsGamestateClient has no bar history; gamestate plays come from live polling"
        )

    def disconnect(self) -> None:
        self._connected = False
        self._states.clear()

    @property
    def is_connected(self) -> bool:
        return self._connected
