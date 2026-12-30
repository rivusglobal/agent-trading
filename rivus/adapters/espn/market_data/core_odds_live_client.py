"""League-neutral live ESPN Core Odds feed for rolling ``game_market`` universes.

Polls ESPN's public Core API v2 per-game odds endpoint (``sports.core.api.espn.com``) for games
reported by ``PolymarketGameMarketPriceClient.tracked_games()`` and emits at most two
``EventType.QUOTE`` events per game:
1. ``espn_odds_open_*`` stamped at ``observed_at`` (pre-tipoff admission) or
   ``kickoff_utc - league.pre_game_window`` (post-tipoff backfill).
2. ``espn_odds_close_*`` stamped strictly at ``kickoff_utc`` ONLY when
   ``game.provider_state != "pre"`` and ``now >= game.kickoff_utc``. Never substitutes ``current``
   or top-level ``spread``/``overUnder`` into ``close``.
"""

from __future__ import annotations

import collections.abc
import itertools
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from rivus.adapters.espn.constant import (
    ESPN_CORE_ODDS_FIELD_NAMES,
    ESPN_ODDS_CLOSE_AWAY_MONEYLINE,
    ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB,
    ESPN_ODDS_CLOSE_HOME_MONEYLINE,
    ESPN_ODDS_CLOSE_HOME_SPREAD,
    ESPN_ODDS_CLOSE_TOTAL,
    ESPN_ODDS_OPEN_AWAY_MONEYLINE,
    ESPN_ODDS_OPEN_HOME_IMPLIED_PROB,
    ESPN_ODDS_OPEN_HOME_MONEYLINE,
    ESPN_ODDS_OPEN_HOME_SPREAD,
    ESPN_ODDS_OPEN_TOTAL,
)
from rivus.adapters.espn.core_odds_fetch import fetch_espn_core_odds
from rivus.adapters.espn.core_odds_parser import (
    EspnOddsContext,
    parse_espn_core_odds,
    snapshot_field_observations,
)
from rivus.adapters.espn.errors import EspnCoreOddsFetchError, EspnCoreOddsParseError
from rivus.adapters.espn.types import EspnCoreOddsPayload
from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.market_data.bars.ensure.vendor_text import transport_label
from rivus.core.market_data.client import Bar, MarketDataClient
from rivus.core.market_data.http_pool import MapOutcome, map_ordered_bounded
from rivus.core.prediction_markets.game_market.constant import (
    LIVE_SLATE_REFRESH_SECONDS,
    LIVE_TRADE_FETCH_MAX_WORKERS,
)
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.live_aux_fields import TrackedLiveGame

logger = logging.getLogger(__name__)

_MAX_CONSECUTIVE_FAILURES = 5
_PROVIDER = "espn_core_odds"
_OPEN_FIELD_NAMES = (
    ESPN_ODDS_OPEN_HOME_SPREAD,
    ESPN_ODDS_OPEN_TOTAL,
    ESPN_ODDS_OPEN_HOME_MONEYLINE,
    ESPN_ODDS_OPEN_AWAY_MONEYLINE,
    ESPN_ODDS_OPEN_HOME_IMPLIED_PROB,
)
_CLOSE_FIELD_NAMES = (
    ESPN_ODDS_CLOSE_HOME_SPREAD,
    ESPN_ODDS_CLOSE_TOTAL,
    ESPN_ODDS_CLOSE_HOME_MONEYLINE,
    ESPN_ODDS_CLOSE_AWAY_MONEYLINE,
    ESPN_ODDS_CLOSE_HOME_IMPLIED_PROB,
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


CoreOddsFetcher = Callable[[LeagueSpec, str], EspnCoreOddsPayload]


@dataclass(frozen=True)
class EspnCoreOddsLiveSeams:
    """Injectable boundaries for deterministic tests; production uses defaults."""

    fetch_odds: CoreOddsFetcher = fetch_espn_core_odds
    now: Callable[[], datetime] = _utc_now
    sleep: Callable[[float], None] = time.sleep


DEFAULT_ESPN_CORE_ODDS_LIVE_SEAMS = EspnCoreOddsLiveSeams()


@dataclass
class _CoreOddsGameState:
    open_emitted: bool = False
    close_emitted: bool = False
    failure_streak: int = 0


@dataclass(frozen=True)
class _CoreOddsPollTarget:
    instrument_id: str
    league: LeagueSpec
    event_id: str
    kickoff_utc: datetime


class EspnCoreOddsLiveClient(MarketDataClient):
    """Perpetual, league-neutral live ESPN Core API v2 open/close odds feed."""

    def __init__(
        self,
        tracked_games: Callable[[], Sequence[TrackedLiveGame]],
        poll_interval_s: float = LIVE_SLATE_REFRESH_SECONDS,
        seams: EspnCoreOddsLiveSeams = DEFAULT_ESPN_CORE_ODDS_LIVE_SEAMS,
        declared_fields: frozenset[str] | None = None,
    ) -> None:
        self._tracked_games = tracked_games
        self._poll_interval_s = poll_interval_s
        self._fetch_odds = seams.fetch_odds
        self._now = seams.now
        self._sleep = seams.sleep
        allowed = (
            frozenset(ESPN_CORE_ODDS_FIELD_NAMES)
            if declared_fields is None
            else frozenset(ESPN_CORE_ODDS_FIELD_NAMES) & declared_fields
        )
        self._open_fields = tuple(name for name in _OPEN_FIELD_NAMES if name in allowed)
        self._close_fields = tuple(name for name in _CLOSE_FIELD_NAMES if name in allowed)
        self._aux_field_names = frozenset((*self._open_fields, *self._close_fields))
        self._states: dict[str, _CoreOddsGameState] = {}
        self._sequence = itertools.count(1)
        self._connected = False

    @property
    def aux_field_names(self) -> frozenset[str]:
        """Flat ``espn_odds_*`` metadata keys emitted by this feed."""
        return self._aux_field_names

    def connect(self, instruments: list[str], **kwargs: object) -> None:
        del instruments, kwargs
        self._connected = True
        logger.info("espn_core_odds_live_client_connected")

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

        if not self._aux_field_names:
            return []

        poll_items: list[tuple[_CoreOddsPollTarget, _CoreOddsGameState, bool]] = []
        for game in games:
            if not isinstance(game.league, LeagueSpec) or game.provider_event_id is None:
                continue
            state = self._states.setdefault(game.instrument_id, _CoreOddsGameState())
            need_open = bool(self._open_fields) and not state.open_emitted
            need_close = bool(self._close_fields) and not state.close_emitted
            if not need_open and not need_close:
                continue
            allow_close = (
                need_close
                and game.provider_state is not None
                and game.provider_state != "pre"
                and now >= game.kickoff_utc
            )
            if not need_open and not allow_close:
                continue
            target = _CoreOddsPollTarget(
                instrument_id=game.instrument_id,
                league=game.league,
                event_id=game.provider_event_id,
                kickoff_utc=game.kickoff_utc,
            )
            poll_items.append((target, state, allow_close))

        if not poll_items:
            return []

        fetched = map_ordered_bounded(
            poll_items,
            lambda item: self._fetch_odds(item[0].league, item[0].event_id),
            LIVE_TRADE_FETCH_MAX_WORKERS,
            catch=(EspnCoreOddsFetchError, EspnCoreOddsParseError, OSError),
        )
        events: list[MarketEvent] = []
        for (target, state, allow_close), outcome in fetched:
            events.extend(self._handle_fetched_odds(target, state, now, allow_close, outcome))
        return events

    def _handle_fetched_odds(
        self,
        target: _CoreOddsPollTarget,
        state: _CoreOddsGameState,
        now: datetime,
        allow_close: bool,
        outcome: MapOutcome[EspnCoreOddsPayload],
    ) -> list[MarketEvent]:
        if outcome.error is not None:
            self._note_failure(
                target.instrument_id, target.league.code, target.event_id, state, outcome.error
            )
            return []
        payload = outcome.value
        if payload is None:
            return []
        try:
            snapshot = parse_espn_core_odds(
                payload,
                context=EspnOddsContext(
                    league=target.league,
                    event_id=target.event_id,
                    kickoff_utc=target.kickoff_utc,
                ),
                observed_at=now,
                allow_close=allow_close,
            )
        except (EspnCoreOddsFetchError, EspnCoreOddsParseError, OSError) as exc:
            self._note_failure(
                target.instrument_id, target.league.code, target.event_id, state, exc
            )
            return []

        if state.failure_streak > 0:
            logger.info(
                "espn_core_odds_live_fetch_recovered",
                extra={
                    "instrument": target.instrument_id,
                    "league": target.league.code,
                    "espn_event_id": target.event_id,
                    "failed_polls": state.failure_streak,
                },
            )
            state.failure_streak = 0

        if snapshot is None:
            return []

        obs_by_field = snapshot_field_observations(snapshot)
        emitted: list[MarketEvent] = []
        if self._open_fields and not state.open_emitted and snapshot.open_line is not None:
            open_meta = {
                name: obs_by_field[name][0].value
                for name in self._open_fields
                if obs_by_field[name]
            }
            if open_meta:
                emitted.append(
                    self._make_quote_event(
                        target.instrument_id, snapshot.open_timestamp, now, open_meta
                    )
                )
                state.open_emitted = True

        if (
            self._close_fields
            and allow_close
            and not state.close_emitted
            and snapshot.close_line is not None
        ):
            close_meta = {
                name: obs_by_field[name][0].value
                for name in self._close_fields
                if obs_by_field[name]
            }
            if close_meta:
                emitted.append(
                    self._make_quote_event(
                        target.instrument_id, snapshot.close_timestamp, now, close_meta
                    )
                )
                state.close_emitted = True
        return emitted

    def _make_quote_event(
        self,
        instrument_id: str,
        timestamp: datetime,
        now: datetime,
        metadata: dict[str, float],
    ) -> MarketEvent:
        payload: dict[str, Any] = {}
        arrival_ts = now if now >= timestamp else timestamp
        return MarketEvent(
            event_id=MarketEvent.compute_event_id(
                instrument_id, timestamp, EventType.QUOTE, payload
            ),
            instrument_id=instrument_id,
            event_type=EventType.QUOTE,
            payload=payload,
            timestamp=timestamp,
            sequence=next(self._sequence),
            provider=_PROVIDER,
            arrival_timestamp=arrival_ts,
            metadata=dict(metadata),
        )

    @staticmethod
    def _note_failure(
        instrument_id: str,
        league_code: str,
        event_id: str,
        state: _CoreOddsGameState,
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
            logger.error("espn_core_odds_live_fetch_failing", extra=extra)
        else:
            logger.warning("espn_core_odds_live_fetch_failed", extra=extra)

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[Bar]:
        del instrument_id, start, end, frequency
        raise NotImplementedError(
            "EspnCoreOddsLiveClient has no bar history; odds arrive via live polling"
        )

    def disconnect(self) -> None:
        self._connected = False
        self._states.clear()

    @property
    def is_connected(self) -> bool:
        return self._connected
