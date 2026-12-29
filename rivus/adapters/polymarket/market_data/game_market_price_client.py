"""PolymarketGameMarketPriceClient: the league-neutral live price feed for game-market moneylines.

Emits one ``TRADE`` :class:`MarketEvent` per real public taker trade (YES-equivalent price, real
size) for ``polymarket_sports:<slug>`` games; the engine's ``BarDataProducer`` builds the bars, as
it does for the backtest. It names no league: the leagues it serves are the ``LeagueSpec`` rows its
caller passes, and games, tokens and kickoff come from Polymarket (``/sports``, ``/events``) joined
to ESPN.

Design invariants
-----------------
* **No stored bars needed**: the slate is the shared ``join_game_window`` (no stored-coverage gate),
  and a game's moneyline is read while open (``read_live_game``), never required to be resolved.
* **The filter's dates are not used**: a game is tracked from ``kickoff - league.pre_game_window``
  until its moneyline market reports ``closed``. ``start_date``/``end_date`` bound a backtest only.
* **Fail-closed tape**: a failed tape read emits nothing (no bars, so no fills); from the 5th
  consecutive failure each one is logged at ERROR and the stream keeps running.
* **Counted skips**: a game whose moneyline cannot be read is logged with its slug and check name
  and retried at the next refresh; no price is ever substituted.
* **Bounded tennis**: a Polymarket-only game is also retired ``VENUE_ONLY_STALE_AFTER_KICKOFF``
  past its Gamma ``gameStartTime`` (a postponed match never closes), and a league tracking more
  than ``max_games_per_day * VENUE_ONLY_MAX_TRACKED_DAYS`` games raises
  ``TrackedGameCapExceededError``.
* **Perpetual**: ``stream_events()`` never returns on its own.
"""

from __future__ import annotations

import collections.abc
import itertools
import logging
import threading
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import partial
from typing import Any, Sequence

from rivus.adapters.polymarket.game_markets.constant import (
    VENUE_ONLY_MAX_TRACKED_DAYS,
    VENUE_ONLY_STALE_AFTER_KICKOFF,
)
from rivus.adapters.polymarket.game_markets.errors import TrackedGameCapExceededError
from rivus.adapters.polymarket.game_markets.game_join_types import MatchedGame
from rivus.adapters.polymarket.game_markets.game_market_feed_seams import (
    DEFAULT_GAME_MARKET_FEED_SEAMS,
    GameMarketFeedSeams,
)
from rivus.adapters.polymarket.game_markets.game_market_trade_tape import game_trade_event
from rivus.adapters.polymarket.game_markets.join_game_window import join_game_window
from rivus.adapters.polymarket.game_markets.read_live_game import read_live_game
from rivus.adapters.polymarket.game_markets.read_polymarket_only_game import (
    fetch_polymarket_only_game,
    open_polymarket_only_events,
    read_polymarket_only_game,
)
from rivus.core.contracts.market_event import MarketEvent
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import MAX_TRADE_SIZE
from rivus.core.market_data.bars.ensure.vendor_text import transport_label
from rivus.core.market_data.client import Bar, MarketDataClient
from rivus.core.prediction_markets.contracts.types import DiscoveredMarket
from rivus.core.prediction_markets.data.errors import DataApiRetriesExhaustedError
from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_INSTRUMENT_PREFIX,
    LIVE_FEED_POLL_SECONDS,
    LIVE_SLATE_LOOKAHEAD_DAYS,
    LIVE_SLATE_LOOKBACK_DAYS,
    LIVE_SLATE_REFRESH_SECONDS,
)
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.feed_types import GameMarketFeedState
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.live_aux_fields import TrackedLiveGame
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

logger = logging.getLogger(__name__)

# Look-back of each poll: the venue's trade feed lags the fill by a few seconds, so a window wider
# than one poll re-offers recent trades and ``emitted_trades`` dedupes them.
_LIVE_TRADE_LOOKBACK_SECONDS = 300
_MAX_CONSECUTIVE_FAILURES = 5
_MAX_LIVE_TRADE_SIZE = Decimal(str(MAX_TRADE_SIZE))


@dataclass(frozen=True)
class _ScoreboardLiveMeta:
    state: str | None
    home_school: str
    away_school: str


def _competitor_school(team: Mapping[str, JsonValue]) -> str:
    for key in ("location", "shortDisplayName", "displayName"):
        raw = team.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


def _extract_scoreboard_schools(event: Mapping[str, JsonValue]) -> tuple[str, str]:
    competitions = event.get("competitions")
    competitors = (
        competitions[0].get("competitors")
        if isinstance(competitions, list) and competitions and isinstance(competitions[0], dict)
        else None
    )
    if not isinstance(competitors, list):
        return "", ""
    home_school = ""
    away_school = ""
    for comp in competitors:
        if not isinstance(comp, dict):
            continue
        team = comp.get("team")
        if not isinstance(team, dict):
            continue
        school = _competitor_school(team)
        if not school:
            continue
        side = comp.get("homeAway")
        if side == "home":
            home_school = school
        elif side == "away":
            away_school = school
    return home_school, away_school


def _record_scoreboard_live_meta(
    events: list[JsonValue],
    meta_by_event: dict[str, _ScoreboardLiveMeta],
) -> None:
    for event in events:
        if not isinstance(event, dict):
            continue
        event_id = event.get("id")
        if not isinstance(event_id, str) or not event_id.strip():
            continue
        status = event.get("status")
        status_type = status.get("type") if isinstance(status, dict) else None
        raw_state = status_type.get("state") if isinstance(status_type, dict) else None
        state = (
            raw_state.strip().lower() if isinstance(raw_state, str) and raw_state.strip() else None
        )
        home_school, away_school = _extract_scoreboard_schools(event)
        meta_by_event[event_id.strip()] = _ScoreboardLiveMeta(
            state=state,
            home_school=home_school,
            away_school=away_school,
        )


def _recording_scoreboard_get(
    base_get: JsonGet,
    meta_by_event: dict[str, _ScoreboardLiveMeta],
) -> JsonGet:
    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        payload = base_get(url, params)
        if url.rstrip("/").endswith("/scoreboard") and isinstance(payload, dict):
            events = payload.get("events")
            if isinstance(events, list):
                _record_scoreboard_live_meta(events, meta_by_event)
        return payload

    return get_json


class PolymarketGameMarketPriceClient(MarketDataClient):
    """Perpetual, schedule-driven Polymarket trade feed for the games of the given leagues.

    ``seams`` (``get_json``, ``fetch_tape``, ``now``, ``sleep``) are the test edges; production
    passes none.
    """

    def __init__(
        self,
        leagues: Sequence[LeagueSpec],
        poll_interval_s: float = LIVE_FEED_POLL_SECONDS,
        seams: GameMarketFeedSeams = DEFAULT_GAME_MARKET_FEED_SEAMS,
        polymarket_only_leagues: Sequence[VenueOnlyLeagueSpec] = (),
    ) -> None:
        if not leagues and not polymarket_only_leagues:
            raise ValueError("PolymarketGameMarketPriceClient needs at least one league")
        self._leagues = tuple(leagues)
        self._polymarket_only_leagues = tuple(polymarket_only_leagues)
        self._poll_interval_s = poll_interval_s
        self._get_json = seams.get_json
        self._fetch_tape = seams.fetch_tape
        self._now = seams.now
        self._sleep = seams.sleep
        self._games: dict[str, GameMarketFeedState] = {}
        self._tracked_meta: dict[str, TrackedLiveGame] = {}
        self._games_lock = threading.Lock()
        self._retired: set[str] = set()
        self._sequence = itertools.count(1)
        self._connected = False
        self._last_refresh: float | None = None
        self._refresh_failures = 0

    # ------------------------------------------------------------------
    # MarketDataClient interface
    # ------------------------------------------------------------------

    def connect(self, instruments: list[str], **kwargs: object) -> None:
        """Mark connected; the instruments list is ignored (games are discovered each refresh)."""
        self._connected = True
        logger.info(
            "polymarket_game_market_price_client_connected",
            extra={
                "leagues": [league.code for league in self._leagues]
                + [league.code for league in self._polymarket_only_leagues]
            },
        )

    def stream_events(self) -> collections.abc.Iterator[MarketEvent]:
        """Refresh the slate (throttled), emit one TRADE per new trade of each tracked game,
        sleep."""
        while self._connected:
            if self._last_refresh is None or (
                time.monotonic() - self._last_refresh >= LIVE_SLATE_REFRESH_SECONDS
            ):
                self._refresh_slate()
                self._last_refresh = time.monotonic()
            with self._games_lock:
                tracked = list(self._games.values())
            for state in tracked:
                yield from self._emit_new_trades(state)
            if self._poll_interval_s > 0:
                self._sleep(self._poll_interval_s)

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[Bar]:
        """Game-market history is the stored bars of the backtest path, never this live feed."""
        raise NotImplementedError(
            "PolymarketGameMarketPriceClient has no history; game-market bars come from storage"
        )

    def disconnect(self) -> None:
        self._connected = False
        with self._games_lock:
            self._games.clear()
            self._tracked_meta.clear()

    @property
    def is_connected(self) -> bool:
        return self._connected

    def tracked_games(self) -> tuple[TrackedLiveGame, ...]:
        """Thread-safe read-only snapshot of all currently admitted live games."""
        with self._games_lock:
            return tuple(self._tracked_meta[key] for key in sorted(self._tracked_meta))

    def discovered_market(self, instrument_id: str) -> DiscoveredMarket | None:
        """The tracked game's moneyline market, which a paper engine prices its fills from."""
        with self._games_lock:
            state = self._games.get(instrument_id)
        if state is None:
            return None
        game = state.game
        return DiscoveredMarket(
            instrument_id=instrument_id,
            yes_token_id=game.tokens.yes_token_id,
            no_token_id=game.tokens.no_token_id,
            tick_size=str(game.tick_size),
            neg_risk=game.neg_risk,
            condition_id=game.tokens.condition_id,
            gamma_market_row=game.gamma_market_row,
        )

    # ------------------------------------------------------------------
    # Slate
    # ------------------------------------------------------------------

    def _refresh_slate(self) -> None:
        """Add games that entered their pre-game window; retire games whose market closed."""
        now = self._now()
        today = now.astimezone(timezone.utc).date()
        meta_by_event: dict[str, _ScoreboardLiveMeta] = {}
        recording_get = _recording_scoreboard_get(self._get_json, meta_by_event)
        for league in self._leagues:
            try:
                matches, excluded = join_game_window(
                    league,
                    today - timedelta(days=LIVE_SLATE_LOOKBACK_DAYS),
                    today + timedelta(days=LIVE_SLATE_LOOKAHEAD_DAYS),
                    recording_get,
                )
            except OSError as exc:
                self._note_refresh_failure(league.code, exc)
                continue
            self._refresh_failures = 0
            if excluded:
                reasons = Counter(game.reason.value for game in excluded)
                logger.info(
                    "game_market_slate_excluded",
                    extra={
                        "league": league.code,
                        "excluded_count": len(excluded),
                        "matched_count": len(matches),
                        "reasons": dict(reasons),
                    },
                )
            for match in matches:
                self._consider(league, match, now, meta_by_event)
        if meta_by_event:
            self._update_tracked_scoreboard_meta(meta_by_event)
        for tennis in self._polymarket_only_leagues:
            try:
                events = open_polymarket_only_events(tennis, self._get_json)
            except OSError as exc:
                self._note_refresh_failure(tennis.code, exc)
                continue
            self._refresh_failures = 0
            for event in events:
                self._consider_polymarket_only(tennis, event, now)
        self._retire_closed(now)
        self._check_tracked_cap()

    def _update_tracked_scoreboard_meta(
        self, meta_by_event: Mapping[str, _ScoreboardLiveMeta]
    ) -> None:
        """Refresh ESPN state and school names on already-tracked games from this slate poll."""
        with self._games_lock:
            for instrument_id, tracked in list(self._tracked_meta.items()):
                if tracked.provider_event_id is None:
                    continue
                meta = meta_by_event.get(tracked.provider_event_id)
                if meta is None:
                    continue
                home_school = meta.home_school or tracked.home_school
                away_school = meta.away_school or tracked.away_school
                provider_state = meta.state if meta.state is not None else tracked.provider_state
                if (
                    provider_state != tracked.provider_state
                    or home_school != tracked.home_school
                    or away_school != tracked.away_school
                ):
                    self._tracked_meta[instrument_id] = replace(
                        tracked,
                        home_school=home_school,
                        away_school=away_school,
                        provider_state=provider_state,
                    )

    def _note_refresh_failure(self, league_code: str, exc: OSError) -> None:
        self._refresh_failures += 1
        extra = {
            "league": league_code,
            "error": transport_label(exc),
            "consecutive_failures": self._refresh_failures,
        }
        if self._refresh_failures >= _MAX_CONSECUTIVE_FAILURES:
            logger.exception("game_market_slate_refresh_failing", extra=extra, exc_info=None)
        else:
            logger.warning("game_market_slate_refresh_failed", extra=extra)

    def _is_known(self, instrument_id: str) -> bool:
        with self._games_lock:
            tracked = instrument_id in self._games
        return tracked or instrument_id in self._retired

    def _consider(
        self,
        league: LeagueSpec,
        match: MatchedGame,
        now: datetime,
        meta_by_event: Mapping[str, _ScoreboardLiveMeta],
    ) -> None:
        """Track ``match`` once it is open and inside its pre-game window; skip it otherwise."""
        if self._is_known(f"{GAME_MARKET_INSTRUMENT_PREFIX}{match.slug}"):
            return
        try:
            game = read_live_game(match, self._get_json)
        except GameMarketFetchError as exc:
            self._log_skipped(match.slug, exc)
            return
        meta = meta_by_event.get(match.espn_event_id)
        tracked = TrackedLiveGame(
            instrument_id=game.instrument_id,
            slug=game.slug,
            league=league,
            kickoff_utc=game.kickoff,
            provider_event_id=match.espn_event_id,
            home_name=match.home_name,
            away_name=game.tokens.away_label,
            home_school=meta.home_school if meta is not None else "",
            away_school=meta.away_school if meta is not None else "",
            provider_state=meta.state if meta is not None else None,
        )
        state = GameMarketFeedState(reread=partial(read_live_game, match), game=game)
        self._admit(league.code, league.pre_game_window, state, tracked, now)

    def _consider_polymarket_only(
        self, league: VenueOnlyLeagueSpec, event: dict[str, Any], now: datetime
    ) -> None:
        """The Gamma-only twin of :meth:`_consider`: the listed event is the game's whole read."""
        try:
            game = read_polymarket_only_game(event, league)
        except GameMarketFetchError as exc:
            self._log_skipped(str(event.get("slug")), exc)
            return
        if self._is_known(game.instrument_id):
            return
        tracked = TrackedLiveGame(
            instrument_id=game.instrument_id,
            slug=game.slug,
            league=league,
            kickoff_utc=game.kickoff,
            provider_event_id=None,
            home_name=game.tokens.home_label,
            away_name=game.tokens.away_label,
        )
        state = GameMarketFeedState(
            reread=partial(fetch_polymarket_only_game, game.slug, league),
            game=game,
            stale_after=VENUE_ONLY_STALE_AFTER_KICKOFF,
        )
        self._admit(league.code, league.pre_game_window, state, tracked, now)

    @staticmethod
    def _log_skipped(slug: str, exc: GameMarketFetchError) -> None:
        logger.warning(
            "game_market_game_skipped",
            extra={"slug": slug, "check": exc.check, "error": transport_label(exc)},
        )

    def _admit(
        self,
        league_code: str,
        pre_game_window: timedelta,
        state: GameMarketFeedState,
        tracked: TrackedLiveGame,
        now: datetime,
    ) -> None:
        """Retire a closed game; track an open one once ``now`` is inside its pre-game window."""
        game = state.game
        if game.closed:
            self._retired.add(game.instrument_id)
            return
        if now < game.kickoff - pre_game_window:
            return
        with self._games_lock:
            self._games[game.instrument_id] = state
            self._tracked_meta[game.instrument_id] = tracked
        logger.info(
            "game_market_game_added",
            extra={
                "instrument": game.instrument_id,
                "league": league_code,
                "kickoff": str(game.kickoff),
            },
        )

    def _check_tracked_cap(self) -> None:
        """Raise when a Polymarket-only league tracks more games than its slate can hold."""
        with self._games_lock:
            slugs = [state.game.slug for state in self._games.values()]
        for league in self._polymarket_only_leagues:
            cap = league.max_games_per_day * VENUE_ONLY_MAX_TRACKED_DAYS
            tracked = sum(slug.startswith(f"{league.code}-") for slug in slugs)
            if tracked > cap:
                raise TrackedGameCapExceededError(
                    f"{league.code!r} tracks {tracked} games, over its cap of {cap}"
                )

    def _retire_closed(self, now: datetime) -> None:
        """Stop tracking a game whose moneyline market reports ``closed`` or whose kickoff is past
        its ``stale_after``."""
        with self._games_lock:
            tracked = list(self._games.items())
        for instrument_id, state in tracked:
            try:
                current = state.reread(self._get_json)
            except GameMarketFetchError as exc:
                logger.warning(
                    "game_market_game_status_unreadable",
                    extra={"slug": state.game.slug, "check": exc.check},
                )
                continue
            if current.closed or (
                state.stale_after is not None and now > current.kickoff + state.stale_after
            ):
                with self._games_lock:
                    self._games.pop(instrument_id, None)
                    self._tracked_meta.pop(instrument_id, None)
                self._retired.add(instrument_id)
                logger.info("game_market_game_retired", extra={"instrument": instrument_id})

    def _emit_new_trades(self, state: GameMarketFeedState) -> collections.abc.Iterator[MarketEvent]:
        """One TRADE event per trade not yet emitted for ``state``; a failed read emits nothing."""
        instrument_id = state.game.instrument_id
        now = self._now()
        now_unix = int(now.timestamp())
        try:
            tape = self._fetch_tape(
                state.game, now_unix - _LIVE_TRADE_LOOKBACK_SECONDS, now_unix + 1
            )
        # The Data API's bounded-retry failure is a RuntimeError; uncaught it would end
        # stream_events (and the engine) for every game, so it is one skipped read like the rest.
        except (OSError, ValueError, DataApiRetriesExhaustedError) as exc:
            state.tape_failures += 1
            extra = {
                "instrument": instrument_id,
                "error": transport_label(exc),
                "consecutive_failures": state.tape_failures,
            }
            if state.tape_failures >= _MAX_CONSECUTIVE_FAILURES:
                logger.exception("game_market_trade_fetch_failing", extra=extra, exc_info=None)
            else:
                logger.warning("game_market_trade_fetch_failed", extra=extra)
            return
        state.tape_failures = 0
        for trade in tape:
            if trade.stable_identity in state.emitted_trades:
                continue
            state.emitted_trades[trade.stable_identity] = trade.timestamp
            if trade.size > _MAX_LIVE_TRADE_SIZE:
                # The bar volume is the fill ceiling: one corrupt giant print must not lift
                # it.
                logger.error(
                    "game_market_trade_size_refused",
                    extra={"instrument": instrument_id, "size": str(trade.size)},
                )
                continue
            yield game_trade_event(state.game, trade, next(self._sequence))
        horizon = now - timedelta(seconds=2 * _LIVE_TRADE_LOOKBACK_SECONDS)
        state.emitted_trades = {
            identity: ts for identity, ts in state.emitted_trades.items() if ts >= horizon
        }
