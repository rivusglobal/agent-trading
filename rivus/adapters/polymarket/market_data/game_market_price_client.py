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
from collections import Counter, deque
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import partial
from typing import Any, Final, Sequence

from rivus.adapters.espn.nba_scoreboard import resolve_espn_scoreboard_game_type
from rivus.adapters.polymarket.game_markets.bounded_json_get import (
    bounded_json_get,
    bounded_json_get_pairs,
)
from rivus.adapters.polymarket.game_markets.constant import (
    VENUE_ONLY_MAX_TRACKED_DAYS,
    VENUE_ONLY_STALE_AFTER_KICKOFF,
)
from rivus.adapters.polymarket.game_markets.errors import TrackedGameCapExceededError
from rivus.adapters.polymarket.game_markets.fetch_gamma_event import fetch_gamma_events_batch
from rivus.adapters.polymarket.game_markets.game_join_types import MatchedGame
from rivus.adapters.polymarket.game_markets.game_market_feed_seams import (
    DEFAULT_GAME_MARKET_FEED_SEAMS,
    GameMarketFeedSeams,
)
from rivus.adapters.polymarket.game_markets.game_market_trade_tape import (
    fetch_game_trades,
    game_trade_event,
)
from rivus.adapters.polymarket.game_markets.join_game_window import join_game_window
from rivus.adapters.polymarket.game_markets.read_live_game import parse_live_game, read_live_game
from rivus.adapters.polymarket.game_markets.read_polymarket_only_game import (
    fetch_polymarket_only_game,
    open_polymarket_only_events,
    read_polymarket_only_game,
)
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.adapters.polymarket.market_data.trade_types import PolymarketTrade
from rivus.core.contracts.market_event import MarketEvent
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import MAX_TRADE_SIZE
from rivus.core.market_data.bars.ensure.vendor_text import transport_label
from rivus.core.market_data.client import Bar, MarketDataClient
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.http_pool import (
    BoundedClientLeasePool,
    PoolClosedError,
    map_ordered_bounded,
    run_coroutine_sync,
)
from rivus.core.prediction_markets.contracts.types import DiscoveredMarket
from rivus.core.prediction_markets.data.errors import DataApiRetriesExhaustedError
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameType
from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_INSTRUMENT_PREFIX,
    GAMMA_EVENTS_SLUG_BATCH_SIZE,
    LIVE_FEED_POLL_SECONDS,
    LIVE_SLATE_FUTURE_RECHECK_SECONDS,
    LIVE_SLATE_LOOKAHEAD_DAYS,
    LIVE_SLATE_LOOKBACK_DAYS,
    LIVE_SLATE_REFRESH_SECONDS,
    LIVE_TRADE_FETCH_MAX_WORKERS,
)
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.feed_types import GameMarketFeedState
from rivus.core.prediction_markets.game_market.filter import (
    parse_game_market_calendar_years,
    parse_game_market_game_types,
)
from rivus.core.prediction_markets.game_market.game_slug_league import slug_date
from rivus.core.prediction_markets.game_market.json_get import JsonGet, JsonGetPairs
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.live_aux_fields import TrackedLiveGame
from rivus.core.prediction_markets.game_market.types import LiveGame
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

logger = logging.getLogger(__name__)

# Look-back of each poll: the venue's trade feed lags the fill by a few seconds, so a window wider
# than one poll re-offers recent trades and ``emitted_trades`` dedupes them.
_LIVE_TRADE_LOOKBACK_SECONDS = 300
_MAX_CONSECUTIVE_FAILURES = 5
_MAX_LIVE_TRADE_SIZE = Decimal(str(MAX_TRADE_SIZE))


@dataclass(frozen=True)
class _TapeFetchOutcome:
    """Result of one tracked-game tape fetch: trades, an error, or a shutdown abort."""

    trades: list[PolymarketTrade] | None = None
    error: Exception | None = None
    disconnected: bool = False


def _create_data_client() -> PolymarketDataClient:
    client = PolymarketDataClient()
    run_coroutine_sync(client.connect())
    return client


def _close_data_client(client: PolymarketDataClient) -> None:
    """Disconnect one pooled data client without letting one failure abort teardown."""
    try:
        run_coroutine_sync(client.disconnect())
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "game_market_data_client_disconnect_failed",
            extra={"error": stored_class_name(exc)},
        )


@dataclass(frozen=True)
class _PendingFutureGame:
    """Cached kickoff of a matched future game outside its pre-game window."""

    kickoff: datetime
    recheck_at: datetime


@dataclass(frozen=True)
class _ScoreboardLiveMeta:
    state: str | None
    home_school: str
    away_school: str
    game_type: NbaGameType | None = None


def _parse_venue_only_event(
    league: VenueOnlyLeagueSpec, event: Mapping[str, JsonValue]
) -> LiveGame:
    return read_polymarket_only_game(event, league)


def _fetch_gamma_events_chunked(
    slugs: Sequence[str],
    get_pairs: JsonGetPairs,
) -> tuple[dict[str, dict[str, JsonValue]], dict[str, GameMarketFetchError]]:
    """Fetch Gamma events for ``slugs`` in bounded batches, bisecting on ``body_size``.

    Returns ``(events_by_slug, errors_by_slug)`` so callers handle per-slug skips and unreadable
    statuses identically to single-slug fetches without aborting the whole slate refresh.
    """
    unique = list(dict.fromkeys(slugs))
    pending: deque[list[str]] = deque(
        unique[start : start + GAMMA_EVENTS_SLUG_BATCH_SIZE]
        for start in range(0, len(unique), GAMMA_EVENTS_SLUG_BATCH_SIZE)
    )
    events_by_slug: dict[str, dict[str, JsonValue]] = {}
    errors_by_slug: dict[str, GameMarketFetchError] = {}
    while pending:
        batch = pending.popleft()
        try:
            found = fetch_gamma_events_batch(batch, get_pairs)
        except GameMarketFetchError as exc:
            if exc.check == "body_size" and len(batch) > 1:
                mid = len(batch) // 2
                pending.appendleft(batch[mid:])
                pending.appendleft(batch[:mid])
                continue
            for slug in batch:
                errors_by_slug[slug] = exc
            continue
        for slug in batch:
            event = found.get(slug)
            if event is None:
                errors_by_slug[slug] = GameMarketFetchError(
                    f"gamma /events?slug={slug!r} is not exactly that one event",
                    check="event_not_one",
                )
            else:
                events_by_slug[slug] = event
    return events_by_slug, errors_by_slug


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
    *,
    league_code: str,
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
        game_type = resolve_espn_scoreboard_game_type(event, league_code=league_code)
        meta_by_event[event_id.strip()] = _ScoreboardLiveMeta(
            state=state,
            home_school=home_school,
            away_school=away_school,
            game_type=game_type,
        )


_RETIRE_LISTENER_ERRORS: Final[tuple[type[Exception], ...]] = (
    RuntimeError,
    ValueError,
    LookupError,
    OSError,
)


def _recording_scoreboard_get(
    base_get: JsonGet,
    meta_by_event: dict[str, _ScoreboardLiveMeta],
    *,
    league_code: str,
) -> JsonGet:
    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        payload = base_get(url, params)
        if url.rstrip("/").endswith("/scoreboard") and isinstance(payload, dict):
            events = payload.get("events")
            if isinstance(events, list):
                _record_scoreboard_live_meta(events, meta_by_event, league_code=league_code)
        return payload

    return get_json


@dataclass(frozen=True)
class LiveGameFilter:
    """Optional league-agnostic discovery filters for ``PolymarketGameMarketPriceClient``.

    ``game_types`` filters admitted markets via ESPN scoreboard game-type classification (failing
    closed on missing/unmapped metadata and on venue-only events). ``calendar_years`` filters by
    slug calendar year (failing closed when the slug date cannot be parsed).
    """

    game_types: tuple[str, ...] | None = None
    calendar_years: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.game_types is not None:
            object.__setattr__(self, "game_types", parse_game_market_game_types(self.game_types))
        if self.calendar_years is not None:
            object.__setattr__(
                self, "calendar_years", parse_game_market_calendar_years(self.calendar_years)
            )


class PolymarketGameMarketPriceClient(MarketDataClient):
    """Perpetual, schedule-driven Polymarket trade feed for the games of the given leagues.

    ``seams`` (``get_json``, ``fetch_tape``, ``now``, ``sleep``) are the test edges; production
    passes none. Optional ``live_filter`` restricts admitted markets by ``game_types`` and/or
    ``calendar_years`` (default ``None`` preserves unfiltered behavior). ``min_games_played`` is
    supported on ``GameMarketFilter`` only; live slate discovery does not fetch full-season
    cumulative game counts.
    """

    def __init__(
        self,
        leagues: Sequence[LeagueSpec],
        poll_interval_s: float = LIVE_FEED_POLL_SECONDS,
        seams: GameMarketFeedSeams = DEFAULT_GAME_MARKET_FEED_SEAMS,
        polymarket_only_leagues: Sequence[VenueOnlyLeagueSpec] = (),
        live_filter: LiveGameFilter | None = None,
    ) -> None:
        if not leagues and not polymarket_only_leagues:
            raise ValueError("PolymarketGameMarketPriceClient needs at least one league")
        self._leagues = tuple(leagues)
        self._polymarket_only_leagues = tuple(polymarket_only_leagues)
        self._game_types: frozenset[str] | None = (
            None
            if live_filter is None or live_filter.game_types is None
            else frozenset(live_filter.game_types)
        )
        self._calendar_years: frozenset[int] | None = (
            None
            if live_filter is None or live_filter.calendar_years is None
            else frozenset(live_filter.calendar_years)
        )
        self._poll_interval_s = poll_interval_s
        self._get_json = seams.get_json
        self._get_json_pairs: JsonGetPairs | None = (
            seams.get_json_pairs
            if seams.get_json_pairs is not None
            else bounded_json_get_pairs
            if seams.get_json is bounded_json_get
            else None
        )
        self._fetch_tape = seams.fetch_tape
        self._now = seams.now
        self._sleep = seams.sleep
        self._games: dict[str, GameMarketFeedState] = {}
        self._tracked_meta: dict[str, TrackedLiveGame] = {}
        self._games_lock = threading.Lock()
        self._retired: set[str] = set()
        self._retire_listeners: list[Callable[[str], None]] = []
        self._pending_kickoffs: dict[str, _PendingFutureGame] = {}
        self._sequence = itertools.count(1)
        self._connected = False
        self._data_client_pool: BoundedClientLeasePool[PolymarketDataClient] = (
            BoundedClientLeasePool(
                factory=_create_data_client,
                close=_close_data_client,
                max_size=LIVE_TRADE_FETCH_MAX_WORKERS,
                name="PolymarketGameMarketPriceClient",
                initially_open=False,
            )
        )
        self._last_refresh: float | None = None
        self._refresh_failures = 0

    @property
    def _idle_data_clients(self) -> list[PolymarketDataClient]:
        return self._data_client_pool._idle

    @contextmanager
    def _borrow_data_client(self) -> collections.abc.Iterator[PolymarketDataClient]:
        """Lease one connected ``PolymarketDataClient`` exclusively for one poll call."""
        with self._data_client_pool.borrow() as client:
            yield client

    # ------------------------------------------------------------------
    # MarketDataClient interface
    # ------------------------------------------------------------------

    def connect(self, instruments: list[str], **kwargs: object) -> None:
        """Mark connected; the instruments list is ignored (games are discovered each refresh)."""
        self._connected = True
        self._data_client_pool.open()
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
            if tracked:
                now = self._now()
                for state, outcome in self._fetch_tapes(tracked, now):
                    yield from self._handle_fetched_tape(state, outcome, now)
            if self._connected and self._poll_interval_s > 0:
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
        try:
            self._data_client_pool.close()
        finally:
            with self._games_lock:
                self._games.clear()
                self._tracked_meta.clear()
                self._pending_kickoffs.clear()
                self._retire_listeners.clear()

    @property
    def is_connected(self) -> bool:
        return self._connected

    def tracked_games(self) -> tuple[TrackedLiveGame, ...]:
        """Thread-safe read-only snapshot of all currently admitted live games."""
        with self._games_lock:
            return tuple(self._tracked_meta[key] for key in sorted(self._tracked_meta))

    def discovers(self, instrument_id: str) -> bool:
        """Whether ``instrument_id`` names a game market this feed discovers mid-run."""
        return instrument_id.startswith(GAME_MARKET_INSTRUMENT_PREFIX)

    def add_market_retire_listener(self, listener: Callable[[str], None]) -> None:
        """Call ``listener(instrument_id)`` once when a game market is retired.

        Duplicate registrations of the same listener are ignored. Runs outside ``_games_lock``
        after the game leaves ``_games``; a failing listener is logged without aborting
        retirement or skipping sibling listeners.
        """
        with self._games_lock:
            if listener not in self._retire_listeners:
                self._retire_listeners.append(listener)

    def _notify_retire_listeners(self, instrument_id: str) -> None:
        with self._games_lock:
            listeners = tuple(self._retire_listeners)
        for listener in listeners:
            try:
                listener(instrument_id)
            except _RETIRE_LISTENER_ERRORS as exc:
                logger.exception(
                    "game_market_retire_listener_failed",
                    extra={
                        "instrument": instrument_id,
                        "error": stored_class_name(exc),
                    },
                )

    def discovered_market(self, instrument_id: str) -> DiscoveredMarket | None:
        """The tracked game's moneyline market, which live and paper engines price fills from."""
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
        just_admitted: set[str] = set()
        for league in self._leagues:
            recording_get = _recording_scoreboard_get(
                self._get_json, meta_by_event, league_code=league.code
            )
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
            self._consider_league_matches(league, matches, now, meta_by_event, just_admitted)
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
                self._consider_polymarket_only(tennis, event, now, just_admitted)
        self._retire_closed(now, skip_reread=frozenset(just_admitted))
        self._prune_pending_kickoffs(now)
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
            return instrument_id in self._games or instrument_id in self._retired

    def _clear_pending_kickoff(self, instrument_id: str) -> None:
        with self._games_lock:
            self._pending_kickoffs.pop(instrument_id, None)

    def _needs_consider_fetch(
        self,
        match: MatchedGame,
        now: datetime,
        meta_by_event: Mapping[str, _ScoreboardLiveMeta],
    ) -> bool:
        instrument_id = f"{GAME_MARKET_INSTRUMENT_PREFIX}{match.slug}"
        with self._games_lock:
            known = instrument_id in self._games or instrument_id in self._retired
            pending = self._pending_kickoffs.get(instrument_id)
        if known:
            return False
        if pending is None:
            return True
        meta = meta_by_event.get(match.espn_event_id)
        if meta is not None and meta.state is not None and meta.state != "pre":
            return True
        return now >= pending.recheck_at

    def _passes_discovery_filters(
        self,
        slug: str,
        league_code: str,
        espn_game_type: NbaGameType | None,
    ) -> bool:
        """Apply optional ``game_types`` and ``calendar_years`` filters; fail closed on missing."""
        if self._calendar_years is not None:
            day = slug_date(slug)
            if day is None or day.year not in self._calendar_years:
                logger.info(
                    "game_market_game_filtered",
                    extra={
                        "slug": slug,
                        "league": league_code,
                        "reason": "calendar_year_missing" if day is None else "calendar_year",
                        "calendar_year": day.year if day is not None else None,
                        "allowed_calendar_years": sorted(self._calendar_years),
                    },
                )
                return False
        if self._game_types is not None:
            if espn_game_type is None or espn_game_type.value not in self._game_types:
                logger.info(
                    "game_market_game_filtered",
                    extra={
                        "slug": slug,
                        "league": league_code,
                        "reason": "game_type_missing" if espn_game_type is None else "game_type",
                        "game_type": espn_game_type.value if espn_game_type is not None else None,
                        "allowed_game_types": sorted(self._game_types),
                    },
                )
                return False
        return True

    def _consider_league_matches(
        self,
        league: LeagueSpec,
        matches: Sequence[MatchedGame],
        now: datetime,
        meta_by_event: Mapping[str, _ScoreboardLiveMeta],
        just_admitted: set[str],
    ) -> None:
        candidates = [
            m
            for m in matches
            if self._needs_consider_fetch(m, now, meta_by_event)
            and self._passes_discovery_filters(
                m.slug,
                league.code,
                meta.game_type
                if (meta := meta_by_event.get(m.espn_event_id)) is not None
                else None,
            )
        ]
        if not candidates:
            return
        if self._get_json_pairs is None:
            for match in candidates:
                self._consider(league, match, now, meta_by_event, just_admitted)
            return
        events_by_slug, errors_by_slug = _fetch_gamma_events_chunked(
            [m.slug for m in candidates], self._get_json_pairs
        )
        for match in candidates:
            instrument_id = f"{GAME_MARKET_INSTRUMENT_PREFIX}{match.slug}"
            err = errors_by_slug.get(match.slug)
            if err is not None:
                self._clear_pending_kickoff(instrument_id)
                self._log_skipped(match.slug, err)
                continue
            try:
                game = parse_live_game(match, events_by_slug[match.slug])
            except GameMarketFetchError as exc:
                self._clear_pending_kickoff(instrument_id)
                self._log_skipped(match.slug, exc)
                continue
            state, tracked = self._build_joined_game(league, match, game, meta_by_event)
            self._admit(state, tracked, now, just_admitted)

    @staticmethod
    def _build_joined_game(
        league: LeagueSpec,
        match: MatchedGame,
        game: LiveGame,
        meta_by_event: Mapping[str, _ScoreboardLiveMeta],
    ) -> tuple[GameMarketFeedState, TrackedLiveGame]:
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
        state = GameMarketFeedState(
            reread=partial(read_live_game, match),
            game=game,
            parse_event=partial(parse_live_game, match),
        )
        return state, tracked

    def _consider(
        self,
        league: LeagueSpec,
        match: MatchedGame,
        now: datetime,
        meta_by_event: Mapping[str, _ScoreboardLiveMeta],
        just_admitted: set[str] | None = None,
    ) -> None:
        """Track ``match`` once it is open and inside its pre-game window; skip it otherwise."""
        instrument_id = f"{GAME_MARKET_INSTRUMENT_PREFIX}{match.slug}"
        if self._is_known(instrument_id):
            return
        meta = meta_by_event.get(match.espn_event_id)
        if not self._passes_discovery_filters(
            match.slug,
            league.code,
            meta.game_type if meta is not None else None,
        ):
            return
        try:
            game = read_live_game(match, self._get_json)
        except GameMarketFetchError as exc:
            self._clear_pending_kickoff(instrument_id)
            self._log_skipped(match.slug, exc)
            return
        state, tracked = self._build_joined_game(league, match, game, meta_by_event)
        self._admit(state, tracked, now, just_admitted)

    def _consider_polymarket_only(
        self,
        league: VenueOnlyLeagueSpec,
        event: dict[str, Any],
        now: datetime,
        just_admitted: set[str] | None = None,
    ) -> None:
        """The Gamma-only twin of :meth:`_consider`: the listed event is the game's whole read."""
        try:
            game = read_polymarket_only_game(event, league)
        except GameMarketFetchError as exc:
            self._log_skipped(str(event.get("slug")), exc)
            return
        if self._is_known(game.instrument_id):
            return
        if not self._passes_discovery_filters(game.slug, league.code, None):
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
            parse_event=partial(_parse_venue_only_event, league),
        )
        self._admit(state, tracked, now, just_admitted)

    @staticmethod
    def _log_skipped(slug: str, exc: GameMarketFetchError) -> None:
        logger.warning(
            "game_market_game_skipped",
            extra={"slug": slug, "check": exc.check, "error": transport_label(exc)},
        )

    def _admit(
        self,
        state: GameMarketFeedState,
        tracked: TrackedLiveGame,
        now: datetime,
        just_admitted: set[str] | None = None,
    ) -> None:
        """Retire a closed game; track an open one once ``now`` is inside its pre-game window."""
        game = state.game
        if game.closed:
            self._clear_pending_kickoff(game.instrument_id)
            with self._games_lock:
                already_retired = game.instrument_id in self._retired
                self._retired.add(game.instrument_id)
            if not already_retired:
                self._notify_retire_listeners(game.instrument_id)
            return
        admit_at = game.kickoff - tracked.league.pre_game_window
        if now < admit_at:
            if tracked.provider_event_id is not None:
                recheck_at = min(
                    admit_at,
                    now + timedelta(seconds=LIVE_SLATE_FUTURE_RECHECK_SECONDS),
                )
                with self._games_lock:
                    self._pending_kickoffs[game.instrument_id] = _PendingFutureGame(
                        kickoff=game.kickoff,
                        recheck_at=recheck_at,
                    )
            return
        with self._games_lock:
            self._pending_kickoffs.pop(game.instrument_id, None)
            self._games[game.instrument_id] = state
            self._tracked_meta[game.instrument_id] = tracked
        if just_admitted is not None:
            just_admitted.add(game.instrument_id)
        logger.info(
            "game_market_game_added",
            extra={
                "instrument": game.instrument_id,
                "league": tracked.league.code,
                "kickoff": str(game.kickoff),
            },
        )

    def _prune_pending_kickoffs(self, now: datetime) -> None:
        cutoff = now - timedelta(days=LIVE_SLATE_LOOKBACK_DAYS)
        with self._games_lock:
            stale = [
                instrument_id
                for instrument_id, pending in self._pending_kickoffs.items()
                if pending.kickoff < cutoff
                or instrument_id in self._games
                or instrument_id in self._retired
            ]
            for instrument_id in stale:
                self._pending_kickoffs.pop(instrument_id, None)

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

    def _retire_closed(self, now: datetime, skip_reread: frozenset[str] = frozenset()) -> None:
        """Stop tracking a game whose moneyline market reports ``closed`` or whose kickoff is past
        its ``stale_after``."""
        with self._games_lock:
            tracked = list(self._games.items())
        if not tracked:
            return
        batched_events: dict[str, dict[str, JsonValue]] = {}
        batched_errors: dict[str, GameMarketFetchError] = {}
        if self._get_json_pairs is not None:
            batch_slugs = [
                state.game.slug
                for instrument_id, state in tracked
                if instrument_id not in skip_reread and state.parse_event is not None
            ]
            if batch_slugs:
                batched_events, batched_errors = _fetch_gamma_events_chunked(
                    batch_slugs, self._get_json_pairs
                )
        for instrument_id, state in tracked:
            current = self._reread_tracked_game(
                instrument_id, state, skip_reread, batched_events, batched_errors
            )
            if current is None:
                continue
            if current.closed or (
                state.stale_after is not None and now > current.kickoff + state.stale_after
            ):
                with self._games_lock:
                    self._games.pop(instrument_id, None)
                    self._tracked_meta.pop(instrument_id, None)
                    already_retired = instrument_id in self._retired
                    self._retired.add(instrument_id)
                logger.info("game_market_game_retired", extra={"instrument": instrument_id})
                if not already_retired:
                    self._notify_retire_listeners(instrument_id)

    def _reread_tracked_game(
        self,
        instrument_id: str,
        state: GameMarketFeedState,
        skip_reread: frozenset[str],
        batched_events: Mapping[str, dict[str, JsonValue]],
        batched_errors: Mapping[str, GameMarketFetchError],
    ) -> LiveGame | None:
        if instrument_id in skip_reread:
            return state.game
        try:
            if self._get_json_pairs is not None and state.parse_event is not None:
                err = batched_errors.get(state.game.slug)
                if err is not None:
                    raise err
                event = batched_events.get(state.game.slug)
                if event is None:
                    raise GameMarketFetchError(
                        f"gamma /events?slug={state.game.slug!r} is not exactly that one event",
                        check="event_not_one",
                    )
                return state.parse_event(event)
            return state.reread(self._get_json)
        except GameMarketFetchError as exc:
            logger.warning(
                "game_market_game_status_unreadable",
                extra={"slug": state.game.slug, "check": exc.check},
            )
            return None

    def _fetch_one_tape(self, state: GameMarketFeedState, now_unix: int) -> _TapeFetchOutcome:
        """Fetch one game's recent trade tape without mutating ``state``."""
        start_ts = now_unix - _LIVE_TRADE_LOOKBACK_SECONDS
        end_ts = now_unix + 1
        try:
            if self._fetch_tape is fetch_game_trades:
                with self._borrow_data_client() as client:
                    trades = fetch_game_trades(state.game, start_ts, end_ts, client=client)
                    return _TapeFetchOutcome(trades=trades)
            return _TapeFetchOutcome(trades=self._fetch_tape(state.game, start_ts, end_ts))
        except PoolClosedError:
            logger.debug(
                "game_market_trade_fetch_aborted_disconnected",
                extra={"instrument": state.game.instrument_id},
            )
            return _TapeFetchOutcome(disconnected=True)
        # The Data API's bounded-retry failure is a RuntimeError; uncaught it would end
        # stream_events (and the engine) for every game, so it is one skipped read like the rest.
        except (OSError, ValueError, DataApiRetriesExhaustedError) as exc:
            return _TapeFetchOutcome(error=exc)

    def _fetch_tapes(
        self,
        tracked: Sequence[GameMarketFeedState],
        now: datetime,
    ) -> list[tuple[GameMarketFeedState, _TapeFetchOutcome]]:
        """Fetch every tracked game's recent trade tape via a bounded worker pool, in game order.

        Always uses the worker pool (even for one game) so ``asyncio.run()`` inside
        ``fetch_game_trades`` never occupies the main thread's event-loop slot during teardown.
        """
        if not tracked:
            return []
        now_unix = int(now.timestamp())
        mapped = map_ordered_bounded(
            tracked,
            lambda state: self._fetch_one_tape(state, now_unix),
            LIVE_TRADE_FETCH_MAX_WORKERS,
            catch=(),
            always_use_pool=True,
        )
        return [
            (state, outcome.value if outcome.value is not None else _TapeFetchOutcome())
            for state, outcome in mapped
        ]

    def _emit_new_trades(self, state: GameMarketFeedState) -> collections.abc.Iterator[MarketEvent]:
        """One TRADE event per trade not yet emitted for ``state``; a failed read emits nothing."""
        now = self._now()
        outcome = self._fetch_one_tape(state, int(now.timestamp()))
        yield from self._handle_fetched_tape(state, outcome, now)

    def _handle_fetched_tape(
        self,
        state: GameMarketFeedState,
        outcome: _TapeFetchOutcome,
        now: datetime,
    ) -> collections.abc.Iterator[MarketEvent]:
        instrument_id = state.game.instrument_id
        if outcome.error is not None:
            state.tape_failures += 1
            extra = {
                "instrument": instrument_id,
                "error": transport_label(outcome.error),
                "consecutive_failures": state.tape_failures,
            }
            if state.tape_failures >= _MAX_CONSECUTIVE_FAILURES:
                logger.exception("game_market_trade_fetch_failing", extra=extra, exc_info=None)
            else:
                logger.warning("game_market_trade_fetch_failed", extra=extra)
            return
        if outcome.disconnected or outcome.trades is None:
            return
        state.tape_failures = 0
        for trade in outcome.trades:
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
