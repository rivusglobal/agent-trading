"""PolymarketNbaPriceClient — perpetual, schedule-driven Polymarket price feed.

Invariants:

* Only Polymarket trades are emitted (``TRADE`` events, real sizes).
* Live bars take OHLC and volume from the same prints (NO prints converted to ``1 - price``), in
  the offline tape's units and ``stable_identity`` dedupe. A bucket with no trade emits no bar.
  Offline OHLC comes from price snapshots, so live and offline OHLC differ by design.
* Live volume covers the whole bucket only because the engine holds ``polymarket_nba:`` buckets
  open ``live_nba_sealing_delay_seconds`` past their end; a later trade is rejected as late.
* Fail closed: a failed tape read emits nothing; from the 5th consecutive failure it logs ERROR.
* ``stream_events()`` never returns on its own.
Schedule-driven: each cycle adds newly discovered games and retires completed ones. ``producers``
exposes token ids to the realtime NBA execution hooks.
"""

from __future__ import annotations

import asyncio
import bisect
import collections.abc
import hashlib
import itertools
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Callable, List, Mapping, Sequence
from zoneinfo import ZoneInfo

import requests

from rivus.adapters.espn.market_data.helpers import (
    _fetch_espn_game_completed_by_espn_id,
    _fetch_espn_game_id,
)
from rivus.adapters.espn.market_data.nba_gamestate_client import EspnNbaGamestateClient
from rivus.adapters.espn.types import NbaFeedGame
from rivus.adapters.polymarket.game_markets.nba_errors import NbaDiscoveryError
from rivus.adapters.polymarket.game_markets.nba_feed_helpers import (
    _DISCOVERY_TTL_SECONDS,
    _GAME_STATUS_FINAL,
    _discover_today_games,
    note_discovery,
)
from rivus.adapters.polymarket.game_markets.nba_game_tick_bar_producer import (
    NbaBarLoaders,
    produce_bars,
)
from rivus.adapters.polymarket.game_markets.nba_helpers import (
    NbaTokenResolution,
    resolve_home_token,
)
from rivus.adapters.polymarket.game_markets.nba_types import NbaDiscoveredGame
from rivus.adapters.polymarket.instrument_prefix import NBA_PREFIX
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.adapters.polymarket.market_data.errors import (
    PolymarketDataApiRejectedError,
    PolymarketFeedHorizonError,
)
from rivus.adapters.polymarket.market_data.price_loader import PolymarketPriceLoader
from rivus.adapters.polymarket.market_data.trade_types import PolymarketTrade
from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.infra.failures.caught_exception_log import log_caught_exception
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import MAX_TRADE_SIZE
from rivus.core.market_data.bars.ensure.vendor_text import transport_label
from rivus.core.market_data.client import Bar, MarketDataClient
from rivus.core.market_data.constant import NbaQualityPolicy
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.errors import TransientVenueError
from rivus.core.market_data.http_pool import (
    BoundedClientLeasePool,
    PoolClosedError,
    map_ordered_bounded,
    run_coroutine_sync,
)
from rivus.core.prediction_markets.constant import NBA_TRADE_BAR_SOURCE_VERSION
from rivus.core.prediction_markets.contracts.types import DiscoveredMarket
from rivus.core.prediction_markets.data.constant import (
    NBA_LIVE_COMPLETION_MAX_WORKERS,
    NBA_TRADE_FETCH_MAX_WORKERS,
    TAKER_BUY,
)
from rivus.core.prediction_markets.data.errors import (
    DataApiInvalidPayloadError,
    DataApiRetriesExhaustedError,
)
from rivus.core.prediction_markets.data.nba_schedule_constant import (
    NBA_SCHEDULE_ET_ZONE,
    NbaGameType,
)
from rivus.core.prediction_markets.game_market.nba_feed_game_types import parse_nba_feed_game_types
from rivus.core.prediction_markets.game_market.nba_slug import is_game_slug, parse_game_slug

logger = logging.getLogger(__name__)


class NbaGameNotFinishedError(RuntimeError):
    """A real slug whose play list is not final. An empty bar list would be cached."""

    def __init__(self, slug: str) -> None:
        super().__init__(f"NBA game {slug} is not finished; bars are not stored as an empty window")
        self.slug = slug


_UTC = timezone.utc


def _freq_to_seconds(frequency: str) -> int:
    if frequency.endswith("s"):
        return int(frequency[:-1])
    if frequency.endswith("m"):
        return int(frequency[:-1]) * 60
    if frequency.endswith("h"):
        return int(frequency[:-1]) * 3600
    raise ValueError(f"Unrecognised frequency string {frequency!r}")


def _game_span(et_date: str) -> tuple[datetime, datetime]:
    """Eastern date through the following day, covering a game that ends after midnight."""
    start = datetime.strptime(et_date, "%Y-%m-%d").replace(tzinfo=ZoneInfo(NBA_SCHEDULE_ET_ZONE))
    return start, start + timedelta(days=2)


# Look-back of each live poll. The venue's trade feed lags the fill by a few seconds, so a
# window wider than one poll re-offers recent trades; ``emitted_trades`` dedupes them.
_LIVE_TRADE_LOOKBACK_SECONDS = 300
_MAX_CONSECUTIVE_TAPE_FAILURES = 5
_MAX_LIVE_TRADE_SIZE = Decimal(str(MAX_TRADE_SIZE))
_NBA_PRICE_FEED_ERRORS = (
    requests.RequestException,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    KeyError,
    NbaDiscoveryError,
    TransientVenueError,
    DataApiInvalidPayloadError,
    DataApiRetriesExhaustedError,
    PolymarketDataApiRejectedError,
    PolymarketFeedHorizonError,
)


def _create_data_client() -> PolymarketDataClient:
    client = PolymarketDataClient()
    run_coroutine_sync(client.connect())
    return client


def _close_data_client(client: PolymarketDataClient) -> None:
    try:
        run_coroutine_sync(client.disconnect())
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "polymarket_nba_data_client_disconnect_failed",
            extra={"error": stored_class_name(exc)},
        )


def _fetch_recent_trades(
    client: PolymarketDataClient, state: "_PriceGameState", start_ts: int, end_ts: int
) -> list[PolymarketTrade]:
    """Every public taker trade of both of the game's tokens in ``[start_ts, end_ts)``.

    ``client`` is leased exclusively from the feed's bounded pool for this poll call.
    """
    if state.condition_id is None or state.token_id is None or state.away_token_id is None:
        raise ValueError(f"game {state.game_id} has no resolved tokens to read trades for")
    return run_coroutine_sync(
        client.get_trades_combined(
            condition_id=state.condition_id,
            yes_token_id=state.token_id,
            no_token_id=state.away_token_id,
            start_ts=start_ts,
            end_ts=end_ts,
        )
    )


class _TradeTape:
    """The three lookups ``produce_bars`` makes on a trade loader, over one fetched tape."""

    def __init__(self, game_id: str, trades: Sequence[PolymarketTrade]) -> None:
        ordered = sorted(trades, key=lambda trade: trade.timestamp)
        self._game_id = game_id
        self._times = [trade.timestamp for trade in ordered]
        self._sizes = [trade.size for trade in ordered]
        self._buy = [trade.size if trade.side == TAKER_BUY else Decimal("0") for trade in ordered]
        self._sell = [Decimal("0") if trade.side == TAKER_BUY else trade.size for trade in ordered]

    def trade_times(self, game_id: str) -> List[datetime]:
        self._check(game_id)
        return list(self._times)

    def volume_in_window(self, game_id: str, start: datetime, end: datetime) -> Decimal:
        lo, hi = self._slice(game_id, start, end)
        return sum(self._sizes[lo:hi], Decimal("0"))

    def taker_split_in_window(
        self, game_id: str, start: datetime, end: datetime
    ) -> tuple[Decimal, Decimal]:
        lo, hi = self._slice(game_id, start, end)
        return (
            sum(self._buy[lo:hi], Decimal("0")),
            sum(self._sell[lo:hi], Decimal("0")),
        )

    def _check(self, game_id: str) -> None:
        if game_id != self._game_id:
            raise KeyError(game_id)

    def _slice(self, game_id: str, start: datetime, end: datetime) -> tuple[int, int]:
        self._check(game_id)
        return bisect.bisect_left(self._times, start), bisect.bisect_left(self._times, end)


@dataclass
class _PriceGameState:
    """Mutable per-game state for the Polymarket price feed."""

    game_id: str
    home_tricode: str
    away_tricode: str
    game_date: str

    # Token fields (set by initialize())
    token_id: str | None = None
    away_token_id: str | None = None
    tick_size: str = "0.01"
    neg_risk: bool = False
    # The game's own Polymarket condition id and the raw Gamma market row the
    # resolver chose. Retained so live-execution registration can capture the
    # venue fee schedule of THIS game from the row already fetched, without a
    # second venue read.
    condition_id: str | None = None
    gamma_market_row: Mapping[str, Any] | None = None  # raw Gamma boundary

    # ESPN game id (used for completion checks without touching the global registry)
    espn_game_id: str | None = None

    # Identities of tape trades already emitted, with their timestamps (pruned to the
    # live look-back window so the set cannot grow without bound).
    emitted_trades: dict[str, datetime] = field(default_factory=dict)
    # Consecutive failed trade-tape reads; a feed that keeps failing must not look idle.
    tape_failures: int = 0

    # Timing
    game_start_time: datetime | None = None
    initialized: bool = False

    @property
    def home_token_id(self) -> str | None:
        return self.token_id

    def initialize(self) -> None:
        """Resolve the Polymarket YES token via gamma + CLOB APIs, and ESPN game id."""
        if not self.home_tricode or not self.away_tricode:
            self.token_id = None
            self.condition_id = None
            self.gamma_market_row = None
            self.initialized = True
            return

        resolution = resolve_home_token(self.home_tricode, self.away_tricode, self.game_date)
        self.token_id = resolution.home_token_id
        self.away_token_id = resolution.away_token_id
        self.tick_size = resolution.tick_size
        self.neg_risk = resolution.neg_risk
        self.condition_id = resolution.condition_id
        self.gamma_market_row = resolution.gamma_market_row

        # A game discovered from ESPN already carries its event id; a stored-schedule game
        # resolves it by team pair (_fetch_espn_game_id already logs and returns None on failure).
        if self.espn_game_id is None:
            self.espn_game_id = _fetch_espn_game_id(self.home_tricode, self.away_tricode)

        self.initialized = True
        logger.info(
            "polymarket_nba_price_game_initialized",
            extra={
                "game_id": self.game_id,
                "token_id": self.token_id,
                "espn_game_id": self.espn_game_id,
            },
        )


class PolymarketNbaPriceClient(MarketDataClient):
    """Perpetual, schedule-driven Polymarket price feed for NBA moneyline tokens.

    Constructor parameters
    ----------------------
    game_types : Sequence[str]
        Required game types to discover (``["regular"]``, ``["playoff"]``, …). There is
        no default; the ids of these types are the only games this feed will trade.
    frequency_seconds : int
        Retained for API compatibility (not used internally — bar frequency
        is determined by the engine config).
    poll_interval_s : int
        Seconds to sleep between polling cycles.
    """

    def __init__(
        self,
        game_types: Sequence[str] | None = None,
        frequency_seconds: int = 60,
        poll_interval_s: int = 30,
    ) -> None:

        self._frequency_seconds = frequency_seconds
        self._poll_interval_s = poll_interval_s
        # Historical bar builds do not discover games. A live feed passes game_types;
        # omitting them refuses to stream rather than assuming a season segment.
        self._game_types: tuple[NbaGameType, ...] = (
            () if game_types is None else parse_nba_feed_game_types(game_types)
        )
        self._discovery_failure_streak = 0

        self._games: dict[str, _PriceGameState] = {}
        self._games_lock = threading.Lock()
        self._connected = False
        self._sequence_counter = itertools.count(1)  # thread-safe monotonic counter
        self._retired: set[str] = set()
        self._retire_listeners: list[Callable[[str], None]] = []
        self._last_discovery_ts: float = 0.0
        self._data_client_pool: BoundedClientLeasePool[PolymarketDataClient] = (
            BoundedClientLeasePool(
                factory=_create_data_client,
                close=_close_data_client,
                max_size=NBA_TRADE_FETCH_MAX_WORKERS,
                name="PolymarketNbaPriceClient",
                initially_open=False,
            )
        )

    @contextmanager
    def _borrow_data_client(self) -> collections.abc.Iterator[PolymarketDataClient]:
        """Lease one connected ``PolymarketDataClient`` exclusively for one poll call."""
        with self._data_client_pool.borrow() as client:
            yield client

    def add_market_retire_listener(self, listener: Callable[[str], None]) -> None:
        """Call ``listener(instrument_id)`` once when a completed game is retired.

        Duplicate registrations of the same listener are ignored. Runs on the thread
        driving ``stream_events``, after the game left ``_games`` and outside
        ``_games_lock``. A listener that raises ends the stream: listeners are
        in-memory bookkeeping, never I/O.
        """
        with self._games_lock:
            if listener not in self._retire_listeners:
                self._retire_listeners.append(listener)

    @classmethod
    def for_bar_fetch(cls) -> PolymarketNbaPriceClient:
        """Historical bars only. Live discovery stays on the factory-built client."""
        return cls(game_types=None, frequency_seconds=0, poll_interval_s=0)

    def connect(self, instruments: list[str], **kwargs: object) -> None:
        """Mark connected.

        The instruments list is ignored — game discovery happens in
        ``stream_events()`` each cycle.
        """
        self._connected = True
        self._data_client_pool.open()
        logger.info(
            "polymarket_nba_price_client_connected",
            extra={
                "hint_instruments": instruments,
                "game_types": [t.value for t in self._game_types],
            },
        )

    def stream_events(self) -> collections.abc.Iterator[MarketEvent]:
        """Perpetual schedule-driven price event loop.

        Each cycle discovers today's games (throttled), initializes new ones (token resolution via
        gamma and CLOB), emits one TRADE event per NEW tick (deduped by timestamp), retires
        completed games and sleeps ``poll_interval_s``.
        """
        if not self._game_types:
            raise RuntimeError(
                "PolymarketNbaPriceClient.for_bar_fetch cannot stream; "
                "live discovery requires game_types"
            )
        while self._connected:
            discovered = [
                NbaDiscoveredGame(
                    game_id=str(g.get("gameId", "")),
                    game_status=int(g.get("gameStatus", 0) or 0),
                    home_tricode=(g.get("homeTeam") or {}).get("teamTricode", ""),
                    away_tricode=(g.get("awayTeam") or {}).get("teamTricode", ""),
                    game_date=g["gameDateEst"],
                    espn_event_id=g.get("espnEventId"),
                )
                for g in self._discover_games()
            ]
            self._track_new_games(discovered)
            with self._games_lock:
                active_items = list(self._games.items())
            for inst, state, tape in self._fetch_tapes(active_items):
                yield from self._new_trade_events(inst, state, tape)
            self._retire_completed()
            if self._connected and self._poll_interval_s > 0:
                time.sleep(self._poll_interval_s)

    def _discover_games(self) -> list[NbaFeedGame]:
        """Step 1: today's games, re-discovered at most every ``_DISCOVERY_TTL_SECONDS``."""
        now_ts = time.monotonic()
        with self._games_lock:
            has_games = bool(self._games)
        should_discover = (
            not has_games or (now_ts - self._last_discovery_ts) >= _DISCOVERY_TTL_SECONDS
        )
        if not should_discover:
            return []
        games: list[NbaFeedGame] = []
        discovery_error: NbaDiscoveryError | None = None
        try:
            games = _discover_today_games(self._game_types)
        except NbaDiscoveryError as exc:
            discovery_error = exc
        self._discovery_failure_streak = note_discovery(
            "polymarket_nba_price", self._discovery_failure_streak, discovery_error
        )
        self._last_discovery_ts = time.monotonic()
        return games

    def _prepare_new_game(self, game: NbaDiscoveredGame) -> tuple[str, _PriceGameState] | None:
        raw_game_id = game.game_id
        if not raw_game_id:
            return None
        instrument_id = f"polymarket_nba:{raw_game_id}"
        with self._games_lock:
            already_tracked = instrument_id in self._games
        if already_tracked or instrument_id in self._retired:
            return None

        if game.game_status == _GAME_STATUS_FINAL:
            self._retired.add(instrument_id)
            return None

        home_tricode = game.home_tricode
        away_tricode = game.away_tricode
        game_date = game.game_date

        if not home_tricode or not away_tricode or not game_date:
            logger.warning(
                "polymarket_nba_price_game_skipped",
                extra={
                    "game_id": raw_game_id,
                    "home": home_tricode,
                    "away": away_tricode,
                    "game_date": game_date,
                },
            )
            return None

        return instrument_id, _PriceGameState(
            game_id=raw_game_id,
            home_tricode=home_tricode,
            away_tricode=away_tricode,
            game_date=game_date,
            espn_game_id=game.espn_event_id,
        )

    def _track_new_games(self, games: Sequence[NbaDiscoveredGame]) -> None:
        """Step 2: initialize newly-appeared games concurrently (Gamma + CLOB token resolution)."""
        candidates: list[tuple[str, _PriceGameState]] = []
        seen_ids: set[str] = set()
        for game in games:
            prepared = self._prepare_new_game(game)
            if prepared is None or prepared[0] in seen_ids:
                continue
            seen_ids.add(prepared[0])
            candidates.append(prepared)
        if not candidates:
            return

        def _init_candidate(item: tuple[str, _PriceGameState]) -> _PriceGameState:
            _inst, state = item
            state.initialize()
            return state

        for (instrument_id, state), outcome in map_ordered_bounded(
            candidates,
            _init_candidate,
            NBA_TRADE_FETCH_MAX_WORKERS,
            catch=_NBA_PRICE_FEED_ERRORS,
        ):
            if outcome.error is not None:
                log_caught_exception(
                    logger,
                    "polymarket_nba_price_init_failed",
                    outcome.error,
                    level=logging.WARNING,
                    game_id=state.game_id,
                )
                continue
            with self._games_lock:
                self._games[instrument_id] = state
            logger.info(
                "polymarket_nba_price_game_added",
                extra={
                    "instrument": instrument_id,
                    "token_id": state.token_id,
                },
            )

    def _track_new_game(self, game: NbaDiscoveredGame) -> None:
        """Step 2: initialize a single newly-appeared game (token resolution via gamma + CLOB)."""
        self._track_new_games((game,))

    def _fetch_tape(self, inst: str, state: _PriceGameState) -> list[PolymarketTrade]:
        """The recent public trade tape for one game; ``[]`` after logging a failed read.

        A failed read emits nothing: no bars, so no fills (fail-closed). A persistent outage is
        logged at ERROR on every poll, never raised, so it cannot kill a paper engine mid-game.
        """
        now_unix = int(time.time())
        try:
            with self._borrow_data_client() as client:
                fetched = _fetch_recent_trades(
                    client,
                    state,
                    now_unix - _LIVE_TRADE_LOOKBACK_SECONDS,
                    now_unix + 1,
                )
        except PoolClosedError:
            logger.debug(
                "polymarket_nba_trade_fetch_aborted_disconnected",
                extra={"instrument": inst},
            )
            return []
        except _NBA_PRICE_FEED_ERRORS as exc:
            state.tape_failures += 1
            extra = {
                "instrument": inst,
                "token_id": state.token_id,
                "error": transport_label(exc),
                "consecutive_failures": state.tape_failures,
            }
            if state.tape_failures >= _MAX_CONSECUTIVE_TAPE_FAILURES:
                logger.exception("polymarket_nba_trade_fetch_failing", extra=extra, exc_info=False)
            else:
                logger.warning("polymarket_nba_trade_fetch_failed", extra=extra)
            return []
        state.tape_failures = 0
        return fetched

    def _fetch_tapes(
        self, items: list[tuple[str, _PriceGameState]]
    ) -> list[tuple[str, _PriceGameState, list[PolymarketTrade]]]:
        """Step 3: every game's tape, fetched concurrently, returned in game order.

        Serial fetches would make later games' bars late enough to be rejected.
        """
        ready = [(i, s) for i, s in items if s.token_id is not None and s.away_token_id is not None]
        if not ready:
            return []
        mapped = map_ordered_bounded(
            ready,
            lambda item: self._fetch_tape(*item),
            NBA_TRADE_FETCH_MAX_WORKERS,
            catch=(),
            always_use_pool=True,
        )
        return [
            (inst, state, outcome.value if outcome.value is not None else [])
            for (inst, state), outcome in mapped
        ]

    def _new_trade_events(
        self, inst: str, state: _PriceGameState, tape: list[PolymarketTrade]
    ) -> collections.abc.Iterator[MarketEvent]:
        """Step 4: yield one TRADE per new trade on the fetched tape."""
        for trade in tape:
            if trade.stable_identity in state.emitted_trades:
                continue
            if trade.size > _MAX_LIVE_TRADE_SIZE:
                # The bar volume is the fill ceiling: one corrupt giant print
                # must not lift it.
                logger.error(
                    "polymarket_nba_trade_size_refused",
                    extra={"instrument": inst, "size": str(trade.size)},
                )
                state.emitted_trades[trade.stable_identity] = trade.timestamp
                continue
            if state.game_start_time is None:
                state.game_start_time = datetime.now(_UTC)
            state.emitted_trades[trade.stable_identity] = trade.timestamp
            seq = next(self._sequence_counter)
            yield self._make_trade_event(inst, trade, seq)

        # Prune identities that fell out of the look-back window (they can no
        # longer be re-offered by the venue query).
        horizon = datetime.now(_UTC) - timedelta(seconds=2 * _LIVE_TRADE_LOOKBACK_SECONDS)
        state.emitted_trades = {
            ident: ts for ident, ts in state.emitted_trades.items() if ts >= horizon
        }

    def _retire_completed(self) -> None:
        """Step 5: retire completed games (HTTP OUTSIDE the lock).

        Snapshot while holding the lock, then do blocking HTTP calls without it,
        then re-acquire only to mutate _games/_retired.
        """
        with self._games_lock:
            snapshot = list(self._games.items())

        checked = [(inst, state.espn_game_id) for inst, state in snapshot if state.espn_game_id]
        mapped = map_ordered_bounded(
            checked,
            lambda item: _fetch_espn_game_completed_by_espn_id(item[1]),
            NBA_LIVE_COMPLETION_MAX_WORKERS,
            catch=(),
        )
        to_retire = [inst for (inst, _), outcome in mapped if outcome.value]

        if to_retire:
            retired_now: list[str] = []
            with self._games_lock:
                for inst in to_retire:
                    if inst in self._games:  # guard: may have been removed concurrently
                        del self._games[inst]
                        self._retired.add(inst)
                        retired_now.append(inst)
                        logger.info(
                            "polymarket_nba_price_game_retired",
                            extra={"instrument": inst},
                        )
                listeners = tuple(self._retire_listeners)
            for inst in retired_now:
                for listener in listeners:
                    listener(inst)

    def _make_trade_event(self, inst: str, trade: PolymarketTrade, seq: int) -> MarketEvent:
        """Build a TRADE MarketEvent from one real public taker trade (YES-equivalent)."""
        payload: dict[str, Any] = {
            "price": float(trade.price),
            "size": float(trade.size),
            "side": "buy" if trade.side == TAKER_BUY else "sell",
            # ``stable_identity`` is ~280 chars; the shared print screen refuses payload text
            # over 256, so the id carries a digest of it.
            "trade_id": f"{inst}:{hashlib.sha256(trade.stable_identity.encode()).hexdigest()[:16]}",
        }
        now = datetime.now(_UTC)
        return MarketEvent(
            event_id=MarketEvent.compute_event_id(inst, trade.timestamp, EventType.TRADE, payload),
            instrument_id=inst,
            event_type=EventType.TRADE,
            payload=payload,
            timestamp=trade.timestamp,
            sequence=seq,
            provider="polymarket_nba_price",
            arrival_timestamp=now,
            metadata={},  # No gamestate — that lives on QUOTE events
        )

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[Bar]:
        """15-second price bars for one slug. A non-slug, including schedule_driven, is []."""
        if not instrument_id.startswith(NBA_PREFIX):
            raise ValueError(f"Not an NBA instrument id: {instrument_id!r}")
        slug = instrument_id[len(NBA_PREFIX) :]
        if not is_game_slug(slug):
            return []

        if not EspnNbaGamestateClient.write_finished_plays(slug):
            raise NbaGameNotFinishedError(slug)
        away, home, et_date = parse_game_slug(slug)
        span_start, span_end = _game_span(et_date)
        resolution = resolve_home_token(home, away, et_date)
        trades = self._trades(resolution, span_start, span_end)
        price_loader = self._prices(slug, trades)
        trade_loader = _TradeTape(slug, trades)
        produced = produce_bars(
            slug,
            et_date,
            frequency_seconds=_freq_to_seconds(frequency),
            loaders=NbaBarLoaders(price_loader, trade_loader),
            quality_policy=NbaQualityPolicy.RAISE,
        )
        bars: List[Bar] = []
        for record in produced.bars:
            ts = record["timestamp"].to_pydatetime()
            if ts < start or ts >= end:
                continue
            bars.append(
                Bar(
                    instrument_id=str(record["instrument_id"]),
                    timestamp=ts,
                    open=float(record["open"]),
                    high=float(record["high"]),
                    low=float(record["low"]),
                    close=float(record["close"]),
                    volume=float(record["volume"]),
                    buy_volume=float(record["buy_volume"]),
                    sell_volume=float(record["sell_volume"]),
                )
            )
        return bars

    def _prices(self, slug: str, trades: Sequence[PolymarketTrade]) -> PolymarketPriceLoader:
        if not trades:
            raise RuntimeError(f"Polymarket returned no trades for {slug}")
        return PolymarketPriceLoader.from_points(
            slug,
            [(t.timestamp, t.price) for t in trades],
            source_version=NBA_TRADE_BAR_SOURCE_VERSION,
        )

    def _trades(
        self,
        resolution: NbaTokenResolution,
        start: datetime,
        end: datetime,
    ) -> list[PolymarketTrade]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "PolymarketNbaPriceClient.get_historical_bars must be called from a sync context"
            )

        # Bar history is a one-off fetch on a feed that is never connected (``for_bar_fetch``)
        # and has no teardown, so it owns its client for the call rather than leaking a session.
        async def _load() -> list[PolymarketTrade]:
            client = PolymarketDataClient()
            await client.connect()
            try:
                return await client.get_trades_combined(
                    condition_id=resolution.condition_id,
                    yes_token_id=resolution.home_token_id,
                    no_token_id=resolution.away_token_id,
                    start_ts=int(start.timestamp()),
                    end_ts=int(end.timestamp()),
                )
            finally:
                await client.disconnect()

        return asyncio.run(_load())

    def disconnect(self) -> None:
        self._connected = False
        try:
            self._data_client_pool.close()
        finally:
            with self._games_lock:
                self._games.clear()

    @property
    def is_connected(self) -> bool:
        return self._connected

    def discovers(self, instrument_id: str) -> bool:
        return instrument_id.startswith(NBA_PREFIX)

    def discovered_market(self, instrument_id: str) -> DiscoveredMarket | None:
        """The tracked game's moneyline market (tokens are ``None`` until resolved)."""
        with self._games_lock:
            state = self._games.get(instrument_id)
            if state is None or not state.initialized:
                return None
            return DiscoveredMarket(
                instrument_id=instrument_id,
                yes_token_id=state.token_id,
                no_token_id=state.away_token_id,
                tick_size=state.tick_size,
                neg_risk=state.neg_risk,
                condition_id=state.condition_id,
                gamma_market_row=state.gamma_market_row,
            )
