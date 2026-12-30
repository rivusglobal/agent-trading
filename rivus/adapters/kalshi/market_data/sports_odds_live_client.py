"""League-neutral live Kalshi sports odds feed for rolling ``game_market`` universes.

Polls Kalshi's public, unauthenticated Elections REST API v2 (``api.elections.kalshi.com``) for
games reported by ``PolymarketGameMarketPriceClient.tracked_games()``:
- Lists open live markets per series (cached 5 minutes) and matches games using the exact
  league-specific matchers (``match_cbb_game_in_events``, ``match_sports_game``,
  ``match_tennis_game_in_events``).
- Bootstraps ``[kickoff - 4h, now]`` 1m candlesticks on first match, verifies home/away pair-sum
  orientation fail-closed via ``_verify_home_away_pair_sum``, and extracts strict-PIT pregame
  snapshots (``t30m``, ``t10m``, ``t2m``) via ``_extract_pregame_snapshots``.
- On each UTC minute tick (``:05s`` with one ``:15s`` retry for active games still missing the
  just-closed minute), batch-fetches trailing 1m candlesticks via ``GET /markets/candlesticks``
  (<=100 tickers per call) and emits ``EventType.QUOTE`` stamped at ``end_period_ts``.
- Invalid, crossed, or empty-book 1m minutes emit explicit ``math.nan`` for mid/bid/ask once a
  valid quote has been observed (breaking FFILL identically to ``sports_odds_parser.py``).
"""

from __future__ import annotations

import collections.abc
import itertools
import logging
import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Final

from rivus.adapters.kalshi.market_data.client import KalshiPublicMarketDataClient
from rivus.adapters.kalshi.market_data.constant import (
    KALSHI_CANDLESTICK_PERIOD_MINUTES,
    KALSHI_CANDLESTICK_POST_KICKOFF_WINDOW,
    KALSHI_CANDLESTICK_PRE_KICKOFF_WINDOW,
    KALSHI_CBB_GAME_SERIES,
    KALSHI_HOME_ASK,
    KALSHI_HOME_BID,
    KALSHI_HOME_MID,
    KALSHI_HOME_OPEN_INTEREST,
    KALSHI_HOME_VOLUME,
    KALSHI_MIN_PAIR_OVERLAP_FOR_CHECK,
    KALSHI_PAIR_SUM_TOLERANCE,
    KALSHI_PREGAME_SNAPSHOT_OFFSETS,
    KALSHI_SPORTS_ODDS_FIELD_NAMES,
    KALSHI_TENNIS_SERIES_BY_TOUR,
)
from rivus.adapters.kalshi.market_data.errors import (
    KalshiMarketDataFetchError,
    KalshiMarketDataParseError,
    KalshiOrientationError,
)
from rivus.adapters.kalshi.market_data.sports_matcher import (
    NBA_MATCH_SPEC,
    NFL_MATCH_SPEC,
    NHL_MATCH_SPEC,
    index_cbb_events,
    index_tennis_events,
    match_cbb_game_in_events,
    match_sports_game,
    match_tennis_game_in_events,
)
from rivus.adapters.kalshi.market_data.sports_odds_parser import (
    _extract_pregame_snapshots,
    _is_nonnegative_finite,
    _verify_home_away_pair_sum,
    valid_quote_mid,
)
from rivus.adapters.kalshi.market_data.types import (
    KalshiCandlestick,
    KalshiCbbMatchQuery,
    KalshiCutoff,
    KalshiLeagueMatchSpec,
    KalshiMarketSummary,
    KalshiMatchQuery,
    KalshiSportsMatch,
    KalshiSportsSeriesContext,
    KalshiTennisMatchQuery,
)
from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.market_data.bars.ensure.vendor_text import transport_label
from rivus.core.market_data.client import Bar, MarketDataClient
from rivus.core.market_data.fetch.errors import VenueRateLimitError
from rivus.core.prediction_markets.game_market.live_aux_fields import TrackedLiveGame

logger = logging.getLogger(__name__)

_PROVIDER: Final[str] = "kalshi_sports_odds"
_MARKET_REFRESH_INTERVAL: Final[timedelta] = timedelta(minutes=5)
_MINUTE_POLL_OFFSET_SECONDS: Final[int] = 5
_MINUTE_RETRY_OFFSET_SECONDS: Final[int] = 15
_TRAILING_BATCH_LOOKBACK_SECONDS: Final[int] = 180
_MAX_CONSECUTIVE_FAILURES: Final[int] = 5
_LIVE_CUTOFF: Final[KalshiCutoff] = KalshiCutoff(
    market_settled_ts=datetime(1970, 1, 1, tzinfo=timezone.utc)
)
_PRO_MATCH_SPECS: Final[dict[str, KalshiLeagueMatchSpec]] = {
    "nfl": NFL_MATCH_SPEC,
    "nba": NBA_MATCH_SPEC,
    "nhl": NHL_MATCH_SPEC,
}
_FETCH_ERRORS = (
    OSError,
    KalshiMarketDataFetchError,
    KalshiMarketDataParseError,
    VenueRateLimitError,
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _noop_close() -> None:
    return None


ListOpenMarkets = Callable[[str], tuple[KalshiMarketSummary, ...]]
FetchCandlesticksBatch = Callable[
    [Sequence[str], int, int, int],
    dict[str, tuple[KalshiCandlestick, ...]],
]


@dataclass(frozen=True)
class KalshiSportsOddsLiveSeams:
    """Injectable boundaries for deterministic tests; production uses public Kalshi HTTP."""

    list_open_markets: ListOpenMarkets
    fetch_candlesticks_batch: FetchCandlesticksBatch
    now: Callable[[], datetime] = _utc_now
    sleep: Callable[[float], None] = time.sleep
    close: Callable[[], None] = _noop_close


def default_kalshi_sports_odds_live_seams() -> KalshiSportsOddsLiveSeams:
    """Build production unauthenticated public Kalshi REST seams."""
    client = KalshiPublicMarketDataClient()

    def _list_open(series_ticker: str) -> tuple[KalshiMarketSummary, ...]:
        return client.list_series_markets(
            series_ticker, include_historical=False, include_live=True, status="open"
        )

    def _fetch_batch(
        tickers: Sequence[str],
        start_ts: int,
        end_ts: int,
        period_interval: int,
    ) -> dict[str, tuple[KalshiCandlestick, ...]]:
        return client.fetch_candlesticks_batch(
            tickers,
            start_ts=start_ts,
            end_ts=end_ts,
            period_interval=period_interval,
        )

    return KalshiSportsOddsLiveSeams(
        list_open_markets=_list_open,
        fetch_candlesticks_batch=_fetch_batch,
        close=client.close,
    )


@dataclass
class _SeriesCacheEntry:
    refreshed_at: datetime
    markets: tuple[KalshiMarketSummary, ...]
    cbb_events: dict[str, tuple[KalshiMarketSummary, KalshiMarketSummary]] | None = None


@dataclass
class _KalshiGameLiveState:
    match: KalshiSportsMatch | None = None
    orientation_verified: bool = False
    orientation_rejected: bool = False
    bootstrapped: bool = False
    has_seen_valid_quote: bool = False
    last_bar_emitted_ts: datetime | None = None
    valid_mids_by_ts: dict[datetime, float] = field(default_factory=dict)
    pending_home_candles: dict[datetime, KalshiCandlestick] = field(default_factory=dict)
    away_candles_by_ts: dict[datetime, KalshiCandlestick] = field(default_factory=dict)
    emitted_pregame_fields: set[str] = field(default_factory=set)
    failure_streak: int = 0


@dataclass(frozen=True)
class _MatchedPollTarget:
    game: TrackedLiveGame
    match: KalshiSportsMatch
    state: _KalshiGameLiveState


def _series_for_league(league_code: str) -> tuple[str, ...]:
    if league_code == "cbb":
        return (KALSHI_CBB_GAME_SERIES,)
    pro_spec = _PRO_MATCH_SPECS.get(league_code)
    if pro_spec is not None:
        return (pro_spec.game_series, *pro_spec.championship_series)
    tennis_series = KALSHI_TENNIS_SERIES_BY_TOUR.get(league_code)
    if tennis_series is not None:
        return tennis_series
    return ()


def _floor_minute(ts: datetime) -> datetime:
    utc = ts.astimezone(timezone.utc)
    return utc.replace(second=0, microsecond=0)


def _seconds_until(target: datetime, now: datetime) -> float:
    return max(0.0, (target - now).total_seconds())


class KalshiSportsOddsLiveClient(MarketDataClient):
    """Perpetual, league-neutral live Kalshi 1m candlestick and pregame snapshot feed."""

    def __init__(
        self,
        tracked_games: Callable[[], Sequence[TrackedLiveGame]],
        seams: KalshiSportsOddsLiveSeams | None = None,
        declared_fields: frozenset[str] | None = None,
    ) -> None:
        resolved = seams or default_kalshi_sports_odds_live_seams()
        self._tracked_games = tracked_games
        self._list_open_markets = resolved.list_open_markets
        self._fetch_candlesticks_batch = resolved.fetch_candlesticks_batch
        self._now = resolved.now
        self._sleep = resolved.sleep
        self._close_http = resolved.close
        self._aux_field_names = (
            frozenset(KALSHI_SPORTS_ODDS_FIELD_NAMES)
            if declared_fields is None
            else frozenset(KALSHI_SPORTS_ODDS_FIELD_NAMES) & declared_fields
        )
        self._states: dict[str, _KalshiGameLiveState] = {}
        self._series_cache: dict[str, _SeriesCacheEntry] = {}
        self._market_refresh_failures: dict[str, int] = {}
        self._sequence = itertools.count(1)
        self._connected = False

    @property
    def aux_field_names(self) -> frozenset[str]:
        """Flat ``kalshi_*`` metadata keys emitted by this feed."""
        return self._aux_field_names

    def connect(self, instruments: list[str], **kwargs: object) -> None:
        del instruments, kwargs
        self._connected = True
        logger.info("kalshi_sports_odds_live_client_connected")

    def stream_events(self) -> collections.abc.Iterator[MarketEvent]:
        """Poll aligned to UTC ``:05s`` with one ``:15s`` retry for missing just-closed bars."""
        while self._connected:
            now = self._now()
            minute_close = _floor_minute(now)
            poll_target = minute_close + timedelta(seconds=_MINUTE_POLL_OFFSET_SECONDS)
            if now < poll_target:
                self._sleep(_seconds_until(poll_target, now))
                if not self._connected:
                    break
                now = self._now()
                minute_close = _floor_minute(now)

            events, missing_ids = self._poll_cycle(now, minute_close)
            yield from events

            if missing_ids and self._connected:
                retry_target = minute_close + timedelta(seconds=_MINUTE_RETRY_OFFSET_SECONDS)
                after_poll = self._now()
                if after_poll < retry_target:
                    self._sleep(_seconds_until(retry_target, after_poll))
                    if self._connected:
                        retry_now = self._now()
                        yield from self._retry_missing_games(missing_ids, retry_now, minute_close)

            if not self._connected:
                break
            next_poll = minute_close + timedelta(seconds=60 + _MINUTE_POLL_OFFSET_SECONDS)
            self._sleep(_seconds_until(next_poll, self._now()))

    def poll_once(self) -> list[MarketEvent]:
        """Run one deterministic poll pass at ``now()`` and return all emitted events."""
        now = self._now()
        events, _missing = self._poll_cycle(now, _floor_minute(now))
        return events

    def _poll_cycle(
        self,
        now: datetime,
        minute_close: datetime,
    ) -> tuple[list[MarketEvent], set[str]]:
        games = tuple(self._tracked_games())
        active_by_id = {game.instrument_id: game for game in games}
        for stale_id in [key for key in self._states if key not in active_by_id]:
            del self._states[stale_id]

        if not self._aux_field_names:
            return [], set()

        needed_series: set[str] = set()
        for game in games:
            needed_series.update(_series_for_league(game.league.code))
        for series_ticker in sorted(needed_series):
            self._refresh_series_if_stale(series_ticker, now)

        bootstrap_targets, incremental_targets = self._classify_tracked_games(games, now)

        events: list[MarketEvent] = []
        if bootstrap_targets:
            events.extend(self._bootstrap_games(bootstrap_targets, now))
        if incremental_targets:
            events.extend(self._poll_incremental_batch(incremental_targets, now, minute_close))

        missing_ids = {
            target.game.instrument_id
            for target in (*bootstrap_targets, *incremental_targets)
            if not target.state.orientation_rejected
            and (
                target.state.last_bar_emitted_ts is None
                or target.state.last_bar_emitted_ts < minute_close
            )
        }
        return events, missing_ids

    def _classify_tracked_games(
        self,
        games: Sequence[TrackedLiveGame],
        now: datetime,
    ) -> tuple[list[_MatchedPollTarget], list[_MatchedPollTarget]]:
        bootstrap_targets: list[_MatchedPollTarget] = []
        incremental_targets: list[_MatchedPollTarget] = []
        for game in games:
            if not _series_for_league(game.league.code):
                continue
            state = self._states.setdefault(game.instrument_id, _KalshiGameLiveState())
            if state.orientation_rejected:
                continue
            match = self._ensure_matched(game, state)
            if match is None or not self._in_active_window(game, now):
                continue
            target = _MatchedPollTarget(game=game, match=match, state=state)
            if not state.bootstrapped:
                bootstrap_targets.append(target)
            else:
                incremental_targets.append(target)
        return bootstrap_targets, incremental_targets

    def _ensure_matched(
        self, game: TrackedLiveGame, state: _KalshiGameLiveState
    ) -> KalshiSportsMatch | None:
        if state.match is not None:
            return state.match
        try:
            matched = self._match_game(game)
        except (KalshiOrientationError, ValueError) as exc:
            self._reject_orientation(game.instrument_id, state, str(exc))
            return None
        if matched is None:
            return None
        if matched.away_ticker is not None and matched.away_ticker == matched.home_ticker:
            self._reject_orientation(
                game.instrument_id,
                state,
                "home_ticker and away_ticker are identical",
            )
            return None
        state.match = matched
        return matched

    def _retry_missing_games(
        self,
        missing_ids: set[str],
        now: datetime,
        minute_close: datetime,
    ) -> list[MarketEvent]:
        games_by_id = {game.instrument_id: game for game in self._tracked_games()}
        targets: list[_MatchedPollTarget] = []
        for inst_id in sorted(missing_ids):
            game = games_by_id.get(inst_id)
            state = self._states.get(inst_id)
            if (
                game is None
                or state is None
                or state.match is None
                or state.orientation_rejected
                or not state.bootstrapped
            ):
                continue
            targets.append(_MatchedPollTarget(game=game, match=state.match, state=state))
        if not targets:
            return []
        return self._poll_incremental_batch(targets, now, minute_close)

    @staticmethod
    def _in_active_window(game: TrackedLiveGame, now: datetime) -> bool:
        window_start = game.kickoff_utc - KALSHI_CANDLESTICK_PRE_KICKOFF_WINDOW
        window_end = game.kickoff_utc + KALSHI_CANDLESTICK_POST_KICKOFF_WINDOW
        return window_start <= now <= window_end

    def _refresh_series_if_stale(self, series_ticker: str, now: datetime) -> None:
        cached = self._series_cache.get(series_ticker)
        if cached is not None and (now - cached.refreshed_at) < _MARKET_REFRESH_INTERVAL:
            return
        try:
            markets = self._list_open_markets(series_ticker)
        except _FETCH_ERRORS as exc:
            streak = self._market_refresh_failures.get(series_ticker, 0) + 1
            self._market_refresh_failures[series_ticker] = streak
            extra = {
                "series_ticker": series_ticker,
                "error": transport_label(exc),
                "consecutive_failures": streak,
            }
            if streak >= _MAX_CONSECUTIVE_FAILURES:
                logger.exception(
                    "kalshi_sports_odds_market_list_failing", extra=extra, exc_info=None
                )
            else:
                logger.warning("kalshi_sports_odds_market_list_failed", extra=extra)
            return

        self._market_refresh_failures[series_ticker] = 0
        cbb_events = index_cbb_events(markets) if series_ticker == KALSHI_CBB_GAME_SERIES else None
        self._series_cache[series_ticker] = _SeriesCacheEntry(
            refreshed_at=now,
            markets=markets,
            cbb_events=cbb_events,
        )

    def _match_game(self, game: TrackedLiveGame) -> KalshiSportsMatch | None:
        code = game.league.code
        if code == "cbb":
            entry = self._series_cache.get(KALSHI_CBB_GAME_SERIES)
            if entry is None or entry.cbb_events is None:
                return None
            if not game.home_school or not game.away_school:
                return None
            return match_cbb_game_in_events(
                KalshiCbbMatchQuery(
                    slug=game.slug,
                    home_school=game.home_school,
                    away_school=game.away_school,
                    kickoff_utc=game.kickoff_utc,
                ),
                entry.cbb_events,
                _LIVE_CUTOFF,
            )

        pro_spec = _PRO_MATCH_SPECS.get(code)
        if pro_spec is not None:
            combined: list[KalshiMarketSummary] = []
            for series_ticker in (pro_spec.game_series, *pro_spec.championship_series):
                entry = self._series_cache.get(series_ticker)
                if entry is not None:
                    combined.extend(entry.markets)
            if not combined:
                return None
            return match_sports_game(
                KalshiMatchQuery(
                    slug=game.slug,
                    espn_home_name=game.home_name or None,
                    kickoff_utc=game.kickoff_utc,
                ),
                combined,
                _LIVE_CUTOFF,
                pro_spec,
            )

        tennis_series = KALSHI_TENNIS_SERIES_BY_TOUR.get(code)
        if tennis_series is not None:
            if not game.home_name or not game.away_name:
                return None
            combined_tennis: list[KalshiMarketSummary] = []
            for series_ticker in tennis_series:
                entry = self._series_cache.get(series_ticker)
                if entry is not None:
                    combined_tennis.extend(entry.markets)
            if not combined_tennis:
                return None
            events = index_tennis_events(combined_tennis, code)
            return match_tennis_game_in_events(
                KalshiTennisMatchQuery(
                    slug=game.slug,
                    home_player=game.home_name,
                    away_player=game.away_name,
                    kickoff_utc=game.kickoff_utc,
                ),
                events,
                _LIVE_CUTOFF,
            )
        return None

    def _bootstrap_games(
        self,
        targets: Sequence[_MatchedPollTarget],
        now: datetime,
    ) -> list[MarketEvent]:
        """Bootstrap newly-matched games, batching same-window targets into one API call."""
        end_ts = int(now.timestamp())
        by_start_ts: dict[int, list[_MatchedPollTarget]] = {}
        for target in targets:
            start_dt = target.game.kickoff_utc - KALSHI_CANDLESTICK_PRE_KICKOFF_WINDOW
            start_ts = int(start_dt.timestamp())
            if end_ts < start_ts:
                continue
            by_start_ts.setdefault(start_ts, []).append(target)

        events: list[MarketEvent] = []
        for start_ts, group in by_start_ts.items():
            tickers: list[str] = []
            for target in group:
                tickers.append(target.match.home_ticker)
                if target.match.away_ticker is not None:
                    tickers.append(target.match.away_ticker)
            try:
                candles_by_ticker = self._fetch_candlesticks_batch(
                    tickers, start_ts, end_ts, KALSHI_CANDLESTICK_PERIOD_MINUTES
                )
            except _FETCH_ERRORS as exc:
                for target in group:
                    self._note_game_failure(
                        target.game.instrument_id, target.match.home_ticker, target.state, exc
                    )
                continue
            for target in group:
                target.state.failure_streak = 0
                target.state.bootstrapped = True
                home_candles = candles_by_ticker.get(target.match.home_ticker, ())
                away_candles = (
                    candles_by_ticker.get(target.match.away_ticker, ())
                    if target.match.away_ticker is not None
                    else ()
                )
                events.extend(self._process_game_candles(target, home_candles, away_candles, now))
        return events

    def _bootstrap_game(
        self,
        target: _MatchedPollTarget,
        now: datetime,
    ) -> list[MarketEvent]:
        return self._bootstrap_games((target,), now)

    def _poll_incremental_batch(
        self,
        targets: Sequence[_MatchedPollTarget],
        now: datetime,
        minute_close: datetime,
    ) -> list[MarketEvent]:
        end_ts = int(minute_close.timestamp())
        start_ts = end_ts - _TRAILING_BATCH_LOOKBACK_SECONDS
        tickers: list[str] = []
        for target in targets:
            tickers.append(target.match.home_ticker)
            if target.match.away_ticker is not None and not target.state.orientation_verified:
                tickers.append(target.match.away_ticker)

        try:
            candles_by_ticker = self._fetch_candlesticks_batch(
                tickers, start_ts, end_ts, KALSHI_CANDLESTICK_PERIOD_MINUTES
            )
        except _FETCH_ERRORS as exc:
            for target in targets:
                self._note_game_failure(
                    target.game.instrument_id, target.match.home_ticker, target.state, exc
                )
            return []

        emitted: list[MarketEvent] = []
        for target in targets:
            target.state.failure_streak = 0
            home_candles = candles_by_ticker.get(target.match.home_ticker, ())
            away_candles = (
                candles_by_ticker.get(target.match.away_ticker, ())
                if target.match.away_ticker is not None and not target.state.orientation_verified
                else ()
            )
            emitted.extend(self._process_game_candles(target, home_candles, away_candles, now))
        return emitted

    def _process_game_candles(
        self,
        target: _MatchedPollTarget,
        home_candles: Sequence[KalshiCandlestick],
        away_candles: Sequence[KalshiCandlestick],
        now: datetime,
    ) -> list[MarketEvent]:
        game, match, state = target.game, target.match, target.state
        new_home: dict[datetime, KalshiCandlestick] = {}
        for candle in home_candles:
            ts = candle.end_period_ts
            if ts <= now and (state.last_bar_emitted_ts is None or ts > state.last_bar_emitted_ts):
                new_home[ts] = candle

        # Fail closed on two-sided matches: buffer home candles until orientation passes on at
        # least KALSHI_MIN_PAIR_OVERLAP_FOR_CHECK overlapping valid bars, rejecting immediately if
        # any available overlaps already breach tolerance.
        if match.away_ticker is not None and not state.orientation_verified:
            state.pending_home_candles.update(new_home)
            for candle in away_candles:
                if candle.end_period_ts <= now:
                    state.away_candles_by_ts[candle.end_period_ts] = candle
            if not self._check_orientation(target, now) or not state.orientation_verified:
                return []
            to_emit = state.pending_home_candles
            state.pending_home_candles = {}
        else:
            to_emit = new_home

        emitted: list[MarketEvent] = []
        for ts in sorted(to_emit):
            candle = to_emit[ts]
            metadata = self._candle_to_metadata(candle, ts, state)
            filtered = {k: v for k, v in metadata.items() if k in self._aux_field_names}
            if filtered:
                emitted.append(self._make_quote_event(game.instrument_id, ts, now, filtered))
            if metadata:
                state.last_bar_emitted_ts = ts

        emitted.extend(self._emit_pregame_snapshots(game, state, now))
        return emitted

    def _check_orientation(self, target: _MatchedPollTarget, now: datetime) -> bool:
        game, match, state = target.game, target.match, target.state
        candidate_quotes: dict[datetime, tuple[float, float]] = {}
        for ts in sorted(state.pending_home_candles):
            quote = valid_quote_mid(state.pending_home_candles[ts])
            if quote is not None:
                candidate_quotes[ts] = (quote[0], quote[1])

        away_list = tuple(state.away_candles_by_ts[ts] for ts in sorted(state.away_candles_by_ts))
        overlap_errors: list[float] = []
        for candle in away_list:
            home_quote = candidate_quotes.get(candle.end_period_ts)
            if home_quote is None:
                continue
            away_quote = valid_quote_mid(candle)
            if away_quote is None:
                continue
            low = home_quote[0] + away_quote[0]
            high = home_quote[1] + away_quote[1]
            overlap_errors.append(max(0.0, low - 1.0, 1.0 - high))

        if overlap_errors and statistics.median(overlap_errors) > KALSHI_PAIR_SUM_TOLERANCE:
            self._reject_orientation(
                game.instrument_id,
                state,
                f"pair-sum median error {statistics.median(overlap_errors):.4f} > "
                f"{KALSHI_PAIR_SUM_TOLERANCE:.4f} across {len(overlap_errors)} bars",
            )
            return False

        context = KalshiSportsSeriesContext(
            slug=game.slug,
            home_ticker=match.home_ticker,
            away_ticker=match.away_ticker,
            kickoff_utc=game.kickoff_utc,
            now_utc=now,
        )
        try:
            pair_err = _verify_home_away_pair_sum(candidate_quotes, away_list, context)
        except KalshiOrientationError as exc:
            self._reject_orientation(game.instrument_id, state, str(exc))
            return False

        if pair_err is not None and len(overlap_errors) >= KALSHI_MIN_PAIR_OVERLAP_FOR_CHECK:
            state.orientation_verified = True
            state.away_candles_by_ts.clear()
        return True

    @staticmethod
    def _reject_orientation(instrument_id: str, state: _KalshiGameLiveState, reason: str) -> None:
        state.orientation_rejected = True
        state.valid_mids_by_ts.clear()
        state.pending_home_candles.clear()
        state.away_candles_by_ts.clear()
        logger.error(
            "kalshi_sports_odds_orientation_rejected",
            extra={"instrument": instrument_id, "reason": reason},
        )

    @staticmethod
    def _candle_to_metadata(
        candle: KalshiCandlestick,
        ts: datetime,
        state: _KalshiGameLiveState,
    ) -> dict[str, float]:
        metadata: dict[str, float] = {}
        quote = valid_quote_mid(candle)
        if quote is not None:
            bid, ask, mid = quote
            metadata[KALSHI_HOME_MID] = mid
            metadata[KALSHI_HOME_BID] = bid
            metadata[KALSHI_HOME_ASK] = ask
            state.has_seen_valid_quote = True
            state.valid_mids_by_ts[ts] = mid
        elif state.has_seen_valid_quote:
            # Break FFILL on invalid/crossed/empty minutes (mirrors sports_odds_parser.py).
            metadata[KALSHI_HOME_MID] = math.nan
            metadata[KALSHI_HOME_BID] = math.nan
            metadata[KALSHI_HOME_ASK] = math.nan

        if _is_nonnegative_finite(candle.volume) and candle.volume is not None:
            metadata[KALSHI_HOME_VOLUME] = candle.volume
        if _is_nonnegative_finite(candle.open_interest) and candle.open_interest is not None:
            metadata[KALSHI_HOME_OPEN_INTEREST] = candle.open_interest
        return metadata

    def _emit_pregame_snapshots(
        self,
        game: TrackedLiveGame,
        state: _KalshiGameLiveState,
        now: datetime,
    ) -> list[MarketEvent]:
        if len(state.emitted_pregame_fields) == len(KALSHI_PREGAME_SNAPSHOT_OFFSETS):
            if now >= game.kickoff_utc and state.valid_mids_by_ts:
                state.valid_mids_by_ts.clear()
            return []

        snapshots = _extract_pregame_snapshots(state.valid_mids_by_ts, game.kickoff_utc, now)
        emitted: list[MarketEvent] = []
        for field_name, _offset in KALSHI_PREGAME_SNAPSHOT_OFFSETS:
            if (
                field_name not in self._aux_field_names
                or field_name in state.emitted_pregame_fields
            ):
                continue
            obs_tuple = snapshots[field_name]
            if not obs_tuple:
                continue
            obs = obs_tuple[0]
            emitted.append(
                self._make_quote_event(
                    game.instrument_id, obs.timestamp, now, {field_name: obs.value}
                )
            )
            state.emitted_pregame_fields.add(field_name)

        if now >= game.kickoff_utc:
            state.valid_mids_by_ts.clear()
        return emitted

    def _make_quote_event(
        self,
        instrument_id: str,
        timestamp: datetime,
        now: datetime,
        metadata: Mapping[str, float],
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
    def _note_game_failure(
        instrument_id: str,
        ticker: str,
        state: _KalshiGameLiveState,
        exc: Exception,
    ) -> None:
        state.failure_streak += 1
        extra = {
            "instrument": instrument_id,
            "ticker": ticker,
            "error": transport_label(exc),
            "consecutive_failures": state.failure_streak,
        }
        if state.failure_streak >= _MAX_CONSECUTIVE_FAILURES:
            logger.error("kalshi_sports_odds_fetch_failing", extra=extra)
        else:
            logger.warning("kalshi_sports_odds_fetch_failed", extra=extra)

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[Bar]:
        del instrument_id, start, end, frequency
        raise NotImplementedError(
            "KalshiSportsOddsLiveClient has no bar history; live odds arrive via minute polling"
        )

    def disconnect(self) -> None:
        self._connected = False
        try:
            self._close_http()
        finally:
            self._states.clear()
            self._series_cache.clear()
            self._market_refresh_failures.clear()

    @property
    def is_connected(self) -> bool:
        return self._connected
