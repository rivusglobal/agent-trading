"""EspnNbaGamestateClient: perpetual, schedule-driven ESPN gamestate feed.

Emits only PBP gamestate ``QUOTE`` events; ``stream_events()`` never returns on its
own. ESPN returns the full game PBP each poll, so only rows with ``event_num`` above
the last seen for that game are emitted.
"""

from __future__ import annotations

import collections.abc
import itertools
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import requests

from rivus.adapters.espn.market_data.constant import (
    ESPN_END_GAME_TYPE_TEXT,
    ESPN_MAX_PLAY_WALLCLOCK_GAP_SECONDS,
    ESPN_NBA_SUMMARY_URL,
)
from rivus.adapters.espn.market_data.errors import EspnRequestError
from rivus.adapters.espn.market_data.helpers import (
    _fetch_espn_game_completed_by_espn_id,
    _fetch_espn_game_id,
    _fetch_pbp_from_espn,
)
from rivus.adapters.espn.market_data.nba_data_client import load_summary, scoreboard_games
from rivus.adapters.espn.market_data.only_pbp import espn_only_pbp_frame, export_refusal
from rivus.adapters.espn.types import EspnSummary, NbaFeedGame
from rivus.adapters.polymarket.game_markets.nba_errors import NbaDiscoveryError
from rivus.adapters.polymarket.game_markets.nba_feed_helpers import (
    _DISCOVERY_TTL_SECONDS,
    _GAME_STATUS_FINAL,
    NBA_AUX_FIELD_NAMES,
    _discover_today_games,
    flat_aux_from_row,
    note_discovery,
    sidecar_row_from_snapshot,
)
from rivus.adapters.polymarket.game_markets.nba_pbp_cache import (
    load_cached_pbp_if_present,
    normalize_pbp_rows,
    pbp_cache_key,
    write_real_time_pbp,
)
from rivus.adapters.polymarket.game_markets.nba_pbp_errors import NbaPbpRefusedError
from rivus.adapters.polymarket.game_markets.nba_types import NbaDiscoveredGame
from rivus.adapters.polymarket.game_markets.pbp_first_seen_row import PbpFirstSeenRow
from rivus.adapters.polymarket.instrument_prefix import NBA_PREFIX
from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.infra.failures.caught_exception_log import log_caught_exception
from rivus.core.infra.failures.constant import FAILURE_SUMMARY_MAX_CHARS
from rivus.core.infra.failures.egress_redaction import (
    redact_and_cap_log_tail,
    redact_job_error_text,
)
from rivus.core.market_data.bar_stream.log_safe_exception import raw_exception_text
from rivus.core.market_data.client import Bar, MarketDataClient
from rivus.core.market_data.http_pool import MapOutcome, map_ordered_bounded
from rivus.core.prediction_markets.data.constant import NBA_LIVE_COMPLETION_MAX_WORKERS
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameType
from rivus.core.prediction_markets.data.pbp_gamestate_parser import (
    GameStateSnapshot,
    parse_pbp_to_gamestate,
)
from rivus.core.prediction_markets.game_market.nba_feed_game_types import parse_nba_feed_game_types
from rivus.core.prediction_markets.game_market.nba_slug import is_game_slug, parse_game_slug

logger = logging.getLogger(__name__)

_ESPN_PBP_FETCH_ERRORS = (
    requests.RequestException,
    OSError,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
)

_UTC = timezone.utc


def _wallclock_instant(wallclock: object) -> datetime:
    """A play's timezone-aware wallclock instant.

    Raises:
        TypeError: ESPN gave a non-string timestamp.
        ValueError: ESPN gave an unparsable string or a timezone-naive timestamp.
    """
    if not isinstance(wallclock, str):
        raise TypeError(f"wallclock is not a string: {wallclock!r}")
    instant = datetime.fromisoformat(wallclock.replace("Z", "+00:00"))
    if instant.tzinfo is None:
        raise ValueError(f"wallclock has no timezone: {wallclock!r}")
    return instant


def _summary_completed(slug: str, summary: EspnSummary) -> bool:
    """ESPN's own verdict (``header.competitions[0].status.type.completed``) on the game."""
    try:
        return bool(summary["header"]["competitions"][0]["status"]["type"]["completed"])
    except (KeyError, IndexError) as exc:
        raise EspnRequestError(
            ESPN_NBA_SUMMARY_URL,
            f"summary of {slug} has no header.competitions[0].status.type.completed",
            False,
        ) from exc


def _has_wallclock_gap(rows: Sequence[PbpFirstSeenRow]) -> bool:
    """True when two plays adjacent in ESPN's list are further apart than a real game allows."""
    instants = [_wallclock_instant(row.espn_wallclock) for row in rows]
    return any(
        abs((later - earlier).total_seconds()) > ESPN_MAX_PLAY_WALLCLOCK_GAP_SECONDS
        for earlier, later in zip(instants, instants[1:], strict=False)
    )


class NbaGameNotOnScoreboardError(LookupError):
    """The slug's Eastern date is on the scoreboard, and that game is not."""

    def __init__(self, et_date: str, slug: str, found: int) -> None:
        super().__init__(f"ESPN scoreboard for {et_date} has {found} games for {slug}")
        self.et_date = et_date
        self.slug = slug
        self.found = found


@dataclass
class _EspnGameState:
    """Mutable per-game state for the ESPN PBP gamestate feed."""

    game_id: str
    home_tricode: str
    away_tricode: str
    game_date: str

    # ESPN numeric event ID (set by initialize())
    espn_game_id: str | None = None
    initialized: bool = False

    # Dedup: max EVENTNUM string seen (ESPN's sequenceNumber-based value)
    last_max_event_num: int = -1

    # Polls in a row whose PBP fetch failed (0 = healthy): while > 0 no gamestate reaches the
    # engine, so a strategy sees prices only.
    pbp_failure_streak: int = 0

    def initialize(self) -> None:
        """Look up the ESPN game ID from today's scoreboard (unless discovery already gave it)."""
        espn_id = self.espn_game_id or _fetch_espn_game_id(self.home_tricode, self.away_tricode)
        if not espn_id:
            raise RuntimeError(
                f"ESPN game ID not found for {self.home_tricode} vs {self.away_tricode}"
            )
        self.espn_game_id = espn_id
        self.initialized = True
        logger.info(
            "espn_nba_gamestate_game_initialized",
            extra={"game_id": self.game_id, "espn_game_id": espn_id},
        )


class EspnNbaGamestateClient(MarketDataClient):
    """Perpetual, schedule-driven ESPN NBA PBP gamestate feed.

    Only games of ``game_types`` (required, no default) are tracked.
    """

    def __init__(
        self,
        game_types: Sequence[str],
        poll_interval_s: int = 30,
    ) -> None:

        self._poll_interval_s = poll_interval_s
        self._game_types: tuple[NbaGameType, ...] = parse_nba_feed_game_types(game_types)
        self._discovery_failure_streak = 0

        self._games: dict[str, _EspnGameState] = {}
        self._games_lock = threading.Lock()
        self._connected = False
        self._sequence_counter = itertools.count(1)  # thread-safe monotonic counter
        self._retired: set[str] = set()
        self._last_discovery_ts: float = 0.0

    @property
    def aux_field_names(self) -> frozenset[str]:
        """Flat box-score gamestate field names emitted in metadata.

        Identical to the backtest sidecar schema (``NBA_AUX_FIELD_NAMES``), including the computed
        percentage fields, so live and backtest agree.
        """
        return NBA_AUX_FIELD_NAMES

    def connect(self, instruments: list[str], **kwargs: object) -> None:
        """Mark connected.  instruments list is ignored."""
        self._connected = True
        logger.info(
            "espn_nba_gamestate_client_connected",
            extra={
                "hint_instruments": instruments,
                "game_types": [t.value for t in self._game_types],
            },
        )

    def stream_events(self) -> collections.abc.Iterator[MarketEvent]:
        """Perpetual schedule-driven gamestate event loop, emitting QUOTE for new plays only."""
        while self._connected:
            for g in self._discover_games():
                self._track_new_game(
                    NbaDiscoveredGame(
                        game_id=str(g.get("gameId", "")),
                        game_status=int(g.get("gameStatus", 0) or 0),
                        home_tricode=(g.get("homeTeam") or {}).get("teamTricode", ""),
                        away_tricode=(g.get("awayTeam") or {}).get("teamTricode", ""),
                        game_date=g["gameDateEst"],
                        espn_event_id=g.get("espnEventId"),
                    )
                )
            with self._games_lock:
                active_items = list(self._games.items())
            for inst, state, outcome in self._fetch_all_pbp(active_items):
                yield from self._emit_pbp_outcome(inst, state, outcome)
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
            "espn_nba_gamestate", self._discovery_failure_streak, discovery_error
        )
        self._last_discovery_ts = time.monotonic()
        return games

    def _track_new_game(self, game: NbaDiscoveredGame) -> None:
        """Step 2: initialize a newly-appeared game (ESPN game ID lookup)."""
        raw_game_id = game.game_id
        if not raw_game_id:
            return
        instrument_id = f"polymarket_nba:{raw_game_id}"
        with self._games_lock:
            already_tracked = instrument_id in self._games
        if already_tracked or instrument_id in self._retired:
            return

        if game.game_status == _GAME_STATUS_FINAL:
            self._retired.add(instrument_id)
            return

        home_tricode = game.home_tricode
        away_tricode = game.away_tricode
        game_date = game.game_date

        if not home_tricode or not away_tricode or not game_date:
            logger.warning(
                "espn_nba_gamestate_game_skipped",
                extra={
                    "game_id": raw_game_id,
                    "home": home_tricode,
                    "away": away_tricode,
                    "game_date": game_date,
                },
            )
            return

        state = _EspnGameState(
            game_id=raw_game_id,
            home_tricode=home_tricode,
            away_tricode=away_tricode,
            game_date=game_date,
            espn_game_id=game.espn_event_id,
        )
        try:
            state.initialize()
        except RuntimeError as exc:
            log_caught_exception(
                logger,
                "espn_nba_gamestate_init_failed",
                exc,
                level=logging.WARNING,
                game_id=raw_game_id,
            )
            return

        with self._games_lock:
            self._games[instrument_id] = state
        logger.info(
            "espn_nba_gamestate_game_added",
            extra={"instrument": instrument_id, "espn_id": state.espn_game_id},
        )

    @staticmethod
    def _note_pbp_fetch_error(state: _EspnGameState, exc: Exception) -> None:
        state.pbp_failure_streak += 1
        summary = redact_and_cap_log_tail(
            redact_job_error_text(raw_exception_text(exc)), FAILURE_SUMMARY_MAX_CHARS
        )
        (logger.error if state.pbp_failure_streak == 1 else logger.warning)(
            "espn_nba_gamestate_pbp_fetch_failed",
            extra={
                "game_id": state.game_id,
                "espn_game_id": state.espn_game_id,
                "error": summary,
                "consecutive_failed_polls": state.pbp_failure_streak,
            },
        )

    @staticmethod
    def _fetch_pbp(state: _EspnGameState, espn_game_id: str) -> list[dict[str, Any]] | None:
        """The ESPN PBP rows, or None after logging the failure (streak-deduplicated)."""
        try:
            return _fetch_pbp_from_espn(espn_game_id).to_dict("records")
        except _ESPN_PBP_FETCH_ERRORS as exc:
            EspnNbaGamestateClient._note_pbp_fetch_error(state, exc)
            return None

    def _fetch_all_pbp(
        self, active_items: Sequence[tuple[str, _EspnGameState]]
    ) -> list[tuple[str, _EspnGameState, MapOutcome[list[dict[str, Any]]]]]:
        """Fetch raw ESPN PBP concurrently for all active games with an ESPN id, in game order."""
        ready = [(inst, state) for inst, state in active_items if state.espn_game_id]
        if not ready:
            return []
        mapped = map_ordered_bounded(
            ready,
            lambda item: _fetch_pbp_from_espn(item[1].espn_game_id or "").to_dict("records"),
            NBA_LIVE_COMPLETION_MAX_WORKERS,
            catch=_ESPN_PBP_FETCH_ERRORS,
        )
        return [(inst, state, outcome) for (inst, state), outcome in mapped]

    def _emit_pbp_outcome(
        self,
        inst: str,
        state: _EspnGameState,
        outcome: MapOutcome[list[dict[str, Any]]],
    ) -> collections.abc.Iterator[MarketEvent]:
        if outcome.error is not None:
            self._note_pbp_fetch_error(state, outcome.error)
            return
        pbp_rows = outcome.value
        if pbp_rows is None:
            return
        if state.pbp_failure_streak:
            logger.info(
                "espn_nba_gamestate_pbp_recovered",
                extra={
                    "game_id": state.game_id,
                    "failed_polls": state.pbp_failure_streak,
                },
            )
            state.pbp_failure_streak = 0
        if not pbp_rows:
            return
        norm_rows = normalize_pbp_rows(pbp_rows).to_dict("records")
        yield from self._emit_norm_rows(inst, state, norm_rows)

    @staticmethod
    def _event_num(norm_row: Mapping[str, object]) -> int:
        raw = norm_row.get("event_num")
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
        text = str(raw).strip() if raw is not None else ""
        if not text:
            return -1
        digits = text[1:] if text.startswith(("-", "+")) else text
        return int(text) if digits.isascii() and digits.isdigit() else -1

    def _fetch_norm_rows(self, state: _EspnGameState) -> list[dict[str, Any]]:
        """Normalized PBP rows for one game; ``[]`` when the fetch failed or ESPN has no plays."""
        if not state.espn_game_id:
            return []
        pbp_rows = self._fetch_pbp(state, state.espn_game_id)
        if pbp_rows is None:
            return []
        if state.pbp_failure_streak:
            logger.info(
                "espn_nba_gamestate_pbp_recovered",
                extra={
                    "game_id": state.game_id,
                    "failed_polls": state.pbp_failure_streak,
                },
            )
            state.pbp_failure_streak = 0

        if not pbp_rows:
            return []

        return normalize_pbp_rows(pbp_rows).to_dict("records")

    def _new_quote_events(
        self, inst: str, state: _EspnGameState
    ) -> collections.abc.Iterator[MarketEvent]:
        """Step 3: fetch PBP for one game; yield a QUOTE for each play not yet emitted."""
        norm_rows = self._fetch_norm_rows(state)
        yield from self._emit_norm_rows(inst, state, norm_rows)

    def _emit_norm_rows(
        self, inst: str, state: _EspnGameState, norm_rows: list[dict[str, Any]]
    ) -> collections.abc.Iterator[MarketEvent]:
        # Filter to only rows we have not yet emitted.
        # EVENTNUM is the sequenceNumber from ESPN; treat as int for ordering.
        new_rows = []
        for norm_row in norm_rows:
            event_num = self._event_num(norm_row)
            if event_num > state.last_max_event_num:
                new_rows.append((event_num, norm_row))

        if not new_rows:
            return

        # Parse the full normalized rows (needed for cumulative stat tracking)
        # then extract only the new ones.
        all_snapshots = parse_pbp_to_gamestate(norm_rows)
        # Map event_num → snapshot
        snapshot_by_event_num: dict[int, GameStateSnapshot] = {}
        for i, norm_row in enumerate(norm_rows):
            if i < len(all_snapshots):
                snapshot_by_event_num[self._event_num(norm_row)] = all_snapshots[i]

        # Emit only new rows in order
        new_rows.sort(key=lambda x: x[0])
        for event_num, _norm_row in new_rows:
            snapshot = snapshot_by_event_num.get(event_num)
            if snapshot is None:
                continue

            seq = next(self._sequence_counter)
            # Emit FLAT aux metadata aligned to the backtest
            # sidecar schema (computed pct fields, not raw counts). The
            # engine derives the previous interval via current→previous
            # rotation, so this client no longer sends prev_gamestate.
            yield self._make_quote_event(inst, snapshot, seq)

            state.last_max_event_num = event_num

    def _retire_completed(self) -> None:
        """Step 4: retire completed games (HTTP OUTSIDE the lock).

        Snapshot while holding the lock, then do blocking HTTP without it,
        then re-acquire only to mutate _games/_retired.
        """
        with self._games_lock:
            snapshot_items = list(self._games.items())

        checked = [
            (inst, state.espn_game_id) for inst, state in snapshot_items if state.espn_game_id
        ]
        mapped = map_ordered_bounded(
            checked,
            lambda item: _fetch_espn_game_completed_by_espn_id(item[1]),
            NBA_LIVE_COMPLETION_MAX_WORKERS,
            catch=(),
        )
        to_retire = [inst for (inst, _), outcome in mapped if outcome.value]

        if to_retire:
            with self._games_lock:
                for inst in to_retire:
                    if inst in self._games:  # guard: may have been removed concurrently
                        del self._games[inst]
                        self._retired.add(inst)
                        logger.info(
                            "espn_nba_gamestate_game_retired",
                            extra={"instrument": inst},
                        )

    def _make_quote_event(
        self,
        inst: str,
        snapshot: GameStateSnapshot,
        seq: int,
    ) -> MarketEvent:
        """Build a QUOTE MarketEvent carrying FLAT aux metadata."""
        ts = snapshot.timestamp
        payload: dict[str, Any] = {}
        metadata: dict[str, Any] = flat_aux_from_row(sidecar_row_from_snapshot(snapshot))
        now = datetime.now(_UTC)
        # Use arrival_timestamp for the event timestamp since PBP rows can be
        # historical (the MarketEvent clock-skew check rejects future timestamps).
        # Historical PBP timestamps (ts < now) are valid; only future timestamps fail.
        event_ts = ts if ts <= now else now
        return MarketEvent(
            event_id=MarketEvent.compute_event_id(inst, event_ts, EventType.QUOTE, payload),
            instrument_id=inst,
            event_type=EventType.QUOTE,
            payload=payload,
            timestamp=event_ts,
            sequence=seq,
            provider="espn_nba",
            arrival_timestamp=now,
            metadata=metadata,
        )

    @classmethod
    def write_finished_plays(cls, slug: str) -> bool:
        """Store ``prediction_markets/nba_pbp/{slug}.parquet`` for a finished game."""
        del cls
        if not is_game_slug(slug):
            return False
        if load_cached_pbp_if_present(slug) is not None:
            return True
        _away, _home, et_date = parse_game_slug(slug)
        matches = [
            game for game in scoreboard_games(et_date, refresh=False) if game["gameId"] == slug
        ]
        if len(matches) != 1:
            raise NbaGameNotOnScoreboardError(et_date, slug, len(matches))
        event_id = str(matches[0]["espnEventId"])
        summary = load_summary(slug, event_id, refresh=False)
        if not _summary_completed(slug, summary):
            logger.info("nba_game_not_finished", extra={"slug": slug, "key": pbp_cache_key(slug)})
            return False
        plays = summary.get("plays")
        if not plays:
            raise EspnRequestError(
                ESPN_NBA_SUMMARY_URL, f"summary of final game {slug} has no plays", False
            )
        if plays[-1]["type"]["text"] != ESPN_END_GAME_TYPE_TEXT:
            raise NbaPbpRefusedError(
                slug,
                f"is final but its play list ends at {plays[-1]['type']['text']!r}, not "
                f"{ESPN_END_GAME_TYPE_TEXT!r} (truncated)",
            )
        now = datetime.now(_UTC).isoformat()
        rows = [
            PbpFirstSeenRow.from_espn_play(slug, play, 0, now, position)
            for position, play in enumerate(plays)
        ]
        refusal = export_refusal(rows)
        if refusal is not None:
            raise NbaPbpRefusedError(slug, f"cannot be stored: {refusal.value}")
        if _has_wallclock_gap(rows):
            raise NbaPbpRefusedError(slug, "has a wallclock gap")
        write_real_time_pbp(slug, espn_only_pbp_frame(rows))
        return True

    def get_historical_bars(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
    ) -> list[Bar]:
        """Write the finished play list. Plays are not OHLC bars, so this returns []."""
        del start, end, frequency
        if not instrument_id.startswith(NBA_PREFIX):
            return []
        slug = instrument_id[len(NBA_PREFIX) :]
        if is_game_slug(slug):
            self.write_finished_plays(slug)
        return []

    def disconnect(self) -> None:
        self._connected = False
        with self._games_lock:
            self._games.clear()

    @property
    def is_connected(self) -> bool:
        return self._connected
