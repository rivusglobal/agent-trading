"""NBA game bars over an ET date window, hosted as ``nba-game-bars``.

The domain work is :func:`~rivus.adapters.polymarket.game_markets.nba_bar_ingest.run_nba_bar_ingest`
(tricode-aware Gamma
event resolution by ET ``eventDate``, trade tapes, play-by-play; a game without PBP is a typed
``missing_pbp`` drop). This adapter picks the window's scheduled games that have no
``bar/polymarket_nba_<id>_15s_*`` object yet, so a run only adds. ``instruments`` optionally
narrows to those game ids (the daily run's league token narrows nothing). Only finished games of
completed Eastern dates are taken: a stored game is never re-fetched, so a live one would stay
partial. Typed drops are counted in the run events. The run fails when an in-season window holds
no finished game, or when nothing is produced although a pending game was played in the last days,
or nothing was already stored.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from rivus.adapters.espn.market_data import nba_data_client
from rivus.adapters.espn.market_data.nba_gamestate_fetcher import EspnNbaGamestateFetcher
from rivus.adapters.polymarket.constant import CLIENT_NBA_GAME_BARS
from rivus.adapters.polymarket.discovery.nba_universe_filter import NBA_INSTRUMENT_PREFIX
from rivus.adapters.polymarket.game_markets.nba_bar_ingest import run_nba_bar_ingest
from rivus.adapters.polymarket.game_markets.nba_bar_ingest_result import NbaBarIngestResult
from rivus.adapters.polymarket.game_markets.nba_types import NbaBarIngestRequest
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import played_recently
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.constant import CLIENT_VENUE_NBA_GAMESTATE
from rivus.core.market_data.bars.ensure.outcome import OutcomeStatus
from rivus.core.market_data.constant import (
    NBA_INGEST_FREQUENCY_SECONDS,
    NBA_INGEST_GAME_TYPE_VALUES,
)
from rivus.core.market_data.fields.ingestion.errors import SportsBarIngestFailedError
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
)
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameStatus, NbaGameType
from rivus.core.prediction_markets.game_market.league_table import (
    daily_bars_league_codes,
    league_spec,
)
from rivus.core.prediction_markets.game_market.nba_bar_file_span import nba_game_spans
from rivus.core.prediction_markets.game_market.types import DailyBarsSource

logger = logging.getLogger(__name__)

_BAR_PREFIX = "bar/polymarket_nba_"


def scheduled_game_ids(start: date, end: date) -> tuple[str, ...]:
    today = date.fromisoformat(nba_data_client.today_et())
    # refresh: a board cached while a late game was still live would hide it forever.
    rows = nba_data_client.games_for_window(
        start.isoformat(), min(end + timedelta(days=1), today).isoformat(), refresh=True
    )
    return tuple(
        sorted(
            str(row["game_id"])
            for row in rows
            if row["game_type"] in NBA_INGEST_GAME_TYPE_VALUES
            and row["status"] == NbaGameStatus.FINAL.value
        )
    )


def _stored_bar_keys() -> list[str]:
    return get_storage_backend().list_keys(_BAR_PREFIX)


def store_play_by_play(game_ids: tuple[str, ...]) -> None:
    """Fetch and store the plays the producer reads; a game it cannot get is its ``missing_pbp``."""
    fetcher = EspnNbaGamestateFetcher()
    now = datetime.now(timezone.utc)
    requests = [
        BarEnsureRequest(
            CLIENT_VENUE_NBA_GAMESTATE,
            f"{NBA_INSTRUMENT_PREFIX}{game_id}",
            f"{NBA_INGEST_FREQUENCY_SECONDS}s",
            # The fetcher reads only the game id; the request type wants a non-empty window.
            now - timedelta(days=1),
            now,
        )
        for game_id in game_ids
    ]
    missing = [r for r in requests if fetcher.find_stored(r) is None]
    for outcome in fetcher.fetch_and_store(missing, now):
        if outcome.status is not OutcomeStatus.FETCHED:
            logger.warning(
                "nba_game_bars_plays_missing",
                extra={"instrument_id": outcome.request.instrument_id, "detail": outcome.detail},
            )


@dataclass(frozen=True)
class NbaGameBarsPorts:
    schedule: Callable[[date, date], tuple[str, ...]] = scheduled_game_ids
    existing_keys: Callable[[], list[str]] = _stored_bar_keys
    ingest: Callable[[NbaBarIngestRequest], NbaBarIngestResult] = run_nba_bar_ingest
    store_plays: Callable[[tuple[str, ...]], None] = store_play_by_play


def run_nba_game_bars(
    request: IngestionRequest,
    *,
    dry_run: bool,
    events: list[dict[str, object]],
    ports: NbaGameBarsPorts | None = None,
) -> IngestionOutcome:
    ports = ports or NbaGameBarsPorts()
    if request.window is None:
        raise ValueError("nba-game-bars requires an explicit --start/--end window.")
    start, end = request.window
    scheduled = ports.schedule(start, end)
    (league,) = daily_bars_league_codes(DailyBarsSource.NBA_GAME_BARS)
    named = set(request.instruments) - {league}
    if named:
        unknown = sorted(named - set(scheduled))
        if unknown:
            raise ValueError(f"not scheduled in {start}..{end}: {unknown}")
        scheduled = tuple(sorted(named))
    keys = ports.existing_keys()
    # Bar files only: a lone sidecar (a crashed write) is still pending.
    stored = nba_game_spans(keys, f"{NBA_INGEST_FREQUENCY_SECONDS}s")
    pending = tuple(g for g in scheduled if g not in stored)
    summary = {"scheduled": len(scheduled), "already_stored": len(scheduled) - len(pending)}
    if dry_run or not pending:
        event = {"event": "nba_game_bars_plan", "to_write": len(pending), "writes": 0, **summary}
        logger.info("nba_game_bars_plan", extra=event)
        events.append(event)
        daily = league_spec(league).daily_bars
        if not dry_run and not scheduled and daily is not None and daily.in_season(start, end):
            raise SportsBarIngestFailedError(
                f"{league}: no finished game for {start}..{end}, inside the season"
            )
        return _outcome((), 0)
    ports.store_plays(pending)
    result = ports.ingest(
        NbaBarIngestRequest(
            start, end, tuple(NbaGameType(v) for v in NBA_INGEST_GAME_TYPE_VALUES), pending
        )
    )
    drops = Counter(d.reason.value for d in result.report.dropped)
    events.append(
        {
            "event": "nba_game_bars_ingest",
            "produced": result.report.produced,
            "bars": result.report.bars,
            "dropped_by_reason": dict(drops),
            **summary,
        }
    )
    if not result.report.produced and (
        not summary["already_stored"] or played_recently(pending, end)
    ):
        raise SportsBarIngestFailedError(
            f"{league}: 0 of {len(pending)} pending games produced bars: {dict(drops)}"
        )
    return _outcome(result.report.produced_game_ids, result.report.bars)


def _outcome(game_ids: tuple[str, ...], bars: int) -> IngestionOutcome:
    return IngestionOutcome(
        client=CLIENT_NBA_GAME_BARS,
        field_names=(),
        instruments_ingested=tuple(game_ids),
        observations_written=bars,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    return run_nba_game_bars(request, dry_run=ctx.dry_run, events=ctx.events)
