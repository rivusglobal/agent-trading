"""League-neutral sports game-market bars hosted in the ingestion framework as ``sports-game-bars``.

Request vocabulary (``RequestKey.SOURCE_OWNED``): ``IngestionRequest.instruments`` are either
explicit BARE Polymarket event slugs (every named game that yields no object fails with
:class:`SportsBarIngestFailedError`) OR league code(s) from ``LEAGUE_BY_CODE`` /
``VENUE_ONLY_LEAGUE_BY_CODE`` (idempotent date-window backfill: discovers conforming slugs across
``--start``..``--end``, skips games already stored at the league's native frequency, persists
resolved game specs to ``GameSpecStore``, writes bars and—for ESPN-joined leagues—ESPN gamestate
sidecars, and records per-game drops as counted events, failing if pending games exist and none
produces objects).
The manual CLI dry-runs unless ``--execute``.
The daily run passes one league code per entry. A window inside the league's season that lists
no game fails that entry; so does one where nothing is produced although a pending game was played
in the last days, or nothing was already stored. Beside a stored game, unfinished games and games
without exactly one winner market are not pending work.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from rivus.adapters.espn.nfl_summary_fetch import fetch_espn_nfl_summary
from rivus.adapters.polymarket.constant import CLIENT_SPORTS_GAME_BARS
from rivus.adapters.polymarket.descriptor import POLYMARKET_BUCKET
from rivus.adapters.polymarket.game_markets.bounded_json_get import bounded_json_get
from rivus.adapters.polymarket.game_markets.join_game_window import join_game_window
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.read_polymarket_only_game import (
    venue_only_game_window,
)
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import (
    FetchBars,
    persist_missing_game_specs,
    plan_sports_bars,
    plan_sports_objects,
    played_recently,
    run_sports_bar_ingest,
    stored_league_bar_slugs,
    stored_league_gamestate_slugs,
)
from rivus.adapters.polymarket.game_markets.sports_bar_types import (
    SportsBarDropReason,
    SportsBarIngestResult,
    SportsBarPlan,
)
from rivus.adapters.polymarket.game_markets.sports_gamestate_ingest import (
    FetchSummary,
    run_sports_gamestate_ingest,
)
from rivus.adapters.polymarket.game_markets.sports_tape_bars import tape_bar_fetcher
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.closure.types import ClosureObjectKind
from rivus.core.market_data.fetch.governor import JobRequestGovernor
from rivus.core.market_data.fields.ingestion.errors import SportsBarIngestFailedError
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
)
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import (
    LEAGUE_BY_CODE,
    VENUE_ONLY_LEAGUE_BY_CODE,
    any_league_spec,
)
from rivus.core.prediction_markets.game_market.types import FetchFailureKind
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

logger = logging.getLogger(__name__)

_GAMMA_RETRY_ATTEMPTS = 3


@dataclass(frozen=True)
class SportsGameBarsPorts:
    get_json: JsonGet = bounded_json_get
    backend: Callable[[], StorageBackend] = get_storage_backend
    fetch_bars: FetchBars | None = None
    fetch_summary: FetchSummary = fetch_espn_nfl_summary
    sleep: Callable[[float], None] = time.sleep


def _outcome(slugs: tuple[str, ...], bars: int) -> IngestionOutcome:
    return IngestionOutcome(
        client=CLIENT_SPORTS_GAME_BARS,
        field_names=(),
        instruments_ingested=slugs,
        observations_written=bars,
    )


def paced_gamma_get(
    governor: JobRequestGovernor,
    base_get: JsonGet,
    sleep: Callable[[float], None],
) -> JsonGet:
    """Rate-governed Gamma/ESPN GET with bounded backoff on transient UNAVAILABLE failures."""

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        for attempt in range(1, _GAMMA_RETRY_ATTEMPTS):
            governor.charge(POLYMARKET_BUCKET)
            try:
                return base_get(url, params)
            except GameMarketFetchError as exc:
                if exc.kind is not FetchFailureKind.UNAVAILABLE:
                    raise
                sleep(float(attempt))
        governor.charge(POLYMARKET_BUCKET)
        return base_get(url, params)

    return memoized_json_get(get_json)


def _execute_plans(
    plans: Sequence[SportsBarPlan],
    *,
    get_json: JsonGet,
    governor: JobRequestGovernor,
    backend: StorageBackend,
    fetch_bars: FetchBars | None,
) -> SportsBarIngestResult:
    if fetch_bars is not None:
        return run_sports_bar_ingest(
            plans, get_json=get_json, fetch_bars=fetch_bars, backend=backend
        )
    client = PolymarketDataClient(request_governor=governor)
    asyncio.run(client.connect())
    try:
        return run_sports_bar_ingest(
            plans,
            get_json=get_json,
            fetch_bars=tape_bar_fetcher(client),
            backend=backend,
        )
    finally:
        asyncio.run(client.disconnect())


_NOT_DUE_REASONS = (
    SportsBarDropReason.NOT_CLOSED,
    SportsBarDropReason.NO_WINNER_MARKET,
    SportsBarDropReason.NOT_FINAL,
)


def _drop_counts(result: SportsBarIngestResult, prefix: str) -> Counter[str]:
    return Counter(f"{prefix}{drop.reason.value}" for drop in result.dropped)


def _require_off_season(
    league: LeagueSpec | VenueOnlyLeagueSpec, window: tuple[date, date]
) -> None:
    start, end = window
    if league.daily_bars is not None and league.daily_bars.in_season(start, end):
        raise SportsBarIngestFailedError(
            f"{league.code}: no game listed for {start}..{end}, inside the season"
        )


def _due(pending: Sequence[str], result: SportsBarIngestResult) -> tuple[str, ...]:
    """The pending games that had something to produce: not unfinished, one winner market."""
    not_due = {drop.slug for drop in result.dropped if drop.reason in _NOT_DUE_REASONS}
    return tuple(slug for slug in pending if slug not in not_due)


def _require_production(
    code: str, kind: str, pending: Sequence[str], result: SportsBarIngestResult
) -> None:
    if pending and not result.produced_slugs:
        raise SportsBarIngestFailedError(
            f"{code}: 0 of {len(pending)} pending games produced {kind}: "
            + ", ".join(f"{d.slug}:{d.reason.value}" for d in result.dropped[:10])
        )


def _run_league_windows(
    codes: Sequence[str],
    window: tuple[date, date],
    *,
    dry_run: bool,
    events: list[dict[str, object]],
    ports: SportsGameBarsPorts,
) -> IngestionOutcome:
    start, end = window
    governor = JobRequestGovernor()
    get_json = paced_gamma_get(governor, ports.get_json, ports.sleep)
    backend = ports.backend()
    produced_all: list[str] = []
    total_bars = 0
    for code in sorted(set(codes)):
        league = any_league_spec(code)
        frequency = league.bar_frequency.value
        if isinstance(league, VenueOnlyLeagueSpec):
            slugs, discovery_excluded = venue_only_game_window(league, start, end, get_json)
            pending_gamestate_slugs: tuple[str, ...] = ()
            gamestate_already_stored = 0
        else:
            matches, discovery_excluded = join_game_window(league, start, end, get_json)
            slugs = tuple(match.slug for match in matches)
            stored_gamestate = stored_league_gamestate_slugs(league, backend)
            pending_gamestate_slugs = tuple(slug for slug in slugs if slug not in stored_gamestate)
            gamestate_already_stored = len(slugs) - len(pending_gamestate_slugs)
        stored_slugs = stored_league_bar_slugs(league, backend)
        pending_slugs = tuple(slug for slug in slugs if slug not in stored_slugs)
        already_stored = len(slugs) - len(pending_slugs)
        if already_stored and not dry_run:
            persist_missing_game_specs(
                plan_sports_bars([s for s in slugs if s in stored_slugs], window),
                get_json=get_json,
                backend=backend,
            )
        if dry_run or (not pending_slugs and not pending_gamestate_slugs):
            event: dict[str, object] = {
                "event": "sports_game_bars_league_plan",
                "league": league.code,
                "frequency": frequency,
                "discovered": len(slugs),
                "already_stored": already_stored,
                "to_write": len(pending_slugs),
                "excluded_discovery": len(discovery_excluded),
                "writes": 0,
            }
            if league.has_gamestate:
                event["gamestate_already_stored"] = gamestate_already_stored
                event["gamestate_to_write"] = len(pending_gamestate_slugs)
            logger.info("sports_game_bars_league_plan", extra=event)
            events.append(event)
            if not dry_run and not slugs:
                _require_off_season(league, window)
            continue
        bar_result = (
            _execute_plans(
                plan_sports_bars(pending_slugs, window),
                get_json=get_json,
                governor=governor,
                backend=backend,
                fetch_bars=ports.fetch_bars,
            )
            if pending_slugs
            else SportsBarIngestResult((), 0, ())
        )
        gs_result = (
            run_sports_gamestate_ingest(
                plan_sports_objects(
                    pending_gamestate_slugs, window, ClosureObjectKind.SPORTS_GAME_GAMESTATE
                ),
                get_json=get_json,
                fetch_summary=ports.fetch_summary,
                backend=backend,
            )
            if pending_gamestate_slugs
            else SportsBarIngestResult((), 0, ())
        )
        ingest_event: dict[str, object] = {
            "event": "sports_game_bars_ingest",
            "league": league.code,
            "frequency": frequency,
            "discovered": len(slugs),
            "already_stored": already_stored,
            "produced": len(bar_result.produced_slugs),
            "bars": bar_result.bars,
            "excluded_discovery": len(discovery_excluded),
            **_drop_counts(bar_result, "excluded_"),
        }
        if league.has_gamestate:
            ingest_event["gamestate_already_stored"] = gamestate_already_stored
            ingest_event["gamestate_produced"] = len(gs_result.produced_slugs)
            ingest_event["gamestate_rows"] = gs_result.bars
            ingest_event.update(_drop_counts(gs_result, "gamestate_excluded_"))
        events.append(ingest_event)
        # Not-due games are exempt only beside a stored one: every game "not due" with nothing
        # stored is how a changed vendor format looks.
        due = _due(pending_slugs, bar_result) if already_stored else pending_slugs
        if not already_stored or played_recently(due, end):
            _require_production(league.code, "bars", due, bar_result)
        due_gamestate = (
            _due(pending_gamestate_slugs, gs_result)
            if gamestate_already_stored
            else pending_gamestate_slugs
        )
        if not gamestate_already_stored or played_recently(due_gamestate, end):
            _require_production(league.code, "gamestate", due_gamestate, gs_result)
        produced_all.extend(dict.fromkeys((*bar_result.produced_slugs, *gs_result.produced_slugs)))
        total_bars += bar_result.bars
    return _outcome(tuple(produced_all), total_bars)


def run_sports_game_bars(
    request: IngestionRequest,
    *,
    dry_run: bool,
    events: list[dict[str, object]],
    ports: SportsGameBarsPorts | None = None,
) -> IngestionOutcome:
    if request.window is None:
        raise ValueError("sports-game-bars requires an explicit --start/--end window.")
    ports = ports or SportsGameBarsPorts()
    all_league_codes = LEAGUE_BY_CODE.keys() | VENUE_ONLY_LEAGUE_BY_CODE.keys()
    league_codes = [i for i in request.instruments if i in all_league_codes]
    if league_codes:
        if len(league_codes) != len(request.instruments):
            raise ValueError(
                "sports-game-bars accepts either league code(s) or explicit bare "
                "game slugs, not both."
            )
        return _run_league_windows(
            league_codes, request.window, dry_run=dry_run, events=events, ports=ports
        )
    plans = plan_sports_bars(request.instruments, request.window)
    if dry_run:
        for plan in plans:
            event: dict[str, object] = {
                "event": "sports_game_bars_dry_run",
                "slug": plan.slug,
                "frequency": plan.frequency,
                "object_prefix": plan.object_prefix,
                "writes": 0,
            }
            logger.info("sports_game_bars_dry_run", extra=event)
            events.append(event)
        return _outcome((), 0)

    governor = JobRequestGovernor()
    get_json = paced_gamma_get(governor, ports.get_json, ports.sleep)
    result = _execute_plans(
        plans,
        get_json=get_json,
        governor=governor,
        backend=ports.backend(),
        fetch_bars=ports.fetch_bars,
    )
    events.append(
        {
            "event": "sports_game_bars_ingest",
            "produced": len(result.produced_slugs),
            **_drop_counts(result, "excluded_"),
        }
    )
    if result.dropped:
        raise SportsBarIngestFailedError(
            f"{len(result.dropped)} of {len(plans)} games produced no bars: "
            + ", ".join(f"{d.slug}:{d.reason.value}" for d in result.dropped)
        )
    return _outcome(result.produced_slugs, result.bars)


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    return run_sports_game_bars(request, dry_run=ctx.dry_run, events=ctx.events)
