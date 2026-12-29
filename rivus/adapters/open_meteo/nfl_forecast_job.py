"""FieldStore ingestion job for Open-Meteo Previous Runs PIT pre-kickoff NFL weather forecasts."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from rivus.adapters.espn.errors import EspnNflVenueError
from rivus.adapters.espn.nfl_scoreboard import NflScheduleGame, fetch_nfl_scoreboard_day
from rivus.adapters.espn.nfl_venue_table import NflVenueMetadata, lookup_nfl_venue
from rivus.adapters.kalshi.market_data.constant import POLYMARKET_NFL_TEAM_CODES
from rivus.adapters.kalshi.market_data.sports_matcher import parse_polymarket_nfl_slug
from rivus.adapters.local.field_job_events import (
    WindowEventTarget,
    emit_window_done_event,
    emit_window_plan_event,
)
from rivus.adapters.open_meteo.constant import (
    CLIENT_OPEN_METEO_NFL_FORECAST,
    OPEN_METEO_BATCH_MAX_VENUES,
    OPEN_METEO_BATCH_MAX_WINDOW_DAYS,
    OPEN_METEO_NFL_FORECAST_CLI_NAME,
    OPEN_METEO_NFL_FORECAST_FIELD_NAMES,
)
from rivus.adapters.open_meteo.errors import OpenMeteoForecastError
from rivus.adapters.open_meteo.nfl_forecast_fetch import (
    OpenMeteoBatchRequest,
    OpenMeteoLocation,
    fetch_open_meteo_forecast_batch,
)
from rivus.adapters.open_meteo.nfl_forecast_parser import (
    OpenMeteoHourlyForecastSeries,
    build_nfl_forecast_observations,
    compute_forecast_observation_ts,
    floor_utc_hour,
    parse_open_meteo_batch_payload,
)
from rivus.adapters.open_meteo.nfl_forecast_source import (
    open_meteo_nfl_forecast_field_definitions,
)
from rivus.adapters.polymarket.game_markets.bounded_json_get import bounded_json_get
from rivus.adapters.polymarket.game_markets.league_window_join import join_league_window
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import slug_day
from rivus.adapters.polymarket.instrument_prefix import SPORTS_PREFIX
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    FieldSeriesStampPolicy,
    register_definitions,
    write_and_stamp_field_series,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_table import league_spec

logger = logging.getLogger(__name__)

_LEAGUE_CODE = "nfl"

FetchForecastBatch = Callable[[OpenMeteoBatchRequest], dict[str, JsonValue] | list[JsonValue]]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class OpenMeteoNflForecastTarget:
    """One Polymarket NFL game-market instrument joined to an ESPN NFL scoreboard event."""

    instrument_id: str
    slug: str
    espn_event_id: str
    slug_away_team: str
    slug_home_team: str


@dataclass(frozen=True)
class _ReadyForecastGame:
    target: OpenMeteoNflForecastTarget
    espn_game: NflScheduleGame
    venue: NflVenueMetadata
    target_hour_utc: datetime


@dataclass(frozen=True)
class OpenMeteoNflForecastRunResult:
    """Structured outcome of one Open-Meteo NFL forecast weather ingestion run."""

    targets_discovered: int
    games_ingested: tuple[str, ...]
    games_unavailable: tuple[str, ...]
    games_future_skipped: tuple[str, ...]
    games_not_played_skipped: tuple[str, ...]
    unmapped_venues: tuple[str, ...]
    batches_fetched: int
    observations_written: int
    dry_run: bool


@dataclass(frozen=True)
class OpenMeteoNflForecastPorts:
    """Injectable boundaries for deterministic offline fixture testing."""

    get_json: JsonGet
    fetch_forecast_batch: FetchForecastBatch
    now: Callable[[], datetime]


def _parse_and_validate_nfl_slug(raw_id: str) -> tuple[str, str, str]:
    bare = raw_id.removeprefix(SPORTS_PREFIX)
    try:
        parsed = parse_polymarket_nfl_slug(bare)
    except ValueError as exc:
        raise SourceCannotServeInstrumentError(
            CLIENT_OPEN_METEO_NFL_FORECAST,
            raw_id,
            f"{CLIENT_OPEN_METEO_NFL_FORECAST} scope is strictly NFL; {exc}",
        ) from exc
    return bare, parsed.away_team, parsed.home_team


def _classify_requests(instruments: Sequence[str]) -> tuple[bool, list[str]]:
    if not instruments:
        return True, []
    discover_all = False
    slugs: list[str] = []
    for raw_id in sorted(set(instruments)):
        if raw_id == _LEAGUE_CODE:
            discover_all = True
            continue
        bare, _, _ = _parse_and_validate_nfl_slug(raw_id)
        slugs.append(bare)
    return discover_all, slugs


def _is_canonical_nfl_slug(slug: str) -> bool:
    parts = slug.split("-")
    if len(parts) != 6 or parts[0] != _LEAGUE_CODE:
        return False
    away = parts[1].lower()
    home = parts[2].lower()
    return away in POLYMARKET_NFL_TEAM_CODES and home in POLYMARKET_NFL_TEAM_CODES and away != home


def _discover_targets(
    instruments: Sequence[str],
    window: tuple[date, date],
    get_json: JsonGet,
) -> tuple[OpenMeteoNflForecastTarget, ...]:
    start, end = window
    if end < start:
        raise ValueError(
            f"{OPEN_METEO_NFL_FORECAST_CLI_NAME} window end {end.isoformat()} precedes "
            f"start {start.isoformat()}"
        )
    discover_all, explicit_slugs = _classify_requests(instruments)
    for slug in explicit_slugs:
        day = slug_day(slug)
        if not start <= day <= end:
            raise ValueError(
                f"{SPORTS_PREFIX}{slug!r} date {day.isoformat()} is outside window "
                f"{start.isoformat()}..{end.isoformat()}"
            )

    league = league_spec(_LEAGUE_CODE)
    query_start = start if discover_all else min(slug_day(s) for s in explicit_slugs)
    query_end = end if discover_all else max(slug_day(s) for s in explicit_slugs)
    joined, _ = join_league_window(league, query_start, query_end, get_json)

    matched_by_slug = {m.slug: m for m in joined.matched}
    if discover_all:
        discovered_slugs = [
            slug for slug in sorted(matched_by_slug) if _is_canonical_nfl_slug(slug)
        ]
    else:
        missing = [slug for slug in explicit_slugs if slug not in matched_by_slug]
        if missing:
            raise OpenMeteoForecastError(
                f"Explicit NFL game instruments could not be joined to ESPN: {missing}"
            )
        discovered_slugs = list(explicit_slugs)

    targets: list[OpenMeteoNflForecastTarget] = []
    for slug in discovered_slugs:
        match = matched_by_slug[slug]
        _, away_code, home_code = _parse_and_validate_nfl_slug(slug)
        targets.append(
            OpenMeteoNflForecastTarget(
                instrument_id=f"{SPORTS_PREFIX}{slug}",
                slug=slug,
                espn_event_id=match.espn_event_id,
                slug_away_team=away_code,
                slug_home_team=home_code,
            )
        )
    return tuple(targets)


def _fetch_target_scoreboards(
    targets: Sequence[OpenMeteoNflForecastTarget],
    get_json: JsonGet,
) -> tuple[dict[str, NflScheduleGame], frozenset[str]]:
    if not targets:
        return {}, frozenset()

    board_dates = sorted(
        {slug_day(t.slug) + timedelta(days=offset) for t in targets for offset in (-1, 0, 1)}
    )
    by_event: dict[str, NflScheduleGame] = {}
    not_played_ids: set[str] = set()
    for day in board_dates:
        day_games, day_not_played = fetch_nfl_scoreboard_day(day, get_json)
        not_played_ids.update(day_not_played)
        for game in day_games:
            by_event[game.espn_event_id] = game

    for target in targets:
        if target.espn_event_id in not_played_ids:
            continue
        espn_game = by_event.get(target.espn_event_id)
        if espn_game is None:
            raise OpenMeteoForecastError(
                f"Joined ESPN NFL event {target.espn_event_id!r} for {target.instrument_id!r} "
                "was absent from ESPN scoreboard window"
            )
        if (
            espn_game.away_team_code != target.slug_away_team
            or espn_game.home_team_code != target.slug_home_team
        ):
            raise OpenMeteoForecastError(
                f"home/away orientation mismatch for {target.instrument_id!r}: "
                f"slug has away={target.slug_away_team}, home={target.slug_home_team} "
                f"but ESPN event {target.espn_event_id} has "
                f"away={espn_game.away_team_code}, home={espn_game.home_team_code}"
            )
    return by_event, frozenset(not_played_ids)


def _resolve_venue_or_record(
    venue_id: str | None,
    unmapped: list[str],
) -> NflVenueMetadata | None:
    try:
        return lookup_nfl_venue(venue_id)
    except EspnNflVenueError:
        unmapped.append(str(venue_id))
        return None


def _partition_date_chunks(
    games: Sequence[_ReadyForecastGame],
) -> list[tuple[date, date, list[_ReadyForecastGame]]]:
    if not games:
        return []
    ordered = sorted(games, key=lambda g: (g.target_hour_utc, g.target.instrument_id))
    chunks: list[tuple[date, date, list[_ReadyForecastGame]]] = []
    current_games: list[_ReadyForecastGame] = [ordered[0]]
    chunk_start = ordered[0].target_hour_utc.date()
    chunk_end = chunk_start
    for game in ordered[1:]:
        game_day = game.target_hour_utc.date()
        if (game_day - chunk_start).days + 1 <= OPEN_METEO_BATCH_MAX_WINDOW_DAYS:
            current_games.append(game)
            if game_day > chunk_end:
                chunk_end = game_day
        else:
            chunks.append((chunk_start, chunk_end, current_games))
            current_games = [game]
            chunk_start = game_day
            chunk_end = game_day
    chunks.append((chunk_start, chunk_end, current_games))
    return chunks


def _fetch_batches_for_games(
    ready_games: Sequence[_ReadyForecastGame],
    fetch_batch: FetchForecastBatch,
) -> tuple[dict[str, OpenMeteoHourlyForecastSeries], int]:
    """Fetch bounded Open-Meteo batches (<= 8 venues x <= 14 days), returning series per game."""
    series_by_instrument: dict[str, OpenMeteoHourlyForecastSeries] = {}
    batches_fetched = 0

    for chunk_start, chunk_end, chunk_games in _partition_date_chunks(ready_games):
        venues_by_id: dict[str, OpenMeteoLocation] = {}
        for game in chunk_games:
            venue = game.venue
            if venue.venue_id not in venues_by_id:
                venues_by_id[venue.venue_id] = OpenMeteoLocation(
                    venue_id=venue.venue_id,
                    latitude=venue.latitude,
                    longitude=venue.longitude,
                )
        unique_locations = [venues_by_id[vid] for vid in sorted(venues_by_id)]
        chunk_series_by_venue: dict[str, OpenMeteoHourlyForecastSeries] = {}

        for idx in range(0, len(unique_locations), OPEN_METEO_BATCH_MAX_VENUES):
            loc_slice = tuple(unique_locations[idx : idx + OPEN_METEO_BATCH_MAX_VENUES])
            batch_req = OpenMeteoBatchRequest(
                locations=loc_slice,
                start_date=chunk_start,
                end_date=chunk_end,
            )
            payload = fetch_batch(batch_req)
            batches_fetched += 1
            parsed = parse_open_meteo_batch_payload(payload, loc_slice)
            chunk_series_by_venue.update(parsed)

        for game in chunk_games:
            series_by_instrument[game.target.instrument_id] = chunk_series_by_venue[
                game.venue.venue_id
            ]

    return series_by_instrument, batches_fetched


def _dry_run_result(
    scope: FieldJobScope,
    targets: Sequence[OpenMeteoNflForecastTarget],
    events: list[dict[str, object]] | None,
) -> OpenMeteoNflForecastRunResult:
    emit_window_plan_event(
        WindowEventTarget(logger, scope, events, client=CLIENT_OPEN_METEO_NFL_FORECAST),
        "open_meteo_nfl_forecast_dry_run",
        target_instruments=[t.instrument_id for t in targets],
    )
    return OpenMeteoNflForecastRunResult(
        targets_discovered=len(targets),
        games_ingested=(),
        games_unavailable=(),
        games_future_skipped=(),
        games_not_played_skipped=(),
        unmapped_venues=(),
        batches_fetched=0,
        observations_written=0,
        dry_run=True,
    )


def _default_ports() -> OpenMeteoNflForecastPorts:
    return OpenMeteoNflForecastPorts(
        get_json=bounded_json_get,
        fetch_forecast_batch=fetch_open_meteo_forecast_batch,
        now=_utc_now,
    )


def _emit_done_event(
    scope: FieldJobScope,
    result: OpenMeteoNflForecastRunResult,
    events: list[dict[str, object]] | None,
) -> None:
    emit_window_done_event(
        WindowEventTarget(logger, scope, events, client=CLIENT_OPEN_METEO_NFL_FORECAST),
        "open_meteo_nfl_forecast_job_done",
        targets=result.targets_discovered,
        extra_fields={
            "games_ingested": len(result.games_ingested),
            "games_unavailable": len(result.games_unavailable),
            "games_future_skipped": len(result.games_future_skipped),
            "games_not_played_skipped": len(result.games_not_played_skipped),
            "unmapped_venues": len(result.unmapped_venues),
            "batches_fetched": result.batches_fetched,
        },
        observations_written=result.observations_written,
    )


def _write_ready_games(
    ready_games: Sequence[_ReadyForecastGame],
    series_by_instrument: dict[str, OpenMeteoHourlyForecastSeries],
    scope: FieldJobScope,
) -> tuple[list[str], list[str], int]:
    ingested: list[str] = []
    unavailable: list[str] = []
    total_obs = 0
    stamp_policy = FieldSeriesStampPolicy(
        client=CLIENT_OPEN_METEO_NFL_FORECAST,
        mark_empty_unavailable=True,
    )

    for ready in ready_games:
        series = series_by_instrument[ready.target.instrument_id]
        obs_by_field = build_nfl_forecast_observations(
            kickoff_utc=ready.espn_game.kickoff_utc,
            series=series,
        )
        stamp_result = write_and_stamp_field_series(
            scope,
            instrument_id=ready.target.instrument_id,
            field_names=OPEN_METEO_NFL_FORECAST_FIELD_NAMES,
            observations_by_field=obs_by_field,
            policy=stamp_policy,
        )
        total_obs += stamp_result.observations_written
        if stamp_result.has_any_series:
            ingested.append(ready.target.instrument_id)
        else:
            unavailable.append(ready.target.instrument_id)
    return ingested, unavailable, total_obs


def run_open_meteo_nfl_forecast_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: OpenMeteoNflForecastPorts | None = None,
) -> OpenMeteoNflForecastRunResult:
    """Ingest PIT pre-kickoff Open-Meteo Previous Runs NFL weather forecasts over ``scope``."""
    resolved_ports = ports or _default_ports()
    get_json = memoized_json_get(resolved_ports.get_json)
    targets = _discover_targets(scope.instruments, (scope.start, scope.end), get_json)
    if dry_run:
        return _dry_run_result(scope, targets, events)

    register_definitions(scope.catalog, list(open_meteo_nfl_forecast_field_definitions()))
    if not targets:
        empty_result = OpenMeteoNflForecastRunResult(
            targets_discovered=0,
            games_ingested=(),
            games_unavailable=(),
            games_future_skipped=(),
            games_not_played_skipped=(),
            unmapped_venues=(),
            batches_fetched=0,
            observations_written=0,
            dry_run=False,
        )
        _emit_done_event(scope, empty_result, events)
        return empty_result

    by_event, not_played_ids = _fetch_target_scoreboards(targets, get_json)
    now_utc = resolved_ports.now()
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    ready_games: list[_ReadyForecastGame] = []
    future_skipped: list[str] = []
    not_played_skipped: list[str] = []
    unmapped_venues: list[str] = []

    for target in targets:
        if target.espn_event_id in not_played_ids:
            not_played_skipped.append(target.instrument_id)
            continue
        espn_game = by_event[target.espn_event_id]
        obs_ts = compute_forecast_observation_ts(espn_game.kickoff_utc)
        if now_utc < obs_ts:
            future_skipped.append(target.instrument_id)
            continue
        venue_meta = _resolve_venue_or_record(espn_game.venue_id, unmapped_venues)
        if venue_meta is None:
            continue
        ready_games.append(
            _ReadyForecastGame(
                target=target,
                espn_game=espn_game,
                venue=venue_meta,
                target_hour_utc=floor_utc_hour(espn_game.kickoff_utc),
            )
        )

    series_by_instrument, batches_fetched = _fetch_batches_for_games(
        ready_games, resolved_ports.fetch_forecast_batch
    )
    ingested, unavailable, total_obs = _write_ready_games(ready_games, series_by_instrument, scope)

    result = OpenMeteoNflForecastRunResult(
        targets_discovered=len(targets),
        games_ingested=tuple(ingested),
        games_unavailable=tuple(unavailable),
        games_future_skipped=tuple(future_skipped),
        games_not_played_skipped=tuple(not_played_skipped),
        unmapped_venues=tuple(unmapped_venues),
        batches_fetched=batches_fetched,
        observations_written=total_obs,
        dry_run=False,
    )
    _emit_done_event(scope, result, events)
    if unmapped_venues:
        raise EspnNflVenueError(
            f"{len(unmapped_venues)} NFL venue id(s) missing from static table: {unmapped_venues}"
        )
    return result


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``open_meteo_nfl_forecast``."""
    scope = windowed_job_scope(
        CLIENT_OPEN_METEO_NFL_FORECAST,
        request,
        ctx,
        write_mode=ctx.write_mode,
    )
    result = run_open_meteo_nfl_forecast_job(
        scope=scope,
        dry_run=ctx.dry_run,
        events=ctx.events,
    )
    if result.dry_run:
        return IngestionOutcome(
            client=CLIENT_OPEN_METEO_NFL_FORECAST,
            field_names=OPEN_METEO_NFL_FORECAST_FIELD_NAMES,
            instruments_ingested=(),
            observations_written=0,
        )
    all_targets = tuple(sorted(set(result.games_ingested) | set(result.games_unavailable)))
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_OPEN_METEO_NFL_FORECAST,
        field_names=OPEN_METEO_NFL_FORECAST_FIELD_NAMES,
        instruments=all_targets,
    )
