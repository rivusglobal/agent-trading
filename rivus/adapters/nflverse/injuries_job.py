"""FieldStore ingestion job for nflverse weekly pre-kickoff NFL injury aggregates."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from rivus.adapters.espn.nfl_scoreboard import NflScheduleGame, fetch_nfl_scoreboard_day
from rivus.adapters.kalshi.market_data.constant import POLYMARKET_NFL_TEAM_CODES
from rivus.adapters.kalshi.market_data.sports_matcher import parse_polymarket_nfl_slug
from rivus.adapters.local.field_job_events import (
    WindowEventTarget,
    emit_window_done_event,
    emit_window_plan_event,
)
from rivus.adapters.nflverse.constant import (
    CLIENT_NFLVERSE_INJURIES,
    NFLVERSE_INJURIES_CLI_NAME,
    NFLVERSE_INJURIES_CUTOFF_LEAD,
    NFLVERSE_INJURIES_FIELD_NAMES,
    NFLVERSE_INJURIES_LIVE_GAME_LOOKAHEAD_DAYS,
)
from rivus.adapters.nflverse.errors import NflverseInjuriesParseError
from rivus.adapters.nflverse.injuries_fetch import fetch_nflverse_injuries_csv
from rivus.adapters.nflverse.injuries_parser import (
    compute_nflverse_injury_observations,
    parse_nflverse_injuries_csv,
)
from rivus.adapters.nflverse.injuries_source import nflverse_injuries_field_definitions
from rivus.adapters.nflverse.types import NflverseInjuryRow, NflverseInjuryTarget
from rivus.adapters.polymarket.game_markets.bounded_json_get import bounded_json_get
from rivus.adapters.polymarket.game_markets.league_window_join import join_league_window
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import slug_day
from rivus.adapters.polymarket.instrument_prefix import SPORTS_PREFIX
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


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class NflverseInjuriesRunResult:
    """Structured outcome of one nflverse weekly injuries ingestion run."""

    targets_discovered: int
    games_ingested: tuple[str, ...]
    games_skipped_no_rows: tuple[str, ...]
    seasons_fetched: tuple[int, ...]
    observations_written: int
    dry_run: bool


@dataclass(frozen=True)
class NflverseInjuriesPorts:
    """Injectable boundaries for deterministic fixture testing without live network calls."""

    get_json: JsonGet
    fetch_season_csv: Callable[[int], str]
    now: Callable[[], datetime]


def _parse_and_validate_nfl_slug(raw_id: str) -> tuple[str, str, str]:
    bare = raw_id.removeprefix(SPORTS_PREFIX)
    try:
        parsed = parse_polymarket_nfl_slug(bare)
    except ValueError as exc:
        raise SourceCannotServeInstrumentError(
            CLIENT_NFLVERSE_INJURIES,
            raw_id,
            f"{CLIENT_NFLVERSE_INJURIES} scope is strictly NFL; {exc}",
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


def _resolve_discovered_slugs(
    *,
    discover_all: bool,
    explicit_slugs: Sequence[str],
    matched_slugs: set[str],
) -> list[str]:
    if discover_all:
        return [slug for slug in sorted(matched_slugs) if _is_canonical_nfl_slug(slug)]
    missing = [slug for slug in explicit_slugs if slug not in matched_slugs]
    if missing:
        raise NflverseInjuriesParseError(
            f"Explicit NFL game instruments could not be joined to ESPN: {missing}"
        )
    return list(explicit_slugs)


def _target_in_scope(
    game_info: NflScheduleGame,
    *,
    discover_all: bool,
    window: tuple[date, date],
    now_utc: datetime,
) -> bool:
    if not discover_all:
        return True
    start, end = window
    cutoff_ts = game_info.kickoff_utc - NFLVERSE_INJURIES_CUTOFF_LEAD
    in_backfill = start <= cutoff_ts.date() <= end
    in_live_capture = end >= now_utc.date() and now_utc < cutoff_ts
    return in_backfill or in_live_capture


def _discover_targets(
    instruments: Sequence[str],
    window: tuple[date, date],
    now_utc: datetime,
    get_json: JsonGet,
) -> tuple[NflverseInjuryTarget, ...]:
    start, end = window
    if end < start:
        raise ValueError(
            f"{NFLVERSE_INJURIES_CLI_NAME} window end {end.isoformat()} precedes "
            f"start {start.isoformat()}"
        )
    discover_all, explicit_slugs = _classify_requests(instruments)
    for slug in explicit_slugs:
        day = slug_day(slug)
        if not start <= day <= end + timedelta(days=NFLVERSE_INJURIES_LIVE_GAME_LOOKAHEAD_DAYS):
            raise ValueError(
                f"{SPORTS_PREFIX}{slug!r} date {day.isoformat()} is outside window "
                f"{start.isoformat()}..{end.isoformat()}"
            )

    today_utc = now_utc.date()
    league = league_spec(_LEAGUE_CODE)
    if discover_all:
        query_start = start
        query_end = (
            end + timedelta(days=NFLVERSE_INJURIES_LIVE_GAME_LOOKAHEAD_DAYS)
            if end >= today_utc
            else end
        )
    else:
        query_start = min(slug_day(s) for s in explicit_slugs)
        query_end = max(slug_day(s) for s in explicit_slugs)

    joined, _ = join_league_window(league, query_start, query_end, get_json)
    matched_by_slug = {m.slug: m for m in joined.matched}
    discovered_slugs = _resolve_discovered_slugs(
        discover_all=discover_all,
        explicit_slugs=explicit_slugs,
        matched_slugs=set(matched_by_slug),
    )
    if not discovered_slugs:
        return ()

    board_by_event: dict[str, NflScheduleGame] = {}
    board_dates = sorted(
        {
            slug_day(slug) + timedelta(days=offset)
            for slug in discovered_slugs
            for offset in (-1, 0, 1)
        }
    )
    for day in board_dates:
        day_games, _ = fetch_nfl_scoreboard_day(day, get_json)
        for game in day_games:
            board_by_event[game.espn_event_id] = game

    targets: list[NflverseInjuryTarget] = []
    for slug in discovered_slugs:
        match = matched_by_slug[slug]
        game_info = board_by_event.get(match.espn_event_id)
        if game_info is None or not _target_in_scope(
            game_info,
            discover_all=discover_all,
            window=(start, end),
            now_utc=now_utc,
        ):
            continue
        _, away_code, home_code = _parse_and_validate_nfl_slug(slug)
        targets.append(
            NflverseInjuryTarget(
                instrument_id=f"{SPORTS_PREFIX}{slug}",
                slug=slug,
                espn_event_id=match.espn_event_id,
                away_team=away_code.upper(),
                home_team=home_code.upper(),
                kickoff_utc=game_info.kickoff_utc,
                season_year=game_info.season_year,
                season_type=game_info.season_type,
                week=game_info.week,
            )
        )
    return tuple(targets)


def _dry_run_result(
    scope: FieldJobScope,
    targets: Sequence[NflverseInjuryTarget],
    events: list[dict[str, object]] | None,
) -> NflverseInjuriesRunResult:
    emit_window_plan_event(
        WindowEventTarget(logger, scope, events, client=CLIENT_NFLVERSE_INJURIES),
        "nflverse_injuries_dry_run",
        target_instruments=[t.instrument_id for t in targets],
    )
    return NflverseInjuriesRunResult(
        targets_discovered=len(targets),
        games_ingested=(),
        games_skipped_no_rows=(),
        seasons_fetched=(),
        observations_written=0,
        dry_run=True,
    )


def _emit_job_done(
    scope: FieldJobScope,
    result: NflverseInjuriesRunResult,
    events: list[dict[str, object]] | None,
) -> NflverseInjuriesRunResult:
    emit_window_done_event(
        WindowEventTarget(logger, scope, events, client=CLIENT_NFLVERSE_INJURIES),
        "nflverse_injuries_job_done",
        targets=result.targets_discovered,
        extra_fields={
            "games_ingested": len(result.games_ingested),
            "games_skipped_no_rows": len(result.games_skipped_no_rows),
            "seasons_fetched": len(result.seasons_fetched),
        },
        observations_written=result.observations_written,
    )
    return result


def _default_ports() -> NflverseInjuriesPorts:
    return NflverseInjuriesPorts(
        get_json=bounded_json_get,
        fetch_season_csv=fetch_nflverse_injuries_csv,
        now=_utc_now,
    )


def run_nflverse_injuries_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: NflverseInjuriesPorts | None = None,
) -> NflverseInjuriesRunResult:
    """Ingest PIT-safe nflverse weekly NFL injury report fields over ``scope``."""
    resolved_ports = ports or _default_ports()
    now_utc = resolved_ports.now()
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    get_json = memoized_json_get(resolved_ports.get_json)

    targets = _discover_targets(scope.instruments, (scope.start, scope.end), now_utc, get_json)
    if dry_run:
        return _dry_run_result(scope, targets, events)

    register_definitions(scope.catalog, list(nflverse_injuries_field_definitions()))
    if not targets:
        return _emit_job_done(
            scope,
            NflverseInjuriesRunResult(
                targets_discovered=0,
                games_ingested=(),
                games_skipped_no_rows=(),
                seasons_fetched=(),
                observations_written=0,
                dry_run=False,
            ),
            events,
        )

    seasons = sorted({t.season_year for t in targets if t.season_year is not None})
    rows_by_season: dict[int, tuple[NflverseInjuryRow, ...]] = {}
    for season in seasons:
        raw_csv = resolved_ports.fetch_season_csv(season)
        rows_by_season[season] = parse_nflverse_injuries_csv(raw_csv)

    ingested: list[str] = []
    skipped_no_rows: list[str] = []
    total_obs = 0

    for target in targets:
        if target.season_year is None:
            skipped_no_rows.append(target.instrument_id)
            continue
        season_rows = rows_by_season.get(target.season_year, ())
        obs_by_field = compute_nflverse_injury_observations(
            target,
            season_rows,
            observed_at=now_utc,
            cutoff_lead=NFLVERSE_INJURIES_CUTOFF_LEAD,
        )
        non_empty = sum(len(obs_by_field[name]) for name in NFLVERSE_INJURIES_FIELD_NAMES)
        if non_empty == 0:
            skipped_no_rows.append(target.instrument_id)
            continue

        total_obs += write_and_stamp_field_series(
            scope,
            instrument_id=target.instrument_id,
            field_names=NFLVERSE_INJURIES_FIELD_NAMES,
            observations_by_field=obs_by_field,
            policy=FieldSeriesStampPolicy(client=CLIENT_NFLVERSE_INJURIES),
        ).observations_written
        ingested.append(target.instrument_id)

    return _emit_job_done(
        scope,
        NflverseInjuriesRunResult(
            targets_discovered=len(targets),
            games_ingested=tuple(ingested),
            games_skipped_no_rows=tuple(skipped_no_rows),
            seasons_fetched=tuple(seasons),
            observations_written=total_obs,
            dry_run=False,
        ),
        events,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``nflverse_injuries``."""
    scope = windowed_job_scope(
        CLIENT_NFLVERSE_INJURIES,
        request,
        ctx,
        write_mode=ctx.write_mode,
    )
    result = run_nflverse_injuries_job(
        scope=scope,
        dry_run=ctx.dry_run,
        events=ctx.events,
    )
    if result.dry_run:
        return IngestionOutcome(
            client=CLIENT_NFLVERSE_INJURIES,
            field_names=NFLVERSE_INJURIES_FIELD_NAMES,
            instruments_ingested=(),
            observations_written=0,
        )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_NFLVERSE_INJURIES,
        field_names=NFLVERSE_INJURIES_FIELD_NAMES,
        instruments=result.games_ingested,
    )
