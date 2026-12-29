"""FieldStore ingestion job for ESPN NFL pre-kickoff schedule fatigue and venue metadata."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NFL_SCHEDULE_FATIGUE,
    ESPN_NFL_SCHEDULE_FATIGUE_CLI_NAME,
    ESPN_NFL_SCHEDULE_FATIGUE_FIELD_NAMES,
    ESPN_NFL_SCHEDULE_FATIGUE_LOOKBACK_DAYS,
)
from rivus.adapters.espn.errors import EspnNflScheduleFatigueError, EspnNflVenueError
from rivus.adapters.espn.nfl_schedule_fatigue import (
    compute_nfl_game_schedule_fatigue,
    has_unsettled_prior_nfl_game,
    nfl_fatigue_field_observations,
)
from rivus.adapters.espn.nfl_schedule_fatigue_source import (
    nfl_schedule_fatigue_field_definitions,
)
from rivus.adapters.espn.nfl_scoreboard import NflScheduleGame, fetch_nfl_scoreboard_day
from rivus.adapters.espn.nfl_venue_table import NflVenueMetadata, lookup_nfl_venue
from rivus.adapters.kalshi.market_data.constant import POLYMARKET_NFL_TEAM_CODES
from rivus.adapters.kalshi.market_data.sports_matcher import parse_polymarket_nfl_slug
from rivus.adapters.local.field_job_events import (
    WindowEventTarget,
    emit_window_done_event,
    emit_window_plan_event,
)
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
class NflFatigueTarget:
    """One Polymarket NFL game-market instrument joined to an ESPN NFL scoreboard event."""

    instrument_id: str
    slug: str
    espn_event_id: str
    slug_away_team: str
    slug_home_team: str


@dataclass(frozen=True)
class EspnNflScheduleFatigueRunResult:
    """Structured outcome of an ESPN NFL schedule fatigue ingestion run."""

    targets_discovered: int
    games_ingested: tuple[str, ...]
    games_future_skipped: tuple[str, ...]
    games_not_played_skipped: tuple[str, ...]
    unmapped_venues: tuple[str, ...]
    observations_written: int
    dry_run: bool


@dataclass(frozen=True)
class EspnNflScheduleFatiguePorts:
    """Injectable boundaries for deterministic fixture testing without live network calls."""

    get_json: JsonGet
    now: Callable[[], datetime]


def _parse_and_validate_nfl_slug(raw_id: str) -> tuple[str, str, str]:
    bare = raw_id.removeprefix(SPORTS_PREFIX)
    try:
        parsed = parse_polymarket_nfl_slug(bare)
    except ValueError as exc:
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_NFL_SCHEDULE_FATIGUE,
            raw_id,
            f"{CLIENT_ESPN_NFL_SCHEDULE_FATIGUE} scope is strictly NFL; {exc}",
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
) -> tuple[tuple[NflFatigueTarget, ...], tuple[date, date]]:
    start, end = window
    if end < start:
        raise ValueError(
            f"{ESPN_NFL_SCHEDULE_FATIGUE_CLI_NAME} window end {end.isoformat()} precedes "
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
            raise EspnNflScheduleFatigueError(
                f"Explicit NFL game instruments could not be joined to ESPN: {missing}"
            )
        discovered_slugs = list(explicit_slugs)

    targets: list[NflFatigueTarget] = []
    for slug in discovered_slugs:
        match = matched_by_slug[slug]
        _, away_code, home_code = _parse_and_validate_nfl_slug(slug)
        targets.append(
            NflFatigueTarget(
                instrument_id=f"{SPORTS_PREFIX}{slug}",
                slug=slug,
                espn_event_id=match.espn_event_id,
                slug_away_team=away_code,
                slug_home_team=home_code,
            )
        )
    return tuple(targets), (query_start, query_end)


def _fetch_schedule_window(
    targets: Sequence[NflFatigueTarget],
    query_window: tuple[date, date],
    get_json: JsonGet,
) -> tuple[dict[str, NflScheduleGame], tuple[NflScheduleGame, ...], frozenset[str]]:
    if not targets:
        return {}, (), frozenset()

    target_days = [slug_day(t.slug) for t in targets]
    sched_start = min(
        min(target_days) - timedelta(days=ESPN_NFL_SCHEDULE_FATIGUE_LOOKBACK_DAYS),
        query_window[0] - timedelta(days=ESPN_NFL_SCHEDULE_FATIGUE_LOOKBACK_DAYS),
    )
    sched_end = max(max(target_days) + timedelta(days=1), query_window[1])

    by_event: dict[str, NflScheduleGame] = {}
    not_played_ids: set[str] = set()
    day = sched_start
    while day <= sched_end:
        day_games, day_not_played = fetch_nfl_scoreboard_day(day, get_json)
        not_played_ids.update(day_not_played)
        for game in day_games:
            by_event[game.espn_event_id] = game
        day += timedelta(days=1)

    for target in targets:
        if target.espn_event_id in not_played_ids:
            continue
        espn_game = by_event.get(target.espn_event_id)
        if espn_game is None:
            raise EspnNflScheduleFatigueError(
                f"Joined ESPN NFL event {target.espn_event_id!r} for {target.instrument_id!r} "
                f"was absent from ESPN scoreboard window {sched_start}..{sched_end}"
            )
        if (
            espn_game.away_team_code != target.slug_away_team
            or espn_game.home_team_code != target.slug_home_team
        ):
            raise EspnNflScheduleFatigueError(
                f"home/away orientation mismatch for {target.instrument_id!r}: "
                f"slug has away={target.slug_away_team}, home={target.slug_home_team} "
                f"but ESPN event {target.espn_event_id} has "
                f"away={espn_game.away_team_code}, home={espn_game.home_team_code}"
            )

    return by_event, tuple(by_event.values()), frozenset(not_played_ids)


def _dry_run_result(
    scope: FieldJobScope,
    targets: Sequence[NflFatigueTarget],
    events: list[dict[str, object]] | None,
) -> EspnNflScheduleFatigueRunResult:
    emit_window_plan_event(
        WindowEventTarget(logger, scope, events, client=CLIENT_ESPN_NFL_SCHEDULE_FATIGUE),
        "espn_nfl_schedule_fatigue_dry_run",
        target_instruments=[t.instrument_id for t in targets],
    )
    return EspnNflScheduleFatigueRunResult(
        targets_discovered=len(targets),
        games_ingested=(),
        games_future_skipped=(),
        games_not_played_skipped=(),
        unmapped_venues=(),
        observations_written=0,
        dry_run=True,
    )


def _emit_job_done(
    scope: FieldJobScope,
    result: EspnNflScheduleFatigueRunResult,
    events: list[dict[str, object]] | None,
) -> EspnNflScheduleFatigueRunResult:
    emit_window_done_event(
        WindowEventTarget(logger, scope, events, client=CLIENT_ESPN_NFL_SCHEDULE_FATIGUE),
        "espn_nfl_schedule_fatigue_job_done",
        targets=result.targets_discovered,
        extra_fields={
            "games_ingested": len(result.games_ingested),
            "games_future_skipped": len(result.games_future_skipped),
            "games_not_played_skipped": len(result.games_not_played_skipped),
            "unmapped_venues": len(result.unmapped_venues),
        },
        observations_written=result.observations_written,
    )
    return result


def _default_ports() -> EspnNflScheduleFatiguePorts:
    return EspnNflScheduleFatiguePorts(
        get_json=bounded_json_get,
        now=_utc_now,
    )


def _resolve_venue_or_record(
    venue_id: str | None,
    unmapped: list[str],
) -> NflVenueMetadata | None:
    try:
        return lookup_nfl_venue(venue_id)
    except EspnNflVenueError:
        unmapped.append(str(venue_id))
        return None


def run_espn_nfl_schedule_fatigue_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: EspnNflScheduleFatiguePorts | None = None,
) -> EspnNflScheduleFatigueRunResult:
    """Ingest pre-kickoff ESPN NFL schedule fatigue and venue fields over ``scope``."""
    resolved_ports = ports or _default_ports()
    get_json = memoized_json_get(resolved_ports.get_json)
    targets, query_window = _discover_targets(scope.instruments, (scope.start, scope.end), get_json)
    if dry_run:
        return _dry_run_result(scope, targets, events)

    register_definitions(scope.catalog, list(nfl_schedule_fatigue_field_definitions()))
    if not targets:
        return _emit_job_done(
            scope,
            EspnNflScheduleFatigueRunResult(
                targets_discovered=0,
                games_ingested=(),
                games_future_skipped=(),
                games_not_played_skipped=(),
                unmapped_venues=(),
                observations_written=0,
                dry_run=False,
            ),
            events,
        )

    league = league_spec(_LEAGUE_CODE)
    by_event, all_games, not_played_ids = _fetch_schedule_window(targets, query_window, get_json)
    now_utc = resolved_ports.now()
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)

    ingested: list[str] = []
    future_skipped: list[str] = []
    not_played_skipped: list[str] = []
    unmapped_venues: list[str] = []
    total_obs = 0

    for target in targets:
        if target.espn_event_id in not_played_ids:
            not_played_skipped.append(target.instrument_id)
            continue
        espn_game = by_event[target.espn_event_id]
        obs_ts = espn_game.kickoff_utc - league.pre_game_window
        if now_utc < obs_ts:
            future_skipped.append(target.instrument_id)
            continue
        if has_unsettled_prior_nfl_game(
            espn_game.home_team_code,
            target_et_date=espn_game.et_date,
            target_kickoff_utc=espn_game.kickoff_utc,
            schedule_games=all_games,
        ) or has_unsettled_prior_nfl_game(
            espn_game.away_team_code,
            target_et_date=espn_game.et_date,
            target_kickoff_utc=espn_game.kickoff_utc,
            schedule_games=all_games,
        ):
            future_skipped.append(target.instrument_id)
            continue

        venue_meta = _resolve_venue_or_record(espn_game.venue_id, unmapped_venues)
        if venue_meta is None:
            continue

        fatigue = compute_nfl_game_schedule_fatigue(
            espn_game,
            observation_ts=obs_ts,
            schedule_games=all_games,
            venue_metadata=venue_meta,
        )
        obs_by_field = nfl_fatigue_field_observations(fatigue)
        total_obs += write_and_stamp_field_series(
            scope,
            instrument_id=target.instrument_id,
            field_names=ESPN_NFL_SCHEDULE_FATIGUE_FIELD_NAMES,
            observations_by_field=obs_by_field,
            policy=FieldSeriesStampPolicy(client=CLIENT_ESPN_NFL_SCHEDULE_FATIGUE),
        ).observations_written
        ingested.append(target.instrument_id)

    result = EspnNflScheduleFatigueRunResult(
        targets_discovered=len(targets),
        games_ingested=tuple(ingested),
        games_future_skipped=tuple(future_skipped),
        games_not_played_skipped=tuple(not_played_skipped),
        unmapped_venues=tuple(unmapped_venues),
        observations_written=total_obs,
        dry_run=False,
    )
    _emit_job_done(scope, result, events)
    if unmapped_venues:
        raise EspnNflVenueError(
            f"{len(unmapped_venues)} NFL venue id(s) missing from static table: {unmapped_venues}"
        )
    return result


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``espn_nfl_schedule_fatigue``."""
    scope = windowed_job_scope(
        CLIENT_ESPN_NFL_SCHEDULE_FATIGUE,
        request,
        ctx,
        write_mode=ctx.write_mode,
    )
    result = run_espn_nfl_schedule_fatigue_job(
        scope=scope,
        dry_run=ctx.dry_run,
        events=ctx.events,
    )
    if result.dry_run:
        return IngestionOutcome(
            client=CLIENT_ESPN_NFL_SCHEDULE_FATIGUE,
            field_names=ESPN_NFL_SCHEDULE_FATIGUE_FIELD_NAMES,
            instruments_ingested=(),
            observations_written=0,
        )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_ESPN_NFL_SCHEDULE_FATIGUE,
        field_names=ESPN_NFL_SCHEDULE_FATIGUE_FIELD_NAMES,
        instruments=result.games_ingested,
    )
