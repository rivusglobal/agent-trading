"""FieldStore ingestion job for zero-spend ESPN NBA pre-tipoff schedule fatigue fields.

Request vocabulary (``RequestKey.SOURCE_OWNED``, ``owned_scope=("nba",)``):
- Empty ``instruments`` or ``("nba",)``: discovers NBA games over ``[start, end]`` via the
  Polymarket Gamma + ESPN scoreboard join and writes under ``polymarket_sports:nba-<slug>``.
- Explicit NBA game IDs: ``polymarket_sports:nba-<away>-<home>-<YYYY-MM-DD>`` (or bare
  ``nba-<away>-<home>-<YYYY-MM-DD>``) -> writes under ``polymarket_sports:<slug>``.
- Non-NBA instruments fail loudly with :class:`SourceCannotServeInstrumentError`.

Zero bogus ``instrument_id="nba"`` UNAVAILABLE rows are ever written (``lists_own_instruments=True``
and empty/0-game windows write nothing).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import cast

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NBA_SCHEDULE_FATIGUE,
    ESPN_NBA_SCHEDULE_FATIGUE_CLI_NAME,
    ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES,
    ESPN_NBA_SCHEDULE_FATIGUE_LOOKBACK_DAYS,
)
from rivus.adapters.espn.errors import EspnNbaScheduleFatigueError
from rivus.adapters.espn.market_data.constant import ESPN_NBA_SCOREBOARD_URL
from rivus.adapters.espn.nba_schedule_fatigue import (
    NbaScheduleGame,
    compute_nba_game_schedule_fatigue,
    fatigue_field_observations,
    has_unsettled_prior_game,
    parse_schedule_game,
)
from rivus.adapters.espn.nba_schedule_fatigue_source import nba_schedule_fatigue_field_definitions
from rivus.adapters.espn.nba_scoreboard import games_and_skips_from_espn_scoreboard
from rivus.adapters.espn.types import EspnScoreboard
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
from rivus.core.market_data.constant import (
    NBA_TRICODES,
    SCOREBOARD_EVENT_NOT_PLAYED_REASON,
    SCOREBOARD_EVENT_UNPARSEABLE_REASON,
)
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
from rivus.core.prediction_markets.game_market.nba_slug import parse_game_slug

logger = logging.getLogger(__name__)

_LEAGUE_CODE = "nba"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class EspnNbaScheduleFatiguePorts:
    """Injectable network and clock boundaries for deterministic testing."""

    get_json: JsonGet = bounded_json_get
    now: Callable[[], datetime] = _utc_now


@dataclass(frozen=True)
class NbaFatigueTarget:
    """One resolved Polymarket/ESPN NBA game ready for schedule fatigue computation."""

    instrument_id: str
    slug: str
    espn_event_id: str
    slug_away_tricode: str
    slug_home_tricode: str


@dataclass(frozen=True)
class EspnNbaScheduleFatigueRunResult:
    """Structured outcome of one :func:`run_espn_nba_schedule_fatigue_job` execution."""

    targets_discovered: int
    games_ingested: tuple[str, ...]
    games_future_skipped: tuple[str, ...]
    games_not_played_skipped: tuple[str, ...]
    observations_written: int
    dry_run: bool


def _parse_and_validate_nba_slug(raw_id: str) -> tuple[str, str, str]:
    """Return ``(bare_slug, away_tricode, home_tricode)`` or raise on unsupported instruments."""
    bare = raw_id.removeprefix(SPORTS_PREFIX)
    try:
        away, home, raw_day = parse_game_slug(bare)
        date.fromisoformat(raw_day)
    except ValueError as exc:
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_NBA_SCHEDULE_FATIGUE,
            raw_id,
            f"{CLIENT_ESPN_NBA_SCHEDULE_FATIGUE} scope is strictly NBA; {exc}",
        ) from exc
    if away not in NBA_TRICODES or home not in NBA_TRICODES or away == home:
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_NBA_SCHEDULE_FATIGUE,
            raw_id,
            f"{CLIENT_ESPN_NBA_SCHEDULE_FATIGUE} requires two distinct canonical NBA team codes, "
            f"got away={away!r}, home={home!r}",
        )
    return bare, away, home


def _classify_requests(instruments: Sequence[str]) -> tuple[bool, list[str]]:
    """Return ``(discover_all, explicit_bare_slugs)``; refuse any non-NBA instrument."""
    if not instruments:
        return True, []
    discover_all = False
    slugs: list[str] = []
    for raw_id in sorted(set(instruments)):
        if raw_id == _LEAGUE_CODE:
            discover_all = True
            continue
        bare, _, _ = _parse_and_validate_nba_slug(raw_id)
        slugs.append(bare)
    return discover_all, slugs


def _is_canonical_nba_slug(slug: str) -> bool:
    parts = slug.split("-")
    if len(parts) != 6 or parts[0] != _LEAGUE_CODE:
        return False
    away = parts[1].upper()
    home = parts[2].upper()
    return away in NBA_TRICODES and home in NBA_TRICODES and away != home


def _fetch_scoreboard_games_for_day(
    day: date, get_json: JsonGet
) -> tuple[list[NbaScheduleGame], set[str]]:
    """Fetch and strictly parse one ET day's ESPN NBA scoreboard via ``nba_scoreboard``."""
    et_date = day.isoformat()
    payload = get_json(ESPN_NBA_SCOREBOARD_URL, {"dates": day.strftime("%Y%m%d")})
    if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
        raise EspnNbaScheduleFatigueError(
            f"ESPN NBA scoreboard payload for {et_date} is missing an 'events' array"
        )
    feed_games, skips = games_and_skips_from_espn_scoreboard(cast(EspnScoreboard, payload), et_date)
    unparseable = [s for s in skips if s.reason == SCOREBOARD_EVENT_UNPARSEABLE_REASON]
    if unparseable:
        raise EspnNbaScheduleFatigueError(
            f"ESPN NBA scoreboard for {et_date} had {len(unparseable)} unparseable event(s); "
            "refusing to compute incomplete schedule fatigue"
        )
    not_played = {
        s.event_id
        for s in skips
        if s.reason == SCOREBOARD_EVENT_NOT_PLAYED_REASON and s.event_id is not None
    }
    return [parse_schedule_game(game) for game in feed_games], not_played


def _discover_targets(
    instruments: Sequence[str],
    window: tuple[date, date],
    get_json: JsonGet,
) -> tuple[tuple[NbaFatigueTarget, ...], tuple[date, date]]:
    start, end = window
    if end < start:
        raise ValueError(
            f"{ESPN_NBA_SCHEDULE_FATIGUE_CLI_NAME} window end {end.isoformat()} precedes "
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
            slug for slug in sorted(matched_by_slug) if _is_canonical_nba_slug(slug)
        ]
        chosen_slugs = sorted(set(discovered_slugs) | set(explicit_slugs))
    else:
        chosen_slugs = sorted(set(explicit_slugs))

    targets: list[NbaFatigueTarget] = []
    for slug in chosen_slugs:
        matched = matched_by_slug.get(slug)
        if matched is None:
            raise SourceCannotServeInstrumentError(
                CLIENT_ESPN_NBA_SCHEDULE_FATIGUE,
                f"{SPORTS_PREFIX}{slug}",
                f"no matched ESPN/Polymarket NBA game for slug {slug!r}",
            )
        away, home, _ = parse_game_slug(slug)
        targets.append(
            NbaFatigueTarget(
                instrument_id=f"{SPORTS_PREFIX}{slug}",
                slug=slug,
                espn_event_id=matched.espn_event_id,
                slug_away_tricode=away,
                slug_home_tricode=home,
            )
        )
    return tuple(targets), (query_start, query_end)


def _load_schedule_history(
    targets: Sequence[NbaFatigueTarget],
    query_window: tuple[date, date],
    get_json: JsonGet,
) -> tuple[dict[str, NbaScheduleGame], tuple[NbaScheduleGame, ...], frozenset[str]]:
    """Fetch and parse target-window plus 7-day lookback ESPN NBA scoreboards."""
    query_start, query_end = query_window
    pad = timedelta(days=1)
    lookback = timedelta(days=ESPN_NBA_SCHEDULE_FATIGUE_LOOKBACK_DAYS)
    # join_league_window already fetched [query_start - 1d, query_end + 1d] into the memo cache;
    # extend backwards by the exact 7-day rest-cap lookback so every target has full history.
    first_day = query_start - pad - lookback
    last_day = query_end + pad

    by_event: dict[str, NbaScheduleGame] = {}
    not_played_ids: set[str] = set()
    day = first_day
    while day <= last_day:
        day_games, day_not_played = _fetch_scoreboard_games_for_day(day, get_json)
        for game in day_games:
            by_event[game.espn_event_id] = game
        not_played_ids.update(day_not_played)
        day += timedelta(days=1)

    # Verify every played target exists in the parsed scoreboard and its orientation matches.
    for target in targets:
        if target.espn_event_id in not_played_ids:
            continue
        espn_game = by_event.get(target.espn_event_id)
        if espn_game is None:
            raise EspnNbaScheduleFatigueError(
                f"ESPN scoreboard event {target.espn_event_id} missing for matched target "
                f"{target.instrument_id!r}"
            )
        if (
            espn_game.home_tricode != target.slug_home_tricode
            or espn_game.away_tricode != target.slug_away_tricode
        ):
            raise EspnNbaScheduleFatigueError(
                f"home/away orientation mismatch for {target.instrument_id!r}: "
                f"slug has away={target.slug_away_tricode}, home={target.slug_home_tricode} "
                f"but ESPN event {target.espn_event_id} has "
                f"away={espn_game.away_tricode}, home={espn_game.home_tricode}"
            )

    all_games = tuple(by_event.values())
    return by_event, all_games, frozenset(not_played_ids)


def _dry_run_result(
    scope: FieldJobScope,
    targets: Sequence[NbaFatigueTarget],
    events: list[dict[str, object]] | None,
) -> EspnNbaScheduleFatigueRunResult:
    emit_window_plan_event(
        WindowEventTarget(logger, scope, events, client=CLIENT_ESPN_NBA_SCHEDULE_FATIGUE),
        "espn_nba_schedule_fatigue_dry_run",
        target_instruments=[t.instrument_id for t in targets],
    )
    return EspnNbaScheduleFatigueRunResult(
        targets_discovered=len(targets),
        games_ingested=(),
        games_future_skipped=(),
        games_not_played_skipped=(),
        observations_written=0,
        dry_run=True,
    )


def _emit_job_done(
    scope: FieldJobScope,
    result: EspnNbaScheduleFatigueRunResult,
    events: list[dict[str, object]] | None,
) -> EspnNbaScheduleFatigueRunResult:
    emit_window_done_event(
        WindowEventTarget(logger, scope, events, client=CLIENT_ESPN_NBA_SCHEDULE_FATIGUE),
        "espn_nba_schedule_fatigue_job_done",
        targets=result.targets_discovered,
        extra_fields={
            "games_ingested": len(result.games_ingested),
            "games_future_skipped": len(result.games_future_skipped),
            "games_not_played_skipped": len(result.games_not_played_skipped),
        },
        observations_written=result.observations_written,
    )
    return result


def _default_ports() -> EspnNbaScheduleFatiguePorts:
    return EspnNbaScheduleFatiguePorts(
        get_json=bounded_json_get,
        now=_utc_now,
    )


def run_espn_nba_schedule_fatigue_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: EspnNbaScheduleFatiguePorts | None = None,
) -> EspnNbaScheduleFatigueRunResult:
    """Ingest pre-tipoff ESPN NBA schedule fatigue fields over ``scope``."""
    resolved_ports = ports or _default_ports()
    get_json = memoized_json_get(resolved_ports.get_json)
    targets, query_window = _discover_targets(scope.instruments, (scope.start, scope.end), get_json)
    if dry_run:
        return _dry_run_result(scope, targets, events)

    register_definitions(scope.catalog, list(nba_schedule_fatigue_field_definitions()))
    if not targets:
        return _emit_job_done(
            scope,
            EspnNbaScheduleFatigueRunResult(
                targets_discovered=0,
                games_ingested=(),
                games_future_skipped=(),
                games_not_played_skipped=(),
                observations_written=0,
                dry_run=False,
            ),
            events,
        )

    by_event, all_games, not_played_ids = _load_schedule_history(targets, query_window, get_json)
    league = league_spec(_LEAGUE_CODE)
    now_utc = resolved_ports.now()

    ingested: list[str] = []
    future_skipped: list[str] = []
    not_played_skipped: list[str] = []
    total_obs = 0

    for target in targets:
        if target.espn_event_id in not_played_ids:
            not_played_skipped.append(target.instrument_id)
            continue
        espn_game = by_event[target.espn_event_id]
        obs_ts = espn_game.tipoff_utc - league.pre_game_window
        if now_utc < obs_ts:
            future_skipped.append(target.instrument_id)
            continue
        if has_unsettled_prior_game(
            espn_game.home_tricode,
            target_et_date=espn_game.et_date,
            target_tipoff_utc=espn_game.tipoff_utc,
            schedule_games=all_games,
        ) or has_unsettled_prior_game(
            espn_game.away_tricode,
            target_et_date=espn_game.et_date,
            target_tipoff_utc=espn_game.tipoff_utc,
            schedule_games=all_games,
        ):
            future_skipped.append(target.instrument_id)
            continue

        fatigue = compute_nba_game_schedule_fatigue(
            espn_game,
            observation_ts=obs_ts,
            schedule_games=all_games,
        )
        obs_by_field = fatigue_field_observations(fatigue)
        total_obs += write_and_stamp_field_series(
            scope,
            instrument_id=target.instrument_id,
            field_names=ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES,
            observations_by_field=obs_by_field,
            policy=FieldSeriesStampPolicy(client=CLIENT_ESPN_NBA_SCHEDULE_FATIGUE),
        ).observations_written
        ingested.append(target.instrument_id)

    return _emit_job_done(
        scope,
        EspnNbaScheduleFatigueRunResult(
            targets_discovered=len(targets),
            games_ingested=tuple(ingested),
            games_future_skipped=tuple(future_skipped),
            games_not_played_skipped=tuple(not_played_skipped),
            observations_written=total_obs,
            dry_run=False,
        ),
        events,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``espn_nba_schedule_fatigue``."""
    scope = windowed_job_scope(
        CLIENT_ESPN_NBA_SCHEDULE_FATIGUE,
        request,
        ctx,
        write_mode=ctx.write_mode,
    )
    result = run_espn_nba_schedule_fatigue_job(
        scope=scope,
        dry_run=ctx.dry_run,
        events=ctx.events,
    )
    if result.dry_run:
        return IngestionOutcome(
            client=CLIENT_ESPN_NBA_SCHEDULE_FATIGUE,
            field_names=ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES,
            instruments_ingested=(),
            observations_written=0,
        )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_ESPN_NBA_SCHEDULE_FATIGUE,
        field_names=ESPN_NBA_SCHEDULE_FATIGUE_FIELD_NAMES,
        instruments=result.games_ingested,
    )
