"""Backfill job for the ESPN NBA plus-minus fields.

Games come from the ESPN scoreboard alone (no market join, so seasons before any market exist)
and are written under ``polymarket_sports:nba-<away>-<home>-<ET date>``. Only FINAL games are
processed. Summaries share the ``espn/nba/summary/{slug}.json`` cache of the PBP features job.
Empty ``instruments`` or ``("nba",)`` means every game in the window.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import cast

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NBA_PLUS_MINUS,
    ESPN_NBA_AWAY_ON_COURT_PLUS_MINUS,
    ESPN_NBA_HOME_ON_COURT_PLUS_MINUS,
    ESPN_NBA_ON_COURT_PLUS_MINUS_FIELD_NAMES,
    ESPN_NBA_PLUS_MINUS_FIELD_NAMES,
    ESPN_NBA_PREV_STARTER_PLUS_MINUS_FIELD_NAMES,
    ESPN_NBA_SEASON_EARLIEST_START_MONTH,
)
from rivus.adapters.espn.errors import EspnNbaPlusMinusError
from rivus.adapters.espn.market_data.constant import ESPN_NBA_SCOREBOARD_URL
from rivus.adapters.espn.nba_pbp_features import (
    change_compressed_observations,
    parse_nba_pbp_features,
    summary_is_completed,
)
from rivus.adapters.espn.nba_pbp_features_job import (
    EspnNbaPbpFeaturesPorts,
    PoliteEspnSummaryFetcher,
    paced_espn_json_get,
)
from rivus.adapters.espn.nba_plus_minus import (
    NbaPlayedGame,
    parse_box_lines,
    previous_starter_plus_minus,
)
from rivus.adapters.espn.nba_plus_minus_source import nba_plus_minus_field_definitions
from rivus.adapters.espn.nba_schedule_fatigue import (
    NbaScheduleGame,
    is_counted_nba_game,
    parse_schedule_game,
)
from rivus.adapters.espn.nba_scoreboard import games_and_skips_from_espn_scoreboard
from rivus.adapters.espn.types import EspnScoreboard, EspnSummary
from rivus.adapters.local.field_job_events import (
    WindowEventTarget,
    emit_window_done_event,
    emit_window_plan_event,
)
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.instrument_prefix import SPORTS_PREFIX
from rivus.core.market_data.constant import SCOREBOARD_EVENT_UNPARSEABLE_REASON
from rivus.core.market_data.fields.field.types import FieldObservation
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
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameStatus
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_table import league_spec
from rivus.core.prediction_markets.game_market.nba_slug import game_slug

logger = logging.getLogger(__name__)

_LEAGUE_CODE = "nba"


@dataclass(frozen=True)
class NbaSeasonGame:
    """One counted scoreboard game, its ESPN season year and Polymarket-style slug."""

    game: NbaScheduleGame
    season: int
    slug: str


@dataclass(frozen=True)
class EspnNbaPlusMinusRunResult:
    """Structured outcome of one :func:`run_espn_nba_plus_minus_job` execution."""

    targets_discovered: int
    games_ingested: tuple[str, ...]
    games_without_play_times: tuple[str, ...]
    games_unsettled_prior_skipped: tuple[str, ...]
    games_not_final_skipped: tuple[str, ...]
    observations_written: int
    dry_run: bool


def _scoreboard_day(day: date, get_json: JsonGet) -> list[NbaSeasonGame]:
    et_date = day.isoformat()
    payload = get_json(ESPN_NBA_SCOREBOARD_URL, {"dates": day.strftime("%Y%m%d")})
    if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
        raise EspnNbaPlusMinusError(f"ESPN NBA scoreboard for {et_date} has no 'events' array")
    board = cast(EspnScoreboard, payload)
    feed_games, skips = games_and_skips_from_espn_scoreboard(board, et_date)
    if any(s.reason == SCOREBOARD_EVENT_UNPARSEABLE_REASON for s in skips):
        raise EspnNbaPlusMinusError(f"ESPN NBA scoreboard for {et_date} has unparseable events")
    seasons = {str(e["id"]): int(e["season"]["year"]) for e in board["events"]}
    games = [parse_schedule_game(feed_game) for feed_game in feed_games]
    return [
        NbaSeasonGame(
            game=game,
            season=seasons[game.espn_event_id],
            slug=game_slug(game.away_tricode, game.home_tricode, et_date),
        )
        for game in games
        if is_counted_nba_game(game)
    ]


def _scoreboard_range(first: date, last: date, get_json: JsonGet) -> list[NbaSeasonGame]:
    games: list[NbaSeasonGame] = []
    day = first
    while day <= last:
        games.extend(_scoreboard_day(day, get_json))
        day += timedelta(days=1)
    return games


def _discover_targets(scope: FieldJobScope, get_json: JsonGet) -> tuple[NbaSeasonGame, ...]:
    if scope.end < scope.start:
        raise ValueError(f"window end {scope.end} precedes start {scope.start}")
    games = _scoreboard_range(scope.start, scope.end, get_json)
    wanted = {i.removeprefix(SPORTS_PREFIX) for i in scope.instruments}
    if wanted and _LEAGUE_CODE not in wanted:
        unknown = sorted(wanted - {g.slug for g in games})
        if unknown:
            raise SourceCannotServeInstrumentError(
                CLIENT_ESPN_NBA_PLUS_MINUS,
                unknown[0],
                f"no ESPN NBA game {unknown[0]!r} between {scope.start} and {scope.end}",
            )
        games = [g for g in games if g.slug in wanted]
    return tuple(sorted(games, key=lambda g: (g.game.tipoff_utc, g.slug)))


class _Summaries:
    """Completed summaries and their box scores, each read at most once per run."""

    def __init__(self, ports: EspnNbaPbpFeaturesPorts) -> None:
        self._ports = ports
        self._fetch = (
            ports.fetch_summary
            or PoliteEspnSummaryFetcher(sleep=ports.sleep, monotonic=ports.monotonic).fetch
        )
        self._played: dict[str, NbaPlayedGame | None] = {}

    def summary(self, season_game: NbaSeasonGame) -> EspnSummary | None:
        event_id = season_game.game.espn_event_id
        cached = self._ports.load_cached_summary(season_game.slug, event_id)
        if cached is not None and summary_is_completed(cached):
            return cached
        fetched = self._fetch(event_id)
        if not summary_is_completed(fetched):
            return None
        self._ports.store_cached_summary(season_game.slug, fetched)
        return fetched

    def played(self, season_game: NbaSeasonGame) -> NbaPlayedGame | None:
        event_id = season_game.game.espn_event_id
        if event_id not in self._played:
            summary = self.summary(season_game)
            self._played[event_id] = (
                None
                if summary is None
                else NbaPlayedGame(
                    tipoff_utc=season_game.game.tipoff_utc,
                    lines=parse_box_lines(cast(Mapping[str, object], summary), season_game.slug),
                )
            )
        return self._played[event_id]


def _previous_starter_values(
    target: NbaSeasonGame,
    season_games: Sequence[NbaSeasonGame],
    summaries: _Summaries,
) -> dict[str, float] | None:
    """Both sides' pre-tipoff values, or None while a prior game of either team is unsettled."""
    cutoff = target.game.tipoff_utc - league_spec(_LEAGUE_CODE).pre_game_window
    prior = sorted(
        (g for g in season_games if g.season == target.season and g.game.tipoff_utc < cutoff),
        key=lambda g: g.game.tipoff_utc,
    )
    team_games: dict[str, list[NbaSeasonGame]] = {
        team: [g for g in prior if team in (g.game.home_tricode, g.game.away_tricode)]
        for team in (target.game.home_tricode, target.game.away_tricode)
    }
    for games in team_games.values():
        for g in games:
            if g.game.status is not NbaGameStatus.FINAL or summaries.played(g) is None:
                return None
    history = [
        played
        for g in prior
        if g.game.status is NbaGameStatus.FINAL and (played := summaries.played(g)) is not None
    ]
    values: dict[str, float] = {}
    for name, team in zip(ESPN_NBA_PREV_STARTER_PLUS_MINUS_FIELD_NAMES, team_games, strict=True):
        previous = summaries.played(team_games[team][-1]) if team_games[team] else None
        values[name] = (
            float("nan")
            if previous is None
            else previous_starter_plus_minus(team, previous_game=previous, season_games=history)
        )
    return values


def _on_court_observations(
    target: NbaSeasonGame, summary: EspnSummary
) -> dict[str, tuple[FieldObservation, ...]]:
    """Empty when ESPN recorded no wallclock on some play (nothing can be stamped)."""
    plays = summary.get("plays")
    if not plays or not all(play.get("wallclock") for play in plays):
        return {}
    snapshots = parse_nba_pbp_features(
        summary,
        expected_home_tricode=target.game.home_tricode,
        expected_away_tricode=target.game.away_tricode,
        game_label=target.slug,
    )
    return change_compressed_observations(
        ESPN_NBA_ON_COURT_PLUS_MINUS_FIELD_NAMES,
        [
            (
                s.timestamp,
                {
                    ESPN_NBA_HOME_ON_COURT_PLUS_MINUS: s.home_on_court_plus_minus,
                    ESPN_NBA_AWAY_ON_COURT_PLUS_MINUS: s.away_on_court_plus_minus,
                },
            )
            for s in snapshots
        ],
    )


def run_espn_nba_plus_minus_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: EspnNbaPbpFeaturesPorts | None = None,
) -> EspnNbaPlusMinusRunResult:
    """Backfill both plus-minus fields for the FINAL games of ``scope``."""
    resolved_ports = ports or EspnNbaPbpFeaturesPorts()
    get_json = memoized_json_get(
        paced_espn_json_get(
            resolved_ports.get_json,
            sleep=resolved_ports.sleep,
            monotonic=resolved_ports.monotonic,
        )
    )
    targets = _discover_targets(scope, get_json)
    target_ids = [SPORTS_PREFIX + t.slug for t in targets]
    ingested: list[str] = []
    without_play_times: list[str] = []
    unsettled: list[str] = []
    not_final: list[str] = []
    total_obs = 0
    event_target = WindowEventTarget(logger, scope, events, client=CLIENT_ESPN_NBA_PLUS_MINUS)

    if dry_run:
        emit_window_plan_event(
            event_target, "espn_nba_plus_minus_dry_run", target_instruments=target_ids
        )
    else:
        register_definitions(scope.catalog, list(nba_plus_minus_field_definitions()))

    season_games: list[NbaSeasonGame] = []
    if targets and not dry_run:
        first_season = min(t.season for t in targets)
        season_games = _scoreboard_range(
            date(first_season - 1, ESPN_NBA_SEASON_EARLIEST_START_MONTH, 1), scope.end, get_json
        )
    summaries = _Summaries(resolved_ports)

    pending = () if dry_run else zip(targets, target_ids, strict=True)
    for target, instrument_id in pending:
        summary = summaries.summary(target) if target.game.status is NbaGameStatus.FINAL else None
        if summary is None:
            not_final.append(instrument_id)
            continue
        observations = _on_court_observations(target, summary)
        if not observations:
            without_play_times.append(instrument_id)
        values = _previous_starter_values(target, season_games, summaries)
        if values is None:
            unsettled.append(instrument_id)
        else:
            stamp = target.game.tipoff_utc - league_spec(_LEAGUE_CODE).pre_game_window
            observations.update(
                {name: (FieldObservation(timestamp=stamp, value=v),) for name, v in values.items()}
            )
        if not observations:
            continue
        total_obs += write_and_stamp_field_series(
            scope,
            instrument_id=instrument_id,
            field_names=tuple(n for n in ESPN_NBA_PLUS_MINUS_FIELD_NAMES if n in observations),
            observations_by_field=observations,
            policy=FieldSeriesStampPolicy(client=CLIENT_ESPN_NBA_PLUS_MINUS),
        ).observations_written
        ingested.append(instrument_id)

    result = EspnNbaPlusMinusRunResult(
        targets_discovered=len(targets),
        games_ingested=tuple(ingested),
        games_without_play_times=tuple(without_play_times),
        games_unsettled_prior_skipped=tuple(unsettled),
        games_not_final_skipped=tuple(not_final),
        observations_written=total_obs,
        dry_run=dry_run,
    )
    if not dry_run:
        emit_window_done_event(
            event_target,
            "espn_nba_plus_minus_job_done",
            targets=result.targets_discovered,
            extra_fields={
                "games_ingested": len(ingested),
                "games_without_play_times": len(without_play_times),
                "games_unsettled_prior_skipped": len(unsettled),
                "games_not_final_skipped": len(not_final),
            },
            observations_written=total_obs,
        )
    return result


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``espn_nba_plus_minus``."""
    scope = windowed_job_scope(CLIENT_ESPN_NBA_PLUS_MINUS, request, ctx, write_mode=ctx.write_mode)
    result = run_espn_nba_plus_minus_job(scope=scope, dry_run=ctx.dry_run, events=ctx.events)
    if result.dry_run:
        return IngestionOutcome(
            client=CLIENT_ESPN_NBA_PLUS_MINUS,
            field_names=ESPN_NBA_PLUS_MINUS_FIELD_NAMES,
            instruments_ingested=(),
            observations_written=0,
        )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_ESPN_NBA_PLUS_MINUS,
        field_names=ESPN_NBA_PLUS_MINUS_FIELD_NAMES,
        instruments=result.games_ingested,
    )
