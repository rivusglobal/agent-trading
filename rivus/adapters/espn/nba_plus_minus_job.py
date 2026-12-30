"""Backfill job for the ESPN NBA plus-minus fields.

Games over ``[start, end]`` resolve Polymarket slugs via the Polymarket Gamma + ESPN scoreboard
join when a matched market exists, writing under ``polymarket_sports:<matched.slug>`` so UTC-dated
and preseason Polymarket markets stay aligned with bar and sibling-field storage. Pre-Polymarket
seasons and unmatched ESPN-only competitive games fall back to ``polymarket_sports:nba-<away>-
<home>-<ET date>``. Rolling pre-tipoff starter priors strictly filter to counted competitive NBA
games (never preseason or All-Star). Only FINAL games are processed. Summaries share the
``espn/nba/summary/{slug}.json`` cache of the PBP features job. Empty ``instruments`` or
``("nba",)`` means every game in the window.
"""

from __future__ import annotations

import calendar
import logging
import re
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
from rivus.adapters.espn.market_data.scoreboard_games import espn_scoreboard_games
from rivus.adapters.espn.market_data.types import EspnDayFailure
from rivus.adapters.espn.market_data.window_outcome import (
    report_espn_window,
    require_usable_espn_window,
)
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
from rivus.adapters.polymarket.game_markets.events_games import fetch_league_gamma_events
from rivus.adapters.polymarket.game_markets.game_join_types import MatchedGame
from rivus.adapters.polymarket.game_markets.join import join_games
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import slug_day
from rivus.adapters.polymarket.game_markets.types import GammaGame
from rivus.adapters.polymarket.instrument_prefix import SPORTS_PREFIX
from rivus.core.market_data.constant import NBA_TRICODES, SCOREBOARD_EVENT_UNPARSEABLE_REASON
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
from rivus.core.prediction_markets.game_market.constant import VENUE_WINDOW_PAD_DAYS
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import league_spec
from rivus.core.prediction_markets.game_market.nba_slug import game_slug, parse_game_slug

logger = logging.getLogger(__name__)

_LEAGUE_CODE = "nba"
_GAMMA_CHUNK_DAYS = 180
_CANONICAL_NBA_SLUG_RE = re.compile(r"nba-([a-z]{3})-([a-z]{3})-(20[0-9]{2})-([0-9]{2})-([0-9]{2})")


@dataclass(frozen=True)
class NbaSeasonGame:
    """One NBA scoreboard game, its ESPN season year, and resolved Polymarket/ET slug."""

    game: NbaScheduleGame
    season: int
    slug: str
    authoritative_slug: bool = False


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


def _is_canonical_nba_slug(slug: str) -> bool:
    match = _CANONICAL_NBA_SLUG_RE.fullmatch(slug)
    if match is None:
        return False
    away = match.group(1).upper()
    home = match.group(2).upper()
    if away not in NBA_TRICODES or home not in NBA_TRICODES or away == home:
        return False
    year, month, day = int(match.group(3)), int(match.group(4)), int(match.group(5))
    return 1 <= month <= 12 and 1 <= day <= calendar.monthrange(year, month)[1]


def _parse_and_validate_nba_slug(raw_id: str) -> str:
    bare = raw_id.removeprefix(SPORTS_PREFIX)
    try:
        away, home, raw_day = parse_game_slug(bare)
        date.fromisoformat(raw_day)
    except ValueError as exc:
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_NBA_PLUS_MINUS,
            raw_id,
            f"{CLIENT_ESPN_NBA_PLUS_MINUS} scope is strictly NBA; {exc}",
        ) from exc
    if away not in NBA_TRICODES or home not in NBA_TRICODES or away == home:
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_NBA_PLUS_MINUS,
            raw_id,
            f"{CLIENT_ESPN_NBA_PLUS_MINUS} requires two distinct canonical NBA team codes, "
            f"got away={away!r}, home={home!r}",
        )
    return bare


def _classify_requests(instruments: Sequence[str]) -> tuple[bool, list[str]]:
    if not instruments:
        return True, []
    discover_all = False
    slugs: list[str] = []
    for raw_id in sorted(set(instruments)):
        if raw_id == _LEAGUE_CODE:
            discover_all = True
            continue
        slugs.append(_parse_and_validate_nba_slug(raw_id))
    return discover_all, slugs


def _is_nba_team_matchup(game: NbaScheduleGame) -> bool:
    return (
        game.home_tricode in NBA_TRICODES
        and game.away_tricode in NBA_TRICODES
        and game.home_tricode != game.away_tricode
    )


def _scoreboard_day(
    day: date,
    get_json: JsonGet,
    *,
    counted_only: bool,
    slug_overrides: Mapping[str, str] | None = None,
) -> list[NbaSeasonGame]:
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
    overrides = slug_overrides or {}
    out: list[NbaSeasonGame] = []
    for game in games:
        if counted_only:
            if not is_counted_nba_game(game):
                continue
        elif not _is_nba_team_matchup(game):
            continue
        override = overrides.get(game.espn_event_id)
        slug = (
            override
            if override is not None
            else game_slug(game.away_tricode, game.home_tricode, et_date)
        )
        out.append(
            NbaSeasonGame(
                game=game,
                season=seasons[game.espn_event_id],
                slug=slug,
                authoritative_slug=override is not None,
            )
        )
    return out


def _scoreboard_range(
    first: date,
    last: date,
    get_json: JsonGet,
    *,
    counted_only: bool,
    slug_overrides: Mapping[str, str] | None = None,
) -> list[NbaSeasonGame]:
    games: list[NbaSeasonGame] = []
    day = first
    while day <= last:
        games.extend(
            _scoreboard_day(
                day,
                get_json,
                counted_only=counted_only,
                slug_overrides=slug_overrides,
            )
        )
        day += timedelta(days=1)
    return games


def _join_canonical_gamma_window(
    league: LeagueSpec,
    first_day: date,
    last_day: date,
    get_json: JsonGet,
    *,
    require_usable: bool,
) -> tuple[MatchedGame, ...]:
    """Join only structured canonical NBA Gamma games in ``[first_day, last_day]`` to ESPN.

    Non-canonical props/futures/play-in/dailies/series-winner/All-Star slugs and legacy
    pre-structured Gamma events without two team names (which cannot match ESPN's two-team
    scoreboard index) are skipped with a structured warning count instead of aborting
    ``require_usable_espn_window``. Genuine match or scoreboard failures on real canonical
    NBA game slugs still fail loudly when ``require_usable`` is True.
    """
    gamma = fetch_league_gamma_events(league, first_day, last_day, get_json)
    canonical_games: list[GammaGame] = []
    skipped_non_canonical = 0
    skipped_missing_teams = 0
    for game in gamma.games:
        if not _is_canonical_nba_slug(game.slug):
            skipped_non_canonical += 1
        elif len(game.team_names) != 2:
            skipped_missing_teams += 1
        else:
            canonical_games.append(game)
    if skipped_non_canonical or skipped_missing_teams:
        logger.warning(
            "espn_nba_plus_minus_gamma_events_skipped",
            extra={
                "window_start": first_day.isoformat(),
                "window_end": last_day.isoformat(),
                "gamma_events_total": len(gamma.games),
                "canonical_games_kept": len(canonical_games),
                "skipped_non_canonical_slugs": skipped_non_canonical,
                "skipped_missing_team_names": skipped_missing_teams,
            },
        )
    if not canonical_games:
        return ()
    pad = timedelta(days=VENUE_WINDOW_PAD_DAYS)
    unavailable_days: list[EspnDayFailure] = []
    espn = espn_scoreboard_games(
        league, first_day - pad, last_day + pad, get_json, unavailable_days
    )
    joined = join_games(league, canonical_games, espn, unavailable_days)
    report_espn_window(league, first_day, last_day, unavailable_days, joined)
    if require_usable:
        require_usable_espn_window(league, first_day, last_day, unavailable_days, joined)
    return joined.matched


def _matched_polymarket_slugs(start: date, end: date, get_json: JsonGet) -> dict[str, str]:
    """Map ``espn_event_id -> matched Polymarket slug`` over ``[start, end]`` plus ``end + 1d``.

    Wide windows are chunked to stay well under Gamma's page cap. Only structured canonical NBA
    game events enter the ESPN join so legacy 2023-24 props/futures and teamless events never
    abort historical seasons while genuine failures on real canonical game slugs still raise.
    The single-day ``end + 1d`` lookahead stays non-fatal on unmatched ``end + 1d`` events so
    an ET-day game on ``end`` whose Polymarket slug carries UTC date ``end + 1d`` is not emitted
    under an orphan ET slug.
    """
    league = league_spec(_LEAGUE_CODE)
    matched: dict[str, str] = {}
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=_GAMMA_CHUNK_DAYS - 1), end)
        for match in _join_canonical_gamma_window(
            league, cursor, chunk_end, get_json, require_usable=True
        ):
            matched[match.espn_event_id] = match.slug
        cursor = chunk_end + timedelta(days=1)
    next_day = end + timedelta(days=1)
    for match in _join_canonical_gamma_window(
        league, next_day, next_day, get_json, require_usable=False
    ):
        if slug_day(match.slug) == next_day and match.espn_event_id not in matched:
            matched[match.espn_event_id] = match.slug
    return matched


def _verify_slug_orientation(slug: str, game: NbaScheduleGame) -> None:
    away, home, _ = parse_game_slug(slug)
    if home != game.home_tricode or away != game.away_tricode:
        instrument_id = f"{SPORTS_PREFIX}{slug}"
        raise EspnNbaPlusMinusError(
            f"home/away orientation mismatch for {instrument_id!r}: "
            f"slug has away={away}, home={home} but ESPN event {game.espn_event_id} has "
            f"away={game.away_tricode}, home={game.home_tricode}"
        )


def _discover_targets(
    scope: FieldJobScope, get_json: JsonGet
) -> tuple[tuple[NbaSeasonGame, ...], dict[str, str]]:
    if scope.end < scope.start:
        raise ValueError(f"window end {scope.end} precedes start {scope.start}")
    discover_all, explicit_slugs = _classify_requests(scope.instruments)
    for slug in explicit_slugs:
        day = slug_day(slug)
        if not scope.start <= day <= scope.end:
            raise ValueError(
                f"{SPORTS_PREFIX}{slug!r} date {day.isoformat()} is outside window "
                f"{scope.start.isoformat()}..{scope.end.isoformat()}"
            )
    query_start = scope.start if discover_all else min(slug_day(s) for s in explicit_slugs)
    query_end = scope.end if discover_all else max(slug_day(s) for s in explicit_slugs)
    matched_by_event = _matched_polymarket_slugs(query_start, query_end, get_json)
    scan_start = query_start - timedelta(days=1) if matched_by_event else query_start
    raw_games = _scoreboard_range(scan_start, query_end, get_json, counted_only=False)
    games: list[NbaSeasonGame] = []
    for candidate in raw_games:
        matched_slug = matched_by_event.get(candidate.game.espn_event_id)
        if matched_slug is not None:
            if query_start <= slug_day(matched_slug) <= query_end:
                games.append(
                    NbaSeasonGame(
                        game=candidate.game,
                        season=candidate.season,
                        slug=matched_slug,
                        authoritative_slug=True,
                    )
                )
        elif (
            is_counted_nba_game(candidate.game)
            and query_start <= candidate.game.et_date <= query_end
        ):
            games.append(candidate)

    if not discover_all:
        wanted = set(explicit_slugs)
        unknown = sorted(wanted - {g.slug for g in games})
        if unknown:
            raise SourceCannotServeInstrumentError(
                CLIENT_ESPN_NBA_PLUS_MINUS,
                f"{SPORTS_PREFIX}{unknown[0]}",
                f"no ESPN NBA game {unknown[0]!r} between {scope.start} and {scope.end}",
            )
        games = [g for g in games if g.slug in wanted]

    for selected in games:
        if selected.authoritative_slug:
            _verify_slug_orientation(selected.slug, selected.game)

    ordered = tuple(sorted(games, key=lambda g: (g.game.tipoff_utc, g.slug)))
    return ordered, matched_by_event


def _summary_matches_event(summary: EspnSummary, event_id: str) -> bool:
    """Fail-closed check that ``summary`` carries ``event_id`` in its ESPN header."""
    header = summary.get("header")
    if not isinstance(header, Mapping):
        return False
    header_id = header.get("id")
    if header_id is not None:
        return str(header_id) == event_id
    competitions = header.get("competitions")
    if isinstance(competitions, list) and competitions and isinstance(competitions[0], Mapping):
        comp_id = competitions[0].get("id")
        if comp_id is not None:
            return str(comp_id) == event_id
    return False


class _Summaries:
    """Completed summaries and their box scores, each read at most once per run."""

    def __init__(self, ports: EspnNbaPbpFeaturesPorts) -> None:
        self._ports = ports
        self._fetch = (
            ports.fetch_summary
            or PoliteEspnSummaryFetcher(sleep=ports.sleep, monotonic=ports.monotonic).fetch
        )
        self._summaries: dict[str, EspnSummary | None] = {}
        self._played: dict[str, NbaPlayedGame | None] = {}

    def _alternate_cache_slugs(self, season_game: NbaSeasonGame) -> tuple[str, ...]:
        game = season_game.game
        et_slug = game_slug(game.away_tricode, game.home_tricode, game.et_date.isoformat())
        utc_slug = game_slug(
            game.away_tricode, game.home_tricode, game.tipoff_utc.date().isoformat()
        )
        alternates: list[str] = []
        for candidate in (utc_slug, et_slug):
            if candidate != season_game.slug and candidate not in alternates:
                alternates.append(candidate)
        return tuple(alternates)

    def summary(self, season_game: NbaSeasonGame) -> EspnSummary | None:
        event_id = season_game.game.espn_event_id
        if event_id in self._summaries:
            return self._summaries[event_id]
        primary = self._ports.load_cached_summary(season_game.slug, event_id)
        if (
            primary is not None
            and summary_is_completed(primary)
            and _summary_matches_event(primary, event_id)
        ):
            self._summaries[event_id] = primary
            return primary
        for alt_slug in self._alternate_cache_slugs(season_game):
            alt_cached = self._ports.load_cached_summary(alt_slug, event_id)
            if (
                alt_cached is not None
                and summary_is_completed(alt_cached)
                and _summary_matches_event(alt_cached, event_id)
            ):
                self._summaries[event_id] = alt_cached
                return alt_cached
        fetched = self._fetch(event_id)
        if not summary_is_completed(fetched):
            self._summaries[event_id] = None
            return None
        if primary is None or season_game.authoritative_slug:
            self._ports.store_cached_summary(season_game.slug, fetched)
        self._summaries[event_id] = fetched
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
    """Both sides' pre-tipoff values, or None while a prior game of either team is unsettled.

    Non-counted games (preseason, All-Star) receive NaN pre-tipoff values and never read or
    pollute competitive regular-season rolling history.
    """
    if not is_counted_nba_game(target.game):
        return {name: float("nan") for name in ESPN_NBA_PREV_STARTER_PLUS_MINUS_FIELD_NAMES}
    cutoff = target.game.tipoff_utc - league_spec(_LEAGUE_CODE).pre_game_window
    prior = sorted(
        (
            g
            for g in season_games
            if is_counted_nba_game(g.game)
            and g.season == target.season
            and g.game.tipoff_utc < cutoff
        ),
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
    targets, matched_by_event = _discover_targets(scope, get_json)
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
    counted_targets = [t for t in targets if is_counted_nba_game(t.game)]
    if counted_targets and not dry_run:
        first_season = min(t.season for t in counted_targets)
        season_games = _scoreboard_range(
            date(first_season - 1, ESPN_NBA_SEASON_EARLIEST_START_MONTH, 1),
            scope.end,
            get_json,
            counted_only=True,
            slug_overrides=matched_by_event,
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
            observations = {name: () for name in ESPN_NBA_ON_COURT_PLUS_MINUS_FIELD_NAMES}
        values = _previous_starter_values(target, season_games, summaries)
        if values is None:
            unsettled.append(instrument_id)
        else:
            stamp = target.game.tipoff_utc - league_spec(_LEAGUE_CODE).pre_game_window
            observations.update(
                {name: (FieldObservation(timestamp=stamp, value=v),) for name, v in values.items()}
            )
        total_obs += write_and_stamp_field_series(
            scope,
            instrument_id=instrument_id,
            field_names=tuple(n for n in ESPN_NBA_PLUS_MINUS_FIELD_NAMES if n in observations),
            observations_by_field=observations,
            policy=FieldSeriesStampPolicy(
                client=CLIENT_ESPN_NBA_PLUS_MINUS,
                mark_empty_unavailable=True,
            ),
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
