"""FieldStore ingestion job for tennis pre-match enrichment.

Request vocabulary is the one of ``espn_tennis_gamestate`` (``RequestKey.SOURCE_OWNED``,
``owned_scope=("atp", "wta")``): empty ``instruments`` or a tour discovers the tour's singles slugs
over ``[start, end]`` from Gamma; explicit ``polymarket_sports:(atp|wta)-...`` slugs are served as
given. Every slug's Gamma title is mapped to its tournament (tier, surface, indoor, qualifying,
format); a slug of a Tour or WTA 125 tournament is also joined to ESPN for round, tournament seed
and prior-match workload. Every observation is stamped ``ESPN_TENNIS_PREMATCH_LEAD`` before the
Gamma ``gameStartTime``; a null value is no observation. A tournament missing from the table is
written for no slug and raises after every mapped slug has been written.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_TENNIS_PREMATCH,
    ESPN_TENNIS_BEST_OF,
    ESPN_TENNIS_FINAL_SET_TIEBREAK_POINTS,
    ESPN_TENNIS_IS_INDOOR,
    ESPN_TENNIS_IS_QUALIFYING,
    ESPN_TENNIS_JOIN_DAY_TOLERANCE,
    ESPN_TENNIS_PREMATCH_FIELD_NAMES,
    ESPN_TENNIS_PREMATCH_LEAD,
    ESPN_TENNIS_SURFACE,
    ESPN_TENNIS_TIER,
    ESPN_TENNIS_WORKLOAD_LOOKBACK_DAYS,
)
from rivus.adapters.espn.tennis_gamestate_job import discover_tennis_slugs
from rivus.adapters.espn.tennis_prematch import espn_prematch_values
from rivus.adapters.espn.tennis_prematch_source import espn_tennis_prematch_field_definitions
from rivus.adapters.espn.tennis_scoreboard import (
    TennisMatchState,
    fetch_tennis_scoreboard,
    join_slug,
)
from rivus.adapters.espn.tennis_tournament import (
    espn_covers,
    lookup_tournament,
    tournament_name,
)
from rivus.adapters.espn.tennis_tournament_types import (
    TournamentInfo,
    UnmappedTennisTournamentError,
)
from rivus.adapters.kalshi.market_data.types import ParsedTennisSlug
from rivus.adapters.polymarket.game_markets.bounded_json_get import (
    bounded_json_get,
    bounded_json_get_pairs,
)
from rivus.adapters.polymarket.game_markets.fetch_gamma_event import fetch_gamma_events_batch
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.moneyline_fields import moneyline_utc
from rivus.adapters.polymarket.game_markets.read_moneyline_tokens import moneyline_market
from rivus.adapters.polymarket.instrument_prefix import SPORTS_PREFIX
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    AvailabilityWrite,
    register_definitions,
    write_availability,
)
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import (
    read_full_series,
    write_field_series,
)
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)
from rivus.core.prediction_markets.game_market.constant import GAMMA_EVENTS_SLUG_BATCH_SIZE
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.json_get import JsonGet, JsonGetPairs

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EspnTennisPrematchPorts:
    get_json: JsonGet = bounded_json_get
    get_json_pairs: JsonGetPairs = bounded_json_get_pairs


@dataclass(frozen=True)
class EspnTennisPrematchRunResult:
    targets_discovered: int
    instruments_written: tuple[str, ...]
    espn_joined: int
    espn_unjoined: tuple[str, ...]
    observations_written: int
    dry_run: bool


@dataclass(frozen=True)
class _Target:
    parsed: ParsedTennisSlug
    info: TournamentInfo
    stamp: datetime


def _utc(value: float) -> datetime:
    return datetime.fromtimestamp(value, tz=timezone.utc)


def _gamma_events(slugs: Sequence[str], get_pairs: JsonGetPairs) -> dict[str, dict[str, JsonValue]]:
    found: dict[str, dict[str, JsonValue]] = {}
    for start in range(0, len(slugs), GAMMA_EVENTS_SLUG_BATCH_SIZE):
        found.update(
            fetch_gamma_events_batch(slugs[start : start + GAMMA_EVENTS_SLUG_BATCH_SIZE], get_pairs)
        )
    return found


def _plan(
    targets: Sequence[ParsedTennisSlug], events: Mapping[str, dict[str, JsonValue]]
) -> tuple[list[_Target], list[str]]:
    planned: list[_Target] = []
    unmapped: set[str] = set()
    for parsed in targets:
        if parsed.slug not in events:
            raise GameMarketFetchError(
                f"gamma has no single event for {parsed.slug!r}", check="event_not_one"
            )
        event = events[parsed.slug]
        title = event["title"]
        if not isinstance(title, str):
            raise GameMarketFetchError(f"{parsed.slug!r}: gamma title is not text", check="title")
        try:
            info = lookup_tournament(parsed.tour_code, title)
        except UnmappedTennisTournamentError:
            unmapped.add(f"{parsed.tour_code}:{tournament_name(title)}")
            continue
        kickoff = moneyline_utc(moneyline_market(event, parsed.slug), "gameStartTime", parsed.slug)
        planned.append(_Target(parsed, info, kickoff - ESPN_TENNIS_PREMATCH_LEAD))
    return planned, sorted(unmapped)


def _tournament_values(info: TournamentInfo) -> dict[str, float]:
    return {
        ESPN_TENNIS_TIER: float(info.tier),
        ESPN_TENNIS_SURFACE: math.nan if info.surface is None else float(info.surface),
        ESPN_TENNIS_IS_INDOOR: math.nan if info.indoor is None else float(info.indoor),
        ESPN_TENNIS_IS_QUALIFYING: float(info.qualifying),
        ESPN_TENNIS_BEST_OF: float(info.best_of),
        ESPN_TENNIS_FINAL_SET_TIEBREAK_POINTS: (
            math.nan
            if info.final_set_tiebreak_points is None
            else float(info.final_set_tiebreak_points)
        ),
    }


def _scoreboards(
    espn_targets: Sequence[_Target], get_json: JsonGet
) -> dict[tuple[str, date], tuple[TennisMatchState, ...]]:
    """Every needed (tour, day) scoreboard; a failed fetch propagates, never a short workload."""
    days = {
        (t.parsed.tour_code, t.parsed.match_date + timedelta(days=offset))
        for t in espn_targets
        for offset in range(
            -(ESPN_TENNIS_WORKLOAD_LOOKBACK_DAYS + ESPN_TENNIS_JOIN_DAY_TOLERANCE),
            ESPN_TENNIS_JOIN_DAY_TOLERANCE + 1,
        )
    }
    return {key: fetch_tennis_scoreboard(key[0], key[1], get_json) for key in sorted(days)}


def _board_around(
    target: _Target, boards: Mapping[tuple[str, date], tuple[TennisMatchState, ...]]
) -> list[TennisMatchState]:
    by_competition: dict[str, TennisMatchState] = {}
    for offset in range(
        -(ESPN_TENNIS_WORKLOAD_LOOKBACK_DAYS + ESPN_TENNIS_JOIN_DAY_TOLERANCE),
        ESPN_TENNIS_JOIN_DAY_TOLERANCE + 1,
    ):
        day = target.parsed.match_date + timedelta(days=offset)
        for match in boards[(target.parsed.tour_code, day)]:
            by_competition[match.competition_id] = match
    return list(by_competition.values())


def _write(
    scope: FieldJobScope, instrument_id: str, ts: datetime, values: Mapping[str, float]
) -> int:
    written = 0
    for name, value in values.items():
        if math.isnan(value):
            continue
        write_field_series(
            scope.store,
            instrument_id,
            name,
            [FieldObservation(timestamp=ts, value=value)],
            mode=scope.write_mode,
        )
        written += 1
    return written


def _write_availability(scope: FieldJobScope, instrument_ids: Sequence[str]) -> None:
    for instrument_id in instrument_ids:
        for name in ESPN_TENNIS_PREMATCH_FIELD_NAMES:
            series = read_full_series(scope.store, instrument_id, name)
            write_availability(
                scope.catalog,
                AvailabilityWrite(
                    field_name=name,
                    instrument_id=instrument_id,
                    client=CLIENT_ESPN_TENNIS_PREMATCH,
                    earliest_obs=series[0].timestamp.date() if series else None,
                    latest_obs=series[-1].timestamp.date() if series else None,
                    status=AvailabilityStatus.CACHED if series else AvailabilityStatus.UNAVAILABLE,
                    fetch_field_id=f"{CLIENT_ESPN_TENNIS_PREMATCH}:{name}",
                ),
            )


def run_espn_tennis_prematch_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: EspnTennisPrematchPorts | None = None,
) -> EspnTennisPrematchRunResult:
    resolved = ports or EspnTennisPrematchPorts()
    get_json = memoized_json_get(resolved.get_json)
    targets, _ = discover_tennis_slugs(scope.instruments, (scope.start, scope.end), get_json)
    if dry_run:
        done: dict[str, object] = {
            "event": "espn_tennis_prematch_dry_run",
            "client": CLIENT_ESPN_TENNIS_PREMATCH,
            "targets": len(targets),
            "writes": 0,
        }
        logger.info("espn_tennis_prematch_dry_run", extra=done)
        if events is not None:
            events.append(done)
        return EspnTennisPrematchRunResult(len(targets), (), 0, (), 0, True)

    register_definitions(scope.catalog, list(espn_tennis_prematch_field_definitions()))
    planned, unmapped = _plan(
        targets, _gamma_events([t.slug for t in targets], resolved.get_json_pairs)
    )
    espn_targets = [t for t in planned if espn_covers(t.parsed.tour_code, t.info)]
    boards = _scoreboards(espn_targets, get_json)
    espn_ids = {t.parsed.slug for t in espn_targets}
    written: list[str] = []
    unjoined: list[str] = []
    joined = total = 0
    for target in planned:
        instrument_id = f"{SPORTS_PREFIX}{target.parsed.slug}"
        values = _tournament_values(target.info)
        if target.parsed.slug in espn_ids:
            board = _board_around(target, boards)
            match = join_slug(target.parsed, board)
            if match is None:
                unjoined.append(instrument_id)
            else:
                joined += 1
                values |= espn_prematch_values(match, target.stamp, board)
        total += _write(scope, instrument_id, target.stamp, values)
        written.append(instrument_id)
    _write_availability(scope, written)
    done = {
        "event": "espn_tennis_prematch_job_done",
        "client": CLIENT_ESPN_TENNIS_PREMATCH,
        "targets": len(targets),
        "instruments_written": len(written),
        "espn_joined": joined,
        "espn_unjoined": len(unjoined),
        "unmapped_tournaments": len(unmapped),
        "observations_written": total,
    }
    logger.info("espn_tennis_prematch_job_done", extra=done)
    if events is not None:
        events.append(done)
    if unmapped:
        raise UnmappedTennisTournamentError(
            f"{len(unmapped)} tennis tournaments missing from the tournament table: {unmapped}"
        )
    return EspnTennisPrematchRunResult(
        len(targets), tuple(written), joined, tuple(unjoined), total, False
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``espn_tennis_prematch``."""
    scope = windowed_job_scope(CLIENT_ESPN_TENNIS_PREMATCH, request, ctx, write_mode=ctx.write_mode)
    result = run_espn_tennis_prematch_job(scope=scope, dry_run=ctx.dry_run, events=ctx.events)
    if result.dry_run:
        return IngestionOutcome(
            client=CLIENT_ESPN_TENNIS_PREMATCH,
            field_names=ESPN_TENNIS_PREMATCH_FIELD_NAMES,
            instruments_ingested=(),
            observations_written=0,
        )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_ESPN_TENNIS_PREMATCH,
        field_names=ESPN_TENNIS_PREMATCH_FIELD_NAMES,
        instruments=result.instruments_written,
    )
