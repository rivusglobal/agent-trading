"""FieldStore ingestion job for free ESPN Core API v2 open/close odds (CBB, NFL, NBA & NHL).

Request vocabulary (``RequestKey.SOURCE_OWNED``):
- Empty ``instruments``: discovers all ESPN-joined leagues in ``LEAGUE_SPECS`` (``cbb``, ``nba``,
  ``nfl``, ``nhl``) over ``[start, end]`` via the Polymarket Gamma + ESPN scoreboard join and
  writes under ``polymarket_sports:<slug>``.
- League code(s) in ``LEAGUE_BY_CODE`` (e.g. ``cbb``, ``nfl``, ``nba``, ``nhl``): discovers matched
  games for those league(s) over ``[start, end]`` and writes under ``polymarket_sports:<slug>``.
- Explicit Rivus game instrument IDs:
  - ``polymarket_sports:<slug>`` (or bare ``<league>-<away>-<home>-YYYY-MM-DD``) -> writes under
    ``polymarket_sports:<slug>``.
  - ``polymarket_nba:<slug>`` -> writes under ``polymarket_nba:<slug>``.
- Direct ESPN event IDs:
  - ``espn:<league>:<event_id>`` (e.g. ``espn:cbb:401856491``, ``espn:nfl:401772636``,
    ``espn:nba:401810433``, ``espn:nhl:401802373``) -> resolves kickoff and state directly from
    ESPN summary (zero Gamma dependency) and writes under ``espn:<league>:<event_id>``.

Dry-run is the default (``dry_run_backfill=True``); pass ``--execute`` to write.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_CORE_ODDS,
    ESPN_CORE_ODDS_EVENT_INSTRUMENT_PREFIX,
    ESPN_CORE_ODDS_FIELD_NAMES,
    ESPN_ODDS_OPEN_AWAY_MONEYLINE,
    ESPN_ODDS_OPEN_HOME_IMPLIED_PROB,
    ESPN_ODDS_OPEN_HOME_MONEYLINE,
    ESPN_ODDS_OPEN_HOME_SPREAD,
    ESPN_ODDS_OPEN_TOTAL,
)
from rivus.adapters.espn.core_odds_fetch import fetch_espn_core_odds
from rivus.adapters.espn.core_odds_parser import (
    EspnOddsContext,
    parse_espn_core_odds,
    parse_espn_utc_timestamp,
    snapshot_field_observations,
)
from rivus.adapters.espn.core_odds_source import espn_core_odds_field_definitions
from rivus.adapters.espn.errors import EspnCoreOddsParseError
from rivus.adapters.espn.market_data.event_id import is_valid_espn_event_id
from rivus.adapters.espn.nfl_summary_fetch import fetch_espn_nfl_summary
from rivus.adapters.espn.nfl_summary_parser import espn_game_state
from rivus.adapters.espn.types import EspnCoreOddsPayload, EspnSummary
from rivus.adapters.local.field_job_events import (
    WindowEventTarget,
    emit_window_done_event,
    emit_window_plan_event,
)
from rivus.adapters.polymarket.game_markets.bounded_json_get import bounded_json_get
from rivus.adapters.polymarket.game_markets.league_window_join import join_league_window
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import slug_day
from rivus.adapters.polymarket.instrument_prefix import NBA_PREFIX, SPORTS_PREFIX
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    FieldSeriesStampPolicy,
    register_definitions,
    stamp_field_availability,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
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
from rivus.core.prediction_markets.game_market.game_slug_league import league_of_slug
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import (
    LEAGUE_BY_CODE,
    LEAGUE_SPECS,
    UnknownLeagueError,
    league_spec,
)
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

logger = logging.getLogger(__name__)

_STATE_PRE = "pre"
_OPEN_FIELD_NAMES: frozenset[str] = frozenset(
    {
        ESPN_ODDS_OPEN_HOME_SPREAD,
        ESPN_ODDS_OPEN_TOTAL,
        ESPN_ODDS_OPEN_HOME_MONEYLINE,
        ESPN_ODDS_OPEN_AWAY_MONEYLINE,
        ESPN_ODDS_OPEN_HOME_IMPLIED_PROB,
    }
)

FetchOdds = Callable[[LeagueSpec, str], EspnCoreOddsPayload]
FetchSummary = Callable[[LeagueSpec, str], EspnSummary]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class EspnCoreOddsPorts:
    """Injectable network/clock boundaries for deterministic testing."""

    get_json: JsonGet = bounded_json_get
    fetch_odds: FetchOdds = fetch_espn_core_odds
    fetch_summary: FetchSummary = fetch_espn_nfl_summary
    now: Callable[[], datetime] = _utc_now


@dataclass(frozen=True)
class EspnCoreOddsTarget:
    """One resolved game ready for ESPN Core Odds ingestion."""

    instrument_id: str
    league: LeagueSpec
    event_id: str
    kickoff_utc: datetime
    state: str


@dataclass(frozen=True)
class EspnCoreOddsRunResult:
    """Structured outcome of one :func:`run_espn_core_odds_job` execution."""

    targets_discovered: int
    games_ingested: tuple[str, ...]
    games_without_odds: tuple[str, ...]
    observations_written: int
    dry_run: bool


@dataclass(frozen=True)
class _ScoreboardEventMeta:
    kickoff_utc: datetime
    state: str


@dataclass(frozen=True)
class _SlugRequest:
    instrument_id: str
    slug: str
    league: LeagueSpec


def _recording_scoreboard_get(
    base_get: JsonGet,
    meta_by_event: dict[str, _ScoreboardEventMeta],
) -> JsonGet:
    """Wrap ``base_get`` with memoization and capture ``(kickoff_utc, state)`` from ESPN
    scoreboard payloads so target discovery needs zero extra HTTP calls."""
    memoized = memoized_json_get(base_get)

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        payload = memoized(url, params)
        if url.endswith("/scoreboard") and isinstance(payload, dict):
            events = payload.get("events")
            if isinstance(events, list):
                _record_scoreboard_events(events, meta_by_event)
        return payload

    return get_json


def _record_scoreboard_events(
    events: list[JsonValue],
    meta_by_event: dict[str, _ScoreboardEventMeta],
) -> None:
    for event in events:
        if not isinstance(event, dict):
            continue
        event_id = event.get("id")
        raw_date = event.get("date")
        status = event.get("status")
        status_type = status.get("type") if isinstance(status, dict) else None
        raw_state = status_type.get("state") if isinstance(status_type, dict) else None
        if (
            isinstance(event_id, str)
            and is_valid_espn_event_id(event_id)
            and isinstance(raw_date, str)
            and isinstance(raw_state, str)
        ):
            kickoff = parse_espn_utc_timestamp(raw_date, f"scoreboard event {event_id} date")
            meta_by_event[event_id] = _ScoreboardEventMeta(kickoff_utc=kickoff, state=raw_state)


def _summary_event_meta(summary: EspnSummary, event_id: str) -> _ScoreboardEventMeta:
    header = summary.get("header")
    competitions = header.get("competitions") if isinstance(header, dict) else None
    if (
        not isinstance(competitions, list)
        or not competitions
        or not isinstance(competitions[0], dict)
    ):
        raise EspnCoreOddsParseError(f"ESPN summary {event_id}: missing header.competitions[0]")
    raw_date = competitions[0].get("date")
    kickoff = parse_espn_utc_timestamp(raw_date, f"summary {event_id} kickoff date")
    state = espn_game_state(summary)
    return _ScoreboardEventMeta(kickoff_utc=kickoff, state=state)


def _parse_espn_event_instrument(instrument_id: str) -> tuple[LeagueSpec, str]:
    parts = instrument_id.split(":")
    if len(parts) != 3 or parts[0] != "espn":
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_CORE_ODDS,
            instrument_id,
            "direct ESPN instrument must have shape espn:<league>:<event_id>",
        )
    _, league_code, event_id = parts
    try:
        league = league_spec(league_code)
    except UnknownLeagueError as exc:
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_CORE_ODDS, instrument_id, str(exc)
        ) from exc
    if not is_valid_espn_event_id(event_id):
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_CORE_ODDS,
            instrument_id,
            f"invalid ESPN event_id {event_id!r}",
        )
    return league, event_id


def _parse_slug_instrument(instrument_id: str) -> _SlugRequest:
    if instrument_id.startswith(SPORTS_PREFIX):
        slug = instrument_id.removeprefix(SPORTS_PREFIX)
        target_id = instrument_id
        require_code: str | None = None
    elif instrument_id.startswith(NBA_PREFIX):
        slug = instrument_id.removeprefix(NBA_PREFIX)
        target_id = instrument_id
        require_code = "nba"
    else:
        slug = instrument_id
        target_id = f"{SPORTS_PREFIX}{slug}"
        require_code = None

    try:
        league = league_of_slug(slug)
    except ValueError as exc:
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_CORE_ODDS, instrument_id, str(exc)
        ) from exc
    if isinstance(league, VenueOnlyLeagueSpec):
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_CORE_ODDS,
            instrument_id,
            f"league {league.code!r} is venue-only and has no ESPN Core Odds",
        )
    if require_code is not None and league.code != require_code:
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_CORE_ODDS,
            instrument_id,
            f"{NBA_PREFIX} instrument must carry an {require_code} slug, got {league.code!r}",
        )
    return _SlugRequest(instrument_id=target_id, slug=slug, league=league)


def _classify_requests(
    instruments: Sequence[str],
) -> tuple[list[str], list[_SlugRequest], list[tuple[str, LeagueSpec, str]]]:
    if not instruments:
        return [spec.code for spec in LEAGUE_SPECS], [], []
    league_codes: list[str] = []
    slug_requests: list[_SlugRequest] = []
    direct_requests: list[tuple[str, LeagueSpec, str]] = []
    for raw_id in sorted(set(instruments)):
        if raw_id in LEAGUE_BY_CODE:
            league_codes.append(raw_id)
        elif raw_id.startswith(ESPN_CORE_ODDS_EVENT_INSTRUMENT_PREFIX):
            league, event_id = _parse_espn_event_instrument(raw_id)
            direct_requests.append((raw_id, league, event_id))
        else:
            slug_requests.append(_parse_slug_instrument(raw_id))
    return league_codes, slug_requests, direct_requests


def _resolve_league_targets(
    league_codes: Sequence[str],
    window: tuple[date, date],
    get_json: JsonGet,
    meta_by_event: Mapping[str, _ScoreboardEventMeta],
) -> dict[str, EspnCoreOddsTarget]:
    start, end = window
    targets: dict[str, EspnCoreOddsTarget] = {}
    for code in sorted(set(league_codes)):
        league = league_spec(code)
        joined, _ = join_league_window(league, start, end, get_json)
        for matched in joined.matched:
            meta = meta_by_event.get(matched.espn_event_id)
            if meta is None:
                raise EspnCoreOddsParseError(
                    f"ESPN scoreboard metadata missing for matched event {matched.espn_event_id}"
                )
            inst_id = f"{SPORTS_PREFIX}{matched.slug}"
            targets[inst_id] = EspnCoreOddsTarget(
                instrument_id=inst_id,
                league=league,
                event_id=matched.espn_event_id,
                kickoff_utc=meta.kickoff_utc,
                state=meta.state,
            )
    return targets


def _resolve_slug_targets(
    slug_requests: Sequence[_SlugRequest],
    window: tuple[date, date],
    get_json: JsonGet,
    meta_by_event: Mapping[str, _ScoreboardEventMeta],
) -> dict[str, EspnCoreOddsTarget]:
    start, end = window
    slugs_by_league: dict[str, list[_SlugRequest]] = defaultdict(list)
    for req in slug_requests:
        day = slug_day(req.slug)
        if not start <= day <= end:
            raise ValueError(
                f"{req.instrument_id!r} date {day.isoformat()} is outside window "
                f"{start.isoformat()}..{end.isoformat()}"
            )
        slugs_by_league[req.league.code].append(req)

    targets: dict[str, EspnCoreOddsTarget] = {}
    for code, reqs in sorted(slugs_by_league.items()):
        league = league_spec(code)
        days = [slug_day(r.slug) for r in reqs]
        joined, _ = join_league_window(league, min(days), max(days), get_json)
        event_by_slug = {m.slug: m.espn_event_id for m in joined.matched}
        for req in reqs:
            matched_event_id = event_by_slug.get(req.slug)
            if matched_event_id is None:
                raise SourceCannotServeInstrumentError(
                    CLIENT_ESPN_CORE_ODDS,
                    req.instrument_id,
                    f"no matched ESPN event for game slug {req.slug!r}",
                )
            meta = meta_by_event.get(matched_event_id)
            if meta is None:
                raise EspnCoreOddsParseError(
                    f"ESPN scoreboard metadata missing for matched event {matched_event_id}"
                )
            targets[req.instrument_id] = EspnCoreOddsTarget(
                instrument_id=req.instrument_id,
                league=league,
                event_id=matched_event_id,
                kickoff_utc=meta.kickoff_utc,
                state=meta.state,
            )
    return targets


def _discover_targets(
    instruments: Sequence[str],
    window: tuple[date, date],
    ports: EspnCoreOddsPorts,
) -> tuple[EspnCoreOddsTarget, ...]:
    start, end = window
    if end < start:
        raise ValueError(
            f"espn-core-odds window end {end.isoformat()} precedes start {start.isoformat()}"
        )
    meta_by_event: dict[str, _ScoreboardEventMeta] = {}
    get_json = _recording_scoreboard_get(ports.get_json, meta_by_event)
    league_codes, slug_requests, direct_requests = _classify_requests(instruments)

    targets_by_id = _resolve_league_targets(league_codes, window, get_json, meta_by_event)
    targets_by_id.update(_resolve_slug_targets(slug_requests, window, get_json, meta_by_event))
    for inst_id, league, event_id in direct_requests:
        summary = ports.fetch_summary(league, event_id)
        meta = _summary_event_meta(summary, event_id)
        targets_by_id[inst_id] = EspnCoreOddsTarget(
            instrument_id=inst_id,
            league=league,
            event_id=event_id,
            kickoff_utc=meta.kickoff_utc,
            state=meta.state,
        )
    return tuple(targets_by_id[k] for k in sorted(targets_by_id))


def _write_target_series(
    target: EspnCoreOddsTarget,
    series_by_field: Mapping[str, list[FieldObservation]],
    scope: FieldJobScope,
) -> tuple[int, bool]:
    written = 0
    has_any_series = False
    for field_name in ESPN_CORE_ODDS_FIELD_NAMES:
        observations = series_by_field[field_name]
        existing = (
            read_full_series(scope.store, target.instrument_id, field_name)
            if field_name in _OPEN_FIELD_NAMES and observations
            else []
        )
        if existing:
            # Preserve the earliest valid open observation instead of appending a duplicate at
            # kickoff_utc - pre_game_window or inserting out-of-order on D+1 re-ingestion.
            earliest_ts: datetime | None = existing[0].timestamp
            latest_ts: datetime | None = existing[-1].timestamp
        else:
            earliest_ts, latest_ts = write_field_series(
                scope.store,
                target.instrument_id,
                field_name,
                observations,
                mode=scope.write_mode,
            )
            if observations:
                written += len(observations)
        if latest_ts is not None:
            has_any_series = True
        stamp_field_availability(
            scope.catalog,
            field_name=field_name,
            instrument_id=target.instrument_id,
            bounds=(earliest_ts, latest_ts),
            policy=FieldSeriesStampPolicy(
                client=CLIENT_ESPN_CORE_ODDS,
                mark_empty_unavailable=True,
            ),
        )
    return written, has_any_series


def _default_ports() -> EspnCoreOddsPorts:
    return EspnCoreOddsPorts(
        get_json=bounded_json_get,
        fetch_odds=fetch_espn_core_odds,
        fetch_summary=fetch_espn_nfl_summary,
        now=_utc_now,
    )


def run_espn_core_odds_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: EspnCoreOddsPorts | None = None,
) -> EspnCoreOddsRunResult:
    """Ingest ESPN Core API v2 opening and closing sportsbook odds over ``scope``."""
    resolved_ports = ports or _default_ports()
    targets = _discover_targets(scope.instruments, (scope.start, scope.end), resolved_ports)
    event_target = WindowEventTarget(logger, scope, events, client=CLIENT_ESPN_CORE_ODDS)
    if dry_run:
        emit_window_plan_event(
            event_target,
            "espn_core_odds_dry_run",
            target_instruments=[t.instrument_id for t in targets],
        )
        return EspnCoreOddsRunResult(
            targets_discovered=len(targets),
            games_ingested=(),
            games_without_odds=(),
            observations_written=0,
            dry_run=True,
        )

    register_definitions(scope.catalog, list(espn_core_odds_field_definitions()))
    now_utc = resolved_ports.now()
    ingested: list[str] = []
    without_odds: list[str] = []
    total_obs = 0
    empty_series: dict[str, list[FieldObservation]] = {
        name: [] for name in ESPN_CORE_ODDS_FIELD_NAMES
    }

    for target in targets:
        payload = resolved_ports.fetch_odds(target.league, target.event_id)
        allow_close = target.state != _STATE_PRE and now_utc >= target.kickoff_utc
        snapshot = parse_espn_core_odds(
            payload,
            context=EspnOddsContext(
                league=target.league,
                event_id=target.event_id,
                kickoff_utc=target.kickoff_utc,
            ),
            observed_at=now_utc,
            allow_close=allow_close,
        )
        if snapshot is None:
            _write_target_series(target, empty_series, scope)
            without_odds.append(target.instrument_id)
            continue
        series_by_field = snapshot_field_observations(snapshot)
        obs_count, has_any_series = _write_target_series(target, series_by_field, scope)
        if has_any_series:
            ingested.append(target.instrument_id)
            total_obs += obs_count
        else:
            without_odds.append(target.instrument_id)

    emit_window_done_event(
        event_target,
        "espn_core_odds_job_done",
        targets=len(targets),
        extra_fields={
            "games_ingested": len(ingested),
            "games_without_odds": len(without_odds),
        },
        observations_written=total_obs,
    )
    return EspnCoreOddsRunResult(
        targets_discovered=len(targets),
        games_ingested=tuple(ingested),
        games_without_odds=tuple(without_odds),
        observations_written=total_obs,
        dry_run=False,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``espn_core_odds``."""
    scope = windowed_job_scope(
        CLIENT_ESPN_CORE_ODDS,
        request,
        ctx,
        write_mode=ctx.write_mode,
    )
    result = run_espn_core_odds_job(
        scope=scope,
        dry_run=ctx.dry_run,
        events=ctx.events,
    )
    if result.dry_run:
        return IngestionOutcome(
            client=CLIENT_ESPN_CORE_ODDS,
            field_names=ESPN_CORE_ODDS_FIELD_NAMES,
            instruments_ingested=(),
            observations_written=0,
        )
    all_targets = tuple(sorted(set(result.games_ingested) | set(result.games_without_odds)))
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_ESPN_CORE_ODDS,
        field_names=ESPN_CORE_ODDS_FIELD_NAMES,
        instruments=all_targets,
    )
