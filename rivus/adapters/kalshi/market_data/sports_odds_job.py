"""Shared FieldStore ingestion job for Kalshi sports (NFL, NBA & Tennis) 1m bars & snapshots."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from rivus.adapters.espn.core_odds_parser import parse_espn_utc_timestamp
from rivus.adapters.espn.market_data.event_id import is_valid_espn_event_id
from rivus.adapters.kalshi.market_data.client import KalshiPublicMarketDataClient
from rivus.adapters.kalshi.market_data.constant import (
    KALSHI_CANDLESTICK_POST_KICKOFF_WINDOW,
    KALSHI_CANDLESTICK_PRE_KICKOFF_WINDOW,
    KALSHI_SPORTS_ODDS_FIELD_NAMES,
    KALSHI_TENNIS_MATCH_END_MAX_LATE,
)
from rivus.adapters.kalshi.market_data.errors import (
    KalshiMarketDataParseError,
    KalshiOrientationError,
)
from rivus.adapters.kalshi.market_data.sports_matcher import (
    match_sports_game,
    parse_polymarket_sports_slug,
)
from rivus.adapters.kalshi.market_data.sports_odds_parser import build_kalshi_sports_game_series
from rivus.adapters.kalshi.market_data.sports_odds_source import (
    kalshi_sports_odds_field_definitions,
)
from rivus.adapters.kalshi.market_data.types import (
    KalshiCandlestick,
    KalshiCandlestickQuery,
    KalshiCutoff,
    KalshiLeagueMatchSpec,
    KalshiMarketSummary,
    KalshiMatchQuery,
    KalshiSportsGameSeries,
    KalshiSportsMatch,
    KalshiSportsSeriesContext,
)
from rivus.adapters.local.field_job_events import (
    WindowEventTarget,
    emit_window_done_event,
    emit_window_plan_event,
)
from rivus.adapters.polymarket.game_markets.bounded_json_get import (
    bounded_json_get,
    bounded_json_get_pairs,
)
from rivus.adapters.polymarket.game_markets.league_window_join import join_league_window
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import slug_day
from rivus.adapters.polymarket.instrument_prefix import SPORTS_PREFIX
from rivus.core.infra.storage.json_value import JsonValue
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
from rivus.core.prediction_markets.game_market.json_get import JsonGet, JsonGetPairs
from rivus.core.prediction_markets.game_market.league_table import league_spec

logger = logging.getLogger(__name__)

_STATE_POST = "post"
_POST_CLOSE_BUFFER = timedelta(minutes=5)

GetCutoff = Callable[[], KalshiCutoff]
ListSeriesMarkets = Callable[[str], tuple[KalshiMarketSummary, ...]]
FetchCandlesticks = Callable[[KalshiCandlestickQuery], tuple[KalshiCandlestick, ...]]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class KalshiSportsJobSpec:
    """League-specific identifiers and matcher config for :func:`run_kalshi_sports_odds_job`."""

    client: str
    cli_name: str
    match_spec: KalshiLeagueMatchSpec


@dataclass(frozen=True)
class KalshiSportsOddsPorts:
    """Injectable network/clock boundaries for deterministic testing."""

    get_json: JsonGet
    get_cutoff: GetCutoff
    list_series_markets: ListSeriesMarkets
    fetch_candlesticks: FetchCandlesticks
    now: Callable[[], datetime] = _utc_now
    get_json_pairs: JsonGetPairs | None = None


@dataclass(frozen=True)
class KalshiOddsTarget:
    """Common game/match target identity & timing consumed by the shared execution loop."""

    instrument_id: str
    slug: str
    kickoff_utc: datetime
    state: str


@dataclass(frozen=True)
class KalshiSportsTarget(KalshiOddsTarget):
    """One resolved ESPN-joined sports game ready for Kalshi matching and candlestick ingestion."""

    espn_event_id: str
    espn_home_name: str


@dataclass(frozen=True)
class KalshiTennisTarget(KalshiOddsTarget):
    """One resolved Polymarket-only ATP/WTA singles match ready for Kalshi ingestion."""

    tour_code: str
    home_player: str
    away_player: str


@dataclass(frozen=True)
class KalshiSportsOddsRunResult:
    """Structured outcome of one :func:`run_kalshi_sports_odds_job` execution."""

    targets_discovered: int
    games_ingested: tuple[str, ...]
    games_unmatched: tuple[str, ...]
    games_future_skipped: tuple[str, ...]
    observations_written: int
    dry_run: bool
    games_orientation_rejected: tuple[str, ...] = ()


@dataclass(frozen=True)
class _ScoreboardEventMeta:
    kickoff_utc: datetime
    state: str


def default_kalshi_sports_ports() -> KalshiSportsOddsPorts:
    """Build production rate-limited public Kalshi & Polymarket/ESPN HTTP ports."""
    client = KalshiPublicMarketDataClient()

    def _list_series(series_ticker: str) -> tuple[KalshiMarketSummary, ...]:
        return client.list_series_markets(series_ticker, include_historical=True, include_live=True)

    return KalshiSportsOddsPorts(
        get_json=bounded_json_get,
        get_cutoff=client.get_historical_cutoff,
        list_series_markets=_list_series,
        fetch_candlesticks=client.fetch_candlesticks,
        now=_utc_now,
        get_json_pairs=bounded_json_get_pairs,
    )


def _recording_scoreboard_get(
    base_get: JsonGet,
    meta_by_event: dict[str, _ScoreboardEventMeta],
) -> JsonGet:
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


def _classify_requests(
    instruments: Sequence[str],
    job_spec: KalshiSportsJobSpec,
) -> tuple[bool, list[str]]:
    """Return ``(discover_all, explicit_bare_slugs)``; refuse any out-of-league instrument."""
    if not instruments:
        return True, []
    league_code = job_spec.match_spec.league_code
    league_prefix = f"{league_code}-"
    discover_all = False
    slugs: list[str] = []
    for raw_id in sorted(set(instruments)):
        if raw_id == league_code:
            discover_all = True
            continue
        bare = raw_id.removeprefix(SPORTS_PREFIX)
        if not bare.startswith(league_prefix):
            raise SourceCannotServeInstrumentError(
                job_spec.client,
                raw_id,
                f"{job_spec.client} scope is strictly {league_code.upper()}; "
                f"unsupported instrument {raw_id!r}",
            )
        try:
            parsed = parse_polymarket_sports_slug(bare, job_spec.match_spec)
        except ValueError as exc:
            raise SourceCannotServeInstrumentError(job_spec.client, raw_id, str(exc)) from exc
        slugs.append(parsed.slug)
    return discover_all, slugs


def _is_canonical_league_slug(slug: str, match_spec: KalshiLeagueMatchSpec) -> bool:
    """True when ``slug`` carries two canonical league franchise codes (skips exhibitions)."""
    parts = slug.split("-")
    if len(parts) != 6:
        return False
    return (
        parts[0] == match_spec.league_code
        and parts[1] in match_spec.team_codes
        and parts[2] in match_spec.team_codes
        and parts[1] != parts[2]
    )


def _discover_targets(
    instruments: Sequence[str],
    window: tuple[date, date],
    ports: KalshiSportsOddsPorts,
    job_spec: KalshiSportsJobSpec,
) -> tuple[KalshiSportsTarget, ...]:
    start, end = window
    if end < start:
        raise ValueError(
            f"{job_spec.cli_name} window end {end.isoformat()} precedes start {start.isoformat()}"
        )
    discover_all, explicit_slugs = _classify_requests(instruments, job_spec)
    for slug in explicit_slugs:
        day = slug_day(slug)
        if not start <= day <= end:
            raise ValueError(
                f"{SPORTS_PREFIX}{slug!r} date {day.isoformat()} is outside window "
                f"{start.isoformat()}..{end.isoformat()}"
            )

    league_code = job_spec.match_spec.league_code
    league = league_spec(league_code)
    meta_by_event: dict[str, _ScoreboardEventMeta] = {}
    get_json = _recording_scoreboard_get(ports.get_json, meta_by_event)
    query_start = start if discover_all else min(slug_day(s) for s in explicit_slugs)
    query_end = end if discover_all else max(slug_day(s) for s in explicit_slugs)
    joined, home_by_slug = join_league_window(league, query_start, query_end, get_json)

    matched_by_slug = {m.slug: m for m in joined.matched}
    if discover_all:
        discovered_slugs = [
            slug
            for slug in sorted(matched_by_slug)
            if _is_canonical_league_slug(slug, job_spec.match_spec)
        ]
        chosen_slugs = sorted(set(discovered_slugs) | set(explicit_slugs))
    else:
        chosen_slugs = sorted(set(explicit_slugs))

    targets: list[KalshiSportsTarget] = []
    for slug in chosen_slugs:
        matched = matched_by_slug.get(slug)
        if matched is None:
            raise SourceCannotServeInstrumentError(
                job_spec.client,
                f"{SPORTS_PREFIX}{slug}",
                f"no matched ESPN/Polymarket {league_code.upper()} game for slug {slug!r}",
            )
        meta = meta_by_event.get(matched.espn_event_id)
        if meta is None:
            raise KalshiMarketDataParseError(
                f"ESPN scoreboard metadata missing for matched {league_code.upper()} "
                f"event {matched.espn_event_id}"
            )
        targets.append(
            KalshiSportsTarget(
                instrument_id=f"{SPORTS_PREFIX}{slug}",
                slug=slug,
                espn_event_id=matched.espn_event_id,
                espn_home_name=home_by_slug[slug],
                kickoff_utc=meta.kickoff_utc,
                state=meta.state,
            )
        )
    return tuple(targets)


def _resolve_matches(
    targets: Sequence[KalshiSportsTarget],
    ports: KalshiSportsOddsPorts,
    match_spec: KalshiLeagueMatchSpec,
) -> dict[str, KalshiSportsMatch | None]:
    if not targets:
        return {}
    cutoff = ports.get_cutoff()
    markets: list[KalshiMarketSummary] = list(ports.list_series_markets(match_spec.game_series))
    matches: dict[str, KalshiSportsMatch | None] = {}
    unmatched: list[KalshiSportsTarget] = []
    for target in targets:
        match = match_sports_game(
            KalshiMatchQuery(
                slug=target.slug,
                espn_home_name=target.espn_home_name,
                kickoff_utc=target.kickoff_utc,
            ),
            markets,
            cutoff,
            match_spec,
        )
        matches[target.instrument_id] = match
        if match is None:
            unmatched.append(target)

    if unmatched and match_spec.championship_series:
        for series in match_spec.championship_series:
            markets.extend(ports.list_series_markets(series))
        for target in unmatched:
            matches[target.instrument_id] = match_sports_game(
                KalshiMatchQuery(
                    slug=target.slug,
                    espn_home_name=target.espn_home_name,
                    kickoff_utc=target.kickoff_utc,
                ),
                markets,
                cutoff,
                match_spec,
            )
    return matches


def _candlestick_window(
    target: KalshiOddsTarget,
    match: KalshiSportsMatch,
    now_utc: datetime,
) -> tuple[int, int] | None:
    """Return ``(start_ts, end_ts)`` UTC seconds for fetching completed 1m bars, or ``None``."""
    window_start = target.kickoff_utc - KALSHI_CANDLESTICK_PRE_KICKOFF_WINDOW
    now_floored = now_utc.replace(second=0, microsecond=0)
    if now_floored < window_start:
        return None
    window_end = min(now_floored, target.kickoff_utc + KALSHI_CANDLESTICK_POST_KICKOFF_WINDOW)
    # A delayed match closes well past the default window; a close outside these bounds is bogus.
    latest_close = min(now_utc, target.kickoff_utc + KALSHI_TENNIS_MATCH_END_MAX_LATE)
    if (
        match.close_time is not None
        and target.state == _STATE_POST
        and target.kickoff_utc <= match.close_time <= latest_close
    ):
        window_end = min(now_floored, match.close_time + _POST_CLOSE_BUFFER)
    window_end = window_end.replace(second=0, microsecond=0)
    return int(window_start.timestamp()), int(window_end.timestamp())


def _is_settled_or_past(target: KalshiOddsTarget, now_utc: datetime) -> bool:
    return (
        target.state == _STATE_POST
        or now_utc >= target.kickoff_utc + KALSHI_CANDLESTICK_POST_KICKOFF_WINDOW
    )


def _write_target_series(
    target: KalshiOddsTarget,
    observations_by_field: Mapping[str, Sequence[FieldObservation]],
    scope: FieldJobScope,
    *,
    client: str,
    mark_empty_unavailable: bool,
) -> int:
    return write_and_stamp_field_series(
        scope,
        instrument_id=target.instrument_id,
        field_names=KALSHI_SPORTS_ODDS_FIELD_NAMES,
        observations_by_field=observations_by_field,
        policy=FieldSeriesStampPolicy(
            client=client,
            mark_empty_unavailable=True,
            skip_empty=not mark_empty_unavailable,
        ),
    ).observations_written


def _dry_run_result(
    client: str,
    scope: FieldJobScope,
    targets: Sequence[KalshiOddsTarget],
    matches: Mapping[str, KalshiSportsMatch | None],
    events: list[dict[str, object]] | None,
) -> KalshiSportsOddsRunResult:
    matched_samples = [
        f"{t.instrument_id}->{m.home_ticker}"
        for t in targets
        if (m := matches.get(t.instrument_id)) is not None
    ]
    unmatched_ids = [t.instrument_id for t in targets if matches.get(t.instrument_id) is None]
    emit_window_plan_event(
        WindowEventTarget(logger, scope, events, client=client),
        f"{client}_dry_run",
        extra_fields={
            "targets": len(targets),
            "matched": len(matched_samples),
            "unmatched": len(unmatched_ids),
            "sample_matches": matched_samples[:10],
            "sample_unmatched": unmatched_ids[:10],
        },
    )
    return KalshiSportsOddsRunResult(
        targets_discovered=len(targets),
        games_ingested=(),
        games_unmatched=tuple(unmatched_ids),
        games_future_skipped=(),
        observations_written=0,
        dry_run=True,
    )


@dataclass(frozen=True)
class KalshiSportsRunInputs:
    """Bundled inputs for :func:`execute_kalshi_sports_odds_run`."""

    client: str
    scope: FieldJobScope
    targets: Sequence[KalshiOddsTarget]
    matches: Mapping[str, KalshiSportsMatch | None]
    ports: KalshiSportsOddsPorts
    dry_run: bool = False
    events: list[dict[str, object]] | None = None


def _fetch_game_series(
    target: KalshiOddsTarget,
    match: KalshiSportsMatch,
    candle_window: tuple[int, int],
    now_utc: datetime,
    ports: KalshiSportsOddsPorts,
) -> KalshiSportsGameSeries:
    start_ts, end_ts = candle_window

    def fetch(ticker: str) -> tuple[KalshiCandlestick, ...]:
        return ports.fetch_candlesticks(
            KalshiCandlestickQuery(
                series_ticker=match.series_ticker,
                ticker=ticker,
                start_ts=start_ts,
                end_ts=end_ts,
                is_historical=match.is_historical,
            )
        )

    return build_kalshi_sports_game_series(
        KalshiSportsSeriesContext(
            slug=target.slug,
            home_ticker=match.home_ticker,
            away_ticker=match.away_ticker,
            kickoff_utc=target.kickoff_utc,
            now_utc=now_utc,
        ),
        home_candles=fetch(match.home_ticker),
        away_candles=fetch(match.away_ticker) if match.away_ticker is not None else None,
    )


def execute_kalshi_sports_odds_run(
    inputs: KalshiSportsRunInputs,
) -> KalshiSportsOddsRunResult:
    """Fetch candlesticks, verify orientation, and write strict-PIT FieldStore series."""
    client = inputs.client
    scope = inputs.scope
    targets = inputs.targets
    matches = inputs.matches
    ports = inputs.ports
    if inputs.dry_run:
        return _dry_run_result(client, scope, targets, matches, inputs.events)

    register_definitions(scope.catalog, list(kalshi_sports_odds_field_definitions()))
    now_utc = ports.now()
    ingested: list[str] = []
    unmatched_out: list[str] = []
    future_skipped: list[str] = []
    orientation_rejected: list[str] = []
    total_obs = 0
    empty_series: dict[str, tuple[FieldObservation, ...]] = {
        name: () for name in KALSHI_SPORTS_ODDS_FIELD_NAMES
    }

    for target in targets:
        match = matches.get(target.instrument_id)
        settled = _is_settled_or_past(target, now_utc)
        candle_window = _candlestick_window(target, match, now_utc) if match is not None else None
        if match is None or candle_window is None:
            if settled:
                _write_target_series(
                    target,
                    empty_series,
                    scope,
                    client=client,
                    mark_empty_unavailable=True,
                )
                unmatched_out.append(target.instrument_id)
            else:
                future_skipped.append(target.instrument_id)
            continue
        try:
            game_series = _fetch_game_series(target, match, candle_window, now_utc, ports)
        except KalshiOrientationError as exc:
            logger.warning(
                f"{client}_orientation_rejected",
                extra={"client": client, "instrument_id": target.instrument_id, "reason": str(exc)},
            )
            orientation_rejected.append(target.instrument_id)
            if settled:
                _write_target_series(
                    target, empty_series, scope, client=client, mark_empty_unavailable=True
                )
            continue
        obs_count = _write_target_series(
            target,
            game_series.observations_by_field,
            scope,
            client=client,
            mark_empty_unavailable=settled,
        )
        if obs_count > 0:
            ingested.append(target.instrument_id)
            total_obs += obs_count
        elif settled:
            unmatched_out.append(target.instrument_id)
        else:
            future_skipped.append(target.instrument_id)

    emit_window_done_event(
        WindowEventTarget(logger, scope, inputs.events, client=client),
        f"{client}_job_done",
        targets=len(targets),
        extra_fields={
            "games_ingested": len(ingested),
            "games_unmatched": len(unmatched_out),
            "games_future_skipped": len(future_skipped),
            "games_orientation_rejected": len(orientation_rejected),
        },
        observations_written=total_obs,
    )
    return KalshiSportsOddsRunResult(
        targets_discovered=len(targets),
        games_ingested=tuple(ingested),
        games_unmatched=tuple(unmatched_out),
        games_future_skipped=tuple(future_skipped),
        observations_written=total_obs,
        dry_run=False,
        games_orientation_rejected=tuple(orientation_rejected),
    )


def run_kalshi_sports_odds_job(
    *,
    job_spec: KalshiSportsJobSpec,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: KalshiSportsOddsPorts | None = None,
) -> KalshiSportsOddsRunResult:
    """Ingest Kalshi sports 1m candlesticks & strict-PIT pre-start snapshots over ``scope``."""
    resolved_ports = ports or default_kalshi_sports_ports()
    targets = _discover_targets(
        scope.instruments, (scope.start, scope.end), resolved_ports, job_spec
    )
    matches = _resolve_matches(targets, resolved_ports, job_spec.match_spec)
    return execute_kalshi_sports_odds_run(
        KalshiSportsRunInputs(
            client=job_spec.client,
            scope=scope,
            targets=targets,
            matches=matches,
            ports=resolved_ports,
            dry_run=dry_run,
            events=events,
        )
    )


def build_sports_ingestion_outcome(
    client: str,
    result: KalshiSportsOddsRunResult,
    ctx: IngestionContext,
) -> IngestionOutcome:
    """Convert a :class:`KalshiSportsOddsRunResult` into a standard :class:`IngestionOutcome`."""
    if result.dry_run:
        return IngestionOutcome(
            client=client,
            field_names=KALSHI_SPORTS_ODDS_FIELD_NAMES,
            instruments_ingested=(),
            observations_written=0,
        )
    all_targets = tuple(
        sorted(
            set(result.games_ingested)
            | set(result.games_unmatched)
            | set(result.games_orientation_rejected)
        )
    )
    return build_ingestion_outcome(
        ctx.catalog,
        client=client,
        field_names=KALSHI_SPORTS_ODDS_FIELD_NAMES,
        instruments=all_targets,
    )


def run_sports_source(
    job_spec: KalshiSportsJobSpec,
    request: IngestionRequest,
    ctx: IngestionContext,
) -> IngestionOutcome:
    """Shared ``IngestionSource`` runner entrypoint for Kalshi NFL & NBA odds sources."""
    scope = windowed_job_scope(
        job_spec.client,
        request,
        ctx,
        write_mode=ctx.write_mode,
    )
    result = run_kalshi_sports_odds_job(
        job_spec=job_spec,
        scope=scope,
        dry_run=ctx.dry_run,
        events=ctx.events,
    )
    return build_sports_ingestion_outcome(job_spec.client, result, ctx)
