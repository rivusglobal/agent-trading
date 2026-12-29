"""FieldStore ingestion job for Kalshi ``KXNCAAMBGAME`` 1m bars & pre-tipoff snapshots.

Request vocabulary (``RequestKey.SOURCE_OWNED``, ``owned_scope=("cbb",)``):
- Empty ``instruments`` or ``("cbb",)``: discovers CBB games over ``[start, end]`` via the
  Polymarket Gamma (series 10470) + ESPN scoreboard join and writes under
  ``polymarket_sports:cbb-<slug>``.
- Explicit CBB game IDs: ``polymarket_sports:cbb-<away>-<home>-<YYYY-MM-DD>`` (or bare
  ``cbb-<away>-<home>-<YYYY-MM-DD>``) -> writes under ``polymarket_sports:<slug>``.
- Non-CBB instruments fail loudly with :class:`SourceCannotServeInstrumentError`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime

from rivus.adapters.espn.core_odds_parser import parse_espn_utc_timestamp
from rivus.adapters.espn.market_data.event_id import is_valid_espn_event_id
from rivus.adapters.kalshi.market_data.constant import (
    CLIENT_KALSHI_CBB_ODDS,
    KALSHI_CBB_GAME_SERIES,
    KALSHI_CBB_ODDS_CLI_NAME,
)
from rivus.adapters.kalshi.market_data.errors import KalshiMarketDataParseError
from rivus.adapters.kalshi.market_data.sports_matcher import (
    index_cbb_events,
    match_cbb_game_in_events,
    parse_polymarket_cbb_slug,
)
from rivus.adapters.kalshi.market_data.sports_odds_job import (
    KalshiOddsTarget,
    KalshiSportsOddsPorts,
    KalshiSportsOddsRunResult,
    KalshiSportsRunInputs,
    build_sports_ingestion_outcome,
    default_kalshi_sports_ports,
    execute_kalshi_sports_odds_run,
)
from rivus.adapters.kalshi.market_data.types import (
    KalshiCbbMatchQuery,
    KalshiSportsMatch,
)
from rivus.adapters.polymarket.game_markets.league_window_join import join_league_window
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import slug_day
from rivus.adapters.polymarket.instrument_prefix import SPORTS_PREFIX
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    windowed_job_scope,
)
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_table import league_spec

_CBB_LEAGUE_CODE = "cbb"


@dataclass(frozen=True)
class KalshiCbbTarget(KalshiOddsTarget):
    """One resolved ESPN-joined CBB game ready for ``KXNCAAMBGAME`` matching and ingestion."""

    espn_event_id: str
    home_school: str
    away_school: str


@dataclass(frozen=True)
class _CbbScoreboardMeta:
    kickoff_utc: datetime
    state: str
    home_school: str
    away_school: str


def _competitor_school(team: Mapping[str, JsonValue]) -> str | None:
    for key in ("location", "shortDisplayName"):
        raw = team.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def _extract_scoreboard_schools(event: Mapping[str, JsonValue]) -> tuple[str, str] | None:
    competitions = event.get("competitions")
    competitors = (
        competitions[0].get("competitors")
        if isinstance(competitions, list) and competitions and isinstance(competitions[0], dict)
        else None
    )
    if not isinstance(competitors, list):
        return None
    home_school: str | None = None
    away_school: str | None = None
    for comp in competitors:
        if not isinstance(comp, dict):
            continue
        team = comp.get("team")
        if not isinstance(team, dict):
            continue
        school = _competitor_school(team)
        if school is None:
            continue
        side = comp.get("homeAway")
        if side == "home":
            home_school = school
        elif side == "away":
            away_school = school
    if home_school is None or away_school is None:
        return None
    return home_school, away_school


def _record_cbb_scoreboard_events(
    events: list[JsonValue],
    meta_by_event: dict[str, _CbbScoreboardMeta],
) -> None:
    for event in events:
        if not isinstance(event, dict):
            continue
        event_id = event.get("id")
        raw_date = event.get("date")
        status = event.get("status")
        status_type = status.get("type") if isinstance(status, dict) else None
        raw_state = status_type.get("state") if isinstance(status_type, dict) else None
        schools = _extract_scoreboard_schools(event)
        if (
            isinstance(event_id, str)
            and is_valid_espn_event_id(event_id)
            and isinstance(raw_date, str)
            and isinstance(raw_state, str)
            and schools is not None
        ):
            kickoff = parse_espn_utc_timestamp(raw_date, f"scoreboard event {event_id} date")
            meta_by_event[event_id] = _CbbScoreboardMeta(
                kickoff_utc=kickoff,
                state=raw_state,
                home_school=schools[0],
                away_school=schools[1],
            )


def _recording_cbb_scoreboard_get(
    base_get: JsonGet,
    meta_by_event: dict[str, _CbbScoreboardMeta],
) -> JsonGet:
    memoized = memoized_json_get(base_get)

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        payload = memoized(url, params)
        if url.endswith("/scoreboard") and isinstance(payload, dict):
            events = payload.get("events")
            if isinstance(events, list):
                _record_cbb_scoreboard_events(events, meta_by_event)
        return payload

    return get_json


def _classify_cbb_requests(instruments: Sequence[str]) -> tuple[bool, list[str]]:
    """Return ``(discover_all, explicit_bare_slugs)``; refuse any non-CBB instrument."""
    if not instruments:
        return True, []
    discover_all = False
    slugs: list[str] = []
    for raw_id in sorted(set(instruments)):
        if raw_id == _CBB_LEAGUE_CODE:
            discover_all = True
            continue
        bare = raw_id.removeprefix(SPORTS_PREFIX)
        try:
            parsed = parse_polymarket_cbb_slug(bare)
        except ValueError as exc:
            raise SourceCannotServeInstrumentError(
                CLIENT_KALSHI_CBB_ODDS,
                raw_id,
                f"{CLIENT_KALSHI_CBB_ODDS} scope is strictly CBB; unsupported instrument "
                f"{raw_id!r}",
            ) from exc
        slugs.append(parsed.slug)
    return discover_all, slugs


def _discover_cbb_targets(
    instruments: Sequence[str],
    window: tuple[date, date],
    ports: KalshiSportsOddsPorts,
) -> tuple[KalshiCbbTarget, ...]:
    start, end = window
    if end < start:
        raise ValueError(
            f"{KALSHI_CBB_ODDS_CLI_NAME} window end {end.isoformat()} precedes "
            f"start {start.isoformat()}"
        )
    discover_all, explicit_slugs = _classify_cbb_requests(instruments)
    for slug in explicit_slugs:
        day = slug_day(slug)
        if not start <= day <= end:
            raise ValueError(
                f"{SPORTS_PREFIX}{slug!r} date {day.isoformat()} is outside window "
                f"{start.isoformat()}..{end.isoformat()}"
            )

    league = league_spec(_CBB_LEAGUE_CODE)
    meta_by_event: dict[str, _CbbScoreboardMeta] = {}
    get_json = _recording_cbb_scoreboard_get(ports.get_json, meta_by_event)
    query_start = start if discover_all else min(slug_day(s) for s in explicit_slugs)
    query_end = end if discover_all else max(slug_day(s) for s in explicit_slugs)
    joined, _home_by_slug = join_league_window(league, query_start, query_end, get_json)

    matched_by_slug = {m.slug: m for m in joined.matched}
    chosen_slugs = (
        sorted(set(matched_by_slug) | set(explicit_slugs))
        if discover_all
        else sorted(set(explicit_slugs))
    )

    targets: list[KalshiCbbTarget] = []
    for slug in chosen_slugs:
        matched = matched_by_slug.get(slug)
        if matched is None:
            raise SourceCannotServeInstrumentError(
                CLIENT_KALSHI_CBB_ODDS,
                f"{SPORTS_PREFIX}{slug}",
                f"no matched ESPN/Polymarket CBB game for slug {slug!r}",
            )
        meta = meta_by_event.get(matched.espn_event_id)
        if meta is None:
            raise KalshiMarketDataParseError(
                f"ESPN scoreboard metadata missing for matched CBB event {matched.espn_event_id}"
            )
        targets.append(
            KalshiCbbTarget(
                instrument_id=f"{SPORTS_PREFIX}{slug}",
                slug=slug,
                espn_event_id=matched.espn_event_id,
                kickoff_utc=meta.kickoff_utc,
                state=meta.state,
                home_school=meta.home_school,
                away_school=meta.away_school,
            )
        )
    return tuple(targets)


def _resolve_cbb_matches(
    targets: Sequence[KalshiCbbTarget],
    ports: KalshiSportsOddsPorts,
) -> dict[str, KalshiSportsMatch | None]:
    if not targets:
        return {}
    cutoff = ports.get_cutoff()
    events = index_cbb_events(ports.list_series_markets(KALSHI_CBB_GAME_SERIES))
    matches: dict[str, KalshiSportsMatch | None] = {}
    for target in targets:
        matches[target.instrument_id] = match_cbb_game_in_events(
            KalshiCbbMatchQuery(
                slug=target.slug,
                home_school=target.home_school,
                away_school=target.away_school,
                kickoff_utc=target.kickoff_utc,
            ),
            events,
            cutoff,
        )
    return matches


def run_kalshi_cbb_odds_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: KalshiSportsOddsPorts | None = None,
) -> KalshiSportsOddsRunResult:
    """Ingest Kalshi ``KXNCAAMBGAME`` 1m candlesticks & strict-PIT pre-tipoff snapshots."""
    resolved_ports = ports or default_kalshi_sports_ports()
    targets = _discover_cbb_targets(scope.instruments, (scope.start, scope.end), resolved_ports)
    matches = _resolve_cbb_matches(targets, resolved_ports)
    return execute_kalshi_sports_odds_run(
        KalshiSportsRunInputs(
            client=CLIENT_KALSHI_CBB_ODDS,
            scope=scope,
            targets=targets,
            matches=matches,
            ports=resolved_ports,
            dry_run=dry_run,
            events=events,
        )
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``kalshi_cbb_odds``."""
    scope = windowed_job_scope(
        CLIENT_KALSHI_CBB_ODDS,
        request,
        ctx,
        write_mode=ctx.write_mode,
    )
    result = run_kalshi_cbb_odds_job(
        scope=scope,
        dry_run=ctx.dry_run,
        events=ctx.events,
    )
    return build_sports_ingestion_outcome(CLIENT_KALSHI_CBB_ODDS, result, ctx)
