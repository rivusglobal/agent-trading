"""FieldStore ingestion job for zero-spend ESPN NBA in-game PBP features (Package A).

Request vocabulary (``RequestKey.SOURCE_OWNED``, ``owned_scope=("nba",)``):
- Empty ``instruments`` or ``("nba",)``: discovers NBA games over ``[start, end]`` via the
  Polymarket Gamma + ESPN scoreboard join and writes under ``polymarket_sports:nba-<slug>``.
- Explicit NBA game IDs: ``polymarket_sports:nba-<away>-<home>-<YYYY-MM-DD>`` (or bare
  ``nba-<away>-<home>-<YYYY-MM-DD>``) -> writes under ``polymarket_sports:<slug>``.
- Non-NBA instruments fail loudly with :class:`SourceCannotServeInstrumentError`.

Artifact-store cache & ESPN politeness contract:
- Reuses ``espn/nba/summary/{slug}.json`` via :func:`load_summary` on cache hit (0 HTTP calls).
- On cache miss, fetches sequentially (1 worker) with ``ESPN_MIN_REQUEST_INTERVAL_SECONDS = 0.8s``
  pacing, exponential backoff (``ESPN_MAX_ATTEMPTS = 5``, ``ESPN_BACKOFF_BASE_SECONDS = 5``), and
  a circuit breaker raising :class:`EspnRequestError` after 3 consecutive HTTP 403/429 responses.
- Never reads or persists ``summary.injuries[]``.
- Zero bogus ``instrument_id="nba"`` UNAVAILABLE rows are ever written (``lists_own_instruments``).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from http import HTTPStatus
from typing import cast

import requests

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NBA_PBP_FEATURES,
    ESPN_NBA_PBP_FEATURES_CLI_NAME,
    ESPN_NBA_PBP_FEATURES_FIELD_NAMES,
)
from rivus.adapters.espn.errors import EspnNbaPbpFeaturesError
from rivus.adapters.espn.market_data.constant import (
    ESPN_BACKOFF_BASE_SECONDS,
    ESPN_MAX_ATTEMPTS,
    ESPN_MAX_CONSECUTIVE_THROTTLE_RESPONSES,
    ESPN_MIN_REQUEST_INTERVAL_SECONDS,
    ESPN_NBA_SCOREBOARD_URL,
    ESPN_NBA_SUMMARY_URL,
    ESPN_REQUEST_TIMEOUT_SECONDS,
    ESPN_USER_AGENT,
)
from rivus.adapters.espn.market_data.errors import EspnRequestError
from rivus.adapters.espn.market_data.event_id import is_valid_espn_event_id
from rivus.adapters.espn.market_data.nba_data_client import load_summary, summary_key
from rivus.adapters.espn.nba_pbp_features import (
    parse_nba_pbp_features,
    pbp_feature_observations,
    summary_is_completed,
)
from rivus.adapters.espn.nba_pbp_features_source import nba_pbp_features_field_definitions
from rivus.adapters.espn.nba_schedule_fatigue import NbaScheduleGame, parse_schedule_game
from rivus.adapters.espn.nba_scoreboard import games_and_skips_from_espn_scoreboard
from rivus.adapters.espn.types import EspnScoreboard, EspnSummary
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
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.catalog.schema import AvailabilityStatus
from rivus.core.market_data.constant import (
    NBA_TRICODES,
    SCOREBOARD_EVENT_NOT_PLAYED_REASON,
    SCOREBOARD_EVENT_UNPARSEABLE_REASON,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.ingestion.catalog_writer import (
    FieldSeriesStampPolicy,
    register_definitions,
    write_and_stamp_field_series,
)
from rivus.core.market_data.fields.ingestion.errors import SourceCannotServeInstrumentError
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.field.writer import FieldSeriesWriteMode
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
    build_ingestion_outcome,
    windowed_job_scope,
)
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameStatus
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_table import league_spec
from rivus.core.prediction_markets.game_market.nba_slug import parse_game_slug

logger = logging.getLogger(__name__)

_LEAGUE_CODE = "nba"
_THROTTLE_STATUSES: frozenset[int] = frozenset({403, 429})
_ALLOWED_SUMMARY_KEYS: frozenset[str] = frozenset({"header", "boxscore", "plays"})

LoadCachedSummary = Callable[[str, str], EspnSummary | None]
StoreCachedSummary = Callable[[str, EspnSummary], None]
FetchSummary = Callable[[str], EspnSummary]


def _sanitize_summary_without_injuries(payload: Mapping[str, object]) -> EspnSummary:
    """Keep only header/boxscore/plays so ``summary.injuries[]`` is never read or stored."""
    cleaned: dict[str, object] = {}
    for key in _ALLOWED_SUMMARY_KEYS:
        if key in payload:
            cleaned[key] = payload[key]
    return cast(EspnSummary, cleaned)


@dataclass(frozen=True)
class EspnPoliteFetchConfig:
    """Politeness bounds for sequential single-worker ESPN HTTP summary fetches."""

    min_interval_seconds: float = ESPN_MIN_REQUEST_INTERVAL_SECONDS
    max_attempts: int = ESPN_MAX_ATTEMPTS
    backoff_base_seconds: float = ESPN_BACKOFF_BASE_SECONDS
    max_consecutive_throttles: int = ESPN_MAX_CONSECUTIVE_THROTTLE_RESPONSES


class PoliteEspnSummaryFetcher:
    """Single-worker paced ESPN summary fetcher with backoff and 3-throttle circuit breaker."""

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        config: EspnPoliteFetchConfig | None = None,
    ) -> None:
        resolved = config or EspnPoliteFetchConfig()
        self._session = session if session is not None else requests.Session()
        self._session.headers["User-Agent"] = ESPN_USER_AGENT
        self._sleep = sleep
        self._monotonic = monotonic
        self._min_interval_seconds = resolved.min_interval_seconds
        self._max_attempts = resolved.max_attempts
        self._backoff_base_seconds = resolved.backoff_base_seconds
        self._max_consecutive_throttles = resolved.max_consecutive_throttles
        self._last_request_at: float | None = None
        self._consecutive_throttled = 0

    def _pace(self) -> None:
        now = self._monotonic()
        if self._last_request_at is not None:
            wait = self._min_interval_seconds - (now - self._last_request_at)
            if wait > 0.0:
                self._sleep(wait)
        self._last_request_at = self._monotonic()

    def fetch(self, event_id: str) -> EspnSummary:
        if not is_valid_espn_event_id(event_id):
            raise EspnNbaPbpFeaturesError(f"invalid ESPN event_id {event_id!r}")
        detail = "no attempt made"
        for attempt in range(self._max_attempts):
            self._pace()
            try:
                response = self._session.get(
                    ESPN_NBA_SUMMARY_URL,
                    params={"event": event_id},
                    timeout=ESPN_REQUEST_TIMEOUT_SECONDS,
                )
            except requests.RequestException as exc:
                detail = f"{stored_class_name(exc)}: {exc}"
            else:
                if response.status_code == HTTPStatus.OK:
                    self._consecutive_throttled = 0
                    raw = response.json()
                    if not isinstance(raw, Mapping):
                        raise EspnNbaPbpFeaturesError(
                            f"ESPN summary event={event_id}: expected JSON object"
                        )
                    return _sanitize_summary_without_injuries(raw)
                detail = f"HTTP {response.status_code} for event={event_id}"
                if response.status_code == HTTPStatus.NOT_FOUND:
                    raise EspnRequestError(
                        ESPN_NBA_SUMMARY_URL, detail, False, response.status_code
                    )
                if response.status_code in _THROTTLE_STATUSES:
                    self._consecutive_throttled += 1
                    if self._consecutive_throttled >= self._max_consecutive_throttles:
                        raise EspnRequestError(
                            ESPN_NBA_SUMMARY_URL,
                            f"{detail} x{self._consecutive_throttled}",
                            True,
                            response.status_code,
                        )
            logger.warning(
                "espn_nba_pbp_summary_fetch_failed",
                extra={"event_id": event_id, "attempt": attempt + 1, "detail": detail},
            )
            if attempt + 1 < self._max_attempts:
                self._sleep(self._backoff_base_seconds * (2**attempt))
        raise EspnRequestError(ESPN_NBA_SUMMARY_URL, detail, False)


def _load_artifact_summary_if_cached(slug: str, event_id: str) -> EspnSummary | None:
    """Reuse artifact-store ``espn/nba/summary/{slug}.json`` via ``load_summary`` on hit only."""
    backend = get_storage_backend()
    if not backend.exists(summary_key(slug)):
        return None
    raw = load_summary(slug, event_id, refresh=False)
    return _sanitize_summary_without_injuries(cast(Mapping[str, object], raw))


def _store_artifact_summary(slug: str, summary: EspnSummary) -> None:
    cleaned = _sanitize_summary_without_injuries(cast(Mapping[str, object], summary))
    get_storage_backend().write_bytes(summary_key(slug), json.dumps(cleaned).encode("utf-8"))


def paced_espn_json_get(
    base_get: JsonGet,
    *,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    min_interval_seconds: float = ESPN_MIN_REQUEST_INTERVAL_SECONDS,
) -> JsonGet:
    """Pace uncached ESPN scoreboard HTTP calls without slowing Gamma or memoized hits."""
    last_espn_at: list[float | None] = [None]

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.startswith("https://site.api.espn.com/"):
            now = monotonic()
            if last_espn_at[0] is not None:
                wait = min_interval_seconds - (now - last_espn_at[0])
                if wait > 0.0:
                    sleep(wait)
            last_espn_at[0] = monotonic()
        return base_get(url, params)

    return get_json


@dataclass(frozen=True)
class EspnNbaPbpFeaturesPorts:
    """Injectable network, artifact-cache, and pacing boundaries for deterministic testing."""

    get_json: JsonGet = bounded_json_get
    load_cached_summary: LoadCachedSummary = _load_artifact_summary_if_cached
    store_cached_summary: StoreCachedSummary = _store_artifact_summary
    fetch_summary: FetchSummary | None = None
    sleep: Callable[[float], None] = time.sleep
    monotonic: Callable[[], float] = time.monotonic


@dataclass(frozen=True)
class NbaPbpTarget:
    """One resolved Polymarket/ESPN NBA game ready for causal PBP feature ingestion."""

    instrument_id: str
    slug: str
    espn_event_id: str
    slug_away_tricode: str
    slug_home_tricode: str


@dataclass(frozen=True)
class EspnNbaPbpFeaturesRunResult:
    """Structured outcome of one :func:`run_espn_nba_pbp_features_job` execution."""

    targets_discovered: int
    games_ingested: tuple[str, ...]
    games_cache_hits: int
    games_http_fetched: int
    games_already_stored_skipped: tuple[str, ...]
    games_not_final_skipped: tuple[str, ...]
    games_not_played_skipped: tuple[str, ...]
    observations_written: int
    dry_run: bool


def _parse_and_validate_nba_slug(raw_id: str) -> tuple[str, str, str]:
    bare = raw_id.removeprefix(SPORTS_PREFIX)
    try:
        away, home, raw_day = parse_game_slug(bare)
        date.fromisoformat(raw_day)
    except ValueError as exc:
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_NBA_PBP_FEATURES,
            raw_id,
            f"{CLIENT_ESPN_NBA_PBP_FEATURES} scope is strictly NBA; {exc}",
        ) from exc
    if away not in NBA_TRICODES or home not in NBA_TRICODES or away == home:
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_NBA_PBP_FEATURES,
            raw_id,
            f"{CLIENT_ESPN_NBA_PBP_FEATURES} requires two distinct canonical NBA team codes, "
            f"got away={away!r}, home={home!r}",
        )
    return bare, away, home


def _classify_requests(instruments: Sequence[str]) -> tuple[bool, list[str]]:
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
    et_date = day.isoformat()
    payload = get_json(ESPN_NBA_SCOREBOARD_URL, {"dates": day.strftime("%Y%m%d")})
    if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
        raise EspnNbaPbpFeaturesError(
            f"ESPN NBA scoreboard payload for {et_date} is missing an 'events' array"
        )
    feed_games, skips = games_and_skips_from_espn_scoreboard(cast(EspnScoreboard, payload), et_date)
    unparseable = [s for s in skips if s.reason == SCOREBOARD_EVENT_UNPARSEABLE_REASON]
    if unparseable:
        raise EspnNbaPbpFeaturesError(
            f"ESPN NBA scoreboard for {et_date} had {len(unparseable)} unparseable event(s)"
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
) -> tuple[tuple[NbaPbpTarget, ...], tuple[date, date]]:
    start, end = window
    if end < start:
        raise ValueError(
            f"{ESPN_NBA_PBP_FEATURES_CLI_NAME} window end {end.isoformat()} precedes "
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

    targets: list[NbaPbpTarget] = []
    for slug in chosen_slugs:
        matched = matched_by_slug.get(slug)
        if matched is None:
            raise SourceCannotServeInstrumentError(
                CLIENT_ESPN_NBA_PBP_FEATURES,
                f"{SPORTS_PREFIX}{slug}",
                f"no matched ESPN/Polymarket NBA game for slug {slug!r}",
            )
        away, home, _ = parse_game_slug(slug)
        targets.append(
            NbaPbpTarget(
                instrument_id=f"{SPORTS_PREFIX}{slug}",
                slug=slug,
                espn_event_id=matched.espn_event_id,
                slug_away_tricode=away,
                slug_home_tricode=home,
            )
        )
    return tuple(targets), (query_start, query_end)


def _load_window_scoreboard_state(
    targets: Sequence[NbaPbpTarget],
    query_window: tuple[date, date],
    get_json: JsonGet,
) -> tuple[dict[str, NbaScheduleGame], frozenset[str]]:
    query_start, query_end = query_window
    pad = timedelta(days=1)
    first_day = query_start - pad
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

    for target in targets:
        if target.espn_event_id in not_played_ids:
            continue
        espn_game = by_event.get(target.espn_event_id)
        if espn_game is None:
            raise EspnNbaPbpFeaturesError(
                f"ESPN scoreboard event {target.espn_event_id} missing for matched target "
                f"{target.instrument_id!r}"
            )
        if (
            espn_game.home_tricode != target.slug_home_tricode
            or espn_game.away_tricode != target.slug_away_tricode
        ):
            raise EspnNbaPbpFeaturesError(
                f"home/away orientation mismatch for {target.instrument_id!r}: "
                f"slug has away={target.slug_away_tricode}, home={target.slug_home_tricode} "
                f"but ESPN event {target.espn_event_id} has "
                f"away={espn_game.away_tricode}, home={espn_game.home_tricode}"
            )
    return by_event, frozenset(not_played_ids)


def _all_fields_already_stored(scope: FieldJobScope, instrument_id: str) -> bool:
    for field_name in ESPN_NBA_PBP_FEATURES_FIELD_NAMES:
        row = scope.catalog.get_availability(
            field_name, instrument_id, CLIENT_ESPN_NBA_PBP_FEATURES
        )
        if row is None or row.status is not AvailabilityStatus.CACHED:
            return False
        if not scope.store.series_exists(field_name, instrument_id):
            return False
    return True


def _dry_run_result(
    scope: FieldJobScope,
    targets: Sequence[NbaPbpTarget],
    events: list[dict[str, object]] | None,
) -> EspnNbaPbpFeaturesRunResult:
    emit_window_plan_event(
        WindowEventTarget(logger, scope, events, client=CLIENT_ESPN_NBA_PBP_FEATURES),
        "espn_nba_pbp_features_dry_run",
        target_instruments=[t.instrument_id for t in targets],
    )
    return EspnNbaPbpFeaturesRunResult(
        targets_discovered=len(targets),
        games_ingested=(),
        games_cache_hits=0,
        games_http_fetched=0,
        games_already_stored_skipped=(),
        games_not_final_skipped=(),
        games_not_played_skipped=(),
        observations_written=0,
        dry_run=True,
    )


def _write_target_features(
    scope: FieldJobScope,
    target: NbaPbpTarget,
    summary: EspnSummary,
) -> int:
    snapshots = parse_nba_pbp_features(
        summary,
        expected_home_tricode=target.slug_home_tricode,
        expected_away_tricode=target.slug_away_tricode,
        game_label=target.instrument_id,
    )
    obs_by_field = pbp_feature_observations(snapshots)
    return write_and_stamp_field_series(
        scope,
        instrument_id=target.instrument_id,
        field_names=ESPN_NBA_PBP_FEATURES_FIELD_NAMES,
        observations_by_field=obs_by_field,
        policy=FieldSeriesStampPolicy(client=CLIENT_ESPN_NBA_PBP_FEATURES),
    ).observations_written


def _emit_job_done(
    scope: FieldJobScope,
    result: EspnNbaPbpFeaturesRunResult,
    events: list[dict[str, object]] | None,
) -> EspnNbaPbpFeaturesRunResult:
    emit_window_done_event(
        WindowEventTarget(logger, scope, events, client=CLIENT_ESPN_NBA_PBP_FEATURES),
        "espn_nba_pbp_features_job_done",
        targets=result.targets_discovered,
        extra_fields={
            "games_ingested": len(result.games_ingested),
            "games_cache_hits": result.games_cache_hits,
            "games_http_fetched": result.games_http_fetched,
            "games_already_stored_skipped": len(result.games_already_stored_skipped),
            "games_not_final_skipped": len(result.games_not_final_skipped),
            "games_not_played_skipped": len(result.games_not_played_skipped),
        },
        observations_written=result.observations_written,
    )
    return result


def _default_ports() -> EspnNbaPbpFeaturesPorts:
    return EspnNbaPbpFeaturesPorts()


def run_espn_nba_pbp_features_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: EspnNbaPbpFeaturesPorts | None = None,
) -> EspnNbaPbpFeaturesRunResult:
    """Ingest causal in-game ESPN NBA PBP features over ``scope``."""
    resolved_ports = ports or _default_ports()
    paced_get = paced_espn_json_get(
        resolved_ports.get_json,
        sleep=resolved_ports.sleep,
        monotonic=resolved_ports.monotonic,
    )
    get_json = memoized_json_get(paced_get)
    targets, query_window = _discover_targets(scope.instruments, (scope.start, scope.end), get_json)
    if dry_run:
        return _dry_run_result(scope, targets, events)

    register_definitions(scope.catalog, list(nba_pbp_features_field_definitions()))
    if not targets:
        return _emit_job_done(
            scope,
            EspnNbaPbpFeaturesRunResult(
                targets_discovered=0,
                games_ingested=(),
                games_cache_hits=0,
                games_http_fetched=0,
                games_already_stored_skipped=(),
                games_not_final_skipped=(),
                games_not_played_skipped=(),
                observations_written=0,
                dry_run=False,
            ),
            events,
        )

    by_event, not_played_ids = _load_window_scoreboard_state(targets, query_window, get_json)
    summary_fetcher = (
        resolved_ports.fetch_summary
        or PoliteEspnSummaryFetcher(
            sleep=resolved_ports.sleep,
            monotonic=resolved_ports.monotonic,
        ).fetch
    )

    ingested: list[str] = []
    already_stored_skipped: list[str] = []
    not_final_skipped: list[str] = []
    not_played_skipped: list[str] = []
    cache_hits = 0
    http_fetched = 0
    total_obs = 0

    for target in targets:
        if target.espn_event_id in not_played_ids:
            not_played_skipped.append(target.instrument_id)
            continue
        if by_event[target.espn_event_id].status is not NbaGameStatus.FINAL:
            not_final_skipped.append(target.instrument_id)
            continue
        if scope.write_mode is FieldSeriesWriteMode.APPEND_NEWER and _all_fields_already_stored(
            scope, target.instrument_id
        ):
            already_stored_skipped.append(target.instrument_id)
            continue

        cached = resolved_ports.load_cached_summary(target.slug, target.espn_event_id)
        if cached is not None and summary_is_completed(cached):
            summary = cached
            cache_hits += 1
        else:
            summary = summary_fetcher(target.espn_event_id)
            http_fetched += 1
            if not summary_is_completed(summary):
                not_final_skipped.append(target.instrument_id)
                continue
            resolved_ports.store_cached_summary(target.slug, summary)

        total_obs += _write_target_features(scope, target, summary)
        ingested.append(target.instrument_id)

    return _emit_job_done(
        scope,
        EspnNbaPbpFeaturesRunResult(
            targets_discovered=len(targets),
            games_ingested=tuple(ingested),
            games_cache_hits=cache_hits,
            games_http_fetched=http_fetched,
            games_already_stored_skipped=tuple(already_stored_skipped),
            games_not_final_skipped=tuple(not_final_skipped),
            games_not_played_skipped=tuple(not_played_skipped),
            observations_written=total_obs,
            dry_run=False,
        ),
        events,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``espn_nba_pbp_features``."""
    scope = windowed_job_scope(
        CLIENT_ESPN_NBA_PBP_FEATURES,
        request,
        ctx,
        write_mode=ctx.write_mode,
    )
    result = run_espn_nba_pbp_features_job(
        scope=scope,
        dry_run=ctx.dry_run,
        events=ctx.events,
    )
    if result.dry_run:
        return IngestionOutcome(
            client=CLIENT_ESPN_NBA_PBP_FEATURES,
            field_names=ESPN_NBA_PBP_FEATURES_FIELD_NAMES,
            instruments_ingested=(),
            observations_written=0,
        )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_ESPN_NBA_PBP_FEATURES,
        field_names=ESPN_NBA_PBP_FEATURES_FIELD_NAMES,
        instruments=result.games_ingested,
    )
