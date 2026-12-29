"""FieldStore ingestion job for zero-spend ESPN NFL in-game PBP features (Package A).

Request vocabulary (``RequestKey.SOURCE_OWNED``, ``owned_scope=("nfl",)``):
- Empty ``instruments`` or ``("nfl",)``: discovers NFL games over ``[start, end]`` via the
  Polymarket Gamma + ESPN NFL scoreboard join and writes under ``polymarket_sports:nfl-<slug>``.
- Explicit NFL game IDs: ``polymarket_sports:nfl-<away>-<home>-<YYYY-MM-DD>`` (or bare
  ``nfl-<away>-<home>-<YYYY-MM-DD>``) -> writes under ``polymarket_sports:<slug>``.
- Non-NFL instruments fail loudly with :class:`SourceCannotServeInstrumentError`.

Artifact-store cache & ESPN politeness contract:
- Caches sanitized bundles (``header``, ``drives``, and compact Core ``/plays`` participants)
  under ``espn/nfl/pbp_raw/{slug}.json`` and reuses completed cached payloads (0 HTTP calls).
- Strictly never reads or stores ``summary.injuries[]`` or post-game ``summary.boxscore``.
"""

from __future__ import annotations

import json
import logging
import time
import zlib
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from http import HTTPStatus
from typing import cast

import requests
import urllib3.exceptions

from rivus.adapters.espn.constant import (
    CLIENT_ESPN_NFL_PBP_FEATURES,
    ESPN_NFL_CORE_PLAYS_MAX_PAGES,
    ESPN_NFL_CORE_PLAYS_PAGE_LIMIT,
    ESPN_NFL_CORE_PLAYS_URL_TEMPLATE,
    ESPN_NFL_FETCH_CHUNK_BYTES,
    ESPN_NFL_MAX_BODY_BYTES,
    ESPN_NFL_PBP_FEATURES_CLI_NAME,
    ESPN_NFL_PBP_FEATURES_FIELD_NAMES,
    ESPN_SUMMARY_URL_TEMPLATE,
)
from rivus.adapters.espn.errors import EspnNflPbpFeaturesError
from rivus.adapters.espn.market_data.constant import (
    ESPN_BACKOFF_BASE_SECONDS,
    ESPN_MAX_ATTEMPTS,
    ESPN_MAX_CONSECUTIVE_THROTTLE_RESPONSES,
    ESPN_MIN_REQUEST_INTERVAL_SECONDS,
    ESPN_REQUEST_TIMEOUT_SECONDS,
    ESPN_USER_AGENT,
)
from rivus.adapters.espn.market_data.errors import EspnRequestError
from rivus.adapters.espn.market_data.event_id import is_valid_espn_event_id
from rivus.adapters.espn.nba_pbp_features_job import EspnPoliteFetchConfig, paced_espn_json_get
from rivus.adapters.espn.nfl_pbp_features import (
    nfl_pbp_feature_observations,
    nfl_summary_is_completed,
    parse_nfl_pbp_features,
)
from rivus.adapters.espn.nfl_pbp_features_source import nfl_pbp_features_field_definitions
from rivus.adapters.espn.nfl_scoreboard import NflScheduleGame, fetch_nfl_scoreboard_day
from rivus.adapters.espn.types import EspnPlay, EspnSummary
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
from rivus.core.market_data.catalog.schema import AvailabilityStatus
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
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_table import league_spec

logger = logging.getLogger(__name__)

_LEAGUE_CODE = "nfl"
_THROTTLE_STATUSES: frozenset[int] = frozenset({403, 429})
_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_ALLOWED_SUMMARY_KEYS: frozenset[str] = frozenset({"header", "drives"})


class _ContentEncoding(StrEnum):
    EMPTY = ""
    IDENTITY = "identity"
    GZIP = "gzip"


_IDENTITY_ENCODINGS: frozenset[str] = frozenset({_ContentEncoding.EMPTY, _ContentEncoding.IDENTITY})
_GZIP_WBITS = 16 + zlib.MAX_WBITS


@dataclass(frozen=True)
class NflPbpRawBundle:
    """Sanitized ESPN NFL summary + Core ``/plays`` participant bundle (zero injuries/boxscore)."""

    summary: EspnSummary
    core_plays: tuple[EspnPlay, ...]


LoadCachedNflPbp = Callable[[str, str], NflPbpRawBundle | None]
StoreCachedNflPbp = Callable[[str, NflPbpRawBundle], None]
FetchNflPbpBundle = Callable[[str], NflPbpRawBundle]


def nfl_pbp_raw_cache_key(slug: str) -> str:
    """Artifact-store object key for sanitized ESPN NFL summary + Core plays bundles."""
    return f"espn/nfl/pbp_raw/{slug}.json"


def sanitize_nfl_summary_without_injuries(payload: Mapping[str, object]) -> EspnSummary:
    """Keep strictly ``header`` and ``drives`` so ``summary.injuries[]`` is never read/stored."""
    cleaned: dict[str, object] = {}
    for key in _ALLOWED_SUMMARY_KEYS:
        if key in payload:
            cleaned[key] = payload[key]
    return cast(EspnSummary, cleaned)


def _sanitize_core_play_item(item: object) -> EspnPlay | None:
    if not isinstance(item, Mapping):
        return None
    participants = item.get("participants")
    if not isinstance(participants, list) or not participants:
        return None
    slim_parts: list[dict[str, object]] = []
    for entry in participants:
        if not isinstance(entry, Mapping):
            continue
        slim = {
            k: entry[k]
            for k in ("type", "athlete", "athlete_id", "position", "position_id")
            if k in entry
        }
        if slim:
            slim_parts.append(slim)
    if not slim_parts:
        return None
    row: dict[str, object] = {"participants": slim_parts}
    for key in ("id", "sequenceNumber"):
        if key in item:
            row[key] = item[key]
    return cast(EspnPlay, row)


def _sanitize_core_plays(items: Sequence[object]) -> tuple[EspnPlay, ...]:
    compact: list[EspnPlay] = []
    for item in items:
        row = _sanitize_core_play_item(item)
        if row is not None:
            compact.append(row)
    return tuple(compact)


def _append_bounded_bytes(body: bytearray, data: bytes, *, event_id: str) -> None:
    if len(body) + len(data) > ESPN_NFL_MAX_BODY_BYTES:
        raise EspnNflPbpFeaturesError(
            f"ESPN payload event={event_id} exceeded {ESPN_NFL_MAX_BODY_BYTES} bytes"
        )
    body.extend(data)


def _decompress_bounded_chunk(
    decomp: zlib._Decompress, chunk: bytes, body: bytearray, *, event_id: str, url: str
) -> None:
    remaining = ESPN_NFL_MAX_BODY_BYTES - len(body) + 1
    try:
        out = decomp.decompress(chunk, max_length=remaining)
    except zlib.error as exc:
        raise EspnNflPbpFeaturesError(
            f"ESPN corrupt gzip payload event={event_id} ({url})"
        ) from exc
    if decomp.unconsumed_tail:
        raise EspnNflPbpFeaturesError(
            f"ESPN payload event={event_id} exceeded {ESPN_NFL_MAX_BODY_BYTES} bytes"
        )
    _append_bounded_bytes(body, out, event_id=event_id)


def _flush_bounded_gzip(
    decomp: zlib._Decompress, body: bytearray, *, event_id: str, url: str
) -> None:
    try:
        flushed = decomp.flush()
    except zlib.error as exc:
        raise EspnNflPbpFeaturesError(
            f"ESPN corrupt gzip payload event={event_id} ({url})"
        ) from exc
    _append_bounded_bytes(body, flushed, event_id=event_id)
    if not decomp.eof:
        raise EspnNflPbpFeaturesError(f"ESPN corrupt gzip payload event={event_id} ({url})")


def _read_bounded_response_bytes(response: requests.Response, *, event_id: str, url: str) -> bytes:
    raw_encoding = response.headers.get("Content-Encoding", "").strip().lower()
    is_gzip = raw_encoding == _ContentEncoding.GZIP
    if raw_encoding not in _IDENTITY_ENCODINGS and not is_gzip:
        raise EspnNflPbpFeaturesError(f"ESPN unsupported Content-Encoding event={event_id} ({url})")
    raw_len = response.headers.get("Content-Length", "").strip()
    expected_len = int(raw_len) if raw_len.isascii() and raw_len.isdigit() else None
    if expected_len is not None and expected_len > ESPN_NFL_MAX_BODY_BYTES:
        raise EspnNflPbpFeaturesError(
            f"ESPN payload event={event_id} exceeded {ESPN_NFL_MAX_BODY_BYTES} bytes"
        )
    raw_stream = response.raw
    if raw_stream is None:
        raise EspnNflPbpFeaturesError(f"ESPN missing raw response stream event={event_id} ({url})")
    decomp = zlib.decompressobj(_GZIP_WBITS) if is_gzip else None
    wire_bytes = 0
    body = bytearray()
    for chunk in raw_stream.stream(ESPN_NFL_FETCH_CHUNK_BYTES, decode_content=False):
        if not chunk:
            continue
        wire_bytes += len(chunk)
        if wire_bytes > ESPN_NFL_MAX_BODY_BYTES:
            raise EspnNflPbpFeaturesError(
                f"ESPN payload event={event_id} exceeded {ESPN_NFL_MAX_BODY_BYTES} bytes"
            )
        if decomp is None:
            _append_bounded_bytes(body, chunk, event_id=event_id)
        else:
            _decompress_bounded_chunk(decomp, chunk, body, event_id=event_id, url=url)
    if (
        expected_len is not None
        and not response.headers.get("Transfer-Encoding")
        and wire_bytes != expected_len
    ):
        raise urllib3.exceptions.ProtocolError(
            f"incomplete response body: read {wire_bytes} of {expected_len} bytes"
        )
    if decomp is not None:
        _flush_bounded_gzip(decomp, body, event_id=event_id, url=url)
    return bytes(body)


def _decode_bounded_json_object(
    response: requests.Response, *, event_id: str, url: str
) -> Mapping[str, object]:
    raw_bytes = _read_bounded_response_bytes(response, event_id=event_id, url=url)
    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise EspnNflPbpFeaturesError(
            f"ESPN malformed JSON payload event={event_id} ({url})"
        ) from exc
    if not isinstance(raw, Mapping):
        raise EspnNflPbpFeaturesError(
            f"ESPN response event={event_id} ({url}): expected JSON object"
        )
    return raw


class PoliteEspnNflPbpFetcher:
    """Single-worker paced ESPN NFL summary + Core ``/plays`` fetcher with backoff & breaker."""

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        config: EspnPoliteFetchConfig | None = None,
    ) -> None:
        resolved = config or EspnPoliteFetchConfig(
            min_interval_seconds=ESPN_MIN_REQUEST_INTERVAL_SECONDS,
            max_attempts=ESPN_MAX_ATTEMPTS,
            backoff_base_seconds=ESPN_BACKOFF_BASE_SECONDS,
            max_consecutive_throttles=ESPN_MAX_CONSECUTIVE_THROTTLE_RESPONSES,
        )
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

    def _get_json_object(
        self, url: str, params: Mapping[str, str], *, event_id: str
    ) -> Mapping[str, object]:
        detail = "no attempt made"
        for attempt in range(self._max_attempts):
            self._pace()
            try:
                with closing(
                    self._session.get(
                        url,
                        params=params,
                        timeout=ESPN_REQUEST_TIMEOUT_SECONDS,
                        headers={"Accept-Encoding": "identity"},
                        allow_redirects=False,
                        stream=True,
                    )
                ) as response:
                    if response.status_code in _REDIRECT_STATUSES:
                        raise EspnNflPbpFeaturesError(
                            f"ESPN redirect refused event={event_id} status={response.status_code}"
                        )
                    if response.status_code == HTTPStatus.OK:
                        self._consecutive_throttled = 0
                        return _decode_bounded_json_object(response, event_id=event_id, url=url)
                    detail = f"HTTP {response.status_code} for event={event_id}"
                    if response.status_code == HTTPStatus.NOT_FOUND:
                        raise EspnRequestError(url, detail, False, response.status_code)
                    if response.status_code in _THROTTLE_STATUSES:
                        self._consecutive_throttled += 1
                        if self._consecutive_throttled >= self._max_consecutive_throttles:
                            raise EspnRequestError(
                                url,
                                f"{detail} x{self._consecutive_throttled}",
                                True,
                                response.status_code,
                            )
            except (requests.RequestException, urllib3.exceptions.HTTPError) as exc:
                detail = f"{stored_class_name(exc)}: {exc}"
            logger.warning(
                "espn_nfl_pbp_fetch_failed",
                extra={"event_id": event_id, "attempt": attempt + 1, "detail": detail},
            )
            if attempt + 1 < self._max_attempts:
                self._sleep(self._backoff_base_seconds * (2**attempt))
        raise EspnRequestError(url, detail, False)

    def fetch(self, event_id: str) -> NflPbpRawBundle:
        """Fetch sanitized ``summary`` + all pages of Core ``/plays`` for ``event_id``."""
        if not is_valid_espn_event_id(event_id):
            raise EspnNflPbpFeaturesError(f"invalid ESPN event_id {event_id!r}")
        summary_url = ESPN_SUMMARY_URL_TEMPLATE.format(sport="football", league="nfl")
        raw_summary = self._get_json_object(summary_url, {"event": event_id}, event_id=event_id)
        summary = sanitize_nfl_summary_without_injuries(raw_summary)

        core_url = ESPN_NFL_CORE_PLAYS_URL_TEMPLATE.format(event_id=event_id)
        core_items: list[object] = []
        for page in range(1, ESPN_NFL_CORE_PLAYS_MAX_PAGES + 1):
            payload = self._get_json_object(
                core_url,
                {"limit": str(ESPN_NFL_CORE_PLAYS_PAGE_LIMIT), "page": str(page)},
                event_id=event_id,
            )
            items = payload.get("items")
            if not isinstance(items, list):
                raise EspnNflPbpFeaturesError(
                    f"ESPN Core /plays event={event_id} page={page}: missing items list"
                )
            core_items.extend(items)
            page_count = payload.get("pageCount")
            if not isinstance(page_count, int) or page >= page_count:
                break
        return NflPbpRawBundle(summary=summary, core_plays=_sanitize_core_plays(core_items))


def _load_artifact_bundle_if_cached(slug: str, event_id: str) -> NflPbpRawBundle | None:
    del event_id
    backend = get_storage_backend()
    key = nfl_pbp_raw_cache_key(slug)
    if not backend.exists(key):
        return None
    raw = json.loads(backend.read_bytes(key).decode("utf-8"))
    if not isinstance(raw, Mapping):
        return None
    summary_raw = raw.get("summary")
    core_raw = raw.get("core_plays")
    if not isinstance(summary_raw, Mapping) or not isinstance(core_raw, list):
        return None
    return NflPbpRawBundle(
        summary=sanitize_nfl_summary_without_injuries(summary_raw),
        core_plays=_sanitize_core_plays(core_raw),
    )


def _store_artifact_bundle(slug: str, bundle: NflPbpRawBundle) -> None:
    payload = {
        "summary": sanitize_nfl_summary_without_injuries(
            cast(Mapping[str, object], bundle.summary)
        ),
        "core_plays": list(_sanitize_core_plays(bundle.core_plays)),
    }
    get_storage_backend().write_bytes(
        nfl_pbp_raw_cache_key(slug), json.dumps(payload).encode("utf-8")
    )


@dataclass(frozen=True)
class EspnNflPbpFeaturesPorts:
    """Injectable network, artifact-cache, and pacing boundaries for deterministic testing."""

    get_json: JsonGet = bounded_json_get
    load_cached_bundle: LoadCachedNflPbp = _load_artifact_bundle_if_cached
    store_cached_bundle: StoreCachedNflPbp = _store_artifact_bundle
    fetch_bundle: FetchNflPbpBundle | None = None
    sleep: Callable[[float], None] = time.sleep
    monotonic: Callable[[], float] = time.monotonic


@dataclass(frozen=True)
class NflPbpTarget:
    """One resolved Polymarket/ESPN NFL game ready for causal PBP feature ingestion."""

    instrument_id: str
    slug: str
    espn_event_id: str
    slug_away_code: str
    slug_home_code: str


@dataclass(frozen=True)
class EspnNflPbpFeaturesRunResult:
    """Structured outcome of one :func:`run_espn_nfl_pbp_features_job` execution."""

    targets_discovered: int
    games_ingested: tuple[str, ...]
    games_cache_hits: int
    games_http_fetched: int
    games_already_stored_skipped: tuple[str, ...]
    games_not_final_skipped: tuple[str, ...]
    games_not_played_skipped: tuple[str, ...]
    observations_written: int
    dry_run: bool


def _parse_and_validate_nfl_slug(raw_id: str) -> tuple[str, str, str]:
    bare = raw_id.removeprefix(SPORTS_PREFIX)
    try:
        parsed = parse_polymarket_nfl_slug(bare)
    except ValueError as exc:
        raise SourceCannotServeInstrumentError(
            CLIENT_ESPN_NFL_PBP_FEATURES,
            raw_id,
            f"{CLIENT_ESPN_NFL_PBP_FEATURES} scope is strictly NFL; {exc}",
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
) -> tuple[tuple[NflPbpTarget, ...], tuple[date, date]]:
    start, end = window
    if end < start:
        raise ValueError(
            f"{ESPN_NFL_PBP_FEATURES_CLI_NAME} window end {end.isoformat()} precedes "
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
        chosen_slugs = sorted(
            {slug for slug in matched_by_slug if _is_canonical_nfl_slug(slug)} | set(explicit_slugs)
        )
    else:
        chosen_slugs = sorted(set(explicit_slugs))

    targets: list[NflPbpTarget] = []
    for slug in chosen_slugs:
        matched = matched_by_slug.get(slug)
        if matched is None:
            raise SourceCannotServeInstrumentError(
                CLIENT_ESPN_NFL_PBP_FEATURES,
                f"{SPORTS_PREFIX}{slug}",
                f"no matched ESPN/Polymarket NFL game for slug {slug!r}",
            )
        _, away_code, home_code = _parse_and_validate_nfl_slug(slug)
        targets.append(
            NflPbpTarget(
                instrument_id=f"{SPORTS_PREFIX}{slug}",
                slug=slug,
                espn_event_id=matched.espn_event_id,
                slug_away_code=away_code,
                slug_home_code=home_code,
            )
        )
    return tuple(targets), (query_start, query_end)


def _load_window_scoreboard_state(
    targets: Sequence[NflPbpTarget],
    query_window: tuple[date, date],
    get_json: JsonGet,
) -> tuple[dict[str, NflScheduleGame], frozenset[str]]:
    first_day = query_window[0] - timedelta(days=1)
    last_day = query_window[1] + timedelta(days=1)

    by_event: dict[str, NflScheduleGame] = {}
    not_played_ids: set[str] = set()
    day = first_day
    while day <= last_day:
        day_games, day_not_played = fetch_nfl_scoreboard_day(day, get_json)
        for game in day_games:
            by_event[game.espn_event_id] = game
        not_played_ids.update(day_not_played)
        day += timedelta(days=1)

    for target in targets:
        if target.espn_event_id in not_played_ids:
            continue
        espn_game = by_event.get(target.espn_event_id)
        if espn_game is None:
            raise EspnNflPbpFeaturesError(
                f"ESPN scoreboard event {target.espn_event_id} missing for matched target "
                f"{target.instrument_id!r}"
            )
        if (
            espn_game.home_team_code != target.slug_home_code
            or espn_game.away_team_code != target.slug_away_code
        ):
            raise EspnNflPbpFeaturesError(
                f"home/away orientation mismatch for {target.instrument_id!r}: "
                f"slug has away={target.slug_away_code}, home={target.slug_home_code} "
                f"but ESPN event {target.espn_event_id} has "
                f"away={espn_game.away_team_code}, home={espn_game.home_team_code}"
            )
    return by_event, frozenset(not_played_ids)


def _all_fields_already_stored(scope: FieldJobScope, instrument_id: str) -> bool:
    for field_name in ESPN_NFL_PBP_FEATURES_FIELD_NAMES:
        row = scope.catalog.get_availability(
            field_name, instrument_id, CLIENT_ESPN_NFL_PBP_FEATURES
        )
        if row is None or row.status is not AvailabilityStatus.CACHED:
            return False
        if not scope.store.series_exists(field_name, instrument_id):
            return False
    return True


def _dry_run_result(
    scope: FieldJobScope,
    targets: Sequence[NflPbpTarget],
    events: list[dict[str, object]] | None,
) -> EspnNflPbpFeaturesRunResult:
    emit_window_plan_event(
        WindowEventTarget(logger, scope, events, client=CLIENT_ESPN_NFL_PBP_FEATURES),
        "espn_nfl_pbp_features_dry_run",
        target_instruments=[t.instrument_id for t in targets],
    )
    return EspnNflPbpFeaturesRunResult(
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
    target: NflPbpTarget,
    bundle: NflPbpRawBundle,
) -> int:
    snapshots = parse_nfl_pbp_features(
        bundle.summary,
        core_plays=bundle.core_plays,
        expected_home_code=target.slug_home_code,
        expected_away_code=target.slug_away_code,
        game_label=target.instrument_id,
    )
    obs_by_field = nfl_pbp_feature_observations(snapshots)
    return write_and_stamp_field_series(
        scope,
        instrument_id=target.instrument_id,
        field_names=ESPN_NFL_PBP_FEATURES_FIELD_NAMES,
        observations_by_field=obs_by_field,
        policy=FieldSeriesStampPolicy(client=CLIENT_ESPN_NFL_PBP_FEATURES),
    ).observations_written


def _emit_job_done(
    scope: FieldJobScope,
    result: EspnNflPbpFeaturesRunResult,
    events: list[dict[str, object]] | None,
) -> EspnNflPbpFeaturesRunResult:
    emit_window_done_event(
        WindowEventTarget(logger, scope, events, client=CLIENT_ESPN_NFL_PBP_FEATURES),
        "espn_nfl_pbp_features_job_done",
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


def run_espn_nfl_pbp_features_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: EspnNflPbpFeaturesPorts | None = None,
) -> EspnNflPbpFeaturesRunResult:
    """Ingest causal in-game ESPN NFL PBP features over ``scope``."""
    resolved_ports = ports or EspnNflPbpFeaturesPorts()
    paced_get = paced_espn_json_get(
        resolved_ports.get_json,
        sleep=resolved_ports.sleep,
        monotonic=resolved_ports.monotonic,
    )
    get_json = memoized_json_get(paced_get)
    targets, query_window = _discover_targets(scope.instruments, (scope.start, scope.end), get_json)
    if dry_run:
        return _dry_run_result(scope, targets, events)

    register_definitions(scope.catalog, list(nfl_pbp_features_field_definitions()))
    if not targets:
        return _emit_job_done(
            scope,
            EspnNflPbpFeaturesRunResult(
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
    bundle_fetcher = (
        resolved_ports.fetch_bundle
        or PoliteEspnNflPbpFetcher(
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
        if not by_event[target.espn_event_id].completed:
            not_final_skipped.append(target.instrument_id)
            continue
        if scope.write_mode is FieldSeriesWriteMode.APPEND_NEWER and _all_fields_already_stored(
            scope, target.instrument_id
        ):
            already_stored_skipped.append(target.instrument_id)
            continue

        cached = resolved_ports.load_cached_bundle(target.slug, target.espn_event_id)
        if cached is not None and nfl_summary_is_completed(cached.summary):
            bundle = cached
            cache_hits += 1
        else:
            raw_bundle = bundle_fetcher(target.espn_event_id)
            bundle = NflPbpRawBundle(
                summary=sanitize_nfl_summary_without_injuries(
                    cast(Mapping[str, object], raw_bundle.summary)
                ),
                core_plays=_sanitize_core_plays(raw_bundle.core_plays),
            )
            http_fetched += 1
            if not nfl_summary_is_completed(bundle.summary):
                not_final_skipped.append(target.instrument_id)
                continue
            resolved_ports.store_cached_bundle(target.slug, bundle)

        total_obs += _write_target_features(scope, target, bundle)
        ingested.append(target.instrument_id)

    return _emit_job_done(
        scope,
        EspnNflPbpFeaturesRunResult(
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
    """``IngestionSource`` runner entrypoint for ``espn_nfl_pbp_features``."""
    scope = windowed_job_scope(
        CLIENT_ESPN_NFL_PBP_FEATURES,
        request,
        ctx,
        write_mode=ctx.write_mode,
    )
    result = run_espn_nfl_pbp_features_job(
        scope=scope,
        dry_run=ctx.dry_run,
        events=ctx.events,
    )
    if result.dry_run:
        return IngestionOutcome(
            client=CLIENT_ESPN_NFL_PBP_FEATURES,
            field_names=ESPN_NFL_PBP_FEATURES_FIELD_NAMES,
            instruments_ingested=(),
            observations_written=0,
        )
    return build_ingestion_outcome(
        ctx.catalog,
        client=CLIENT_ESPN_NFL_PBP_FEATURES,
        field_names=ESPN_NFL_PBP_FEATURES_FIELD_NAMES,
        instruments=result.games_ingested,
    )
