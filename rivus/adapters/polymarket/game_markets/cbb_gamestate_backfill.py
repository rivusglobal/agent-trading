"""Sliceable, polite CBB ``sg_*`` gamestate backfill with sanitized summary write-through cache.

Backfills causal play-by-play box-score columns (FG/3P/FT/REB/TOV/AST) onto per-game CBB
``SPORTS_GAME_GAMESTATE`` parquets across an explicit ``[start, end]`` date slice while caching
sanitized ``{"header", "plays"}`` summaries to ``espn/cbb/summary/{slug}.json.gz`` (never storing
``injuries`` or reading ``boxscore``).

- ``dry_run=True`` (default): inspects stored Blob keys in ``[start, end]`` with zero HTTP calls
  and zero storage writes.
- ``dry_run=False``: discovers matched CBB games chunk-by-chunk strictly within ``[start, end]``,
  skips games whose stored gamestate parquet already has all box-score columns and whose summary
  cache exists (unless ``force_refresh=True``), reuses cached summaries when present, and fetches
  uncached summaries sequentially through :class:`PoliteEspnCbbSummaryFetcher` (0.8s min interval,
  exponential backoff, hard 3-consecutive 403/429 circuit breaker).
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, timedelta

from rivus.adapters.espn.cbb_summary_cache import (
    CBB_SUMMARY_CACHE_PREFIX,
    PoliteEspnCbbSummaryFetcher,
    load_cached_cbb_summary,
    slug_from_cbb_summary_cache_key,
    store_cached_cbb_summary,
)
from rivus.adapters.espn.nba_pbp_features_job import EspnPoliteFetchConfig, paced_espn_json_get
from rivus.adapters.espn.nfl_summary_parser import (
    espn_game_state,
    parse_nfl_summary,
    summary_has_plays,
)
from rivus.adapters.espn.play_row_frame import (
    BASKETBALL_BOXSCORE_PARQUET_COLUMNS,
    parquet_has_columns,
    rows_to_frame,
)
from rivus.adapters.polymarket.game_markets.bounded_json_get import bounded_json_get
from rivus.adapters.polymarket.game_markets.league_window_join import join_league_window
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import (
    object_key,
    parquet_bytes,
    plan_sports_objects,
    slug_day,
)
from rivus.adapters.polymarket.game_markets.sports_bar_types import (
    SportsBarDrop,
    SportsBarDropReason,
    SportsBarPlan,
)
from rivus.adapters.polymarket.game_markets.sports_gamestate_ingest import FetchSummary
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.closure.constant import SPORTS_GAMESTATE_SUFFIX
from rivus.core.market_data.closure.types import ClosureObjectKind
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.prediction_markets.discovery.constant import SPORTS_GAME_BAR_KEY_PREFIX
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import league_spec
from rivus.core.prediction_markets.game_market.nba_bar_file_span import (
    sports_game_gamestate_spans,
    sports_game_spans,
)

logger = logging.getLogger(__name__)

_CBB_CODE = "cbb"
_STATE_FINAL = "post"
DEFAULT_CBB_BACKFILL_CHUNK_DAYS = 14


@dataclass(frozen=True)
class CbbGamestateBackfillConfig:
    """Explicit slice and politeness parameters for one CBB gamestate backfill run."""

    start: date
    end: date
    dry_run: bool = True
    force_refresh: bool = False
    chunk_days: int = DEFAULT_CBB_BACKFILL_CHUNK_DAYS
    limit: int | None = None
    fetch_config: EspnPoliteFetchConfig = EspnPoliteFetchConfig()

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(
                f"CBB backfill end {self.end.isoformat()} precedes start {self.start.isoformat()}"
            )
        if self.chunk_days < 1:
            raise ValueError(f"chunk_days must be >= 1, got {self.chunk_days}")
        if self.limit is not None and self.limit < 1:
            raise ValueError(f"limit must be >= 1 when set, got {self.limit}")


@dataclass(frozen=True)
class CbbGamestateBackfillPorts:
    """Injectable boundaries for deterministic offline testing."""

    get_json: JsonGet = bounded_json_get
    backend: Callable[[], StorageBackend] = get_storage_backend
    fetch_summary: FetchSummary | None = None
    sleep: Callable[[float], None] = time.sleep
    monotonic: Callable[[], float] = time.monotonic


@dataclass(frozen=True)
class CbbGamestateBackfillResult:
    """Structured summary of one CBB gamestate backfill run."""

    start: date
    end: date
    dry_run: bool
    discovered: int
    skipped_already_upgraded: int
    cache_hits: int
    http_fetched: int
    produced: int
    rows_written: int
    dropped_by_reason: tuple[tuple[str, int], ...]


def _date_chunks(start: date, end: date, chunk_days: int) -> Iterator[tuple[date, date]]:
    cursor = start
    step = timedelta(days=chunk_days - 1)
    while cursor <= end:
        chunk_end = min(cursor + step, end)
        yield (cursor, chunk_end)
        cursor = chunk_end + timedelta(days=1)


def _matching_slug_for_gamestate_key(
    key: str,
    league_code: str,
    freq: str,
    gs_slugs: frozenset[str],
) -> str | None:
    prefix = f"{SPORTS_GAME_BAR_KEY_PREFIX}{league_code}-"
    if not key.startswith(prefix):
        return None
    marker = f"_{freq}_"
    rest = key[len(SPORTS_GAME_BAR_KEY_PREFIX) :]
    slug, sep, _ = rest.partition(marker)
    if not sep or slug not in gs_slugs:
        return None
    return slug


def _index_existing_cbb_storage(
    league: LeagueSpec,
    backend: StorageBackend,
) -> tuple[frozenset[str], dict[str, set[str]], set[str]]:
    """List CBB bar slugs, gamestate keys by slug, and cached summary slugs once."""
    freq = league.bar_frequency.value
    bar_prefix = f"{SPORTS_GAME_BAR_KEY_PREFIX}{league.code}-"
    raw_keys = list(backend.list_keys(bar_prefix))
    bar_slugs = frozenset(sports_game_spans(raw_keys, freq))
    gs_slugs = frozenset(sports_game_gamestate_spans(raw_keys, freq))
    gs_keys_by_slug: dict[str, set[str]] = {}
    for key in raw_keys:
        if not key.endswith(SPORTS_GAMESTATE_SUFFIX):
            continue
        matched_slug = _matching_slug_for_gamestate_key(key, league.code, freq, gs_slugs)
        if matched_slug is not None:
            gs_keys_by_slug.setdefault(matched_slug, set()).add(key)
    cached_slugs: set[str] = set()
    for cache_key in backend.list_keys(CBB_SUMMARY_CACHE_PREFIX):
        cached_slug = slug_from_cbb_summary_cache_key(cache_key)
        if cached_slug is not None:
            cached_slugs.add(cached_slug)
    return bar_slugs, gs_keys_by_slug, cached_slugs


def _stored_gamestate_is_upgraded(
    existing_keys: set[str] | None,
    backend: StorageBackend,
) -> bool:
    if not existing_keys or len(existing_keys) != 1:
        return False
    key = next(iter(existing_keys))
    return parquet_has_columns(backend.read_bytes(key), BASKETBALL_BOXSCORE_PARQUET_COLUMNS)


def _dry_run_backfill(
    config: CbbGamestateBackfillConfig,
    bar_slugs: frozenset[str],
    gs_keys_by_slug: dict[str, set[str]],
    cached_slugs: set[str],
    backend: StorageBackend,
) -> CbbGamestateBackfillResult:
    in_slice = sorted(
        slug
        for slug in (bar_slugs | gs_keys_by_slug.keys())
        if config.start <= slug_day(slug) <= config.end
    )
    if config.limit is not None:
        in_slice = in_slice[: config.limit]
    already_upgraded = 0
    cache_hits = 0
    http_needed = 0
    for slug in in_slice:
        has_cache = slug in cached_slugs
        if (
            not config.force_refresh
            and has_cache
            and _stored_gamestate_is_upgraded(gs_keys_by_slug.get(slug), backend)
        ):
            already_upgraded += 1
            continue
        if not config.force_refresh and has_cache:
            cache_hits += 1
        else:
            http_needed += 1
    logger.info(
        "cbb_gamestate_backfill_dry_run",
        extra={
            "start": config.start.isoformat(),
            "end": config.end.isoformat(),
            "discovered": len(in_slice),
            "skipped_already_upgraded": already_upgraded,
            "cache_hits_planned": cache_hits,
            "http_fetches_planned": http_needed,
            "writes": 0,
        },
    )
    return CbbGamestateBackfillResult(
        start=config.start,
        end=config.end,
        dry_run=True,
        discovered=len(in_slice),
        skipped_already_upgraded=already_upgraded,
        cache_hits=cache_hits,
        http_fetched=0,
        produced=0,
        rows_written=0,
        dropped_by_reason=(),
    )


@dataclass
class _BackfillCounters:
    discovered: int = 0
    skipped_already_upgraded: int = 0
    cache_hits: int = 0
    http_fetched: int = 0
    produced: int = 0
    rows_written: int = 0
    attempted: int = 0
    drops: Counter[str] | None = None

    def __post_init__(self) -> None:
        if self.drops is None:
            self.drops = Counter()

    def record_drop(self, drop: SportsBarDrop) -> None:
        assert self.drops is not None
        self.drops[drop.reason.value] += 1


@dataclass(frozen=True)
class _BackfillRuntime:
    config: CbbGamestateBackfillConfig
    league: LeagueSpec
    get_json: JsonGet
    fetch_summary: FetchSummary
    backend: StorageBackend
    gs_keys_by_slug: dict[str, set[str]]
    cached_slugs: set[str]
    seen_slugs: set[str]
    counters: _BackfillCounters


def _upgrade_one_cbb_game(
    plan: SportsBarPlan,
    event_id: str,
    runtime: _BackfillRuntime,
) -> tuple[SportsBarDrop | int, bool, bool]:
    """Return ``(outcome, used_cache, fetched_http)`` for one game."""
    backend = runtime.backend
    league = runtime.league
    has_cache = plan.slug in runtime.cached_slugs
    existing_keys = runtime.gs_keys_by_slug.get(plan.slug)
    used_cache = False
    fetched_http = False
    summary = None
    if has_cache and not runtime.config.force_refresh:
        summary = load_cached_cbb_summary(plan.slug, backend)
        if summary is not None and espn_game_state(summary) == _STATE_FINAL:
            used_cache = True
        else:
            summary = None
    if summary is None:
        summary = runtime.fetch_summary(league, event_id)
        fetched_http = True

    state = espn_game_state(summary)
    if state != _STATE_FINAL:
        return (
            SportsBarDrop(
                plan.slug,
                SportsBarDropReason.NOT_FINAL,
                f"ESPN event {event_id} state is {state!r}",
            ),
            used_cache,
            fetched_http,
        )
    if not summary_has_plays(summary, league.parser_key):
        return (
            SportsBarDrop(
                plan.slug,
                SportsBarDropReason.NO_PLAYS,
                f"ESPN event {event_id} lists no play",
            ),
            used_cache,
            fetched_http,
        )
    try:  # boundary: one malformed vendor game drops cleanly without aborting the slice
        rows = parse_nfl_summary(summary, league.parser_key)
    except ValueError as exc:
        return (
            SportsBarDrop(
                plan.slug,
                SportsBarDropReason.MALFORMED_SUMMARY,
                f"ESPN event {event_id}: {exc}",
            ),
            used_cache,
            fetched_http,
        )
    if not rows[-1].ended:
        return (
            SportsBarDrop(
                plan.slug,
                SportsBarDropReason.NOT_FINAL,
                f"ESPN event {event_id} is post but not completed",
            ),
            used_cache,
            fetched_http,
        )

    frame = rows_to_frame(rows)
    kind = ClosureObjectKind.SPORTS_GAME_GAMESTATE
    key = object_key(plan, kind, frame["timestamp"].min(), frame["timestamp"].max())
    conflicting = [k for k in (existing_keys or set()) if k != key]
    if conflicting:
        return (
            SportsBarDrop(
                plan.slug,
                SportsBarDropReason.CONFLICTING_OBJECT,
                f"{sorted(conflicting)} holds a different date span for {plan.slug}",
            ),
            used_cache,
            fetched_http,
        )

    if fetched_http or not has_cache:
        store_cached_cbb_summary(plan.slug, summary, backend)
    backend.write_bytes(key, parquet_bytes(frame))
    runtime.gs_keys_by_slug.setdefault(plan.slug, set()).add(key)
    return (len(rows), used_cache, fetched_http)


def _process_backfill_chunk(
    chunk_window: tuple[date, date],
    runtime: _BackfillRuntime,
) -> bool:
    """Process one date chunk; return True when the configured ``limit`` has been reached."""
    config = runtime.config
    counters = runtime.counters
    c_start, c_end = chunk_window
    joined, _ = join_league_window(runtime.league, c_start, c_end, runtime.get_json)
    matched = [
        game
        for game in sorted(joined.matched, key=lambda g: g.slug)
        if c_start <= slug_day(game.slug) <= c_end and game.slug not in runtime.seen_slugs
    ]
    if not matched:
        return False
    plans_by_slug = {
        plan.slug: plan
        for plan in plan_sports_objects(
            [g.slug for g in matched],
            (config.start, config.end),
            ClosureObjectKind.SPORTS_GAME_GAMESTATE,
        )
    }
    for game in matched:
        if config.limit is not None and counters.attempted >= config.limit:
            return True
        runtime.seen_slugs.add(game.slug)
        counters.discovered += 1
        counters.attempted += 1
        has_cache = game.slug in runtime.cached_slugs
        existing_keys = runtime.gs_keys_by_slug.get(game.slug)
        if (
            not config.force_refresh
            and has_cache
            and _stored_gamestate_is_upgraded(existing_keys, runtime.backend)
        ):
            counters.skipped_already_upgraded += 1
            continue
        outcome, used_cache, fetched_http = _upgrade_one_cbb_game(
            plans_by_slug[game.slug],
            game.espn_event_id,
            runtime,
        )
        if used_cache:
            counters.cache_hits += 1
        if fetched_http:
            counters.http_fetched += 1
        if isinstance(outcome, SportsBarDrop):
            counters.record_drop(outcome)
            continue
        counters.produced += 1
        counters.rows_written += outcome
        runtime.cached_slugs.add(game.slug)
    logger.info(
        "cbb_gamestate_backfill_chunk_done",
        extra={
            "chunk_start": c_start.isoformat(),
            "chunk_end": c_end.isoformat(),
            "discovered": counters.discovered,
            "produced": counters.produced,
            "skipped_already_upgraded": counters.skipped_already_upgraded,
            "cache_hits": counters.cache_hits,
            "http_fetched": counters.http_fetched,
        },
    )
    return config.limit is not None and counters.attempted >= config.limit


def run_cbb_gamestate_backfill(
    config: CbbGamestateBackfillConfig,
    *,
    ports: CbbGamestateBackfillPorts | None = None,
) -> CbbGamestateBackfillResult:
    """Run one sliceable CBB ``sg_*`` gamestate backfill over ``[config.start, config.end]``."""
    resolved_ports = ports or CbbGamestateBackfillPorts()
    league = league_spec(_CBB_CODE)
    backend = resolved_ports.backend()
    bar_slugs, gs_keys_by_slug, cached_slugs = _index_existing_cbb_storage(league, backend)
    if config.dry_run:
        return _dry_run_backfill(config, bar_slugs, gs_keys_by_slug, cached_slugs, backend)

    paced_get = memoized_json_get(
        paced_espn_json_get(
            resolved_ports.get_json,
            sleep=resolved_ports.sleep,
            monotonic=resolved_ports.monotonic,
            min_interval_seconds=config.fetch_config.min_interval_seconds,
        )
    )
    fetch_summary = (
        resolved_ports.fetch_summary
        or PoliteEspnCbbSummaryFetcher(
            sleep=resolved_ports.sleep,
            monotonic=resolved_ports.monotonic,
            config=config.fetch_config,
        ).fetch
    )
    counters = _BackfillCounters()
    runtime = _BackfillRuntime(
        config=config,
        league=league,
        get_json=paced_get,
        fetch_summary=fetch_summary,
        backend=backend,
        gs_keys_by_slug=gs_keys_by_slug,
        cached_slugs=cached_slugs,
        seen_slugs=set(),
        counters=counters,
    )
    for chunk in _date_chunks(config.start, config.end, config.chunk_days):
        if _process_backfill_chunk(chunk, runtime):
            break
    assert counters.drops is not None
    dropped_pairs = tuple(sorted(counters.drops.items()))
    logger.info(
        "cbb_gamestate_backfill_done",
        extra={
            "start": config.start.isoformat(),
            "end": config.end.isoformat(),
            "discovered": counters.discovered,
            "skipped_already_upgraded": counters.skipped_already_upgraded,
            "cache_hits": counters.cache_hits,
            "http_fetched": counters.http_fetched,
            "produced": counters.produced,
            "rows_written": counters.rows_written,
            "dropped_by_reason": dict(dropped_pairs),
        },
    )
    return CbbGamestateBackfillResult(
        start=config.start,
        end=config.end,
        dry_run=False,
        discovered=counters.discovered,
        skipped_already_upgraded=counters.skipped_already_upgraded,
        cache_hits=counters.cache_hits,
        http_fetched=counters.http_fetched,
        produced=counters.produced,
        rows_written=counters.rows_written,
        dropped_by_reason=dropped_pairs,
    )
