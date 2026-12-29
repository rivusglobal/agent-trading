"""One sports game-market bar ingestion run: the body of ``sports-game-bars``.

* Gamma + the ESPN scoreboard are joined (the universe resolver's own join) to find the game's
  ESPN home team, and the game's moneyline market becomes a ``PredictionContractSpec``;
* the combined (YES + NO token) trade tape is aggregated into bars at the table frequency by the
  injected ``fetch_bars`` (production: ``PolymarketBarSource``); buckets with no trade are absent
  (NaN to every reader), never filled;
* the bars are written as ONE per-game object at the key the closure reads
  (:func:`~rivus.core.market_data.closure.object.source_prefix` + the bars' first/last UTC day)
  with the stamp marker beside it.

A named game that yields no object for a known reason is a typed :class:`SportsBarDrop` with a
counted reason. SO-13: a failing ESPN scoreboard day drops only the games within a day of it
(``ESPN_DAY_UNAVAILABLE`` / ``ESPN_CONFIG_ERROR``); a window where nothing joined because of it, or
Gamma unreadable, raises. Any other error (an empty contract window, an HTTP failure) propagates and
aborts the run: games already written stay written, later games are not attempted.
:func:`plan_sports_bars` needs no network and is what a dry run reports.
"""

from __future__ import annotations

import io
import logging
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from datetime import date, datetime, timedelta

import pandas as pd

from rivus.adapters.polymarket.constant import GAME_BARS_RECENT_GAME_DAYS
from rivus.adapters.polymarket.game_markets.fetch_failure import describe_fetch_failure
from rivus.adapters.polymarket.game_markets.game_join_types import GameMarketJoinResult
from rivus.adapters.polymarket.game_markets.league_window_join import join_league_window
from rivus.adapters.polymarket.game_markets.spec_resolver import (
    resolve_game_market_spec,
    resolve_venue_only_game_market_spec,
)
from rivus.adapters.polymarket.game_markets.sports_bar_types import (
    SportsBarDrop,
    SportsBarDropReason,
    SportsBarIngestResult,
    SportsBarPlan,
)
from rivus.adapters.polymarket.market_data.errors import PolymarketFeedHorizonError
from rivus.adapters.polymarket.resolution_stage import (
    DURABLE_CACHE_WRITE_ERRORS,
    is_readonly_storage_denial,
)
from rivus.core.infra.storage.base import (
    ConditionalWriteBackend,
    StorageBackend,
    StorageWriteConflictError,
)
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text
from rivus.core.market_data.bars.timestamp_convention import stamped_parquet_bytes
from rivus.core.market_data.client import Bar
from rivus.core.market_data.closure.constant import SPORTS_BARS_SUFFIX, SPORTS_GAMESTATE_SUFFIX
from rivus.core.market_data.closure.object import is_object_filename, source_prefix
from rivus.core.market_data.closure.types import ClosureObjectKind, ClosureObjectRequirement
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.discovery.constant import SPORTS_GAME_BAR_KEY_PREFIX
from rivus.core.prediction_markets.discovery.game_spec_store import GameSpecStore
from rivus.core.prediction_markets.game_market.bar_manifest import (
    GameBarManifestKind,
    batch_game_bar_manifest_updates,
    record_game_bar_keys,
)
from rivus.core.prediction_markets.game_market.constant import GAME_MARKET_INSTRUMENT_PREFIX
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.game_slug_league import (
    base_game_slug,
    league_of_slug,
)
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.nba_bar_file_span import (
    sports_game_gamestate_spans,
    sports_game_spans,
)
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

logger = logging.getLogger(__name__)

_SLUG_DATE_CHARS = len("YYYY-MM-DD")

# Spec refusals that are the game's own state, not a failure to read it.
_SPEC_CHECK_REASONS: dict[str | None, SportsBarDropReason] = {
    "not_closed": SportsBarDropReason.NOT_CLOSED,
    "moneyline_count": SportsBarDropReason.NO_WINNER_MARKET,
}

FetchBars = Callable[[PredictionContractSpec, str], list[Bar]]


def slug_day(slug: str) -> date:
    return date.fromisoformat(base_game_slug(slug)[-_SLUG_DATE_CHARS:])


def played_recently(slugs: Sequence[str], window_end: date) -> bool:
    """True when one of ``slugs`` was played in the days just before ``window_end``."""
    first = window_end - timedelta(days=GAME_BARS_RECENT_GAME_DAYS)
    return any(first <= slug_day(slug) < window_end for slug in slugs)


def plan_sports_objects(
    slugs: Sequence[str], window: tuple[date, date], kind: ClosureObjectKind
) -> tuple[SportsBarPlan, ...]:
    """The plan of each named slug's ``kind`` object, in sorted order; no network.

    Raises ``UnknownLeagueError`` for a slug whose league has no table row and ``ValueError`` for
    a prefixed id, an empty list, a slug not ending in ``-YYYY-MM-DD`` or one dated outside
    ``window`` (the window is a statement of intent: a slug outside it is a mistake).
    """
    if not slugs:
        raise ValueError("sports-game-bars needs explicit game slugs (--instruments).")
    first_day, last_day = window
    plans: list[SportsBarPlan] = []
    for slug in sorted(set(slugs)):
        if slug.startswith(GAME_MARKET_INSTRUMENT_PREFIX):
            raise ValueError(f"pass the bare slug, not the instrument id: {slug!r}")
        frequency = league_of_slug(slug).bar_frequency.value
        if not first_day <= slug_day(slug) <= last_day:
            raise ValueError(f"{slug!r} is dated outside the window {first_day}..{last_day}")
        instrument_id = f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}"
        requirement = ClosureObjectRequirement(kind, instrument_id, frequency)
        plans.append(SportsBarPlan(slug, instrument_id, frequency, source_prefix(requirement)))
    return tuple(plans)


def plan_sports_bars(slugs: Sequence[str], window: tuple[date, date]) -> tuple[SportsBarPlan, ...]:
    """The bar-object plan of each named slug (:func:`plan_sports_objects`)."""
    return plan_sports_objects(slugs, window, ClosureObjectKind.SPORTS_GAME_BARS)


def stored_league_bar_slugs(
    league: LeagueSpec | VenueOnlyLeagueSpec, backend: StorageBackend
) -> frozenset[str]:
    """Slugs of ``league`` that already have a stored bar parquet at its native frequency."""
    keys = backend.list_keys(f"{SPORTS_GAME_BAR_KEY_PREFIX}{league.code}-")
    return frozenset(sports_game_spans(keys, league.bar_frequency.value))


def stored_league_gamestate_slugs(league: LeagueSpec, backend: StorageBackend) -> frozenset[str]:
    """Slugs of ``league`` that already have a stored gamestate parquet at its native frequency."""
    keys = backend.list_keys(f"{SPORTS_GAME_BAR_KEY_PREFIX}{league.code}-")
    return frozenset(sports_game_gamestate_spans(keys, league.bar_frequency.value))


def bars_frame(instrument_id: str, bars: Sequence[Bar]) -> pd.DataFrame:
    """The per-game bar parquet frame (the columns ``HistoricalDataFetcher._df_to_bars`` reads)."""
    frame = pd.DataFrame(
        {
            "instrument_id": instrument_id,
            "timestamp": pd.to_datetime([b.timestamp for b in bars], utc=True),
            "open": [float(b.open) for b in bars],
            "high": [float(b.high) for b in bars],
            "low": [float(b.low) for b in bars],
            "close": [float(b.close) for b in bars],
            "volume": [float(b.volume) for b in bars],
        }
    )
    if any(b.buy_volume is not None for b in bars):
        frame["buy_volume"] = [None if b.buy_volume is None else float(b.buy_volume) for b in bars]
        frame["sell_volume"] = [
            None if b.sell_volume is None else float(b.sell_volume) for b in bars
        ]
    return frame


def unmatched_drops(slugs: Sequence[str], joined: GameMarketJoinResult) -> list[SportsBarDrop]:
    """A typed drop for each of ``slugs`` the game-market join did not match to an ESPN event."""
    matched = {g.slug for g in joined.matched}
    excluded = {g.slug: g for g in joined.excluded}
    drops: list[SportsBarDrop] = []
    for slug in slugs:
        if slug in matched:
            continue
        if slug in excluded:
            reason = SportsBarDropReason(excluded[slug].reason.value)
            drops.append(SportsBarDrop(slug, reason, "game-market join"))
        else:
            drops.append(
                SportsBarDrop(slug, SportsBarDropReason.NOT_LISTED, "no Gamma event with that slug")
            )
    return drops


def _join_home_teams(
    league: LeagueSpec, slugs: Sequence[str], first_day: date, last_day: date, get_json: JsonGet
) -> tuple[dict[str, str], list[SportsBarDrop]]:
    """``{slug: ESPN home team name}`` of the matched slugs, and a drop for each unmatched one."""
    joined, matched = join_league_window(league, first_day, last_day, get_json)
    drops = unmatched_drops(slugs, joined)
    return {slug: matched[slug] for slug in slugs if slug in matched}, drops


def ingest_plan(
    plan: SportsBarPlan,
    spec: PredictionContractSpec,
    fetch_bars: FetchBars,
    backend: StorageBackend,
) -> int | SportsBarDrop:
    try:
        bars = fetch_bars(spec, plan.frequency)
    except PolymarketFeedHorizonError as exc:
        return SportsBarDrop(
            plan.slug,
            SportsBarDropReason.OUTSIDE_FEED_HORIZON,
            clean_vendor_text(str(exc)),
        )
    if not bars:
        return SportsBarDrop(plan.slug, SportsBarDropReason.ZERO_BARS, "the tape holds no bucket")
    drop = _write_object(plan, bars, backend)
    return drop if drop is not None else len(bars)


def persist_resolved_game_specs(
    backend: StorageBackend,
    specs: Sequence[PredictionContractSpec],
    *,
    tolerate_readonly: bool = False,
) -> None:
    if not specs or not isinstance(backend, ConditionalWriteBackend):
        return
    if not tolerate_readonly:
        GameSpecStore(backend).insert_new(specs)
        return
    try:
        GameSpecStore(backend).insert_new(specs)
    except StorageWriteConflictError as exc:
        logger.warning(
            "game_specs_durable_cache_write_skipped",
            extra={
                "reason": "cas_conflict",
                "n_newly_resolved": len(specs),
                "error": stored_class_name(exc),
            },
        )
    except DURABLE_CACHE_WRITE_ERRORS as exc:
        if not is_readonly_storage_denial(exc):
            raise
        logger.warning(
            "game_specs_durable_cache_write_skipped",
            extra={
                "reason": "readonly_storage",
                "n_newly_resolved": len(specs),
                "error": stored_class_name(exc),
            },
        )


def _resolve_specs(
    league: LeagueSpec | VenueOnlyLeagueSpec,
    league_plans: Sequence[SportsBarPlan],
    get_json: JsonGet,
) -> Iterator[tuple[SportsBarPlan, PredictionContractSpec] | SportsBarDrop]:
    """Each plan's resolved game spec, or the typed drop that says why there is none."""
    plan_specs: list[tuple[SportsBarPlan, str | None]]
    if isinstance(league, VenueOnlyLeagueSpec):
        plan_specs = [(plan, None) for plan in league_plans]
    else:
        days = [slug_day(p.slug) for p in league_plans]
        homes, join_drops = _join_home_teams(
            league, [p.slug for p in league_plans], min(days), max(days), get_json
        )
        yield from join_drops
        plan_specs = [(plan, homes[plan.slug]) for plan in league_plans if plan.slug in homes]
    for plan, home_name in plan_specs:
        try:
            spec = (
                resolve_venue_only_game_market_spec(league, plan.slug, get_json)
                if isinstance(league, VenueOnlyLeagueSpec)
                else resolve_game_market_spec(league, plan.slug, str(home_name), get_json)
            )
        except GameMarketFetchError as exc:
            reason = _SPEC_CHECK_REASONS.get(exc.check, SportsBarDropReason.SPEC_UNRESOLVED)
            yield SportsBarDrop(plan.slug, reason, describe_fetch_failure(exc))
            continue
        yield plan, spec


def persist_missing_game_specs(
    plans: Sequence[SportsBarPlan],
    *,
    get_json: JsonGet,
    backend: StorageBackend,
) -> None:
    """Write the game-spec rows that one league's already stored games do not have."""
    if not isinstance(backend, ConditionalWriteBackend):
        return
    stored = GameSpecStore(backend).load_by_ids([p.instrument_id for p in plans])
    missing = [p for p in plans if p.instrument_id not in stored]
    if not missing:
        return
    specs: list[PredictionContractSpec] = []
    try:
        for resolved in _resolve_specs(league_of_slug(missing[0].slug), missing, get_json):
            if isinstance(resolved, SportsBarDrop):
                logger.warning(
                    "game_specs_backfill_unresolved",
                    extra={"slug": resolved.slug, "reason": resolved.reason.value},
                )
            else:
                specs.append(resolved[1])
    finally:
        persist_resolved_game_specs(backend, specs)
    logger.info("game_specs_backfilled", extra={"missing": len(missing), "resolved": len(specs)})


def run_sports_bar_ingest(
    plans: Sequence[SportsBarPlan],
    *,
    get_json: JsonGet,
    fetch_bars: FetchBars,
    backend: StorageBackend,
    tolerate_readonly_spec_cache: bool = False,
) -> SportsBarIngestResult:
    """Produce the planned games' bar objects; every game is produced or a typed drop.

    The finished games' spec rows are written once, also when a later game fails the run.
    """
    by_league: dict[str, list[SportsBarPlan]] = {}
    for plan in plans:
        by_league.setdefault(league_of_slug(plan.slug).code, []).append(plan)
    dropped: list[SportsBarDrop] = []
    produced: list[str] = []
    finished_specs: list[PredictionContractSpec] = []
    total_bars = 0
    try:
        with batch_game_bar_manifest_updates(backend, GameBarManifestKind.SPORTS):
            for league_plans in by_league.values():
                league = league_of_slug(league_plans[0].slug)
                for resolved in _resolve_specs(league, league_plans, get_json):
                    if isinstance(resolved, SportsBarDrop):
                        dropped.append(resolved)
                        continue
                    plan, spec = resolved
                    outcome = ingest_plan(plan, spec, fetch_bars, backend)
                    finished_specs.append(spec)
                    if isinstance(outcome, SportsBarDrop):
                        dropped.append(outcome)
                    else:
                        produced.append(plan.slug)
                        total_bars += outcome
    finally:
        persist_resolved_game_specs(
            backend, finished_specs, tolerate_readonly=tolerate_readonly_spec_cache
        )
    logger.info(
        "sports_game_bars_ingest_finished",
        extra={
            "produced": len(produced),
            "bars": total_bars,
            "dropped": len(dropped),
            "dropped_by_reason": dict(Counter(d.reason.value for d in dropped)),
        },
    )
    return SportsBarIngestResult(tuple(produced), total_bars, tuple(dropped))


def parquet_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, engine="pyarrow", index=False)
    return buffer.getvalue()


def object_key(
    plan: SportsBarPlan, kind: ClosureObjectKind, first: datetime, last: datetime
) -> str:
    """The key of the game's one ``kind`` object, named by its first and last UTC day.

    Raises ``ValueError`` when the name is not the one the closure reads for the requirement.
    """
    suffix = (
        SPORTS_GAMESTATE_SUFFIX
        if kind is ClosureObjectKind.SPORTS_GAME_GAMESTATE
        else SPORTS_BARS_SUFFIX
    )
    key = f"{plan.object_prefix}{first:%Y%m%d}_{last:%Y%m%d}{suffix}"
    requirement = ClosureObjectRequirement(kind, plan.instrument_id, plan.frequency)
    if not is_object_filename(requirement, key.rsplit("/", 1)[-1]):
        raise ValueError(f"{key!r} is not the object name the closure reads for {requirement.key}")
    return key


def conflicting_object_drop(
    plan: SportsBarPlan, kind: ClosureObjectKind, key: str, backend: StorageBackend
) -> SportsBarDrop | None:
    """A drop when a different-dated object of ``kind`` already sits under the game's prefix."""
    requirement = ClosureObjectRequirement(kind, plan.instrument_id, plan.frequency)
    others = [
        existing
        for existing in backend.list_keys(plan.object_prefix)
        if is_object_filename(requirement, existing.rsplit("/", 1)[-1]) and existing != key
    ]
    if others:
        return SportsBarDrop(
            plan.slug,
            SportsBarDropReason.CONFLICTING_OBJECT,
            f"{sorted(others)} already holds this game's {kind.value} under a different date "
            "span; delete it deliberately to re-produce",
        )
    return None


def _write_object(
    plan: SportsBarPlan, bars: Sequence[Bar], backend: StorageBackend
) -> SportsBarDrop | None:
    """Write the game's one object; a different-dated object under the same prefix is a drop."""
    ordered = sorted(bars, key=lambda b: b.timestamp)
    kind = ClosureObjectKind.SPORTS_GAME_BARS
    key = object_key(plan, kind, ordered[0].timestamp, ordered[-1].timestamp)
    drop = conflicting_object_drop(plan, kind, key, backend)
    if drop is not None:
        return drop
    backend.write_bytes(key, stamped_parquet_bytes(bars_frame(plan.instrument_id, ordered)))
    record_game_bar_keys(backend, GameBarManifestKind.SPORTS, (key,))
    return None
