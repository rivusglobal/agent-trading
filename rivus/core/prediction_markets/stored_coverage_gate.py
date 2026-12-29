"""The one owner of "ensure the bars, then gate on what is stored" for every prediction
universe filter (pinned by an architecture test).

List stored, ensure missing once, list again. The sandbox child never fetches or
writes. A game still absent is the caller's ``NO_BARS``, with exactly one ERROR naming
client, instrument, window and fetch stamp.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import TYPE_CHECKING, Callable, FrozenSet, Mapping, Sequence

from rivus.core.market_data import paths as market_paths
from rivus.core.market_data.bars.ensure.fetcher import Fetcher
from rivus.core.market_data.bars.ensure.outcome import Outcome, OutcomeStatus
from rivus.core.market_data.bars.ensure.types import Outcomes
from rivus.core.market_data.bars.ensure.vendor_text import clean_vendor_text
from rivus.core.market_data.bars.freshness import BAR_COMPLETENESS_LAG
from rivus.core.market_data.closure.object import (
    sports_object_requirements,
    stored_object_keys_by_requirement,
    stored_object_keys_from_listing,
)
from rivus.core.market_data.closure.object_ensure import ensure_closure_objects
from rivus.core.market_data.closure.types import (
    BarRequirement,
    ClosureObjectKind,
    ClosureObjectRequirement,
)
from rivus.core.market_data.fetch.errors import SportsGamesNotFetchedError
from rivus.core.market_data.hooks.live_fetch_hook import live_fetch_disabled
from rivus.core.prediction_markets.data.nba_game_date import et_game_date
from rivus.core.prediction_markets.discovery.constant import SPORTS_GAME_BAR_KEY_PREFIX
from rivus.core.prediction_markets.game_market.constant import (
    GAME_MARKET_INSTRUMENT_PREFIX,
    SPORTS_ENSURE_BATCH_GAMES,
    VENUE_WINDOW_PAD_DAYS,
)
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.game_slug_league import (
    base_game_slug,
    is_line_market_slug,
    slug_market_type,
)
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.nba_bar_file_span import (
    nba_frequency_tokens,
    nba_game_spans,
    nba_span_inside_window,
    nba_stored_frequencies,
    sports_game_spans,
)
from rivus.core.prediction_markets.game_market.nba_slug import is_game_slug
from rivus.core.prediction_markets.game_market.venue_only_league_spec import VenueOnlyLeagueSpec

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StoredCoverageEnsure:
    """The fetch side of the gate, supplied by the launcher
    (it names the NBA and sports clients).
    """

    ensure_nba_games: Callable[["StorageBackend", Sequence[str], str, datetime, datetime], Outcomes]
    nba_bar_key_prefix: str
    sports_fetchers: Callable[["StorageBackend"], Mapping[str, Fetcher]]
    slug_day: Callable[[str], date]


@dataclass(frozen=True)
class StoredCoverage:
    """``covered``: ids whose declared objects are each stored exactly once. ``ambiguous``: ids with
    two or more stored objects for one requirement (the source is untrustworthy; never fetched)."""

    covered: FrozenSet[str]
    ambiguous: FrozenSet[str]


def _log_sports_excluded(report: Outcomes) -> None:
    for result in report.failed():
        logger.error(
            "game_excluded_source_empty",
            extra={
                "client": result.request.client,
                "instrument_id": result.request.instrument_id,
                "window": (
                    f"{result.request.window_start.isoformat()}"
                    f"..{result.request.window_end.isoformat()}"
                ),
                "fetched_at": None if result.fetched_at is None else result.fetched_at.isoformat(),
                "status": result.status.value,
                "detail": clean_vendor_text(result.detail),
            },
        )


def _ensure_then_gate(
    candidates: Sequence[str],
    list_stored: Callable[[], StoredCoverage],
    ensure: Callable[[Sequence[str]], Outcomes],
) -> StoredCoverage:
    stored = list_stored()
    missing = [c for c in candidates if c not in stored.covered and c not in stored.ambiguous]
    if not missing or live_fetch_disabled():
        return stored
    ensure(missing)
    return list_stored()


def nba_games_with_stored_bars(
    game_ids: Sequence[str],
    bar_frequency: str,
    window_start: datetime,
    window_end: datetime,
    ensure_step: StoredCoverageEnsure,
) -> FrozenSet[str]:
    """The ``game_ids`` (NBA game instrument ids without the prefix) whose NBA bar files lie wholly
    inside
    UTC ``[window_start, window_end)``, after the missing games were ensured once.
    """

    frequency = bar_frequency.strip()
    if frequency.isdigit():
        frequency = f"{frequency}s"
    backend = market_paths.get_storage_backend()

    def list_stored() -> StoredCoverage:
        spans = nba_game_spans(backend.list_keys(ensure_step.nba_bar_key_prefix), frequency)
        inside = frozenset(
            game_id
            for game_id, span in spans.items()
            if nba_span_inside_window(span, window_start, window_end)
        )
        return StoredCoverage(inside, frozenset())

    def ensure(missing: Sequence[str]) -> Outcomes:
        # Clamp inside the 24h bar completeness lag and defer today's/unsettled NBA game slugs so
        # live runs ending near "now" ensure settled games without raising BarWindowInLagError.
        settled_day = (datetime.now(timezone.utc) - BAR_COMPLETENESS_LAG).date()
        settled_at = datetime.combine(settled_day, time.min, tzinfo=timezone.utc)
        if window_end <= settled_at:
            return ensure_step.ensure_nba_games(
                backend, missing, frequency, window_start, window_end
            )
        if settled_at <= window_start:
            logger.info("nba_ensure_deferred_recent_games", extra={"deferred": len(missing)})
            return Outcomes(())
        eligible = [
            game_id
            for game_id in missing
            if not is_game_slug(game_id) or date.fromisoformat(et_game_date(game_id)) < settled_day
        ]
        deferred = len(missing) - len(eligible)
        if deferred:
            logger.info("nba_ensure_deferred_recent_games", extra={"deferred": deferred})
        if not eligible:
            return Outcomes(())
        return ensure_step.ensure_nba_games(backend, eligible, frequency, window_start, settled_at)

    return _ensure_then_gate(game_ids, list_stored, ensure).covered


def nba_other_stored_frequencies(
    game_ids: Sequence[str], bar_frequency: str, ensure_step: StoredCoverageEnsure
) -> tuple[str, ...]:
    """The frequencies ``game_ids`` are stored at, or ``()`` when ``bar_frequency`` is one."""
    keys = market_paths.get_storage_backend().list_keys(ensure_step.nba_bar_key_prefix)
    stored = nba_stored_frequencies(keys, game_ids)
    return () if set(stored) & set(nba_frequency_tokens(bar_frequency)) else stored


def sports_games_with_stored_objects(
    league: LeagueSpec | VenueOnlyLeagueSpec,
    slugs: Sequence[str],
    backend: "StorageBackend | None",
    ensure_step: StoredCoverageEnsure,
    *,
    frequency: str | None = None,
) -> StoredCoverage:
    """Which of ``slugs`` have every declared sports object (bars and gamestate) stored,
    after ensuring the missing ones once, ``SPORTS_ENSURE_BATCH_GAMES`` games at a time.

    Raises ``SportsGamesNotFetchedError`` when a game was not fetched (deadline or a failed
    call): a run never scores part of a window. A game the source has no data for is not that.
    """

    if not slugs:
        return StoredCoverage(frozenset(), frozenset())
    resolved_frequency = league.bar_frequency.value if frequency is None else frequency
    if not league.supports_frequency(resolved_frequency):
        supported = ", ".join(freq.value for freq in league.supported_bar_frequencies)
        raise ValueError(
            f"{league.code} does not support bar frequency {resolved_frequency!r} "
            f"(supported: {supported})"
        )
    store = backend if backend is not None else market_paths.get_storage_backend()
    requirements = {
        slug: sports_object_requirements(
            f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}", resolved_frequency
        )
        for slug in slugs
    }
    all_requirements = [req for reqs in requirements.values() for req in reqs]

    def list_stored() -> StoredCoverage:
        found = stored_object_keys_by_requirement(store, all_requirements)
        covered: set[str] = set()
        ambiguous: set[str] = set()
        for slug, reqs in requirements.items():
            counts = [len(found[req]) for req in reqs]
            if any(count > 1 for count in counts):
                ambiguous.add(slug)
            elif all(count == 1 for count in counts):
                covered.add(slug)
        return StoredCoverage(frozenset(covered), frozenset(ambiguous))

    def ensure(missing: Sequence[str]) -> Outcomes:
        # A game is ensured only when it settled: dated before `settled_day`, two days behind the
        # completeness lag, so its whole tape is past it. A newer game is left missing (excluded,
        # never fetched), and the window never reaches into the lag, so a recent game neither aborts
        # the resolve with BarWindowInLagError nor freezes a partial object (stored objects are
        # never refreshed).
        now = datetime.now(timezone.utc)
        settled_day = (now - BAR_COMPLETENESS_LAG).date() - timedelta(days=1)
        settled_at = datetime.combine(settled_day, time.min, tzinfo=timezone.utc)
        eligible = [slug for slug in missing if ensure_step.slug_day(slug) < settled_day]
        if not eligible:
            logger.info(
                "sports_ensure_deferred_recent_games",
                extra={"league": league.code, "deferred": len(missing)},
            )
            return Outcomes(())
        ensure_with = ensure_step.sports_fetchers(store)
        # Each game is asked over its own day, not the resolve window, so its stored negative
        # result (keyed by the request window) is found again by every later resolve.
        bar_requirements = []
        for slug in eligible:
            game_start = datetime.combine(ensure_step.slug_day(slug), time.min, tzinfo=timezone.utc)
            game_end = min(game_start + timedelta(days=1 + VENUE_WINDOW_PAD_DAYS), settled_at)
            bar_requirements.append(
                BarRequirement(
                    f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}",
                    resolved_frequency,
                    game_start,
                    game_end,
                    game_start,
                    game_end,
                )
            )
        # The fetchers ask every game's bars before any game state, under one shared deadline:
        # batches keep an expired deadline from leaving many games half stored and none usable.
        outcomes: list[Outcome] = []
        for first in range(0, len(eligible), SPORTS_ENSURE_BATCH_GAMES):
            batch = slice(first, first + SPORTS_ENSURE_BATCH_GAMES)
            report = ensure_closure_objects(
                bar_requirements[batch],
                [req for slug in eligible[batch] for req in requirements[slug]],
                store,
                ensure_with,
                now,
            )
            _log_sports_excluded(report)
            outcomes.extend(report.results)
        no_data = {
            o.request.instrument_id
            for o in outcomes
            if o.status in (OutcomeStatus.EMPTY, OutcomeStatus.NOT_YET)
        }
        failed = {o.request.instrument_id for o in outcomes if o.status is OutcomeStatus.FAILED}
        unfetched = failed - no_data
        if unfetched:
            wanted = len(eligible) - len(no_data)
            raise SportsGamesNotFetchedError(
                f"sports games not all fetched: fetched {wanted - len(unfetched)} of {wanted} "
                f"{league.code} games. Fetched games are kept; relaunch to fetch the rest."
            )
        return Outcomes(tuple(outcomes))

    return _ensure_then_gate(slugs, list_stored, ensure)


def sports_line_slugs_with_stored_bars(
    filt: GameMarketFilter,
    matched_slugs: FrozenSet[str],
    backend: "StorageBackend | None",
) -> StoredCoverage:
    """Unambiguous stored line-market slugs for ``matched_slugs`` matching ``filt.market_types``,
    plus any line slugs with two or more conflicting bar objects (``AMBIGUOUS_SOURCE``).

    Line markets are ``MANUAL_ONLY`` (``sports-line-bars``): only already-stored bar objects are
    admitted, never ensured on demand.
    """
    if not matched_slugs or not filt.includes_line_markets:
        return StoredCoverage(frozenset(), frozenset())
    store = backend if backend is not None else market_paths.get_storage_backend()
    keys = store.list_keys(f"{SPORTS_GAME_BAR_KEY_PREFIX}{filt.league.code}-")
    frequency = filt.effective_frequency
    spans = sports_game_spans(keys, frequency)
    candidates = sorted(
        slug
        for slug in spans
        if is_line_market_slug(slug)
        and slug_market_type(slug) in filt.market_types
        and base_game_slug(slug) in matched_slugs
    )
    if not candidates:
        return StoredCoverage(frozenset(), frozenset())
    requirements = {
        slug: ClosureObjectRequirement(
            ClosureObjectKind.SPORTS_GAME_BARS,
            f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}",
            frequency,
        )
        for slug in candidates
    }
    found = stored_object_keys_from_listing(keys, requirements.values())
    covered = frozenset(slug for slug in candidates if len(found[requirements[slug]]) == 1)
    ambiguous = frozenset(slug for slug in candidates if len(found[requirements[slug]]) > 1)
    return StoredCoverage(covered, ambiguous)
