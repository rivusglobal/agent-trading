"""NBA rolling-universe filter — expands date windows into ``polymarket_nba:*`` instruments."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Dict, FrozenSet, List, Optional, Sequence

from rivus.adapters.espn.market_data.nba_data_client import window_games_and_skips
from rivus.adapters.polymarket.discovery.backtest_candidate_finder import infer_season_from_date
from rivus.adapters.polymarket.game_markets.nba_game_denylist import (
    NbaDenylistUnresolvedError,
    load_system_denylist,
    match_denylist,
)
from rivus.adapters.polymarket.market_data.price_loader import PolymarketPriceLoader
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.data.types import NbaWindowGame
from rivus.core.prediction_markets.discovery.constant import NBA_ASSET_CLASS
from rivus.core.prediction_markets.discovery.nba_universe_filter_spec import NbaUniverseFilter
from rivus.core.prediction_markets.game_market.nba_types import NbaDenylistedGame, NbaDenylistEntry
from rivus.core.prediction_markets.game_market.skipped_unit_types import SkippedScoreboardUnit
from rivus.core.prediction_markets.stored_coverage_gate import (
    StoredCoverageEnsure,
    nba_games_with_stored_bars,
    nba_other_stored_frequencies,
)


@dataclass(frozen=True)
class NbaFilterWindow:
    """Games dated in ``[start_date, end_date)`` are kept. ``price_covered`` is the set of game
    ids with Polymarket prices; ``bar_covered`` is the set with stored bars, or ``None`` for the
    first pass that runs before bars are checked."""

    start_date: date
    end_date: date
    price_covered: FrozenSet[str]
    bar_covered: Optional[FrozenSet[str]] = None
    bar_frequency: str = ""
    # set when no candidate has bars at ``bar_frequency`` but some are stored at these
    other_frequencies: tuple[str, ...] = ()


@dataclass(frozen=True)
class NbaResolveWindow:
    """``backtest_start`` / ``backtest_end`` are ``YYYY-MM-DD``; the prices path is required only
    when the filter requires Polymarket prices."""

    backtest_start: str
    backtest_end: str
    nba_prices_parquet_path: Optional[str]
    bar_frequency: str


class NbaBarFrequencyUnavailableError(RuntimeError):
    """No candidate game has bars at ``requested``, even after the ensure step built what the
    source could supply; some are stored at ``available``."""

    def __init__(self, message: str, requested: str, available: tuple[str, ...]) -> None:
        self.requested = requested
        self.available = available
        super().__init__(
            f"{message} No bars at {requested}; stored frequencies: {', '.join(available)}."
        )


logger = logging.getLogger(__name__)

NBA_INSTRUMENT_PREFIX = "polymarket_nba:"
# Storage key prefix of the per-game NBA bar files.
NBA_BAR_KEY_PREFIX = "bar/polymarket_nba_"


def instrument_id_for_game(game_id: str) -> str:
    return f"{NBA_INSTRUMENT_PREFIX}{game_id}"


def parse_game_id(instrument_id: str) -> str:
    if not instrument_id.startswith(NBA_INSTRUMENT_PREFIX):
        raise ValueError(f"Not an NBA instrument id: {instrument_id!r}")
    return instrument_id[len(NBA_INSTRUMENT_PREFIX) :]


def _skipped_summary(skipped: Sequence[SkippedScoreboardUnit]) -> str:
    """Counts by kind plus the first reason, for an error that must name what was skipped."""
    if not skipped:
        return ""
    by_kind = Counter(unit.unit_kind.value for unit in skipped)
    counts = ", ".join(f"{kind}={count}" for kind, count in sorted(by_kind.items()))
    return (
        f" {len(skipped)} scoreboard unit(s) were skipped ({counts}); "
        f"first: {skipped[0].et_date} {skipped[0].reason}"
    )


def season_games_index(games: Sequence[NbaWindowGame]) -> Dict[str, List[NbaWindowGame]]:
    """Group games by NBA season string inferred from each game date."""
    by_season: Dict[str, List[NbaWindowGame]] = {}
    for game in games:
        season = infer_season_from_date(str(game.get("date", "")))
        by_season.setdefault(season, []).append(game)
    return by_season


def apply_nba_filter(
    games: Sequence[NbaWindowGame],
    filt: NbaUniverseFilter,
    window: NbaFilterWindow,
    *,
    denylist: Sequence[NbaDenylistEntry],
    skipped: Sequence[SkippedScoreboardUnit],
) -> List[str]:
    """Filter games and return sorted ``polymarket_nba:<game_id>`` instrument ids.

    A game a ``denylist`` row denies (by id, or by the game's ET ``date``) is excluded and
    listed with its row in one WARNING per game plus a summary: it is never silently
    skipped and never traded. Nothing left fails the run, and the message
    names the scoreboard units ``skipped`` while the window was read (standing order 13).
    """
    price_covered, bar_covered = window.price_covered, window.bar_covered
    start_s = window.start_date.isoformat()
    end_s = window.end_date.isoformat()
    by_season = season_games_index(games)
    matched: List[str] = []
    denied: List[NbaDenylistedGame] = []
    without_bars: List[str] = []
    for game in games:
        gd = str(game.get("date", ""))
        if gd < start_s or gd >= end_s:
            continue
        season = infer_season_from_date(gd)
        if not filt.matches_game(game, by_season.get(season, [])):
            continue
        gid = str(game["game_id"])
        if filt.require_venue_prices and gid not in price_covered:
            continue
        if bar_covered is not None and gid not in bar_covered:
            without_bars.append(gid)
            logger.warning(
                "nba_game_excluded_bar_span",
                extra={
                    "game_id": gid,
                    "window": f"{start_s}..{end_s}",
                    "reason": "no bar file, or its UTC span is not wholly inside the window",
                },
            )
            continue
        try:
            entry = match_denylist(denylist, gid, gd)
        except NbaDenylistUnresolvedError as exc:
            # A slug cannot be checked against a 10-digit GAME row. Exclude this
            # game and keep every other date in the window.
            logger.warning("nba_game_excluded_denylist_unresolved: %s", exc)
            continue
        if entry is not None:
            denied.append(NbaDenylistedGame(gid, entry))
            continue
        matched.append(instrument_id_for_game(gid))
    if without_bars:
        logger.warning(
            "%d NBA games EXCLUDED for lack of bars in %s..%s: %s",
            len(without_bars),
            start_s,
            end_s,
            without_bars,
        )
    for excluded in denied:
        logger.warning("nba_game_excluded_denylist: %s", excluded.describe())
    if denied:
        logger.warning(
            "%d NBA games EXCLUDED by the game denylist in %s..%s: %s",
            len(denied),
            start_s,
            end_s,
            [g.game_id for g in denied],
        )
    if not matched:
        message = (
            "NBA prediction-universe filter matched no games with Polymarket/bar "
            f"coverage in {start_s}..{end_s}. Check game_types, teams, "
            f"nba_prices_parquet_path, and produced bars.{_skipped_summary(skipped)}"
        )
        if window.other_frequencies:
            raise NbaBarFrequencyUnavailableError(
                message, window.bar_frequency, window.other_frequencies
            )
        raise RuntimeError(message)
    return matched


def resolve_nba_instruments_and_skips(
    filt_dict: dict[str, JsonValue],
    window: NbaResolveWindow,
    *,
    ensure_step: StoredCoverageEnsure,
) -> tuple[List[str], List[SkippedScoreboardUnit]]:
    """:func:`resolve_nba_instruments` plus every scoreboard unit the window left out."""

    games, skipped = window_games_and_skips(
        window.backtest_start, window.backtest_end, refresh=False
    )
    ids = resolve_nba_instruments_from_games(
        filt_dict,
        games,
        window,
        skipped=skipped,
        ensure_step=ensure_step,
    )
    return ids, skipped


def nba_scheduled_instruments(
    filt_dict: dict[str, JsonValue], *, backtest_start: str, backtest_end: str
) -> List[str]:
    """Instrument ids ``filt_dict`` schedules over the window with no price and no bar gate.

    An inspection for the smoke bar-coverage report: no bar ensure and no bar fetch, so the games
    the
    store lacks bars for stay visible. The ESPN schedule layer may fetch and cache scoreboard JSON
    for days not yet stored. A run's universe is
    :func:`resolve_nba_instruments`, which gates on stored bars after the ensure.
    """

    filt = NbaUniverseFilter.from_dict({**filt_dict, "require_polymarket_prices": False})
    if filt.asset_class != NBA_ASSET_CLASS:
        raise ValueError(f"Expected asset_class='nba', got {filt.asset_class!r}")
    games, skipped = window_games_and_skips(backtest_start, backtest_end, refresh=False)
    return apply_nba_filter(
        games,
        filt,
        NbaFilterWindow(
            start_date=datetime.strptime(backtest_start, "%Y-%m-%d").date(),
            end_date=datetime.strptime(backtest_end, "%Y-%m-%d").date(),
            price_covered=frozenset(),
        ),
        denylist=load_system_denylist(),
        skipped=skipped,
    )


def resolve_nba_instruments_from_games(
    filt_dict: dict[str, JsonValue],
    games: Sequence[NbaWindowGame],
    window: NbaResolveWindow,
    *,
    skipped: Sequence[SkippedScoreboardUnit],
    ensure_step: StoredCoverageEnsure,
) -> List[str]:
    """Apply one NBA filter dict to the window's ``games`` (``skipped``: units left out of them)."""
    backtest_start, backtest_end = window.backtest_start, window.backtest_end
    nba_prices_parquet_path, bar_frequency = window.nba_prices_parquet_path, window.bar_frequency
    filt = NbaUniverseFilter.from_dict(filt_dict)
    if filt.asset_class != NBA_ASSET_CLASS:
        raise ValueError(f"Expected asset_class='nba', got {filt.asset_class!r}")

    if filt.require_venue_prices:
        if not nba_prices_parquet_path:
            raise ValueError(
                "require_polymarket_prices is set but nba_prices_parquet_path is missing"
            )

        price_covered: FrozenSet[str] = PolymarketPriceLoader(
            nba_prices_parquet_path
        ).covered_game_ids
    else:
        price_covered = frozenset()
    start_d = datetime.strptime(backtest_start, "%Y-%m-%d").date()
    end_d = datetime.strptime(backtest_end, "%Y-%m-%d").date()
    denylist = load_system_denylist()
    window_start = datetime.strptime(backtest_start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    window_end = datetime.strptime(backtest_end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    # Games that pass every other filter but have no stored bars are fetched
    # once, then the stored coverage gates them; the shared owner does both.
    candidates = apply_nba_filter(
        games,
        filt,
        NbaFilterWindow(start_date=start_d, end_date=end_d, price_covered=price_covered),
        denylist=denylist,
        skipped=skipped,
    )
    bar_covered = nba_games_with_stored_bars(
        [parse_game_id(i) for i in candidates],
        bar_frequency,
        window_start,
        window_end,
        ensure_step,
    )
    other_frequencies: tuple[str, ...] = ()
    if not bar_covered:
        other_frequencies = nba_other_stored_frequencies(
            [parse_game_id(i) for i in candidates], bar_frequency, ensure_step
        )

    return apply_nba_filter(
        games,
        filt,
        NbaFilterWindow(
            start_date=start_d,
            end_date=end_d,
            price_covered=price_covered,
            bar_covered=bar_covered,
            bar_frequency=bar_frequency,
            other_frequencies=other_frequencies,
        ),
        denylist=denylist,
        skipped=skipped,
    )
