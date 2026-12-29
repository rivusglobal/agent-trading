"""FieldStore ingestion job for Kalshi Tennis singles 1m bars & pre-match snapshots.

Request vocabulary (``RequestKey.SOURCE_OWNED``, ``owned_scope=("atp", "wta")``):
- Empty ``instruments`` or ``("atp", "wta")``: discovers ATP and WTA singles matches over
  ``[start, end]`` via Polymarket Gamma (no ESPN join) and matches across ``KXATPMATCH``,
  ``KXATPCHALLENGERMATCH``, ``KXWTAMATCH``, and ``KXWTACHALLENGERMATCH``, writing under
  ``polymarket_sports:(atp|wta)-<slug>``.
- ``("atp",)`` or ``("wta",)``: discovers only the requested tour over ``[start, end]``.
- Explicit tennis match IDs: ``polymarket_sports:(atp|wta)-<p1>-<p2>-<YYYY-MM-DD>`` (or bare
  slug) -> writes under ``polymarket_sports:<slug>``.
- Non-tennis or doubles instruments fail loudly with :class:`SourceCannotServeInstrumentError`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import date

from rivus.adapters.kalshi.market_data.constant import (
    CLIENT_KALSHI_TENNIS_ODDS,
    KALSHI_TENNIS_ODDS_CLI_NAME,
    KALSHI_TENNIS_OWNED_SCOPE,
    KALSHI_TENNIS_SERIES_BY_TOUR,
)
from rivus.adapters.kalshi.market_data.sports_matcher import (
    index_tennis_events,
    is_doubles_player_name,
    match_tennis_game_in_events,
    parse_polymarket_tennis_slug,
)
from rivus.adapters.kalshi.market_data.sports_odds_job import (
    KalshiSportsOddsPorts,
    KalshiSportsOddsRunResult,
    KalshiSportsRunInputs,
    KalshiTennisTarget,
    build_sports_ingestion_outcome,
    default_kalshi_sports_ports,
    execute_kalshi_sports_odds_run,
)
from rivus.adapters.kalshi.market_data.types import (
    KalshiMarketSummary,
    KalshiSportsMatch,
    KalshiTennisMatchQuery,
    ParsedTennisSlug,
)
from rivus.adapters.polymarket.game_markets.fetch_gamma_event import fetch_gamma_events_batch
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.moneyline_fields import moneyline_utc
from rivus.adapters.polymarket.game_markets.read_polymarket_only_game import (
    venue_only_game_window,
)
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
from rivus.core.prediction_markets.game_market.constant import (
    GAMMA_BASE_URL,
    GAMMA_EVENTS_SLUG_BATCH_SIZE,
    GAMMA_MONEYLINE_MARKET_TYPE,
)
from rivus.core.prediction_markets.game_market.league_table import venue_only_league_spec

logger = logging.getLogger(__name__)

_HOME_ORDERING = "home"
_STATE_POST = "post"
_STATE_PRE = "pre"


def _classify_tennis_requests(
    instruments: Sequence[str],
) -> tuple[set[str], list[ParsedTennisSlug]]:
    """Return ``(discover_tours, explicit_slugs)``; refuse any non-tennis/doubles instrument."""
    if not instruments:
        return set(KALSHI_TENNIS_OWNED_SCOPE), []
    discover_tours: set[str] = set()
    explicit: list[ParsedTennisSlug] = []
    for raw_id in sorted(set(instruments)):
        if raw_id in KALSHI_TENNIS_OWNED_SCOPE:
            discover_tours.add(raw_id)
            continue
        bare = raw_id.removeprefix(SPORTS_PREFIX)
        try:
            parsed = parse_polymarket_tennis_slug(bare)
        except ValueError as exc:
            raise SourceCannotServeInstrumentError(
                CLIENT_KALSHI_TENNIS_ODDS,
                raw_id,
                f"{CLIENT_KALSHI_TENNIS_ODDS} scope is strictly ATP/WTA singles; "
                f"unsupported instrument {raw_id!r}",
            ) from exc
        explicit.append(parsed)
    return discover_tours, explicit


def _fetch_gamma_events(
    slugs: Sequence[str],
    ports: KalshiSportsOddsPorts,
) -> dict[str, dict[str, JsonValue]]:
    if not slugs:
        return {}
    if ports.get_json_pairs is not None:
        found: dict[str, dict[str, JsonValue]] = {}
        for idx in range(0, len(slugs), GAMMA_EVENTS_SLUG_BATCH_SIZE):
            chunk = slugs[idx : idx + GAMMA_EVENTS_SLUG_BATCH_SIZE]
            found.update(fetch_gamma_events_batch(chunk, ports.get_json_pairs))
        return found

    found = {}
    for slug in slugs:
        rows = ports.get_json(f"{GAMMA_BASE_URL}/events", {"slug": slug})
        if (
            isinstance(rows, list)
            and len(rows) == 1
            and isinstance(rows[0], dict)
            and rows[0].get("slug") == slug
        ):
            found[slug] = rows[0]
    return found


def _extract_players_with_home_ordering(event: Mapping[str, JsonValue]) -> tuple[str, str] | None:
    """Return ``(home_player, away_player)`` strictly from Gamma ``ordering == 'home'``."""
    raw_teams = event.get("teams")
    if not isinstance(raw_teams, list):
        return None
    names: list[str] = []
    homes: list[str] = []
    for team in raw_teams:
        if not isinstance(team, dict):
            continue
        raw_name = team.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        clean_name = raw_name.strip()
        names.append(clean_name)
        if team.get("ordering") == _HOME_ORDERING:
            homes.append(clean_name)
    if len(names) != 2 or len(homes) != 1 or names[0] == names[1]:
        return None
    home_player = homes[0]
    away_player = next(name for name in names if name != home_player)
    if is_doubles_player_name(home_player) or is_doubles_player_name(away_player):
        return None
    return home_player, away_player


def _parse_tennis_event_target(
    parsed: ParsedTennisSlug,
    event: Mapping[str, JsonValue],
) -> KalshiTennisTarget | None:
    players = _extract_players_with_home_ordering(event)
    if players is None:
        return None
    home_player, away_player = players

    raw_markets = event.get("markets")
    if not isinstance(raw_markets, list):
        return None
    moneylines = [
        market
        for market in raw_markets
        if isinstance(market, dict)
        and market.get("sportsMarketType") == GAMMA_MONEYLINE_MARKET_TYPE
    ]
    if len(moneylines) != 1:
        return None
    market = moneylines[0]
    raw_start = market.get("gameStartTime")
    raw_closed = market.get("closed")
    if not isinstance(raw_start, str) or not raw_start.strip() or not isinstance(raw_closed, bool):
        return None
    kickoff_utc = moneyline_utc(market, "gameStartTime", parsed.slug)
    return KalshiTennisTarget(
        instrument_id=f"{SPORTS_PREFIX}{parsed.slug}",
        slug=parsed.slug,
        kickoff_utc=kickoff_utc,
        state=_STATE_POST if raw_closed else _STATE_PRE,
        tour_code=parsed.tour_code,
        home_player=home_player,
        away_player=away_player,
    )


def _discover_tennis_targets(
    instruments: Sequence[str],
    window: tuple[date, date],
    ports: KalshiSportsOddsPorts,
) -> tuple[KalshiTennisTarget, ...]:
    start, end = window
    if end < start:
        raise ValueError(
            f"{KALSHI_TENNIS_ODDS_CLI_NAME} window end {end.isoformat()} precedes "
            f"start {start.isoformat()}"
        )
    discover_tours, explicit_parsed = _classify_tennis_requests(instruments)
    for parsed in explicit_parsed:
        if not start <= parsed.match_date <= end:
            raise ValueError(
                f"{SPORTS_PREFIX}{parsed.slug!r} date {parsed.match_date.isoformat()} "
                f"is outside window {start.isoformat()}..{end.isoformat()}"
            )

    chosen_by_slug: dict[str, ParsedTennisSlug] = {p.slug: p for p in explicit_parsed}
    explicit_slugs = frozenset(chosen_by_slug)
    if discover_tours:
        get_json = memoized_json_get(ports.get_json)
        for tour in sorted(discover_tours):
            league = venue_only_league_spec(tour)
            slugs, _ = venue_only_game_window(league, start, end, get_json)
            for slug in slugs:
                if slug not in chosen_by_slug:
                    chosen_by_slug[slug] = parse_polymarket_tennis_slug(slug)

    if not chosen_by_slug:
        return ()

    ordered_slugs = sorted(chosen_by_slug)
    events_by_slug = _fetch_gamma_events(ordered_slugs, ports)
    targets: list[KalshiTennisTarget] = []
    skipped_discovery = 0
    for slug in ordered_slugs:
        parsed = chosen_by_slug[slug]
        event = events_by_slug.get(slug)
        target = _parse_tennis_event_target(parsed, event) if event is not None else None
        if target is None:
            if slug in explicit_slugs:
                raise SourceCannotServeInstrumentError(
                    CLIENT_KALSHI_TENNIS_ODDS,
                    f"{SPORTS_PREFIX}{slug}",
                    f"no valid Polymarket singles Gamma event with home ordering for {slug!r}",
                )
            skipped_discovery += 1
            continue
        targets.append(target)

    if skipped_discovery:
        logger.info(
            "kalshi_tennis_odds_discovery_skipped_invalid_events",
            extra={
                "client": CLIENT_KALSHI_TENNIS_ODDS,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "skipped_count": skipped_discovery,
                "valid_targets": len(targets),
            },
        )
    return tuple(targets)


def _resolve_tennis_matches(
    targets: Sequence[KalshiTennisTarget],
    ports: KalshiSportsOddsPorts,
) -> dict[str, KalshiSportsMatch | None]:
    if not targets:
        return {}
    cutoff = ports.get_cutoff()
    tours_needed = sorted({target.tour_code for target in targets})
    events_by_tour = {}
    for tour in tours_needed:
        tour_markets: list[KalshiMarketSummary] = []
        for series in KALSHI_TENNIS_SERIES_BY_TOUR[tour]:
            tour_markets.extend(ports.list_series_markets(series))
        events_by_tour[tour] = index_tennis_events(tour_markets, tour)

    matches: dict[str, KalshiSportsMatch | None] = {}
    for target in targets:
        matches[target.instrument_id] = match_tennis_game_in_events(
            KalshiTennisMatchQuery(
                slug=target.slug,
                home_player=target.home_player,
                away_player=target.away_player,
                kickoff_utc=target.kickoff_utc,
            ),
            events_by_tour[target.tour_code],
            cutoff,
        )
    return matches


def run_kalshi_tennis_odds_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: KalshiSportsOddsPorts | None = None,
) -> KalshiSportsOddsRunResult:
    """Ingest Kalshi Tennis singles 1m candlesticks & strict-PIT pre-match snapshots."""
    resolved_ports = ports or default_kalshi_sports_ports()
    targets = _discover_tennis_targets(scope.instruments, (scope.start, scope.end), resolved_ports)
    matches = _resolve_tennis_matches(targets, resolved_ports)
    return execute_kalshi_sports_odds_run(
        KalshiSportsRunInputs(
            client=CLIENT_KALSHI_TENNIS_ODDS,
            scope=scope,
            targets=targets,
            matches=matches,
            ports=resolved_ports,
            dry_run=dry_run,
            events=events,
        )
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``kalshi_tennis_odds``."""
    scope = windowed_job_scope(
        CLIENT_KALSHI_TENNIS_ODDS,
        request,
        ctx,
        write_mode=ctx.write_mode,
    )
    result = run_kalshi_tennis_odds_job(
        scope=scope,
        dry_run=ctx.dry_run,
        events=ctx.events,
    )
    return build_sports_ingestion_outcome(CLIENT_KALSHI_TENNIS_ODDS, result, ctx)
