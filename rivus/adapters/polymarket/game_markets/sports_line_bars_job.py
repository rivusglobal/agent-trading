"""Spread and total trade bars of a league window, the ``sports-line-bars`` ingestion job.

Each line market is its own instrument, ``polymarket_sports:<market slug>``, stored like a
moneyline game object. YES is the home team (spread) or Over (total). Games come from the
moneyline's Gamma + ESPN join. Idempotent: stored markets are skipped, unsettled ones wait, and a
settled market whose tape held no trade is remembered for ``EMPTY_SENTINEL_TTL``.
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from rivus.adapters.polymarket.constant import CLIENT_SPORTS_LINE_BARS
from rivus.adapters.polymarket.game_markets.fetch_failure import describe_fetch_failure
from rivus.adapters.polymarket.game_markets.fetch_gamma_event import fetch_gamma_event
from rivus.adapters.polymarket.game_markets.game_join_types import MatchedGame
from rivus.adapters.polymarket.game_markets.join_game_window import join_game_window
from rivus.adapters.polymarket.game_markets.read_moneyline_tokens import (
    read_moneyline_tokens,
    tokens_for_labels,
)
from rivus.adapters.polymarket.game_markets.spec_resolver import build_closed_game_spec
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import (
    FetchBars,
    ingest_plan,
    persist_resolved_game_specs,
    stored_league_bar_slugs,
)
from rivus.adapters.polymarket.game_markets.sports_bar_types import (
    SportsBarDrop,
    SportsBarDropReason,
    SportsBarPlan,
)
from rivus.adapters.polymarket.game_markets.sports_game_bars_job import (
    SportsGameBarsPorts,
    paced_gamma_get,
)
from rivus.adapters.polymarket.game_markets.sports_tape_bars import tape_bar_fetcher
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.ensure.bar_ensure_request import BarEnsureRequest
from rivus.core.market_data.bars.ensure.bar_stamp_store import (
    read_honoured_sentinel,
    sentinel_key,
    write_empty_sentinel,
)
from rivus.core.market_data.bars.ensure.constant import EMPTY_SENTINEL_PREFIX
from rivus.core.market_data.closure.object import source_prefix
from rivus.core.market_data.closure.types import ClosureObjectKind, ClosureObjectRequirement
from rivus.core.market_data.fetch.governor import JobRequestGovernor
from rivus.core.market_data.fields.ingestion.errors import SportsBarIngestFailedError
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
)
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.game_market.constant import GAME_MARKET_INSTRUMENT_PREFIX
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.game_slug_league import (
    game_slug,
    is_line_market_slug,
)
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.league_table import LEAGUE_BY_CODE, league_spec

logger = logging.getLogger(__name__)

_SPREADS = "spreads"
_TOTALS = "totals"


def line_market_spec(
    league: LeagueSpec,
    match: MatchedGame,
    event: dict[str, JsonValue],
    market: dict[str, JsonValue],
) -> PredictionContractSpec:
    """One closed spread or total market as a spec, with the moneyline's validation."""
    slug = market.get("slug")
    if not isinstance(slug, str) or not is_line_market_slug(slug, match.slug):
        raise GameMarketFetchError(
            f"{match.slug!r}: unreadable line market slug", check="line_slug"
        )
    # The moneyline readers take an event's one moneyline market: show them this market as it.
    view: dict[str, JsonValue] = {**event, "markets": [{**market, "sportsMarketType": "moneyline"}]}
    tokens = (
        tokens_for_labels(view, "Over", "Under", slug)
        if market.get("sportsMarketType") == _TOTALS
        else read_moneyline_tokens(view, match.home_name, slug)
    )
    spec = build_closed_game_spec(league, match.slug, view, tokens)
    return replace(spec, instrument_id=f"{GAME_MARKET_INSTRUMENT_PREFIX}{slug}", slug=slug)


def _line_markets(event: dict[str, JsonValue]) -> list[dict[str, JsonValue]]:
    markets = event.get("markets")
    return [
        market
        for market in (markets if isinstance(markets, list) else [])
        if isinstance(market, dict) and market.get("sportsMarketType") in (_SPREADS, _TOTALS)
    ]


def _plan(spec: PredictionContractSpec, frequency: str) -> SportsBarPlan:
    requirement = ClosureObjectRequirement(
        ClosureObjectKind.SPORTS_GAME_BARS, spec.instrument_id, frequency
    )
    slug = game_slug(spec.instrument_id)
    return SportsBarPlan(slug, spec.instrument_id, frequency, source_prefix(requirement))


def _tape_request(spec: PredictionContractSpec, frequency: str) -> BarEnsureRequest:
    return BarEnsureRequest(
        CLIENT_SPORTS_LINE_BARS, spec.instrument_id, frequency, spec.market_start, spec.expiry
    )


@dataclass(frozen=True)
class _EmptyTapes:
    """Settled markets whose tape answered with no trade; a failed request raises instead."""

    backend: StorageBackend
    keys: frozenset[str]
    as_of: datetime

    @classmethod
    def load(cls, backend: StorageBackend) -> "_EmptyTapes":
        # One listing, so a market with no remembered tape costs no storage read.
        keys = backend.list_keys(f"{EMPTY_SENTINEL_PREFIX}{CLIENT_SPORTS_LINE_BARS}/")
        return cls(backend, frozenset(keys), datetime.now(timezone.utc))

    def unasked(
        self, specs: list[PredictionContractSpec], frequency: str, counts: Counter[str]
    ) -> list[PredictionContractSpec]:
        kept = [spec for spec in specs if not self._remembered(_tape_request(spec, frequency))]
        counts["known_no_trades"] += len(specs) - len(kept)
        return kept

    def _remembered(self, request: BarEnsureRequest) -> bool:
        return (
            sentinel_key(request) in self.keys
            and read_honoured_sentinel(self.backend, request, self.as_of, 0) is not None
        )

    def ingest(
        self, spec: PredictionContractSpec, frequency: str, fetch_bars: FetchBars
    ) -> int | SportsBarDrop:
        outcome = ingest_plan(_plan(spec, frequency), spec, fetch_bars, self.backend)
        if isinstance(outcome, SportsBarDrop) and outcome.reason is SportsBarDropReason.ZERO_BARS:
            request = _tape_request(spec, frequency)
            write_empty_sentinel(self.backend, request, self.as_of, outcome.detail, 0)
        return outcome


def _game_specs(
    league: LeagueSpec,
    match: MatchedGame,
    stored: frozenset[str],
    get_json: JsonGet,
    counts: Counter[str],
) -> list[PredictionContractSpec]:
    """The game's settled, not yet stored line markets; every other one is counted."""
    try:
        event = fetch_gamma_event(match.slug, get_json)
    except GameMarketFetchError as exc:
        logger.warning(
            "sports_line_bars_game_unreadable",
            extra={"slug": match.slug, "detail": describe_fetch_failure(exc)},
        )
        counts["game_unreadable"] += 1
        return []
    specs: list[PredictionContractSpec] = []
    for market in _line_markets(event):
        if market.get("slug") in stored:
            counts["already_stored"] += 1
        elif market.get("closed") is not True:
            counts["not_closed"] += 1
        else:
            try:
                specs.append(line_market_spec(league, match, event, market))
            except GameMarketFetchError as exc:
                logger.warning(
                    "sports_line_bars_market_unreadable",
                    extra={"slug": match.slug, "detail": describe_fetch_failure(exc)},
                )
                counts["market_unreadable"] += 1
    return specs


def run_sports_line_bars(
    request: IngestionRequest,
    *,
    dry_run: bool,
    events: list[dict[str, object]],
    ports: SportsGameBarsPorts | None = None,
) -> IngestionOutcome:
    """``request.instruments`` are league codes (empty: every ESPN-joined league)."""
    if request.window is None:
        raise ValueError("sports-line-bars requires an explicit --start/--end window.")
    ports = ports or SportsGameBarsPorts()
    start, end = request.window
    codes = sorted(set(request.instruments) or LEAGUE_BY_CODE)
    leagues = [league_spec(code) for code in codes]
    governor = JobRequestGovernor()
    get_json = paced_gamma_get(governor, ports.get_json, ports.sleep)
    backend = ports.backend()
    client: PolymarketDataClient | None = None
    fetch_bars = ports.fetch_bars
    if fetch_bars is None and not dry_run:
        client = PolymarketDataClient(request_governor=governor)
        asyncio.run(client.connect())
        fetch_bars = tape_bar_fetcher(client)
    produced: list[str] = []
    total_bars = 0
    tapes = _EmptyTapes.load(backend)
    try:
        for league in leagues:
            frequency = league.bar_frequency.value
            matches, _excluded = join_game_window(league, start, end, get_json)
            stored = stored_league_bar_slugs(league, backend)
            counts: Counter[str] = Counter()
            drops: list[SportsBarDrop] = []
            for match in matches:
                specs = tapes.unasked(
                    _game_specs(league, match, stored, get_json, counts), frequency, counts
                )
                counts["to_write"] += len(specs)
                if fetch_bars is None or dry_run:
                    continue
                # Specs first: a run killed here re-produces the bars; the reverse loses specs.
                persist_resolved_game_specs(backend, specs, tolerate_readonly=False)
                for spec in specs:
                    outcome = tapes.ingest(spec, frequency, fetch_bars)
                    if isinstance(outcome, SportsBarDrop):
                        drops.append(outcome)
                        counts[f"excluded_{outcome.reason.value}"] += 1
                    else:
                        produced.append(game_slug(spec.instrument_id))
                        counts["produced"] += 1
                        counts["bars"] += outcome
                        total_bars += outcome
            event: dict[str, object] = {
                "event": "sports_line_bars_ingest",
                "league": league.code,
                "frequency": frequency,
                "games": len(matches),
                "dry_run": dry_run,
                **counts,
            }
            logger.info("sports_line_bars_ingest", extra=event)
            events.append(event)
            # A market nobody traded is normal; anything else dropping the whole batch is not.
            broken = [d for d in drops if d.reason.value != "zero_bars"]
            if broken and not counts["produced"] and not counts["already_stored"]:
                raise SportsBarIngestFailedError(
                    f"{league.code}: 0 line markets produced bars: "
                    + ", ".join(f"{d.slug}:{d.reason.value}" for d in broken[:10])
                )
    finally:
        if client is not None:
            asyncio.run(client.disconnect())
    return IngestionOutcome(
        client=CLIENT_SPORTS_LINE_BARS,
        field_names=(),
        instruments_ingested=tuple(produced),
        observations_written=total_bars,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    return run_sports_line_bars(request, dry_run=ctx.dry_run, events=ctx.events)
