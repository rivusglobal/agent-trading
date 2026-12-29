"""Backfill durable bars for a league's matched games.

Bars come from the complete combined (YES + NO) trade tape of the home token at the league table's
frequency; empty buckets stay absent rows.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.game_markets.fetch_failure import (
    classify_fetch_failure,
    describe_fetch_failure,
)
from rivus.adapters.polymarket.game_markets.game_join_types import MatchedGame
from rivus.adapters.polymarket.game_markets.spec_resolver import resolve_game_market_spec
from rivus.adapters.polymarket.market_data.backfill_types import BackfillRuntime, BackfillStatus
from rivus.adapters.polymarket.market_data.bar_source import PolymarketBarSource
from rivus.adapters.polymarket.market_data.durable_bar_cache import TieredDurableCache
from rivus.adapters.polymarket.market_data.trade_bar_backfill import (
    CatalogSpecLoader,
    ContractBackfillResult,
    backfill_contract,
    count_failed_or_raise,
)
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.spec_registry import PredictionContractSpecRegistry
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.league_spec import LeagueSpec
from rivus.core.prediction_markets.game_market.types import FetchFailureKind


@dataclass(frozen=True)
class SpecUnresolved:
    """``kind`` is the same classification the ESPN resolve uses. ``detail`` is always typed (kind,
    exception class, HTTP status, and for an invalid payload the fixed code of the failed check),
    never exception text or a payload value."""

    slug: str
    kind: FetchFailureKind
    detail: str


@dataclass(frozen=True)
class GameMarketBackfillResult:
    """Every matched game is in exactly one of ``contracts`` or ``unresolved``; none is dropped."""

    league: str
    frequency: str
    contracts: tuple[ContractBackfillResult, ...]
    unresolved: tuple[SpecUnresolved, ...]

    @property
    def failed(self) -> int:
        """Contracts whose trade tape was unusable (bad row / invalid payload); each has a
        reason."""
        return sum(1 for row in self.contracts if row.status == BackfillStatus.FAILED)


logger = logging.getLogger(__name__)


async def backfill_game_markets(
    *,
    league: LeagueSpec,
    matches: Sequence[MatchedGame],
    get_json: JsonGet,
    runtime: BackfillRuntime,
    combined_tape: bool = True,
) -> GameMarketBackfillResult:
    """Backfill ``matches`` at ``league.bar_frequency``.

    ``combined_tape=False`` builds bars from the YES token's trades alone, only to measure how much
    the combined tape adds. Those bars are written to a throwaway store (``runtime.durable_cache``
    and ``runtime.skip_covered`` are ignored), never to the cache that holds the league's combined
    bars.

    Standing order 13: a game whose spec cannot be fetched or built is skipped, never the run. It
    is reported in ``unresolved`` with the same ``FetchFailureKind`` the ESPN resolve uses (a
    source outage, a config error such as a 403, or an invalid payload for a game not closed yet
    or a malformed market) and a typed reason, and counted in one summary warning per kind; config
    errors are logged at ERROR. If matches exist and none resolves, that is a systematic outage,
    config error or a wrong league, not a quiet slice, and it raises. (No retry exists on either
    path: a transient failure is skipped, not retried.)
    """
    specs: list[PredictionContractSpec] = []
    unresolved: list[SpecUnresolved] = []
    for match in matches:
        try:
            specs.append(
                await asyncio.to_thread(
                    resolve_game_market_spec, league, match.slug, match.home_name, get_json
                )
            )
        except OSError as exc:  # indeterministic I/O: one game's fetch never fails the run
            kind = classify_fetch_failure(exc)
            detail = describe_fetch_failure(exc)
            logger.warning(
                "game_market_spec_unresolved",
                extra={"slug": match.slug, "failure_kind": kind.value, "detail": detail},
            )
            unresolved.append(SpecUnresolved(match.slug, kind, detail))
    if unresolved:
        logger.warning(
            "game_market_backfill_unresolved",
            extra={"unresolved_count": len(unresolved), "matched_count": len(matches)},
        )
    config_errors = [u for u in unresolved if u.kind is FetchFailureKind.CONFIG_ERROR]
    if config_errors:
        logger.error(
            "game_market_backfill_config_error",
            extra={
                "config_error_count": len(config_errors),
                "matched_count": len(matches),
                "first_slug": config_errors[0].slug,
                "failure_description": config_errors[0].detail,
            },
        )
    if matches and not specs:
        logger.error(
            "game_market_backfill_nothing_usable",
            extra={
                "matched_count": len(matches),
                "failure_kinds": sorted({u.kind.value for u in unresolved}),
            },
        )
        raise GameMarketFetchError(
            f"{league.code}: none of {len(matches)} matched games resolved to a spec "
            f"(first: {unresolved[0].detail})"
        )
    frequency = league.bar_frequency.value
    registry = PredictionContractSpecRegistry(CatalogSpecLoader(specs))
    source = PolymarketBarSource(
        client=runtime.client, registry=registry, combined_tape=combined_tape
    )
    with ExitStack() as stack:
        if not combined_tape:
            scratch = stack.enter_context(tempfile.TemporaryDirectory())
            runtime = BackfillRuntime(
                durable_cache=TieredDurableCache((LocalStorageBackend(root_dir=Path(scratch)),)),
                client=runtime.client,
                skip_covered=False,
                now=runtime.now,
            )
        contracts = [
            await backfill_contract(
                spec=spec,
                frequency=frequency,
                source=source,
                runtime=runtime,
                combined_tape=combined_tape,
            )
            for spec in specs
        ]
    count_failed_or_raise(contracts)
    return GameMarketBackfillResult(league.code, frequency, tuple(contracts), tuple(unresolved))
