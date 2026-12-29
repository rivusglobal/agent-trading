"""The production sports ensurers: the one wiring of both closure object kinds to their ingests.

Fetchers are built once per ``production_fetchers`` call, so the deadline, request pacing and
memoized Gamma/ESPN answers span one resolve.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from rivus.adapters.espn.nfl_summary_fetch import fetch_espn_nfl_summary
from rivus.adapters.polymarket.game_markets.bounded_json_get import bounded_json_get
from rivus.adapters.polymarket.game_markets.memoized_json_get import memoized_json_get
from rivus.adapters.polymarket.game_markets.sports_bar_ingest import (
    plan_sports_bars,
    plan_sports_objects,
    run_sports_bar_ingest,
    slug_day,
)
from rivus.adapters.polymarket.game_markets.sports_bar_types import SportsBarIngestResult
from rivus.adapters.polymarket.game_markets.sports_ensure_types import SportsObjectSpec
from rivus.adapters.polymarket.game_markets.sports_gamestate_ingest import (
    run_sports_gamestate_ingest,
)
from rivus.adapters.polymarket.game_markets.sports_object_fetcher import SportsObjectFetcher
from rivus.adapters.polymarket.game_markets.sports_tape_bars import tape_bar_fetcher
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.core.market_data.bars.ensure.constant import (
    CLIENT_VENUE_SPORTS,
    CLIENT_VENUE_SPORTS_BARS,
    SPORTS_BARS_SOURCE,
    SPORTS_ENSURE_DEADLINE_SECONDS,
    SPORTS_GAMESTATE_EMPTY_VERSION,
    SPORTS_GAMESTATE_SOURCE,
)
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.closure.types import ClosureObjectKind
from rivus.core.market_data.fetch.governor import JobRequestGovernor

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


def production_sports_fetchers(
    backend: "StorageBackend",
) -> tuple[SportsObjectFetcher, SportsObjectFetcher]:
    """``(bars ensurer, gamestate ensurer)``, sharing one deadline, governor and JSON cache."""
    get_json = memoized_json_get(bounded_json_get)
    deadline = EnsureDeadline.after(SPORTS_ENSURE_DEADLINE_SECONDS)
    governor = JobRequestGovernor()

    def produce_bars(slug: str) -> SportsBarIngestResult:
        day = slug_day(slug)
        client = PolymarketDataClient(request_governor=governor)
        asyncio.run(client.connect())
        try:
            return run_sports_bar_ingest(
                plan_sports_bars([slug], (day, day)),
                get_json=get_json,
                fetch_bars=tape_bar_fetcher(client),
                backend=backend,
                tolerate_readonly_spec_cache=True,
            )
        finally:
            asyncio.run(client.disconnect())

    def produce_gamestate(slug: str) -> SportsBarIngestResult:
        day = slug_day(slug)
        return run_sports_gamestate_ingest(
            plan_sports_objects([slug], (day, day), ClosureObjectKind.SPORTS_GAME_GAMESTATE),
            get_json=get_json,
            fetch_summary=fetch_espn_nfl_summary,
            backend=backend,
            tolerate_readonly_summary_cache=True,
        )

    return (
        SportsObjectFetcher(
            SportsObjectSpec(
                CLIENT_VENUE_SPORTS_BARS,
                ClosureObjectKind.SPORTS_GAME_BARS,
                SPORTS_BARS_SOURCE,
                0,
            ),
            backend,
            produce_bars,
            deadline,
        ),
        SportsObjectFetcher(
            SportsObjectSpec(
                CLIENT_VENUE_SPORTS,
                ClosureObjectKind.SPORTS_GAME_GAMESTATE,
                SPORTS_GAMESTATE_SOURCE,
                SPORTS_GAMESTATE_EMPTY_VERSION,
            ),
            backend,
            produce_gamestate,
            deadline,
        ),
    )
